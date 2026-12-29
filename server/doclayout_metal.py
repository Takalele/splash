"""Lower the pinned, batch-one PP-DocLayoutV4 export to Apple MLX Metal ops.

Only graph constants and shape arithmetic are NumPy values during tracing.
Page-dependent tensors stay on the GPU until the six detector outputs are ready.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import cache

import mlx.core as mx
import numpy as np


@cache
def _resize_kernel():
    return mx.fast.metal_kernel(
        name="splash_layout_cubic",
        input_names=["rgb", "xs", "ys", "wx", "wy"],
        output_names=["page"],
        source="""
        uint x = thread_position_in_grid.x, y = thread_position_in_grid.y;
        int3 sum = 0;
        for (int j = 0; j < 4; ++j) {
            int3 row = 0;
            int offset = ys[4*y+j] * rgb_shape[1];
            for (int i = 0; i < 4; ++i) {
                int p = 3 * (offset + xs[4*x+i]);
                row += int3(rgb[p], rgb[p+1], rgb[p+2]) * wx[4*x+i];
            }
            sum += row * wy[4*y+j];
        }
        int3 pixels = clamp((sum + (1 << 21)) >> 22, 0, 255);
        for (int c = 0; c < 3; ++c)
            page[(c * SIDE + y) * SIDE + x] = pixels[c] * (1.0f / 255.0f);
        """,
    )


def resize(pixels, x, y, wx, wy):
    side = len(x)
    return _resize_kernel()(
        inputs=[mx.array(a) for a in (pixels, x, y, wx, wy)],
        template=[("SIDE", side)],
        grid=(side, side, 1),
        threadgroup=(16, 16, 1),
        output_shapes=[(1, 3, side, side)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]


@cache
def _sampler():
    # GridSample: zero extension, bilinear, align_corners=false. One thread
    # per head/channel/sample; the three feature levels have different sides.
    return mx.fast.metal_kernel(
        name="splash_layout_grid_sample",
        input_names=["features", "coords"],
        output_names=["values"],
        source="""
        uint p = thread_position_in_grid.x;
        uint c = thread_position_in_grid.y;
        uint b = thread_position_in_grid.z;
        int width = features_shape[3], height = features_shape[2];
        int count = coords_shape[1] * coords_shape[2];
        int plane = b * features_shape[1] + c;
        int k = 2 * (b * count + p);
        float x = ((coords[k] + 1.0f) * width - 1.0f) * 0.5f;
        float y = ((coords[k+1] + 1.0f) * height - 1.0f) * 0.5f;
        float value = 0.0f;
        if (x > -1 && x < width && y > -1 && y < height) {
            int x0 = int(metal::floor(x)), y0 = int(metal::floor(y));
            float dx = x - x0, dy = y - y0;
            for (int j = 0; j < 2; ++j) {
                for (int i = 0; i < 2; ++i) {
                    if (uint(x0+i) < uint(width) && uint(y0+j) < uint(height)) {
                        int index = (plane * height + y0+j) * width + x0+i;
                        value += features[index] * (i ? dx : 1-dx) * (j ? dy : 1-dy);
                    }
                }
            }
        }
        values[plane * count + p] = value;
        """,
    )


def grid_sample(features, coords):
    n, c = features.shape[:2]
    h, w = coords.shape[1:3]
    return _sampler()(
        inputs=[features, coords],
        grid=(h * w, c, n),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, c, h, w)],
        output_dtypes=[mx.float32],
        stream=mx.gpu,
    )[0]


def _gpu(x):
    if isinstance(x, mx.array):
        return x
    # The export uses int64 for indices. All offsets fit in 32 bits.
    return mx.array(x, dtype=mx.int32 if x.dtype == np.int64 else None)


def _conv(x, kernel, attrs):
    padding = attrs.get("pads")
    if padding is None:  # Both even 2x2 stem kernels use SAME_UPPER.
        padding = ([0, 0], [1, 1])
    else:
        padding = padding[:2]
    out = mx.conv_general(
        x.transpose(0, 2, 3, 1),
        kernel,
        stride=attrs["strides"],
        padding=padding,
        kernel_dilation=attrs["dilations"],
        groups=attrs["group"],
    )
    return out.transpose(0, 3, 1, 2)


# Shared between constant folding and the corresponding MLX tensor ops.
_BINARY = {
    "Add": (np.add, mx.add),
    "Sub": (np.subtract, mx.subtract),
    "Mul": (np.multiply, mx.multiply),
    "Div": (np.divide, mx.divide),
    "Max": (np.maximum, mx.maximum),
    "Mod": (np.remainder, mx.remainder),
    "Less": (np.less, mx.less),
}
_CAST = {1: np.float32, 6: np.int32, 7: np.int64, 9: np.bool_, 11: np.float64}


def _op(kind, args, attrs):
    x = args[0]
    live = isinstance(x, mx.array)
    if kind == "Shape":
        return np.array(x.shape, dtype=np.int64)
    if kind == "Reshape":
        return x.reshape(tuple(n or x.shape[i] for i, n in enumerate(args[1].tolist())))
    if kind == "Slice":
        starts, ends, axes = args[1:4]
        steps = args[4] if len(args) == 5 else np.ones_like(axes)
        selection = [slice(None)] * x.ndim
        for axis, lo, hi, step in zip(axes, starts, ends, steps):
            selection[int(axis)] = slice(int(lo), int(hi), int(step))
        return x[tuple(selection)]
    if kind in ("Squeeze", "Unsqueeze"):
        lib = mx if live else np
        fn = lib.squeeze if kind == "Squeeze" else lib.expand_dims
        return fn(x, axis=tuple(args[1].tolist()) if len(args) > 1 else None)
    if kind == "Concat":
        axis = attrs["axis"]
        if any(isinstance(v, mx.array) for v in args):
            return mx.concatenate([_gpu(v) for v in args], axis=axis)
        return np.concatenate(args, axis=axis)
    if kind in _BINARY:
        host, gpu = _BINARY[kind]
        if live or isinstance(args[1], mx.array):
            return gpu(_gpu(x), _gpu(args[1]))
        return host(*args)
    if kind == "Cast":
        target = attrs["to"]
        if live:
            return x.astype({1: mx.float32, 7: mx.int32, 9: mx.bool_}[target])
        return x.astype(_CAST[target], copy=False)
    if kind == "Abs":
        return mx.abs(x) if live else np.abs(x)
    if kind == "Where":
        return mx.where(*map(_gpu, args))
    if kind == "Conv":
        return _conv(x, args[1], attrs)
    if kind == "BatchNormalization":
        scale, bias, mean, variance = args[1:]
        gain = scale / np.sqrt(variance + attrs["epsilon"])
        offset = bias - mean * gain
        return x * mx.array(gain[:, None, None]) + mx.array(offset[:, None, None])
    if kind == "MaxPool":
        # Stride-one 2x2 SAME_UPPER over the nonnegative stem activation.
        pair = mx.maximum(x[:, :, :, :-1], x[:, :, :, 1:])
        row = mx.concatenate([pair, x[:, :, :, -1:]], axis=3)
        return mx.concatenate(
            [mx.maximum(row[:, :, :-1], row[:, :, 1:]), row[:, :, -1:]], axis=2
        )
    if kind == "Resize":
        return mx.repeat(mx.repeat(x, 2, axis=2), 2, axis=3)
    if kind == "Transpose":
        return x.transpose(*attrs["perm"])
    if kind == "MatMul":
        # Attention projections can be slices of a packed constant.
        return x @ _gpu(args[1])
    if kind == "Einsum":
        return x @ args[1].swapaxes(-1, -2)
    if kind == "LayerNormalization":
        return mx.fast.layer_norm(x, _gpu(args[1]), _gpu(args[2]), attrs["epsilon"])
    if kind == "Relu":
        return mx.maximum(x, 0)
    if kind == "Sigmoid":
        return mx.sigmoid(x)
    if kind == "Softmax":
        return mx.softmax(x, axis=-1, precise=True)
    if kind == "Clip":
        return mx.clip(x, float(args[1].item()), float(args[2].item()))
    if kind in ("Log", "Erf", "Neg", "Floor"):
        return {"Log": mx.log, "Erf": mx.erf, "Neg": mx.negative, "Floor": mx.floor}[
            kind
        ](x)
    if kind in ("ReduceMax", "ReduceMin", "ReduceSum"):
        reduce = {"ReduceMax": mx.max, "ReduceMin": mx.min, "ReduceSum": mx.sum}[kind]
        return reduce(x, axis=-1, keepdims=bool(attrs["keepdims"]))
    if kind == "ArgMax":
        return mx.argmax(x, axis=-1)
    if kind == "TopK":
        indices = mx.argsort(-x, axis=-1)[..., : args[1].item()].astype(mx.int32)
        return mx.take_along_axis(x, indices, axis=-1), indices
    if kind == "GatherND":
        # Batch one: the first coordinate always selects image zero.
        return mx.take(x[0], args[1][..., 1], axis=0)
    if kind == "Split":
        return mx.split(x, np.cumsum(args[1])[:-1].tolist(), axis=1)
    if kind == "GridSample":
        return grid_sample(x, args[1])
    # Fixed feature-map geometry, masks and coordinate ramps, never page data.
    if kind == "Expand":
        return np.broadcast_to(x, np.broadcast_shapes(x.shape, tuple(args[1])))
    if kind == "Range":
        return np.arange(*[a.item() for a in args], dtype=x.dtype)
    if kind == "Tile":
        return np.tile(x, args[1])
    if kind == "EyeLike":
        return np.eye(*x.shape, dtype=x.dtype)
    if kind == "ConstantOfShape":
        return np.ones(tuple(x), dtype=np.float32)
    if kind == "NonZero":
        return np.array(np.nonzero(x))
    raise ValueError(f"unsupported PP-DocLayoutV4 operator: {kind}")


def _lower(model):
    # Parse only the already verified in-memory export. No ORT execution
    # provider, filesystem tensor references or downloaded code are involved.
    import onnx

    graph = onnx.load_model_from_string(model).graph
    names = {node.name: node.name for node in graph.input}
    constants, steps = {}, []
    for node in graph.node:
        kind = node.op_type
        inputs = [names[name] for name in node.input]
        names.update((name, name) for name in node.output)
        out = node.output[0]
        if kind == "Identity":
            names[out] = inputs[0]
        elif kind == "Constant":
            constants[out] = onnx.numpy_helper.to_array(node.attribute[0].t)
        else:
            attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
            if kind == "Conv":
                weight = constants[inputs[1]]
                constants[inputs[1]] = mx.array(
                    np.ascontiguousarray(weight.transpose(0, 2, 3, 1))
                )
            elif kind == "MatMul" and inputs[1] in constants:
                constants[inputs[1]] = _gpu(constants[inputs[1]])
            steps.append((kind, inputs, attrs, tuple(node.output)))
    outputs = [names[node.name] for node in graph.output]

    @mx.compile
    def forward(image, im_shape, scale_factor):
        values = dict(
            constants, image=image, im_shape=im_shape, scale_factor=scale_factor
        )
        for kind, inputs, attrs, targets in steps:
            result = _op(kind, [values[name] for name in inputs], attrs)
            if len(targets) == 1:
                values[targets[0]] = result
            else:
                values.update(zip(targets, result, strict=True))
        return tuple(_gpu(values[name]) for name in outputs)

    return forward


class MetalLayout:
    def __init__(self, model):
        if not mx.metal.is_available():
            raise RuntimeError("PP-DocLayoutV4 requires an available Metal GPU")
        # MLX streams and compiled graphs are thread-local. HTTP handlers are
        # short lived; keep one owner for the lifetime of the resident model.
        self.worker = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="layout-metal"
        )
        self.forward = self.worker.submit(self._load, model).result()

    @staticmethod
    def _load(model):
        with mx.stream(mx.gpu):
            return _lower(model)

    def run(self, image, prepare):
        return self.worker.submit(self._run, image, prepare).result()

    def _run(self, image, prepare):
        # Reduced-precision NAX matmuls can move proposals across the score
        # cutoff. Keep this model in FP32 without changing other MLX users.
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_ENABLE_TF32=0):
            feed = prepare(image)
            outputs = self.forward(
                feed["image"],
                mx.array(feed["im_shape"]),
                mx.array(feed["scale_factor"]),
            )
            mx.eval(*outputs)
            return tuple(np.asarray(x) for x in outputs)
