"""CPU inference and reading-order decoding for Paddle's PP-DocLayoutV4 export."""

import hashlib
import math
import os
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# PaddlePaddle/PP-DocLayoutV4_onnx, inference.onnx. The corresponding inference.yml
# fixes the input geometry and class order; never load config or code beside it.
_MODEL_SIZE = 136832715
_MODEL_SHA256 = "47e158c877ba082674a00463e01a52aa84917f3ba5a2c77731688c85eb4b6e75"
_SIDE = 800
_LABELS = (
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
)
# PaddleOCR-VL-1.8 pipeline settings, rather than the standalone draw threshold.
_THRESHOLD = 0.3
_KEEP_OUTER = {
    "chart",
    "display_formula",
    "doc_title",
    "inline_formula",
    "paragraph_title",
}
_VISUAL = {"chart", "image", "seal", "table"}


@dataclass(frozen=True)
class Region:
    """Original pixel coordinates, clockwise from the page's reading top-left."""

    label: str
    score: float
    quad: tuple[tuple[float, float], ...]


def _cubic_axis(length: int):
    # Paddle's INTER_CUBIC uses a=-0.75, replicated edges and 11-bit weights.
    # Pillow's BICUBIC uses a different kernel and antialiases reductions.
    pos = ((np.arange(_SIDE) + 0.5) * (length / _SIDE) - 0.5).astype(np.float32)
    base = np.floor(pos)
    t = pos - base
    a = -0.75
    left = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
    center = ((a + 2) * t - (a + 3)) * t * t + 1
    right = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1
    weights = np.stack((left, center, right, 1 - left - center - right), axis=1)
    indices = base.astype(np.intp)[:, None] + np.arange(-1, 3)
    return indices.clip(0, length - 1), np.rint(weights * 2048).astype(np.int32)


def _inputs(image: Image.Image) -> dict[str, np.ndarray]:
    width, height = image.size
    pixels = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
    tensor = np.empty((1, 3, _SIDE, _SIDE), np.float32)
    x, wx = _cubic_axis(width)
    y, wy = _cubic_axis(height)
    # Only gather the source rows needed by each strip, even for large PDFs.
    for start in range(0, _SIDE, 40):
        strip = slice(start, start + 40)
        rows, mapping = np.unique(y[strip], return_inverse=True)
        horizontal = sum(
            pixels[rows[:, None], x[:, k]] * wx[None, :, k, None] for k in range(4)
        )
        values = np.einsum(
            "ykxc,yk->yxc", horizontal[mapping.reshape(-1, 4)], wy[strip]
        )
        values += 1 << 21
        values >>= 22
        np.clip(values, 0, 255, out=values)
        tensor[0, :, strip] = values.transpose(2, 0, 1)
    tensor *= np.float32(1 / 255)
    return {
        "image": tensor,
        "im_shape": np.array([[_SIDE, _SIDE]], np.float32),
        "scale_factor": np.array([[_SIDE / height, _SIDE / width]], np.float32),
    }


def _cycle(graph: list[list[int]]) -> list[int] | None:
    visited = set()
    path = []

    def visit(node):
        if node in path:
            return path[path.index(node) :] + [node]
        if node not in visited:
            visited.add(node)
            path.append(node)
            for target in graph[node]:
                if cycle := visit(target):
                    return cycle
            path.pop()
        return None

    for node in range(len(graph)):
        if cycle := visit(node):
            return cycle
    return None


def _reading_order(
    queries: np.ndarray, relative: np.ndarray, direct: np.ndarray
) -> np.ndarray:
    """Decode D²RO into row indices. Multiple classes can share a query."""
    unique, inverse = np.unique(queries, return_inverse=True)
    subset = np.ix_(unique, unique)
    edges = direct[subset]
    np.fill_diagonal(edges, 0)
    graph = [np.flatnonzero(row > 0).tolist() for row in edges]
    while cycle := _cycle(graph):
        source, target = min(zip(cycle, cycle[1:]), key=edges.__getitem__)
        graph[source].remove(target)

    # Stable sigmoid: masked pairs can have logits of magnitude 10,000.
    logits = relative[subset]
    exp = np.exp(-np.abs(logits))
    votes = np.where(logits >= 0, 1, exp) / (1 + exp)
    np.fill_diagonal(votes, 0)
    precedents = votes.sum(axis=0)
    parents = [[] for _ in graph]
    for node, targets in enumerate(graph):
        for target in targets:
            parents[target].append(node)

    # Rank weakly connected components by mean incoming relative-order vote.
    components = []
    seen = set()
    for root in range(len(graph)):
        if root in seen:
            continue
        component = [root]
        seen.add(root)
        for node in component:
            for other in graph[node] + parents[node]:
                if other not in seen:
                    component.append(other)
                    seen.add(other)
        components.append(sorted(component))
    components.sort(key=lambda c: precedents[c].mean())

    # Within each component, prefer the zero-indegree node that wins the
    # most pairwise comparisons against the other currently eligible nodes.
    degree = list(map(len, parents))
    ordered = []
    for component in components:
        ready = [i for i in component if not degree[i]]
        while ready:
            best = ready[0]
            if len(ready) > 1:
                best = max(ready, key=lambda i: (votes[i, ready].sum(), -i))
            ordered.append(best)
            ready.remove(best)
            for target in graph[best]:
                degree[target] -= 1
                if not degree[target]:
                    ready.append(target)
    ranks = np.empty(len(graph), np.intp)
    ranks[ordered] = np.arange(len(graph))
    return np.argsort(ranks[inverse], kind="stable")


def _turn(a, b, point):
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def _area(points):
    return (
        sum(_turn(points[0], points[i - 1], points[i]) for i in range(2, len(points)))
        / 2
    )


def _intersection(points, clip):
    # Clip against the four interior half-planes. Axis-aligned IoU would
    # suppress adjacent lines on a rotated page.
    for i, end in enumerate(clip):
        start = clip[i - 1]
        output = []
        prev = points[-1]
        prev_side = _turn(start, end, prev)
        for point in points:
            side = _turn(start, end, point)
            if (side >= 0) != (prev_side >= 0):
                t = prev_side / (prev_side - side)
                output.append(
                    (
                        prev[0] + t * (point[0] - prev[0]),
                        prev[1] + t * (point[1] - prev[1]),
                    )
                )
            if side >= 0:
                output.append(point)
            prev, prev_side = point, side
        if len(output) < 3:
            return 0.0
        points = output
    return _area(points)


def _filter(regions: list[Region], width: int, height: int) -> list[Region]:
    if not regions:
        return []
    areas = [_area(r.quad) for r in regions]
    quads = np.array([r.quad for r in regions])
    low, high = quads.min(axis=1), quads.max(axis=1)
    large = (0.82 if width > height else 0.93) * width * height
    dropped = {
        i for i, r in enumerate(regions) if r.label == "image" and areas[i] > large
    }
    if len(dropped) == len(regions):
        dropped.clear()

    # Greedy NMS by confidence. Save only relevant intersections so that the
    # subsequent containment and reading-order passes need no polygon work.
    overlaps = {}
    kept = []
    for i in sorted(range(len(regions)), key=lambda i: -regions[i].score):
        if i in dropped:
            continue
        for j in kept:
            if (
                low[i, 0] >= high[j, 0]
                or low[j, 0] >= high[i, 0]
                or low[i, 1] >= high[j, 1]
                or low[j, 1] >= high[i, 1]
            ):
                continue
            intersection = _intersection(regions[i].quad, regions[j].quad)
            threshold = 0.6 if regions[i].label == regions[j].label else 0.98
            if intersection >= threshold * (areas[i] + areas[j] - intersection):
                dropped.add(i)
                break
            ratio = intersection / min(areas[i], areas[j])
            if ratio > 0.5:
                overlaps[min(i, j), max(i, j)] = ratio
        else:
            kept.append(i)

    nested = set()
    for (i, j), ratio in overlaps.items():
        if ratio >= 0.9 and i not in dropped and j not in dropped:
            outer, inner = (i, j) if areas[i] >= areas[j] else (j, i)
            if regions[outer].label in _KEEP_OUTER:
                nested.add(inner)
    dropped.update(nested)
    dropped.update(i for i, r in enumerate(regions) if r.label == "reference")
    for (i, j), ratio in sorted(overlaps.items()):
        if i in dropped or j in dropped:
            continue
        labels = {regions[i].label, regions[j].label}
        if "inline_formula" in labels:
            dropped.update(k for k in (i, j) if regions[k].label == "inline_formula")
        elif ratio > 0.7:
            # Keep annotations inside illustrations, but not individual text
            # detections inside tables: the table recognizer reads those cells.
            if (
                len(labels) > 1
                and labels & _VISUAL
                and ("table" not in labels or labels <= _VISUAL)
            ):
                continue
            dropped.add(j if areas[i] >= areas[j] else i)
    return [region for i, region in enumerate(regions) if i not in dropped]


def _decode(outputs, size: tuple[int, int]) -> list[Region]:
    boxes, count, queries, relative, direct, warp = outputs
    boxes = boxes[: count[0]]
    keep = np.flatnonzero((boxes[:, 1] > _THRESHOLD) & (boxes[:, 0] >= 0))
    if not len(keep):
        return []
    order = _reading_order(queries[0, keep], relative[0], direct[0])
    # V4's corners are already in original pixels. Only change the starting
    # corner for a confident page orientation; preserve the predicted skew.
    roll, confidence = warp[0, :2]
    angle = math.radians(roll) if confidence >= 0.9 else 0.0
    cos, sin = math.cos(angle), math.sin(angle)
    regions = []
    for row in boxes[keep[order]]:
        points = row[2:].reshape(4, 2).clip(0, size)
        if not np.isfinite(points).all() or np.any(np.ptp(np.rint(points), axis=0) < 6):
            continue
        quad = tuple((float(x), float(y)) for x, y in points)
        if any(_turn(quad[i - 2], quad[i - 1], quad[i]) <= 0 for i in range(4)):
            continue
        if angle:
            start = min(
                range(4),
                key=lambda k: (cos + sin) * quad[k][0] + (cos - sin) * quad[k][1],
            )
            quad = quad[start:] + quad[:start]
        regions.append(Region(_LABELS[int(row[0])], float(row[1]), quad))
    return _filter(regions, *size)


class DocLayout:
    def __init__(self, path: Path):
        # Hash and load the same bounded byte buffer. In particular ORT must
        # never reopen a network path that could have changed since validation.
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size != _MODEL_SIZE:
                raise ValueError(
                    "Expected the official PP-DocLayoutV4 inference.onnx file"
                )
            model = stream.read(_MODEL_SIZE + 1)
        if hashlib.sha256(model).hexdigest() != _MODEL_SHA256:
            raise ValueError(
                "PP-DocLayoutV4 inference.onnx failed SHA-256 verification"
            )

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            model, options, providers=["CPUExecutionProvider"]
        )

    def detect(self, image: Image.Image) -> list[Region]:
        # A uniformly blank scan can otherwise score as a full-page table.
        if image.getcolors(maxcolors=1) is not None:
            return []
        return _decode(self._session.run(None, _inputs(image)), image.size)
