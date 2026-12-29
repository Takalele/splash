#include "metal/abi/PaddleVision.h"
#include "metal/abi/Vision.h"
#include "metal/kernels/common/merge_blocks.h"
#include <metal_stdlib>

using namespace metal;

// The tower attends the entire image. Keep the four patches of each projector row together throughout it, using
// their original raster coordinates for the convolution, the learned positions and both RoPE axes.
kernel void paddle_vision_prepare(
    device const uchar *pixels [[buffer(0)]],
    device const bfloat *table [[buffer(1)]],
    device bfloat *patches [[buffer(2)]],
    device bfloat *positions [[buffer(3)]],
    device float *rope_cos [[buffer(4)]],
    device float *rope_sin [[buffer(5)]],
    constant VisionGridParams &grid [[buffer(6)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint patch = SPLASH_PADDLE_VISION_PATCH;
    constexpr uint columns = SPLASH_PADDLE_VISION_PATCH_COLUMNS;
    constexpr uint side = SPLASH_PADDLE_VISION_POSITION_SIDE;
    constexpr uint hidden = SPLASH_PADDLE_VISION_HIDDEN;
    constexpr uint head_dim = SPLASH_PADDLE_VISION_HEAD_DIM;
    const uint2 pos = merge_block_position(token, grid.grid_width);
    for (uint feature = tid; feature < columns; feature += 256) {
        const uint channel = feature / (patch * patch);
        float value = 0.0f;
        if (channel < 3) {
            const uint y = pos.x * patch + feature / patch % patch;
            const uint x = pos.y * patch + feature % patch;
            value = float(pixels[(y * grid.grid_width * patch + x) * 3 + channel]) * (2.0f / 255.0f) - 1.0f;
        }
        patches[token * columns + feature] = bfloat(value);
    }

    // Generation sets interpolate_pos_encoding=True: bilinear with align_corners=False, not a lookup in the
    // packing_position_embedding table. Sampling outside the table repeats the nearest edge.
    const float2 size(grid.grid_height, grid.grid_width);
    const float2 source = clamp((float2(pos) + 0.5f) * (float(side) / size) - 0.5f, 0.0f, float(side - 1));
    const uint2 lo = uint2(source), hi = min(lo + 1u, side - 1u);
    const float2 t = source - float2(lo);
    for (uint d = tid; d < hidden; d += 256) {
        const float top = mix(float(table[(lo.x * side + lo.y) * hidden + d]),
                              float(table[(lo.x * side + hi.y) * hidden + d]), t.y);
        const float bottom = mix(float(table[(hi.x * side + lo.y) * hidden + d]),
                                 float(table[(hi.x * side + hi.y) * hidden + d]), t.y);
        positions[token * hidden + d] = bfloat(mix(top, bottom, t.x));
    }

    // Per head, 18 row frequencies then 18 column frequencies, repeated for the second half of a split rotation.
    if (tid < head_dim / 2) {
        constexpr uint frequencies = head_dim / 4;
        const float inverse = precise::pow(float(SPLASH_PADDLE_VISION_ROPE_THETA),
                                           -float(tid % frequencies) / float(frequencies));
        const float angle = float(pos[tid / frequencies]) * inverse;
        const uint index = token * head_dim + tid;
        rope_cos[index] = rope_cos[index + head_dim / 2] = precise::cos(angle);
        rope_sin[index] = rope_sin[index + head_dim / 2] = precise::sin(angle);
    }
}

// Both the projection and the residual addition round to bf16 in the checkpoint's vision tower.
kernel void paddle_vision_residual(
    device bfloat4 *hidden [[buffer(0)]],
    device const bfloat4 *update [[buffer(1)]],
    uint token [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    constexpr uint width = SPLASH_PADDLE_VISION_HIDDEN / 4;
    for (uint i = tid; i < width; i += 256) {
        const uint index = token * width + i;
        hidden[index] = bfloat4(float4(hidden[index]) + float4(update[index]));
    }
}
