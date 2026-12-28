#include "metal/abi/Edge0.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_embedding_formats.h"

// Four adjacent values of a native Q8_0 row. Consecutive lanes cover a group of four blocks.
inline float4 edge0_q8_values(device const uchar *row, uint k) {
  device const uchar *block = row + (k / GgufEmbedQ80::Weights) * GgufEmbedQ80::Bytes;
  return float4(GgufEmbedQ80::decode(block, k), GgufEmbedQ80::decode(block, k + 1),
                GgufEmbedQ80::decode(block, k + 2), GgufEmbedQ80::decode(block, k + 3));
}

// One simdgroup per output column, reusing its weights across up to four input rows. The gate/up sums and the
// activated rows round to bf16 as in the other MoE SwiGLU passes.
template <bool GateUp>
inline void edge0_shared_product(device const bfloat4 *input, device const uchar *weights, device const uchar *gate,
                                 device bfloat *output, uint rows, uint2 group, uint sg, uint lane) {
  constexpr uint K = GateUp ? EDGE0_HIDDEN : EDGE0_INTERMEDIATE;
  constexpr uint N = GateUp ? EDGE0_INTERMEDIATE : EDGE0_HIDDEN;
  constexpr uint rowBytes = K / GgufEmbedQ80::Weights * GgufEmbedQ80::Bytes;
  static_assert(K % 128 == 0 && N % EDGE0_SIMDGROUPS == 0, "whole shared projection tiles");
  const uint column = group.x * EDGE0_SIMDGROUPS + sg, first = group.y * 4;
  const uint count = min(4u, rows - first);
  float4 sums = 0, gates = 0;
  for (uint k = 4 * lane; k < K; k += 128) {
    const float4 w = edge0_q8_values(weights + column * rowBytes, k);
    float4 g;
    if constexpr (GateUp) g = edge0_q8_values(gate + column * rowBytes, k);
#pragma unroll
    for (uint r = 0; r < 4; ++r) {
      if (r >= count) continue;
      const float4 x = float4(input[(first + r) * (K / 4) + k / 4]);
      sums[r] += dot(x, w);
      if constexpr (GateUp) gates[r] += dot(x, g);
    }
  }
  sums = simd_sum(sums);
  if constexpr (GateUp) gates = simd_sum(gates);
  if (lane >= count) return;
  const uint row = first + lane;
  if constexpr (GateUp) {
    output[row * N + column] = bfloat(splash_silu(float(bfloat(gates[lane]))) * float(bfloat(sums[lane])));
  } else {
    output[(row * EDGE0_ROUTES + EDGE0_TOP_K) * N + column] = bfloat(sums[lane]);
  }
}

kernel void edge0_shared_gate_up(device const bfloat4 *input [[buffer(0)]], device const uchar *gate [[buffer(1)]],
                                 device const uchar *up [[buffer(2)]], device bfloat *intermediate [[buffer(3)]],
                                 constant uint &rows [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  edge0_shared_product<true>(input, up, gate, intermediate, rows, group, sg, lane);
}

kernel void edge0_shared_down(device const bfloat4 *intermediate [[buffer(0)]], device const uchar *down [[buffer(1)]],
                              device bfloat *output [[buffer(2)]], constant uint &rows [[buffer(3)]],
                              uint2 group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  edge0_shared_product<false>(intermediate, down, nullptr, output, rows, group, sg, lane);
}
