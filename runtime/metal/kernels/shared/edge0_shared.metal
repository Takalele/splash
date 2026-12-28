#include "metal/abi/Edge0.h"
#include "metal/kernels/common/activation.h"
#include "metal/abi/QuantFormat.h"

// One simdgroup per output column, reusing its weights across up to four input rows. The gate/up sums and the
// activated rows round to bf16 as in the other MoE SwiGLU passes.
template <bool GateUp>
inline void edge0_shared_product(device const bfloat4 *input, device const char4 *weights, device const half *scales,
                                 device const char4 *gate, device const half *gateScales, device bfloat *output,
                                 uint rows, uint2 group, uint sg, uint lane) {
  constexpr uint K = GateUp ? EDGE0_HIDDEN : EDGE0_INTERMEDIATE;
  constexpr uint N = GateUp ? EDGE0_INTERMEDIATE : EDGE0_HIDDEN;
  static_assert(K % 128 == 0 && N % EDGE0_SIMDGROUPS == 0, "whole shared projection tiles");
  const uint column = group.x * EDGE0_SIMDGROUPS + sg, first = group.y * 4;
  const uint count = min(4u, rows - first);
  float4 sums = 0, gates = 0;
  for (uint k = 4 * lane; k < K; k += 128) {
    // Reuse the ANE packer's tiled Q8_0 codes and scales, including their interleaved four-value slots.
    const uint block = uint(quant_tile_index(column, k / 32, K / 32));
    const uint index = block * 8 + quant_slot(k % 32) / 4;
    const float4 w = float4(weights[index]) * float(scales[block]);
    float4 g;
    if constexpr (GateUp) g = float4(gate[index]) * float(gateScales[block]);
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

kernel void edge0_shared_gate_up(device const bfloat4 *input [[buffer(0)]], device const char4 *gate [[buffer(1)]],
                                 device const half *gateScales [[buffer(2)]], device const char4 *up [[buffer(3)]],
                                 device const half *upScales [[buffer(4)]], device bfloat *intermediate [[buffer(5)]],
                                 constant uint &rows [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  edge0_shared_product<true>(input, up, upScales, gate, gateScales, intermediate, rows, group, sg, lane);
}

kernel void edge0_shared_down(device const bfloat4 *intermediate [[buffer(0)]], device const char4 *down [[buffer(1)]],
                              device const half *scales [[buffer(2)]], device bfloat *output [[buffer(3)]],
                              constant uint &rows [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  edge0_shared_product<false>(intermediate, down, scales, nullptr, nullptr, output, rows, group, sg, lane);
}
