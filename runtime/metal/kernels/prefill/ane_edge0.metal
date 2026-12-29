#include "metal/abi/AneEdge0.h"

using namespace metal;

// One simdgroup per output row. Requantize the signed Q8_0 block scales against the largest magnitude
// in the row. The ANE matmul takes a common 1/128 factor per operand; restore it at scatter.
kernel void ane_edge0_weights(device const uchar *matrix [[buffer(0)]], device char4 *packed [[buffer(1)]],
                              device float *scales [[buffer(2)]], constant uint &width [[buffer(3)]],
                              uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tid / 32, blocks = width / 32;
  matrix += row * blocks * 34;
  float peak = 0;
  for (uint j = lane; j < blocks; j += 32)
    peak = max(peak, abs(float(*(device const half *)(matrix + j * 34))));
  peak = simd_max(peak);
  if (!lane) scales[row] = peak * 128;
  float inverse = peak ? 1.0f / peak : 0.0f;
  for (uint i = lane; i < width / 4; i += 32) {
    device const uchar *block = matrix + i / 8 * 34;
    float4 codes = float4(((device const packed_char4 *)(block + 2))[i % 8]);
    float ratio = float(*(device const half *)block) * inverse;
    packed[row * (width / 4) + i] = char4(clamp(rint(codes * ratio), -128.0f, 127.0f));
  }
}

// Test exponent bits rather than isfinite, which fast math can fold to true.
inline bool ane_edge0_finite(float value) { return (as_type<uint>(value) & 0x7f800000u) != 0x7f800000u; }

template <class Input>
inline float ane_edge0_pack(device const Input *input, device char *output, device atomic_uint *status,
                            uint width, uint lane) {
  float peak = 0;
  bool finite = true;
  for (uint i = lane; i < width; i += 32) {
    float value = float(input[i]);
    finite &= ane_edge0_finite(value);
    peak = max(peak, abs(value));
  }
  if (simd_any(!finite)) {
    if (!lane) atomic_store_explicit(status, 1u, memory_order_relaxed);
    return 0;
  }
  peak = simd_max(peak);
  float inverse = 127.0f / max(peak, 0x1p-100f);
  for (uint i = lane; i < width; i += 32)
    output[i * ANE_EDGE0_ROWS] = char(clamp(rint(float(input[i]) * inverse), -127.0f, 127.0f));
  return peak * (128.0f / 127.0f);
}

kernel void ane_edge0_pack_d(device const bfloat *input [[buffer(0)]], device char *packed [[buffer(1)]],
                             device float *scales [[buffer(2)]], device atomic_uint *status [[buffer(3)]],
                             constant uint &first [[buffer(4)]], uint tid [[thread_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
  uint token = tid / 32;
  float scale = ane_edge0_pack(input + (first + token) * EDGE0_HIDDEN, packed + token, status, EDGE0_HIDDEN, lane);
  if (!lane) scales[token] = scale;
}

kernel void ane_edge0_scatter_d(device const half *products [[buffer(0)]], device const float *weights [[buffer(1)]],
                                device const float *scales [[buffer(2)]], device const float *inverse [[buffer(3)]],
                                device float *projected [[buffer(4)]], device atomic_uint *status [[buffer(5)]],
                                constant AneEdge0Params &p [[buffer(6)]], uint2 pos [[thread_position_in_grid]]) {
  uint token = p.first + pos.y;
  float value = float(products[pos.x * ANE_EDGE0_ROWS + token]) * weights[pos.x] * scales[token];
  if (!p.nvfp4) value *= inverse[pos.x % p.latent];
  if (!ane_edge0_finite(value)) {
    atomic_store_explicit(status, 1u, memory_order_relaxed);
    value = 0;
  }
  projected[pos.y * EDGE0_GROUPS * p.latent + pos.x] = value;
}

// Pool leaves each group's input at the first participating rank. Keep compact slots within the chunk,
// marking unused columns so that scatter never overwrites a masked route or the shared expert.
kernel void ane_edge0_pack_u(device const Edge0Chunk &chunk [[buffer(0)]], device const float *down [[buffer(1)]],
                             device char *packed [[buffer(2)]], device AneEdge0Slot *slots [[buffer(3)]],
                             device atomic_uint *status [[buffer(4)]], constant AneEdge0Params &p [[buffer(5)]],
                             uint2 tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  uint group = tid.y, index = tid.x / 32, column = p.first + index;
  uint slot = group * ANE_EDGE0_ROWS + column;
  if (index >= chunk.counts[group]) {
    if (!lane) slots[slot] = AneEdge0Slot{~0u, 0};
    return;
  }
  Edge0GroupRow row = chunk.groups[group][index];
  down += (row.token * EDGE0_TOP_K + ctz(row.mask)) * p.latent;
  float scale = ane_edge0_pack(down, packed + group * p.latent * ANE_EDGE0_ROWS + column, status, p.latent, lane);
  if (!lane) slots[slot] = AneEdge0Slot{p.first + row.token, scale};
}

kernel void ane_edge0_scatter_u(device const half *products [[buffer(0)]], device const float *weights [[buffer(1)]],
                                device const AneEdge0Slot *slots [[buffer(2)]], device bfloat *output [[buffer(3)]],
                                device atomic_uint *status [[buffer(4)]], constant uint &first [[buffer(5)]],
                                uint3 pos [[thread_position_in_grid]]) {
  AneEdge0Slot slot = slots[pos.z * ANE_EDGE0_ROWS + pos.y];
  if (slot.token == ~0u) return;
  uint row = pos.z * EDGE0_HIDDEN + pos.x;
  bfloat value = bfloat(float(products[row * ANE_EDGE0_ROWS + pos.y]) * weights[row] * slot.scale);
  if (!ane_edge0_finite(float(value))) {
    atomic_store_explicit(status, 1u, memory_order_relaxed);
    value = bfloat(0);
  }
  uint route = (first + slot.token) * EDGE0_ROUTES + pos.z;
  output[route * EDGE0_HIDDEN + pos.x] = value;
}
