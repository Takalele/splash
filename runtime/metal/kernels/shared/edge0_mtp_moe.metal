#include "metal/abi/Edge0MtpMoE.h"
#include "metal/kernels/common/activation.h"

// dense.bin uses native Q8_0 blocks. Adjacent blocks alternate their alignment mod 4.
struct Edge0MtpQ8 {
  half scale;
  packed_char4 q[8];
};
static_assert(sizeof(Edge0MtpQ8) == 34, "native Q8_0 block");

kernel void edge0_mtp_logits(device const bfloat4 *input [[buffer(0)]], device const bfloat4 *router [[buffer(1)]],
                              device const bfloat4 *shared_gate [[buffer(2)]], device Edge0MtpMoEScratch &s [[buffer(3)]],
                              uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group * EDGE0_SIMDGROUPS + sg;
  if (row > EDGE0_EXPERTS) return;
  device const bfloat4 *w = row == EDGE0_EXPERTS ? shared_gate : router + row * (EDGE0_HIDDEN / 4);
  float v = 0;
  for (uint i = lane; i < EDGE0_HIDDEN / 4; i += 32) v += dot(float4(w[i]), float4(input[i]));
  v = simd_sum(v);
  if (lane != 0) return;
  if (row == EDGE0_EXPERTS) s.weights[EDGE0_TOP_K] = splash_sigmoid(v);
  else s.logits[row] = v;
}

// Normalizing the top ten softmax probabilities cancels the 512-way denominator. Select on logits,
// breaking ties by lower expert id, then evaluate the stable softmax only over the winners.
kernel void edge0_mtp_route(device Edge0MtpMoEScratch &s [[buffer(0)]], uint lane [[thread_index_in_simdgroup]]) {
  float logits[EDGE0_EXPERTS / 32];
  for (uint i = 0; i < EDGE0_EXPERTS / 32; ++i) logits[i] = s.logits[32 * i + lane];
  float chosen = 0;
  uint expert = 0;
  for (uint rank = 0; rank < EDGE0_TOP_K; ++rank) {
    float best = -INFINITY;
    uint id = lane;
    for (uint i = 0; i < EDGE0_EXPERTS / 32; ++i) {
      if (logits[i] > best) {
        best = logits[i];
        id = 32 * i + lane;
      }
    }
    const float top = simd_max(best);
    const uint winner = simd_min(best == top ? id : ~0u);
    if (lane == rank) {
      chosen = top;
      expert = winner;
    }
    if (lane == winner % 32) logits[winner / 32] = -INFINITY;
  }
  const float largest = simd_broadcast_first(chosen);
  const float p = lane < EDGE0_TOP_K ? exp(chosen - largest) : 0;
  const float sum = simd_sum(p);
  if (lane < EDGE0_TOP_K) {
    s.ids[lane] = expert;
    s.weights[lane] = p / sum;
  }
}

// Each lane consumes eight adjacent values. Q2_0 is little-endian, with levels {-1, 0, 1, 2}.
inline float mtp_q2_dot(ushort word, float4 x, float4 y) {
  const ushort4 lo = (ushort4(word) >> ushort4(0, 2, 4, 6)) & ushort(3);
  const ushort4 hi = (ushort4(word) >> ushort4(8, 10, 12, 14)) & ushort(3);
  return dot(float4(lo) - 1.0f, x) + dot(float4(hi) - 1.0f, y);
}

inline float mtp_q8_dot(device const Edge0MtpQ8 *row, uint i, float4 x, float4 y) {
  device const Edge0MtpQ8 &block = row[i / 4];
  const uint offset = (i % 4) * 2;
  return float(block.scale) * (dot(float4(block.q[offset]), x) + dot(float4(block.q[offset + 1]), y));
}

kernel void edge0_mtp_gate_up(device const bfloat4 *input [[buffer(0)]], device const Edge0MtpExpert *experts [[buffer(1)]],
                               device const Edge0MtpQ8 *gate [[buffer(2)]], device const Edge0MtpQ8 *up [[buffer(3)]],
                               device Edge0MtpMoEScratch &s [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group.x * EDGE0_SIMDGROUPS + sg, route = group.y;
  float g = 0, u = 0;
  if (route == EDGE0_TOP_K) {
    const uint base = row * (EDGE0_HIDDEN / 32);
    for (uint i = lane; i < EDGE0_HIDDEN / 8; i += 32) {
      const float4 x = float4(input[2 * i]), y = float4(input[2 * i + 1]);
      g += mtp_q8_dot(gate + base, i, x, y);
      u += mtp_q8_dot(up + base, i, x, y);
    }
  } else {
    device const Edge0MtpExpert &e = experts[s.ids[route]];
    for (uint i = lane; i < EDGE0_HIDDEN / 8; i += 32) {
      const float4 x = float4(input[2 * i]), y = float4(input[2 * i + 1]);
      g += float(as_type<half>(e.gate_up_scales[2 * row][i / 8])) * mtp_q2_dot(e.gate_up[2 * row][i], x, y);
      u += float(as_type<half>(e.gate_up_scales[2 * row + 1][i / 8])) * mtp_q2_dot(e.gate_up[2 * row + 1][i], x, y);
    }
  }
  g = simd_sum(g);
  u = simd_sum(u);
  if (lane == 0) s.middle[route][row] = s.weights[route] * splash_silu(g) * u;
}

// The scalar route weights commute with down. Accumulate all eleven weighted projections into a
// single SIMD reduction per output column, without materializing a [routes, hidden] buffer.
kernel void edge0_mtp_down(device const Edge0MtpMoEScratch &s [[buffer(0)]], device const Edge0MtpExpert *experts [[buffer(1)]],
                            device const Edge0MtpQ8 *down [[buffer(2)]], device bfloat *output [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const uint row = group * EDGE0_SIMDGROUPS + sg;
  float sum = 0;
  for (uint route = 0; route < EDGE0_TOP_K; ++route) {
    device const Edge0MtpExpert &e = experts[s.ids[route]];
    device const packed_float4 *x = (device const packed_float4 *)s.middle[route];
    for (uint i = lane; i < EDGE0_INTERMEDIATE / 8; i += 32)
      sum += float(as_type<half>(e.down_scales[row][i / 8])) * mtp_q2_dot(e.down[row][i], x[2 * i], x[2 * i + 1]);
  }
  device const packed_float4 *x = (device const packed_float4 *)s.middle[EDGE0_TOP_K];
  for (uint i = lane; i < EDGE0_INTERMEDIATE / 8; i += 32)
    sum += mtp_q8_dot(down + row * (EDGE0_INTERMEDIATE / 32), i, x[2 * i], x[2 * i + 1]);
  sum = simd_sum(sum);
  if (lane == 0) output[row] = bfloat(sum);
}
