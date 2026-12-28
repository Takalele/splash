#include "metal/abi/Edge0.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/quant_formats.h"

// One simdgroup per output. A Q8_0 row is a sequence of {half scale, char codes[32]}; the codes
// are only two-byte aligned. Four adjacent lanes share a scale and read one whole block.
template <class Input4>
inline float edge0_q8(device const uchar *w, device const Input4 *x, uint width, uint lane) {
  float sum = 0;
  for (uint i = lane; i < width / 8; i += 32) {
    device const uchar *block = w + i / 4 * 34;
    device const packed_char4 *q = (device const packed_char4 *)(block + 2 + i % 4 * 8);
    float v = dot(float4(q[0]), float4(x[2 * i])) + dot(float4(q[1]), float4(x[2 * i + 1]));
    sum = fma(float(*(device const half *)block), v, sum);
  }
  return simd_sum(sum);
}

// D is shared within a group. Skip groups this token did not visit; column calibration precedes both
// expert projections. Exclude an ANE-owned shared slice until joinShared adds it after the GPU combine.
kernel void edge0_d(device const bfloat4 *input [[buffer(0)]], device const uchar *d [[buffer(1)]],
                    device const uint *labels [[buffer(2)]], device const uint *selected [[buffer(3)]],
                    device const float *inverse [[buffer(4)]], device float *projected [[buffer(5)]],
                    device uint *route_rows [[buffer(6)]], constant Edge0Params &p [[buffer(7)]],
                    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint column = tile.x * EDGE0_SIMDGROUPS + sg;
  uint token = p.first_row + tile.z;
  uint first = token * EDGE0_ROUTES;
  if (column == 0 && tile.y == 0 && lane < EDGE0_ROUTES)
    route_rows[first + lane] = p.skip_shared && lane == EDGE0_TOP_K ? ~0u : first + lane;
  if (!simd_any(labels[selected[first + min(lane, EDGE0_TOP_K - 1)]] == tile.y)) return;

  uint row = tile.y * p.latent + column;
  float v = edge0_q8(d + row * (EDGE0_HIDDEN / 32 * 34), input + token * (EDGE0_HIDDEN / 4), EDGE0_HIDDEN, lane);
  if (lane == 0) projected[tile.z * EDGE0_GROUPS * p.latent + row] = p.nvfp4 ? v : v * inverse[column];
}

// Each Q3_K block holds 8 groups of 32. The high bit comes from the group's bit in each of the
// first 32 bytes; the low two bits share a byte with three other groups. Each 16 has its own scale.
inline float edge0_q3k(device const uchar *w, device const float4 *x, uint width, uint lane) {
  float sum = 0;
  for (uint i = lane; i < width / 16; i += 32) {
    device const uchar *block = w + i / 16 * 110;
    uint group = (i / 2) % 8;
    device const ushort *scales = (device const ushort *)(block + 96);
    float2 s = FmtQ3K::scales(as_type<half>(scales[6]), scales[group % 4], scales[4 + group % 2], group).s;
    device const packed_uchar4 *hi = (device const packed_uchar4 *)(block + (i % 2) * 16);
    device const packed_uchar4 *lo = hi + 8 + group / 4 * 8;
    float dot16 = 0;
    for (uint j = 0; j < 4; ++j) {
      uint4 code = ((uint4(hi[j]) >> group) & 1u) * 4u + ((uint4(lo[j]) >> (2 * (group % 4))) & 3u);
      dot16 += dot(float4(code) - 4.0f, x[4 * i + j]);
    }
    sum = fma(s[i % 2], dot16, sum);
  }
  return simd_sum(sum);
}

// Each byte supplies a pair of codes, 8 values apart for NVFP4 or 16 for IQ4_NL.
template <bool NV>
inline float edge0_nibbles(device const uchar *w, device const float4 *x, uint width, uint lane) {
  float sum = 0;
  for (uint i = lane; i < width / 16; i += 32) {
    device const uchar *bytes;
    uint first;
    float scale;
    if constexpr (NV) {
      device const uchar *block = w + i / 4 * 36;
      uint e = block[i % 4] & 127u;
      // The FP4 codebook contains twice the E2M1 value. UE4M3 reserves 0x7f for zero.
      scale = e == 127u ? 0.0f : float(quant_e4m3_pair(e).x) * 128.0f;
      bytes = block + 4 + i % 4 * 8;
      first = i * 4;
    } else {
      device const uchar *block = w + i / 2 * 18;
      scale = float(*(device const half *)block);
      bytes = block + 2 + i % 2 * 8;
      first = i / 2 * 8 + i % 2 * 2;
    }
    float v = 0;
    for (uint j = 0; j < 2; ++j) {
      uchar4 q = ((device const packed_uchar4 *)bytes)[j];
      float4 low, high;
      for (uint k = 0; k < 4; ++k) {
        low[k] = NV ? kFP4Values[q[k] & 15] : kIQ4NLValues[q[k] & 15];
        high[k] = NV ? kFP4Values[q[k] >> 4] : kIQ4NLValues[q[k] >> 4];
      }
      v += dot(low, x[first + j]) + dot(high, x[first + j + (NV ? 2 : 4)]);
    }
    sum = fma(scale, v, sum);
  }
  return simd_sum(sum);
}

inline uint edge0_route(constant Edge0Params &p, uint3 tile) {
  return (p.first_row + tile.z) * EDGE0_ROUTES + tile.y;
}

kernel void edge0_gate_up(device const float4 *projected [[buffer(0)]], device const uchar *experts [[buffer(1)]],
                          device const uint *labels [[buffer(2)]], device const uint *selected [[buffer(3)]],
                          device float *middle [[buffer(4)]], constant Edge0Params &p [[buffer(5)]],
                          uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  uint row = tile.x * EDGE0_SIMDGROUPS + sg;
  uint expert = selected[edge0_route(p, tile)];
  device const float4 *x = projected + (tile.z * EDGE0_GROUPS + labels[expert]) * (p.latent / 4);
  uint stride = edge0_expert_bytes(p.latent, p.nvfp4);
  uint bytes = edge0_gate_row_bytes(p.latent, p.nvfp4);
  device const uchar *base = experts + expert * stride;
  device const uchar *gate = base + row * bytes;
  device const uchar *up = gate + EDGE0_INTERMEDIATE * bytes;
  float g, u;
  if (p.nvfp4) {
    device const float *tail = (device const float *)(base + stride - 16);
    g = edge0_nibbles<true>(gate, x, p.latent, lane) * tail[0];
    u = edge0_nibbles<true>(up, x, p.latent, lane) * tail[1];
  } else {
    g = edge0_q3k(gate, x, p.latent, lane);
    u = edge0_q3k(up, x, p.latent, lane);
  }
  if (lane == 0) middle[(tile.z * EDGE0_TOP_K + tile.y) * EDGE0_INTERMEDIATE + row] = splash_silu(g) * u;
}

kernel void edge0_down(device const float4 *middle [[buffer(0)]], device const uchar *experts [[buffer(1)]],
                       device const uint *selected [[buffer(2)]], device float *down [[buffer(3)]],
                       constant Edge0Params &p [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  uint row = tile.x * EDGE0_SIMDGROUPS + sg;
  uint route = tile.z * EDGE0_TOP_K + tile.y;
  device const float4 *x = middle + route * (EDGE0_INTERMEDIATE / 4);
  uint stride = edge0_expert_bytes(p.latent, p.nvfp4);
  device const uchar *base = experts + selected[edge0_route(p, tile)] * stride;
  device const uchar *w = base + 2 * EDGE0_INTERMEDIATE * edge0_gate_row_bytes(p.latent, p.nvfp4) +
                          row * edge0_down_row_bytes();
  float v;
  if (p.nvfp4) {
    device const float *tail = (device const float *)(base + stride - 16);
    v = edge0_nibbles<true>(w, x, EDGE0_INTERMEDIATE, lane) * tail[2];
  } else {
    v = edge0_nibbles<false>(w, x, EDGE0_INTERMEDIATE, lane);
  }
  if (lane == 0) down[route * p.latent + row] = v;
}

kernel void edge0_u(device const float4 *down [[buffer(0)]], device const uchar *u [[buffer(1)]],
                    device const uint *labels [[buffer(2)]], device const uint *selected [[buffer(3)]],
                    device bfloat *output [[buffer(4)]], constant Edge0Params &p [[buffer(5)]],
                    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint row = tile.x * EDGE0_SIMDGROUPS + sg;
  uint route = edge0_route(p, tile);
  uint group = labels[selected[route]];
  device const uchar *w = u + (group * EDGE0_HIDDEN + row) * (p.latent / 32 * 34);
  device const float4 *x = down + (tile.z * EDGE0_TOP_K + tile.y) * (p.latent / 4);
  float v = edge0_q8(w, x, p.latent, lane);
  if (lane == 0) output[route * EDGE0_HIDDEN + row] = bfloat(v);
}
