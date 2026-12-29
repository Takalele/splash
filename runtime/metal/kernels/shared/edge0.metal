#include "metal/abi/Edge0.h"
#include "metal/abi/MoE.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/quant_formats.h"

// A raw chunk has one plane. Use 64-bit byte offsets even when the record and slot fit in 32 bits.
inline device uchar *edge0_record(constant ulong *chunks, uint floor_slots, uint chunk_slots, uint slot, uint bytes) {
  uint chunk = 0;
  if (slot >= floor_slots) {
    slot -= floor_slots;
    chunk = 1 + slot / chunk_slots;
    slot %= chunk_slots;
  }
  return reinterpret_cast<device uchar *>(chunks[chunk]) + ulong(slot) * bytes;
}

kernel void edge0_load(device const uchar *staging [[buffer(0)]], device const uint *slots [[buffer(1)]],
                       device const ulong *sources [[buffer(2)]], constant MoeExpertLoadParams &p [[buffer(3)]],
                       constant ulong *chunks [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
  if (pos.x >= p.raw_bytes / 16) return;
  device uchar *out = edge0_record(chunks, p.floor_slots, p.chunk_slots, slots[pos.y], p.raw_bytes);
  reinterpret_cast<device uint4 *>(out)[pos.x] =
      reinterpret_cast<device const uint4 *>(staging + sources[3 * pos.y])[pos.x];
}

inline device const uchar *edge0_expert(device const uchar *records, constant ulong *chunks,
                                        constant Edge0Params &p, uint expert, uint bytes) {
  if (!p.floor_slots) return records + ulong(expert) * bytes;
  uint slot = reinterpret_cast<device const uint *>(records)[expert];
  return edge0_record(chunks, p.floor_slots, p.chunk_slots, slot, bytes);
}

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
                    device uint *route_rows [[buffer(6)]], device const SplashLaneRows *lanes [[buffer(7)]],
                    constant Edge0Params &p [[buffer(8)]],
                    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint column = tile.x * EDGE0_SIMDGROUPS + sg;
  uint token = p.first_row + tile.z;
  uint first = token * EDGE0_ROUTES;
  // Match moe_group_routes_verified: no expert was loaded for the padded suffix of a packed step.
  bool active = true;
  if (p.lanes) {
    SplashLaneRows last = lanes[p.lanes - 1];
    active = token < last.first + last.rows;
  }
  uint expert = active && lane < EDGE0_TOP_K ? selected[first + lane] : ~0u;
  if (column == 0 && tile.y == 0 && lane < EDGE0_ROUTES) {
    bool keep = lane == EDGE0_TOP_K ? active && !p.skip_shared : expert != ~0u;
    route_rows[first + lane] = keep ? first + lane : ~0u;
  }
  if (!simd_any(expert != ~0u && labels[expert] == tile.y)) return;

  uint row = tile.y * p.latent + column;
  float v = edge0_q8(d + row * (EDGE0_HIDDEN / 32 * 34), input + token * (EDGE0_HIDDEN / 4), EDGE0_HIDDEN, lane);
  if (lane == 0) projected[tile.z * EDGE0_GROUPS * p.latent + row] = p.nvfp4 ? v : v * inverse[column];
}

template <uint Lanes, class T>
inline T edge0_reduce(T sum) {
  if constexpr (Lanes == 32) return simd_sum(sum);
#pragma unroll
  for (uint offset = Lanes / 2; offset; offset /= 2) sum += simd_shuffle_xor(sum, offset);
  return sum;
}

// Each Q3_K block holds 8 groups of 32. The high bit comes from the group's bit in each of the
// first 32 bytes; the low two bits share a byte with three other groups. Each 16 has its own scale.
template <uint Lanes>
inline float edge0_q3k(device const uchar *w, device const float4 *x, uint width, uint lane) {
  float sum = 0;
  for (uint i = lane; i < width / 16; i += Lanes) {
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
  return edge0_reduce<Lanes>(sum);
}

// Each byte supplies a pair of codes, 8 values apart for NVFP4 or 16 for IQ4_NL.
template <bool NV, uint Lanes>
inline float edge0_nibbles(device const uchar *w, device const float4 *x, uint width, uint lane) {
  float sum = 0;
  for (uint i = lane; i < width / 16; i += Lanes) {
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
  return edge0_reduce<Lanes>(sum);
}

inline uint edge0_route(constant Edge0Params &p, uint3 tile) {
  return (p.first_row + tile.z) * EDGE0_ROUTES + tile.y;
}

// Decode visits routes in selection order. A prefill uses the same products in expert order, retaining the
// original slot as the destination so that the later pool always sums in selection order.
inline Edge0ExpertRoute edge0_item(device const uint *selected, device const uint *route_rows,
                                   constant Edge0Params &p, uint3 tile) {
  uint route = edge0_route(p, tile);
  return {tile.z * EDGE0_TOP_K + tile.y, p.lanes && route_rows[route] == ~0u ? ~0u : selected[route]};
}
inline Edge0ExpertRoute edge0_item(device const Edge0Chunk *chunk, device const uint *, constant Edge0Params &,
                                   uint3 tile) {
  return tile.y < chunk->routes ? chunk->sorted[tile.y] : Edge0ExpertRoute{0, ~0u};
}

template <uint Lanes, class Routes>
kernel void edge0_gate_up_pass(device const float4 *projected [[buffer(0)]], device const uchar *experts [[buffer(1)]],
                               device const uint *labels [[buffer(2)]], device const Routes *routes [[buffer(3)]],
                               device float *middle [[buffer(4)]], device const uint *route_rows [[buffer(5)]],
                               constant Edge0Params &p [[buffer(6)]], constant ulong *chunks [[buffer(7)]],
                               uint3 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const Edge0ExpertRoute item = edge0_item(routes, route_rows, p, tile);
  uint expert = item.expert;
  if (expert == ~0u) return;
  uint row = tile.x * (EDGE0_SIMDGROUPS * 32 / Lanes) + tid / Lanes;
  uint lane = tid % Lanes;
  device const float4 *x = projected + (item.slot / EDGE0_TOP_K * EDGE0_GROUPS + labels[expert]) * (p.latent / 4);
  uint stride = edge0_expert_bytes(p.latent, p.nvfp4);
  uint bytes = edge0_gate_row_bytes(p.latent, p.nvfp4);
  device const uchar *base = edge0_expert(experts, chunks, p, expert, stride);
  device const uchar *gate = base + row * bytes;
  device const uchar *up = gate + EDGE0_INTERMEDIATE * bytes;
  float g, u;
  if (p.nvfp4) {
    device const float *tail = (device const float *)(base + stride - 16);
    g = edge0_nibbles<true, Lanes>(gate, x, p.latent, lane) * tail[0];
    u = edge0_nibbles<true, Lanes>(up, x, p.latent, lane) * tail[1];
  } else {
    g = edge0_q3k<Lanes>(gate, x, p.latent, lane);
    u = edge0_q3k<Lanes>(up, x, p.latent, lane);
  }
  if (lane == 0) middle[item.slot * EDGE0_INTERMEDIATE + row] = splash_silu(g) * u;
}

template <uint Lanes, class Routes>
kernel void edge0_down_pass(device const float4 *middle [[buffer(0)]], device const uchar *experts [[buffer(1)]],
                            device const Routes *routes [[buffer(2)]], device float *down [[buffer(3)]],
                            device const uint *route_rows [[buffer(4)]], constant Edge0Params &p [[buffer(5)]],
                            constant ulong *chunks [[buffer(6)]], uint3 tile [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const Edge0ExpertRoute item = edge0_item(routes, route_rows, p, tile);
  if (item.expert == ~0u) return;
  uint row = tile.x * (EDGE0_SIMDGROUPS * 32 / Lanes) + tid / Lanes;
  uint lane = tid % Lanes;
  device const float4 *x = middle + item.slot * (EDGE0_INTERMEDIATE / 4);
  uint stride = edge0_expert_bytes(p.latent, p.nvfp4);
  device const uchar *base = edge0_expert(experts, chunks, p, item.expert, stride);
  device const uchar *w = base + 2 * EDGE0_INTERMEDIATE * edge0_gate_row_bytes(p.latent, p.nvfp4) +
                          row * edge0_down_row_bytes();
  float v;
  if (p.nvfp4) {
    device const float *tail = (device const float *)(base + stride - 16);
    v = edge0_nibbles<true, Lanes>(w, x, EDGE0_INTERMEDIATE, lane) * tail[2];
  } else {
    v = edge0_nibbles<false, Lanes>(w, x, EDGE0_INTERMEDIATE, lane);
  }
  if (lane == 0) down[item.slot * p.latent + row] = v;
}

#define EDGE0_EXPERT_PASSES(Lanes, Type, Suffix)                                                 \
  template [[host_name("edge0_gate_up" Suffix)]] kernel decltype(edge0_gate_up_pass<Lanes, Type>) \
      edge0_gate_up_pass<Lanes, Type>;                                                            \
  template [[host_name("edge0_down" Suffix)]] kernel decltype(edge0_down_pass<Lanes, Type>)        \
      edge0_down_pass<Lanes, Type>;
EDGE0_EXPERT_PASSES(32, uint, "")
EDGE0_EXPERT_PASSES(4, Edge0Chunk, "_4")
EDGE0_EXPERT_PASSES(8, Edge0Chunk, "_8")
EDGE0_EXPERT_PASSES(32, Edge0Chunk, "_32")
#undef EDGE0_EXPERT_PASSES

kernel void edge0_u(device const float4 *down [[buffer(0)]], device const uchar *u [[buffer(1)]],
                    device const uint *labels [[buffer(2)]], device const uint *selected [[buffer(3)]],
                    device bfloat *output [[buffer(4)]], device const uint *route_rows [[buffer(5)]],
                    constant Edge0Params &p [[buffer(6)]],
                    uint3 tile [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  uint row = tile.x * EDGE0_SIMDGROUPS + sg;
  uint route = edge0_route(p, tile);
  if (route_rows[route] == ~0u) return;
  uint group = labels[selected[route]];
  device const uchar *w = u + (group * EDGE0_HIDDEN + row) * (p.latent / 32 * 34);
  device const float4 *x = down + (tile.z * EDGE0_TOP_K + tile.y) * (p.latent / 4);
  float v = edge0_q8(w, x, p.latent, lane);
  if (lane == 0) output[route * EDGE0_HIDDEN + row] = bfloat(v);
}

// One threadgroup per chunk. Scan each projection group's two simdgroups to compact its tokens. In parallel,
// histogram the live top-k ranks to put adjacent gate/up and down threadgroups on the same expert.
kernel void edge0_group(device const uint *selected [[buffer(0)]], device const uint *labels [[buffer(1)]],
                        device const float *weights [[buffer(2)]], device Edge0Chunk &chunk [[buffer(3)]],
                        device uint *route_rows [[buffer(4)]], device float *combine [[buffer(5)]],
                        constant Edge0PrefillParams &p [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  static_assert(EDGE0_CHUNK_ROWS == 64 && EDGE0_EXPERTS == EDGE0_CHUNK_ROWS * EDGE0_GROUPS);
  threadgroup atomic_uint counts[EDGE0_EXPERTS];
  threadgroup uint totals[EDGE0_EXPERTS / 32];
  threadgroup uint lower[EDGE0_GROUPS];
  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  uint group = tid / EDGE0_CHUNK_ROWS, token = tid % EDGE0_CHUNK_ROWS;
  uint first = (p.layer.first_row + token) * EDGE0_ROUTES;
  uint mask = 0;
  if (token < p.rows) {
    for (uint rank = 0; rank < EDGE0_TOP_K; ++rank)
      if (weights[first + rank] != 0 && labels[selected[first + rank]] == group) mask |= 1u << rank;
    route_rows[first + group] = mask ? first + group : ~0u;
    combine[first + group] = 1.0f;
    if (!group) {
      for (uint k = EDGE0_GROUPS; k < EDGE0_TOP_K; ++k) route_rows[first + k] = ~0u;
      uint shared = first + EDGE0_TOP_K;
      route_rows[shared] = p.layer.skip_shared ? ~0u : shared;
      combine[shared] = weights[shared];
    }
  }
  uint live = mask != 0, index = simd_prefix_exclusive_sum(live);
  if (!(sg % 2) && lane == 31) lower[group] = index + live;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg % 2) {
    index += lower[group];
    if (lane == 31) chunk.counts[group] = index + live;
  }
  if (mask) chunk.groups[group][index] = Edge0GroupRow{token, mask};

  for (uint slot = tid; slot < p.rows * EDGE0_TOP_K; slot += EDGE0_EXPERTS) {
    uint r = (p.layer.first_row + slot / EDGE0_TOP_K) * EDGE0_ROUTES + slot % EDGE0_TOP_K;
    if (weights[r] != 0) atomic_fetch_add_explicit(counts + selected[r], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint count = atomic_load_explicit(counts + tid, memory_order_relaxed);
  uint start = simd_prefix_exclusive_sum(count);
  if (lane == 31) totals[sg] = start + count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint s = 0; s < sg; ++s) start += totals[s];
  if (tid == EDGE0_EXPERTS - 1) chunk.routes = start + count;
  atomic_store_explicit(counts + tid, start, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint slot = tid; slot < p.rows * EDGE0_TOP_K; slot += EDGE0_EXPERTS) {
    uint r = (p.layer.first_row + slot / EDGE0_TOP_K) * EDGE0_ROUTES + slot % EDGE0_TOP_K;
    if (weights[r] == 0) continue;
    uint expert = selected[r];
    uint at = atomic_fetch_add_explicit(counts + expert, 1u, memory_order_relaxed);
    chunk.sorted[at] = Edge0ExpertRoute{slot, expert};
  }
}

// The first participating rank's down vector becomes the weighted sum for this token and group. No other
// group visits any of the same ranks, so the pool needs neither an atomic nor another latent-sized buffer.
kernel void edge0_pool(device float4 *down [[buffer(0)]], device const Edge0Chunk &chunk [[buffer(1)]],
                       device const float *weights [[buffer(2)]], constant Edge0Params &p [[buffer(3)]],
                       uint3 pos [[thread_position_in_grid]]) {
  uint width = p.latent / 4;
  if (pos.x >= width || pos.y >= chunk.counts[pos.z]) return;
  Edge0GroupRow row = chunk.groups[pos.z][pos.y];
  uint first = (p.first_row + row.token) * EDGE0_ROUTES;
  down += row.token * EDGE0_TOP_K * width + pos.x;
  float4 sum = 0;
  for (uint mask = row.mask; mask; mask &= mask - 1) {
    uint rank = ctz(mask);
    sum += weights[first + rank] * down[rank * width];
  }
  down[ctz(row.mask) * width] = sum;
}

// Four live tokens per Q8_0 row. A short tile repeats its last input, discarding the extra sums.
template <uint Lanes, class Input4>
inline float4 edge0_q8_tile(device const uchar *w, device const Input4 *x, uint4 offsets, uint width, uint lane) {
  float4 sums = 0;
  for (uint i = lane; i < width / 8; i += Lanes) {
    device const uchar *block = w + i / 4 * 34;
    device const packed_char4 *q = (device const packed_char4 *)(block + 2 + i % 4 * 8);
    float4 a = float4(q[0]), b = float4(q[1]);
    float scale = float(*(device const half *)block);
#pragma unroll
    for (uint r = 0; r < EDGE0_TILE_ROWS; ++r) {
      device const Input4 *v = x + offsets[r] + 2 * i;
      sums[r] = fma(scale, dot(a, float4(v[0])) + dot(b, float4(v[1])), sums[r]);
    }
  }
  return edge0_reduce<Lanes>(sums);
}

template <uint Lanes>
kernel void edge0_d_tile(device const bfloat4 *input [[buffer(0)]], device const uchar *d [[buffer(1)]],
                         device const Edge0Chunk &chunk [[buffer(2)]], device const float *inverse [[buffer(3)]],
                         device float *projected [[buffer(4)]], constant Edge0Params &p [[buffer(5)]],
                         uint3 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  uint group = tile.z, start = tile.y * EDGE0_TILE_ROWS, count = chunk.counts[group];
  if (start >= count) return;
  uint column = tile.x * (EDGE0_SIMDGROUPS * 32 / Lanes) + tid / Lanes, lane = tid % Lanes;
  uint row = group * p.latent + column;
  uint4 tokens;
#pragma unroll
  for (uint r = 0; r < EDGE0_TILE_ROWS; ++r) tokens[r] = chunk.groups[group][min(start + r, count - 1)].token;
  float4 sums = edge0_q8_tile<Lanes>(d + row * (EDGE0_HIDDEN / 32 * 34), input,
                                    (p.first_row + tokens) * (EDGE0_HIDDEN / 4), EDGE0_HIDDEN, lane);
  if (lane < EDGE0_TILE_ROWS && start + lane < count)
    projected[tokens[lane] * EDGE0_GROUPS * p.latent + row] = p.nvfp4 ? sums[lane] : sums[lane] * inverse[column];
}

template <uint Lanes>
kernel void edge0_u_tile(device const float4 *down [[buffer(0)]], device const uchar *u [[buffer(1)]],
                         device const Edge0Chunk &chunk [[buffer(2)]], device bfloat *output [[buffer(3)]],
                         constant Edge0Params &p [[buffer(4)]], uint3 tile [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  uint group = tile.z, start = tile.y * EDGE0_TILE_ROWS, count = chunk.counts[group];
  if (start >= count) return;
  uint column = tile.x * (EDGE0_SIMDGROUPS * 32 / Lanes) + tid / Lanes, lane = tid % Lanes;
  uint4 tokens, offsets;
#pragma unroll
  for (uint r = 0; r < EDGE0_TILE_ROWS; ++r) {
    Edge0GroupRow row = chunk.groups[group][min(start + r, count - 1)];
    tokens[r] = row.token;
    offsets[r] = (row.token * EDGE0_TOP_K + ctz(row.mask)) * (p.latent / 4);
  }
  device const uchar *w = u + (group * EDGE0_HIDDEN + column) * (p.latent / 32 * 34);
  float4 sums = edge0_q8_tile<Lanes>(w, down, offsets, p.latent, lane);
  if (lane < EDGE0_TILE_ROWS && start + lane < count) {
    uint route = (p.first_row + tokens[lane]) * EDGE0_ROUTES + group;
    output[route * EDGE0_HIDDEN + column] = bfloat(sums[lane]);
  }
}

#define EDGE0_PROJECTIONS(Lanes)                                                                 \
  template [[host_name("edge0_d_" #Lanes)]] kernel decltype(edge0_d_tile<Lanes>) edge0_d_tile<Lanes>; \
  template [[host_name("edge0_u_" #Lanes)]] kernel decltype(edge0_u_tile<Lanes>) edge0_u_tile<Lanes>;
EDGE0_PROJECTIONS(4)
EDGE0_PROJECTIONS(8)
EDGE0_PROJECTIONS(32)
#undef EDGE0_PROJECTIONS
