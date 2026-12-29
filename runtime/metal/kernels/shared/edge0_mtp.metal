#include "metal/abi/Edge0Mtp.h"
#include "metal/kernels/common/activation.h"

// Native Q8_0 blocks. One simdgroup shares a weight row across the streams of fc_hidden or projects a single row.
kernel void edge0_mtp_q8(device const bfloat4 *input [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                         device float *output [[buffer(2)]], constant Edge0MtpProjectionParams &p [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const uint column = group * EDGE0_SIMDGROUPS + sg;
  device const uchar *row = weights + column * (p.inputs / 32 * 34);
  float4 sums = 0;
  for (uint k = 4 * lane; k < p.inputs; k += 128) {
    device const uchar *block = row + (k / 32) * 34;
    const float scale = float(*reinterpret_cast<device const half *>(block));
    const float4 w = float4(*reinterpret_cast<device const packed_char4 *>(block + 2 + k % 32)) * scale;
#pragma unroll
    for (uint r = 0; r < EDGE0_MTP_STREAMS; ++r)
      if (r < p.rows) sums[r] += dot(w, float4(input[(r * p.inputs + k) / 4]));
  }
  sums = simd_sum(sums);
  if (lane < p.rows) output[lane * p.outputs + column] = sums[lane];
}

kernel void edge0_mtp_combine(device const float *hidden [[buffer(0)]], device const float *embeddings [[buffer(1)]],
                              device bfloat *streams [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
  const float e = embeddings[at.y * EDGE0_HIDDEN + at.x];
  for (uint s = 0; s < EDGE0_MTP_STREAMS; ++s) {
    const uint i = at.y * SPLASH_EDGE0_MTP_RESIDUAL + s * EDGE0_HIDDEN + at.x;
    streams[i] = bfloat(hidden[i] + e);
  }
}

// A branch writes the same row back to each stream, with its own weight computed from all four normalized streams.
template <class T>
kernel void edge0_mtp_write(device const bfloat4 *normalized [[buffer(0)]], device const bfloat4 *inject [[buffer(1)]],
                            device const T *branch [[buffer(2)]], device bfloat *streams [[buffer(3)]],
                            uint stream [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint width = SPLASH_EDGE0_MTP_RESIDUAL / 4;
  threadgroup float part[8];
  float sum = 0;
  for (uint i = tid; i < width; i += 256) sum += dot(float4(normalized[i]), float4(inject[stream * width + i]));
  sum = simd_sum(sum);
  if (!lane) part[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0;
  for (uint i = 0; i < 8; ++i) total += part[i];
  const float weight = 2.0f * splash_sigmoid(total / EDGE0_MTP_STREAMS);
  device bfloat *row = streams + stream * EDGE0_HIDDEN;
  for (uint d = tid; d < EDGE0_HIDDEN; d += 256) row[d] = bfloat(fma(weight, float(branch[d]), float(row[d])));
}
template [[host_name("edge0_mtp_write_f32")]] kernel decltype(edge0_mtp_write<float>) edge0_mtp_write<float>;
template [[host_name("edge0_mtp_write_bf16")]] kernel decltype(edge0_mtp_write<bfloat>) edge0_mtp_write<bfloat>;

// RoPE uses the absolute cell, never its ring slot. Recover the rounding error of the large angle and apply that
// small correction separately so positions near the end of the context retain the phase of a double-precision table.
inline float2 mtp_rotation(constant Edge0MtpFrequencies &freq, uint pair, uint cell) {
#pragma clang fp reassociate(off) contract(off)
  const float pos = float(cell), angle = pos * freq.high[pair];
  const float correction = fma(pos, freq.high[pair], -angle) + pos * freq.low[pair];
  const float2 a(precise::cos(angle), precise::sin(angle));
  return a * precise::cos(correction) + float2(-a.y, a.x) * precise::sin(correction);
}

// One simdgroup per head. The first two groups of each row populate K and V. Only a draft step also issues the
// query groups, which leave the interleaved output gates untouched. Lanes own both halves of each NEOX pair.
kernel void edge0_mtp_prepare(device const float *key [[buffer(0)]], device const float *value [[buffer(1)]],
                              device float *query_gate [[buffer(2)]], device const float *key_norm [[buffer(3)]],
                              device const float *query_norm [[buffer(4)]], device bfloat *keys [[buffer(5)]],
                              device bfloat *values [[buffer(6)]], constant uint &first_cell [[buffer(7)]],
                              constant Edge0MtpFrequencies &freq [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint dim = EDGE0_MTP_DIM;
  const bool kv = group.x < EDGE0_MTP_KV_HEADS;
  const uint cell = first_cell + group.y, head = kv ? group.x : group.x - EDGE0_MTP_KV_HEADS;
  const uint source = group.y * SPLASH_EDGE0_MTP_KV + head * dim, query = 2 * head * dim;
  device const float *x = kv ? key + source : query_gate + query;
  device const float *norm = kv ? key_norm : query_norm;
  float v[dim / 32], sum = 0;
  for (uint i = 0; i < dim / 32; ++i) {
    v[i] = x[lane + i * 32];
    sum = fma(v[i], v[i], sum);
  }
  const float inv = rsqrt(simd_sum(sum) / dim + float(SPLASH_RMS_EPSILON));
  for (uint i = 0; i < dim / 32; ++i) v[i] *= inv * norm[lane + i * 32];
  const float2 rotation = mtp_rotation(freq, lane, cell);
  const float low = v[0], high = v[1];
  v[0] = low * rotation.x - high * rotation.y;
  v[1] = low * rotation.y + high * rotation.x;
  if (kv) {
    const uint dest = (cell % SPLASH_EDGE0_MTP_WINDOW) * SPLASH_EDGE0_MTP_KV + head * dim;
    for (uint i = 0; i < dim / 32; ++i) {
      const uint d = lane + i * 32;
      keys[dest + d] = bfloat(v[i]);
      values[dest + d] = bfloat(value[source + d]);
    }
  } else {
    for (uint i = 0; i < dim / 32; ++i) query_gate[query + lane + i * 32] = v[i];
  }
}

// One tile of adjacent queries sharing a KV head. Eight simdgroups split the key rows; a thread then owns one
// dimension of all the value sums. Only the live splits are dispatched, including a possibly short last one.
kernel void edge0_mtp_attention(device const float4 *query_gate [[buffer(0)]], device const bfloat4 *keys [[buffer(1)]],
                                device const bfloat *values [[buffer(2)]], device Edge0MtpPartial *partial [[buffer(3)]],
                                constant Edge0MtpAttentionParams &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint heads = EDGE0_MTP_HEAD_TILE, dim = EDGE0_MTP_DIM, tile = EDGE0_MTP_CELL_TILE;
  const uint head = group.y * heads, kv_head = head / (EDGE0_MTP_HEADS / EDGE0_MTP_KV_HEADS);
  const uint start = group.x * tile, count = min(tile, p.cells - start);
  const auto offset = [&](uint c) {
    return ((p.first_cell + start + c) % SPLASH_EDGE0_MTP_WINDOW) * SPLASH_EDGE0_MTP_KV + kv_head * dim;
  };
  threadgroup float scores[heads][tile];
  float4 q[heads][2];
  for (uint h = 0; h < heads; ++h) {
    const uint base = (head + h) * (2 * dim / 4) + lane;
    q[h][0] = query_gate[base];
    q[h][1] = query_gate[base + 32];
  }
  for (uint c = sg; c < count; c += 8) {
    const uint base = offset(c) / 4 + lane;
    const float4 k0 = float4(keys[base]), k1 = float4(keys[base + 32]);
    for (uint h = 0; h < heads; ++h) {
      const float score = simd_sum(dot(q[h][0], k0) + dot(q[h][1], k1)) * (1.0f / 16.0f);
      if (!lane) scores[h][c] = score;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device Edge0MtpPartial *out = partial + group.x * EDGE0_MTP_HEADS + head;
  if (sg < heads) {
    float largest = -INFINITY;
    for (uint c = lane; c < count; c += 32) largest = max(largest, scores[sg][c]);
    largest = simd_max(largest);
    float sum = 0;
    for (uint c = lane; c < count; c += 32) {
      const float weight = fast::exp2((scores[sg][c] - largest) * 1.44269504089f);
      scores[sg][c] = weight;
      sum += weight;
    }
    sum = simd_sum(sum);
    if (!lane) {
      out[sg].sum = sum;
      out[sg].maximum = largest;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float accum[heads] = {};
  for (uint c = 0; c < count; ++c) {
    const float v = float(values[offset(c) + tid]);
    for (uint h = 0; h < heads; ++h) accum[h] = fma(scores[h][c], v, accum[h]);
  }
  for (uint h = 0; h < heads; ++h) out[h].values[tid] = accum[h];
}

// Restore a common softmax maximum and denominator, then apply the per-dimension output gate of each query head.
kernel void edge0_mtp_merge(device const Edge0MtpPartial *partial [[buffer(0)]], device const float *query_gate [[buffer(1)]],
                            device bfloat *attention [[buffer(2)]], constant Edge0MtpAttentionParams &p [[buffer(3)]],
                            uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scales[EDGE0_MTP_SPLITS];
  device const Edge0MtpPartial *parts = partial + head;
  if (tid < 32) {
    float largest = -INFINITY;
    for (uint s = tid; s < p.splits; s += 32) largest = max(largest, parts[s * EDGE0_MTP_HEADS].maximum);
    largest = simd_max(largest);
    float sum = 0;
    for (uint s = tid; s < p.splits; s += 32) {
      device const Edge0MtpPartial &part = parts[s * EDGE0_MTP_HEADS];
      const float scale = fast::exp2((part.maximum - largest) * 1.44269504089f);
      scales[s] = scale;
      sum = fma(scale, part.sum, sum);
    }
    sum = simd_sum(sum);
    for (uint s = tid; s < p.splits; s += 32) scales[s] /= sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float result = 0;
  for (uint s = 0; s < p.splits; ++s) result = fma(parts[s * EDGE0_MTP_HEADS].values[tid], scales[s], result);
  const float gate = query_gate[(2 * head + 1) * EDGE0_MTP_DIM + tid];
  attention[head * EDGE0_MTP_DIM + tid] = bfloat(result * splash_sigmoid(gate));
}
