#include "metal/abi/PaddleText.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/rms_inverse.h"

// The three coordinates split the first half of each head into runs of 16, 24 and 24. Store each pair of
// coefficients once per input row, shared by every head and layer.
kernel void paddle_text_embed(device const uint4 *inputs [[buffer(0)]], device const bfloat4 *table [[buffer(1)]],
                              device bfloat4 *hidden [[buffer(2)]], device bfloat2 *rotation [[buffer(3)]],
                              constant PaddleTextFrequencies &freq [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint4 input = inputs[row];
  const uint token = input.x < PADDLE_TEXT_VOCAB ? input.x : 0;
  hidden[row * (PADDLE_TEXT_HIDDEN / 4) + tid] = table[token * (PADDLE_TEXT_HIDDEN / 4) + tid];
  if (tid < PADDLE_TEXT_HEAD / 2) {
    const uint coordinate = tid < 16 ? input.y : tid < 40 ? input.z : input.w;
    const float angle = float(coordinate) * freq.inverse[tid];
    rotation[row * (PADDLE_TEXT_HEAD / 2) + tid] = bfloat2(float2(precise::cos(angle), precise::sin(angle)));
  }
}

// ERNIE rounds both the residual addition and the unit-RMS row to bf16 before applying the learned gain.
kernel void paddle_text_norm(device bfloat4 *hidden [[buffer(0)]], device const bfloat4 *gain [[buffer(1)]],
                             device bfloat4 *projection [[buffer(2)]], constant uint &add [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float reductions[8];
  const uint i = row * (PADDLE_TEXT_HIDDEN / 4) + tid;
  bfloat4 residual = hidden[i];
  if (add) {
    residual = bfloat4(float4(residual) + float4(projection[i]));
    hidden[i] = residual;
  }
  const float4 x = float4(residual);
  const float inverse = rms_inverse_of_sums<8, RmsEpsilonE5>(dot(x, x), PADDLE_TEXT_HIDDEN, reductions, tid, lane, sg);
  projection[i] = bfloat4(float4(bfloat4(x * inverse)) * float4(gain[tid]));
}

// One token: a simdgroup per output instead of multiplying an entire padded tile. All widths are multiples of 128.
inline float paddle_text_dot(device const bfloat4 *input, device const bfloat4 *weights, uint width, uint lane) {
  float total = 0.0f;
  for (uint i = lane; i < width / 4; i += 32) total += dot(float4(input[i]), float4(weights[i]));
  return simd_sum(total);
}

kernel void paddle_text_vector(device const bfloat4 *input [[buffer(0)]], device const bfloat4 *weights [[buffer(1)]],
                               device bfloat *output [[buffer(2)]], constant uint &width [[buffer(3)]],
                               uint column [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
  const uint n = group * 8 + column;
  const float value = paddle_text_dot(input, weights + n * (width / 4), width, lane);
  if (!lane) output[n] = bfloat(value);
}

kernel void paddle_text_up(device const bfloat4 *input [[buffer(0)]], device const bfloat4 *weights [[buffer(1)]],
                           device bfloat *gate [[buffer(2)]], constant uint &width [[buffer(3)]],
                           uint column [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint n = group * 8 + column;
  const float value = paddle_text_dot(input, weights + n * (width / 4), width, lane);
  if (!lane) gate[n] = bfloat(splash_silu(float(gate[n])) * value);
}

kernel void paddle_text_logits(device const bfloat4 *input [[buffer(0)]], device const bfloat4 *weights [[buffer(1)]],
                               device float *output [[buffer(2)]], uint column [[simdgroup_index_in_threadgroup]],
                               uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = group * 8 + column;
  const float value = paddle_text_dot(input, weights + n * (PADDLE_TEXT_HIDDEN / 4), PADDLE_TEXT_HIDDEN, lane);
  if (!lane) output[n] = value;
}

// Each thread owns both halves of a NeoX pair. Q stays in place, K and unrotated V go directly to the token cache.
kernel void paddle_text_rope(device bfloat *qkv [[buffer(0)]], device const bfloat2 *rotation [[buffer(1)]],
                             device bfloat *kv [[buffer(2)]], constant uint &position [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]) {
  constexpr uint Half = PADDLE_TEXT_HEAD / 2, Keys = PADDLE_TEXT_KV_WIDTH / 2;
  device bfloat *src = qkv + group.y * PADDLE_TEXT_QKV_WIDTH + group.x * PADDLE_TEXT_HEAD + i;
  const float2 cs = float2(rotation[group.y * Half + i]);
  const float x = float(src[0]), y = float(src[Half]);
  device bfloat *dst = src;
  if (group.x >= PADDLE_TEXT_QUERY_HEADS) {
    dst = kv + (position + group.y) * PADDLE_TEXT_KV_WIDTH + (group.x - PADDLE_TEXT_QUERY_HEADS) * PADDLE_TEXT_HEAD + i;
    dst[Keys] = src[Keys];
    dst[Keys + Half] = src[Keys + Half];
  }
  dst[0] = bfloat(float(bfloat(x * cs.x)) - float(bfloat(y * cs.y)));
  dst[Half] = bfloat(float(bfloat(y * cs.x)) + float(bfloat(x * cs.y)));
}

constant constexpr float PaddleScoreScale = 0.08838834764831844f; // 1 / sqrt(128)
constant constexpr uint PaddleGroup = PADDLE_TEXT_QUERY_HEADS / PADDLE_TEXT_KV_HEADS;

// Prefill: the eight SIMD groups share a KV head and attend the same causal prefix. Decode:
// partition a single query's history between groups, then merge their online softmax sums.
kernel void paddle_text_attention(device const bfloat4 *qkv [[buffer(0)]], device const bfloat4 *kv [[buffer(1)]],
                               device bfloat4 *output [[buffer(2)]], constant PaddleTextAttention &p [[buffer(3)]],
                               uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint D = PADDLE_TEXT_HEAD / 4, Stride = PADDLE_TEXT_KV_WIDTH / 4;
  threadgroup float2 stats[8];
  threadgroup float4 parts[8][D];
  static_assert(PaddleGroup == 8);
  const bool decode = p.rows == 1;
  const uint head = decode ? group.y : group.y * PaddleGroup + sg;
  const uint dim = head * D + lane;
  const float4 q = float4(qkv[group.x * (PADDLE_TEXT_QKV_WIDTH / 4) + dim]);
  float4 result = 0.0f;
  float largest = -INFINITY, sum = 0.0f;
  for (uint t = decode ? sg : 0; t <= p.position + group.x; t += decode ? 8 : 1) {
    const uint i = t * Stride + (head / PaddleGroup) * D + lane;
    const float score = simd_sum(dot(q, float4(kv[i]))) * PaddleScoreScale;
    const float next = max(largest, score), previous = fast::exp(largest - next), weight = fast::exp(score - next);
    sum = sum * previous + weight;
    result = result * previous + weight * float4(kv[i + Stride / 2]);
    largest = next;
  }
  if (!decode) {
    output[group.x * (PADDLE_TEXT_QUERY_WIDTH / 4) + dim] = bfloat4(result / sum);
    return;
  }
  if (!lane) stats[sg] = float2(largest, sum);
  parts[sg][lane] = result;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg) return;
  for (uint i = 1; i < 8; ++i) largest = max(largest, stats[i].x);
  sum = 0.0f;
  result = 0.0f;
  for (uint i = 0; i < 8; ++i) {
    const float scale = fast::exp(stats[i].x - largest);
    result += scale * parts[i][lane];
    sum += scale * stats[i].y;
  }
  output[dim] = bfloat4(result / sum);
}

