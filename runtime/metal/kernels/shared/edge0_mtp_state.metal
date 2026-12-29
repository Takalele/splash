#include "metal/abi/Edge0MtpState.h"

using namespace metal;

namespace {

// State transfers never do arithmetic on the BF16s. Each thread moves eight of them.
constant constexpr uint kRow = SPLASH_EDGE0_MTP_KV / 8;
constant constexpr uint kRing = SPLASH_EDGE0_MTP_WINDOW * kRow;
constant constexpr uint kResidual = SPLASH_EDGE0_MTP_RESIDUAL / 8;
static_assert(kResidual == SPLASH_EDGE0_MTP_RESIDUAL_GROUPS * SPLASH_EDGE0_MTP_COPY_THREADS,
              "MTP residuals occupy whole copy groups");

// Retained tree rows are in increasing order, but need not be consecutive.
inline uint path_row(uint mask, uint index) {
  for (uint i = 0; i < index; ++i)
    mask &= mask - 1;
  return ctz(mask);
}

} // namespace

kernel void edge0_mtp_gather(device const uint *tokens [[buffer(0)]],
                             device const uint4 *residuals [[buffer(1)]],
                             device const uint4 *window [[buffer(2)]],
                             device const uint *retained [[buffer(3)]],
                             device const SplashLaneRows *lanes [[buffer(4)]],
                             device uint *out_tokens [[buffer(5)]],
                             device uint4 *shifted [[buffer(6)]],
                             constant Edge0MtpRowsParams &p [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint column = group.x * SPLASH_EDGE0_MTP_COPY_THREADS + tid;
  const uint row = group.y + (p.position == 0);
  uint token_row = row, first = p.first, previous = row - 1;
  if (p.decode) {
    const uint mask = retained[p.lane];
    first = lanes[p.lane].first;
    // The staged projection has a fixed grid. Pad its unused rows without reading rejected paths.
    if (row >= popcount(mask)) {
      if (!column) out_tokens[group.y] = tokens[first];
      shifted[group.y * kResidual + column] = uint4(0);
      return;
    }
    token_row = first + path_row(mask, row);
    if (row) previous = path_row(mask, row - 1);
  }
  if (!column) out_tokens[group.y] = tokens[token_row];
  shifted[group.y * kResidual + column] = row ? residuals[(ulong(first) + previous) * kResidual + column]
                                              : p.reset ? uint4(0) : window[2 * kRing + column];
}

kernel void edge0_mtp_commit(device const uint4 *residuals [[buffer(0)]],
                             device const uint4 *keys [[buffer(1)]],
                             device const uint4 *values [[buffer(2)]],
                             device const uint *retained [[buffer(3)]],
                             device const SplashLaneRows *lanes [[buffer(4)]],
                             device uint4 *window [[buffer(5)]],
                             constant Edge0MtpRowsParams &p [[buffer(6)]],
                             uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint mask = p.decode ? retained[p.lane] : 0u;
  const uint kept = p.decode ? min(p.cut, uint(popcount(mask))) : p.cut;
  if (!kept) return;
  if (group < SPLASH_EDGE0_MTP_RESIDUAL_GROUPS) {
    const uint column = group * SPLASH_EDGE0_MTP_COPY_THREADS + tid;
    const ulong last = p.decode ? ulong(lanes[p.lane].first) + path_row(mask, kept - 1) : ulong(p.first) + kept - 1;
    window[2 * kRing + column] = residuals[last * kResidual + column];
    return;
  }
  const uint row = group - SPLASH_EDGE0_MTP_RESIDUAL_GROUPS;
  const uint skip = p.position == 0;
  const uint first_cell = p.position + skip - 1;
  const uint slots = min(SPLASH_EDGE0_MTP_WINDOW, first_cell + p.cut - skip);
  // In a reset, groups past the new pairs clear the missing earlier cells, wrapping at the live prefix.
  const bool copy = row < kept - skip;
  if (!copy && !p.reset) return;
  const uint at = ((first_cell + row) % slots) * kRow + tid % kRow;
  if (tid < kRow)
    window[at] = copy ? keys[at] : uint4(0);
  else
    window[kRing + at] = copy ? values[at] : uint4(0);
}

kernel void edge0_mtp_copy(device const uint4 *source [[buffer(0)]], device uint4 *destination [[buffer(1)]],
                           constant uint &length [[buffer(2)]], uint group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  if (group < SPLASH_EDGE0_MTP_RESIDUAL_GROUPS) {
    const uint at = 2 * kRing + group * SPLASH_EDGE0_MTP_COPY_THREADS + tid;
    destination[at] = length ? source[at] : uint4(0);
    return;
  }
  const uint slot = group - SPLASH_EDGE0_MTP_RESIDUAL_GROUPS;
  const uint at = slot * kRow + tid % kRow + (tid < kRow ? 0u : kRing);
  destination[at] = source[at];
}

namespace {

// Sum of exp(logit - best) over the tokens so far. The score for the winning token is 1 / sum.
struct MtpChoice {
  float best;
  float sum;
  uint token;
};

inline float mtp_mass(MtpChoice choice, float best) {
  return choice.best == best ? choice.sum : choice.sum * exp(choice.best - best);
}

inline MtpChoice mtp_join(MtpChoice a, MtpChoice b) {
  const bool take = b.best > a.best || (b.best == a.best && b.token < a.token);
  return take ? MtpChoice{b.best, b.sum + mtp_mass(a, b.best), b.token}
              : MtpChoice{a.best, a.sum + mtp_mass(b, a.best), a.token};
}

inline MtpChoice mtp_reduce(MtpChoice value) {
  const float best = simd_max(value.best);
  const uint token = simd_min(value.best == best ? value.token : SPLASH_NO_TOKEN);
  return {best, simd_sum(mtp_mass(value, best)), token};
}

} // namespace

kernel void edge0_mtp_argmax(device const float *logits [[buffer(0)]], device const uint *ids [[buffer(1)]],
                             device uint *partial_ids [[buffer(2)]], device float2 *partial_values [[buffer(3)]],
                             constant Edge0MtpSelectParams &p [[buffer(4)]], uint shard [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup MtpChoice partials[8];
  const MtpChoice empty{-INFINITY, 0.0f, SPLASH_NO_TOKEN};
  MtpChoice local = empty;
  for (uint i = shard * 256 + tid; i < p.count; i += SPLASH_EDGE0_MTP_SHARDS * 256) {
    const uint token = ids[i];
    if (token >= p.vocabulary) continue;
    const float value = logits[token];
    const uint bits = as_type<uint>(value);
    // As in target sampling, skip NaN and -infinity, even with Metal fast math.
    if ((bits & 0x7fffffffu) > 0x7f800000u || bits == 0xff800000u) continue;
    local = mtp_join(local, {value, 1.0f, token});
  }
  local = mtp_reduce(local);
  if (!lane) partials[simd_group] = local;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!simd_group) {
    MtpChoice part = empty;
    if (lane < 8) part = partials[lane];
    const MtpChoice result = mtp_reduce(part);
    if (!lane) {
      partial_ids[shard] = result.token;
      partial_values[shard] = float2(result.best, result.sum);
    }
  }
}

kernel void edge0_mtp_select(device const uint *partial_ids [[buffer(0)]],
                             device const float2 *partial_values [[buffer(1)]], device uint *tokens [[buffer(2)]],
                             device SplashTreeRow *tree [[buffer(3)]], device float2 *scores [[buffer(4)]],
                             device uint *sizes [[buffer(5)]], device float *caps [[buffer(6)]],
                             constant Edge0MtpSelectParams &p [[buffer(7)]], uint lane [[thread_index_in_simdgroup]]) {
  MtpChoice result{-INFINITY, 0.0f, SPLASH_NO_TOKEN};
  if (p.depth) {
    for (uint shard = lane; shard < SPLASH_EDGE0_MTP_SHARDS; shard += 32) {
      const float2 pair = partial_values[shard];
      result = mtp_join(result, {pair.x, pair.y, partial_ids[shard]});
    }
    result = mtp_reduce(result);
  }
  if (lane) return;
  const uint first = p.lane * SPLASH_TARGET_VERIFY_ROWS;
  if (!p.step) {
    tokens[first] = p.anchor;
    tree[first] = {1u, ushort(SPLASH_TREE_ROOT), ushort(0)};
    scores[first] = float2(1.0f);
    caps[first] = 1.0f;
    sizes[p.lane] = 1;
  }
  if (!p.depth) return;
  const uint row = p.step + 1, at = first + row;
  // All steps are encoded before verification. Even past a stop the next embedding must have a valid ID.
  tokens[at] = result.token == SPLASH_NO_TOKEN ? p.anchor : result.token;
  if (result.token == SPLASH_NO_TOKEN || sizes[p.lane] != row) return;
  for (uint i = 0; i < SPLASH_STOP_TOKENS; ++i)
    if (result.token == p.stop_tokens[i]) return;
  const float q = 1.0f / result.sum;
  const float bounded = clamp(q, 1.0e-6f, 1.0f - 1.0e-6f);
  const float z = p.slope * log(bounded / (1.0f - bounded)) + p.intercept;
  tree[at] = {(2u << row) - 1u, ushort(p.step), ushort(row)};
  scores[at] = float2(q, scores[at - 1].y / (1.0f + exp(-z)));
  caps[at] = 1.0f;
  sizes[p.lane] = row + 1;
}
