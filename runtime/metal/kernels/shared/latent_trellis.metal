// oQh v2 Trellis routed experts and strided trunk helper for NemoChonk Nano
// (ops/HybridText.cpp, metal/abi/LatentExperts.h, metal/abi/Trellis.h).
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/abi/LatentExperts.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/gguf_matrix_tile.h"
#include "metal/kernels/common/gguf_segments.h"
#include "metal/kernels/common/trellis_tile.h"

namespace latent_trellis {

inline float clamped_square(float x) {
  const float value = 16.0f * tanh(max(0.0f, x) / 16.0f);
  return value * value;
}

// A 32-row wide walk over 32-column strips (4 simdgroups = 128 threads),
// reading each live row r from `row_of(r)` in `x` (so expand reads directly
// from rotated token rows without gathering 10x).
constant constexpr uint kWideStrips = TRELLIS_OUTPUT_BLOCK / 32;
typedef float WideSums[2 * GGUF_FRAGMENT_ROWS][TRELLIS_OUTPUT_BLOCK];

template <ushort Fragments, class RowOf, class StripOf>
inline void wide_walk(device const bfloat *x, uint input_size, uint code, uint live, uint local0, RowOf row_of,
                      StripOf strip_of, uint sg, uint lane, threadgroup WideSums &sums) {
  constexpr auto descriptor = matmul2d_descriptor(GGUF_FRAGMENT_ROWS, 32, kMatrixStep, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<descriptor, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, half, float>();
#define LT_RIGHT op.template get_right_input_cooperative_tensor<bfloat, half, float>()
  auto r0 = LT_RIGHT, r1 = LT_RIGHT, r2 = LT_RIGHT, r3 = LT_RIGHT;
#undef LT_RIGHT
  auto s0 = op.template get_destination_cooperative_tensor<decltype(left), decltype(r0), float>();
  auto s1 = op.template get_destination_cooperative_tensor<decltype(left), decltype(r0), float>();
  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    if constexpr (Fragments > 1) fn(ushort(1), s1);
  };
  each([&](ushort, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < 16; ++e) total[e] = 0.0f;
  });
  const ushort2 coord = MatmulLaneQuads::at(ushort(lane));
  device const uint2 *rows[Fragments][2];
#pragma unroll
  for (ushort fi = 0; fi < Fragments; ++fi)
#pragma unroll
    for (ushort r = 0; r < 2; ++r) {
      const uint idx = min(fi * GGUF_FRAGMENT_ROWS + coord.y + 8 * r, live - 1);
      rows[fi][r] = reinterpret_cast<device const uint2 *>(x + ulong(row_of(idx)) * input_size + coord.x);
    }
  const uint words = trellis_words(code), first = (local0 + sg * 32) / 16;
  const half centre = trellis_staged_centre(code);
  for (uint u = 0; u < input_size / 64; ++u) {
#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const auto unit = reinterpret_cast<device const uint4 *>(strip_of(first + j / 2) + ulong(u) * 4 * words);
      const uint4 bytes = trellis_bytes(unit, code, coord.y + 8 * (j % 2), coord.x / 4);
      const half4 v0 = trellis_half4(bytes.x, centre), v1 = trellis_half4(bytes.y, centre),
                  v2 = trellis_half4(bytes.z, centre), v3 = trellis_half4(bytes.w, centre);
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        r0[4 * j + i] = v0[i];
        r1[4 * j + i] = v1[i];
        r2[4 * j + i] = v2[i];
        r3[4 * j + i] = v3[i];
      }
    }
    each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
      const auto multiply = [&](uint t, thread auto &weights) __attribute__((always_inline)) {
        const uint at = u * 16 + t * 4;
        const bfloat4 a = as_type<bfloat4>(rows[fi][0][at]), b = as_type<bfloat4>(rows[fi][1][at]);
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          left[i] = a[i];
          left[4 + i] = b[i];
        }
        op.run(left, weights, total);
      };
      multiply(0, r0);
      multiply(1, r1);
      multiply(2, r2);
      multiply(3, r3);
    });
  }
  each([&](ushort fi, thread auto &total) __attribute__((always_inline)) {
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kMatrixRuns);
      sums[fi * GGUF_FRAGMENT_ROWS + coord.y + offset.y][sg * 32 + coord.x + offset.x] = total[e];
    }
  });
}

// Staged path for Apple9 (256 threads = 8 strips of 16 columns): requires
// contiguous rows starting at `x`.
struct StagedShared {
  float sums[GGUF_FRAGMENT_ROWS][TRELLIS_OUTPUT_BLOCK];
  alignas(half4) half stage[TRELLIS_TILE_STRIPS][16 * 64];
};
static_assert(alignof(StagedShared) % alignof(half4) == 0 &&
                  __builtin_offsetof(StagedShared, stage) % alignof(half4) == 0,
              "lanes store half4 into staged weights");

template <ushort Rows, class StripOf, class Finish>
inline void staged_pass(device const bfloat *x, uint input_size, uint code, uint live, uint local0, StripOf strip_of,
                        uint sg, uint lane, threadgroup StagedShared &shared, Finish finish) {
  trellis_strip<Rows, true, false>(
      x, x, input_size, strip_of((local0 + sg * 16) / 16), code, 0, input_size / 64, 1, ushort(lane),
      shared.stage[sg], live, [&](ushort fi, auto elements) __attribute__((always_inline)) {
        const uint first = uint(fi) * GGUF_FRAGMENT_ROWS,
                   rows = live > first ? min(live - first, GGUF_FRAGMENT_ROWS) : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        elements([&](uint row, uint column, float v) __attribute__((always_inline)) {
          if (row < rows) shared.sums[row][sg * 16 + column] = v;
        });
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = sg; r < rows; r += TRELLIS_TILE_STRIPS)
          finish(first + r, [&](uint j) { return shared.sums[r][j * 32 + lane]; });
      });
}

template <class StripOf, class Finish>
inline void staged_tile(device const bfloat *x, uint input_size, uint code, uint live, uint local0, StripOf strip_of,
                        uint sg, uint lane, threadgroup StagedShared &shared, Finish finish) {
  if (live <= 2)
    staged_pass<GGUF_COLUMN_ROWS>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
  else if (live <= 8)
    staged_pass<8>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
  else if (live <= 16)
    staged_pass<16>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
  else if (live <= 24)
    staged_pass<24>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
  else
    staged_pass<32>(x, input_size, code, live, local0, strip_of, sg, lane, shared, finish);
}

} // namespace latent_trellis

// BF16 projection writing into a strided destination buffer at [r * out_stride + out_offset + col].
// Used for GDP w_decay_beta (96 x 3072) alongside Trellis wqkv_gate (18432 x 3072).
// Grid ((outputs + 3) / 4, rows, 1), 128 threads (4 simdgroups).
kernel void text_project_bf16_strided(device const bfloat *x [[buffer(0)]], device const bfloat *weight [[buffer(1)]],
                                      device bfloat *y [[buffer(2)]], constant TextStridedProjectionParams &p [[buffer(3)]],
                                      uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = g.x * 4u + sg;
  if (col >= p.outputs || g.y >= p.rows) return;
  const uint chunks = p.inputs / 8u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x + ulong(g.y) * p.inputs);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(weight + ulong(col) * p.inputs);
  float acc = 0.0f;
  for (uint j = lane; j < chunks; j += 32u) {
    const uint4 xv = xb[j], wv = w[j];
    acc += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(wv.xy))) +
           dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<bfloat4>(wv.zw)));
  }
  const float s = simd_sum(acc);
  if (!lane) y[ulong(g.y) * p.out_stride + p.out_offset + col] = bfloat(s);
}

// In-place 4096-point Hadamard rotation of expertHidden [count, LATENT_HIDDEN]
// using each route's expert's input signs. Writes 1 float block-sum per row
// into `sums`. Grid (1, count, 1), 256 threads.
kernel void latent_trellis_rotate_contract(device bfloat *hidden [[buffer(0)]], device const uint *signs [[buffer(1)]],
                                           device const uint *routes [[buffer(2)]],
                                           device const uint *grouped_routes [[buffer(3)]],
                                           device float *sums [[buffer(4)]], constant uint &token_rows [[buffer(5)]],
                                           uint2 g [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float values[LATENT_HIDDEN];
  threadgroup float partial[trellis_rotation_threads(LATENT_HIDDEN) / 32];
  const uint row = g.y;
  const uint route = token_rows == 1u ? row : grouped_routes[row];
  const uint expert = routes[route];
  device const uint *expert_signs = signs + ulong(expert) * ((LATENT_HIDDEN + LATENT_WIDTH) / 32u);
  device bfloat *row_ptr = hidden + ulong(row) * LATENT_HIDDEN;
  const float sum = trellis_rotate_block<LATENT_HIDDEN, false>(
      [&](uint j) { return float(row_ptr[j]); }, expert_signs, 0u, row_ptr, row_ptr, tid, values, partial);
  if (tid == 0) sums[row] = sum;
}

template <bool Up, bool Wide>
inline void latent_trellis_pass_impl(device const uchar *x_bytes, device const uint *tiles, device const uint *signs,
                                     device const float *scales, device const uint *routes,
                                     device const uint *grouped_routes, device const uint4 *tile_descs,
                                     device const float *contract_sums, device bfloat *output,
                                     constant LatentTrellisParams &p, uint2 g, uint sg, uint lane,
                                     threadgroup conditional_t<Wide, latent_trellis::WideSums,
                                                               latent_trellis::StagedShared> &shared) {
  constexpr uint K = Up ? LATENT_WIDTH : LATENT_HIDDEN;
  constexpr uint N = Up ? LATENT_HIDDEN : LATENT_WIDTH;
  const bool single = p.rows == 1u;
  uint expert, start, live;
  if (single) {
    if (g.y >= LATENT_ROUTES) return;
    expert = routes[g.y];
    start = g.y;
    live = 1u;
  } else {
    if (g.y >= tile_descs[0].y) return;
    const uint4 desc = tile_descs[2u + g.y];
    expert = desc.x;
    start = desc.y;
    live = desc.z;
  }
  const uint local0 = g.x * TRELLIS_OUTPUT_BLOCK;
  const uint rot_blocks = K / p.block;
  device const bfloat *x = reinterpret_cast<device const bfloat *>(x_bytes);
  device const float *sums =
      Up ? reinterpret_cast<device const float *>(x_bytes + p.sums_offset) : contract_sums;
  device const uint *expert_out_signs = signs + ulong(expert) * ((K + N) / 32u) + K / 32u;
  device const float *expert_scales = scales + ulong(expert) * N;
  trellis_codes()(p.code, [&](uint code) {
    const uint strip_words = (K / 16u) * trellis_words(code);
    device const uint *expert_tiles = tiles + ulong(expert) * (N / 16u) * strip_words;
    const auto strip_of = [&](uint strip) { return expert_tiles + ulong(strip) * strip_words; };
    const auto finish = [&](uint r, auto sum_at) __attribute__((always_inline)) {
      const uint sum_row = Up ? (Wide ? (single ? 0u : grouped_routes[start + r] / LATENT_ROUTES) : (single ? 0u : start + r))
                              : (start + r);
      const uint out_row = Up ? (start + r) : (single ? start : grouped_routes[start + r]);
      float4 v;
#pragma unroll
      for (uint j = 0; j < 4; ++j) v[j] = sum_at(j);
      v = trellis_output(v, trellis_correction(code, sums + ulong(sum_row) * rot_blocks, rot_blocks), expert_scales,
                         expert_out_signs, local0, lane);
#pragma unroll
      for (uint j = 0; j < 4; ++j) {
        const float val = v[j];
        output[ulong(out_row) * N + local0 + j * 32u + lane] =
            Up ? bfloat(latent_trellis::clamped_square(float(bfloat(val)))) : bfloat(val);
      }
    };
    if constexpr (Wide) {
      const auto row_of = [&](uint r) -> uint {
        if constexpr (Up) return single ? 0u : grouped_routes[start + r] / LATENT_ROUTES;
        else return start + r;
      };
      if (live <= GGUF_FRAGMENT_ROWS)
        latent_trellis::wide_walk<1>(x, K, code, live, local0, row_of, strip_of, sg, lane, shared);
      else
        latent_trellis::wide_walk<2>(x, K, code, live, local0, row_of, strip_of, sg, lane, shared);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint r = sg; r < live; r += latent_trellis::kWideStrips)
        finish(r, [&](uint j) { return shared[r][j * 32u + lane]; });
    } else {
      const uint x_row0 = Up ? (single ? 0u : start) : start;
      latent_trellis::staged_tile(x + ulong(x_row0) * K, K, code, live, local0, strip_of, sg, lane, shared, finish);
    }
  });
}

#define LATENT_TRELLIS_KERNEL(Name, Up, Wide)                                                                      \
  kernel void Name(device const uchar *x [[buffer(0)]], device const uint *tiles [[buffer(1)]],                    \
                   device const uint *signs [[buffer(2)]], device const float *scales [[buffer(3)]],               \
                   device const uint *routes [[buffer(4)]], device const uint *grouped_routes [[buffer(5)]],       \
                   device const uint4 *tile_descs [[buffer(6)]], device const float *contract_sums [[buffer(7)]],  \
                   device bfloat *output [[buffer(8)]], constant LatentTrellisParams &p [[buffer(9)]],             \
                   uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],           \
                   uint lane [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup conditional_t<Wide, latent_trellis::WideSums, latent_trellis::StagedShared> shared;                \
    latent_trellis_pass_impl<Up, Wide>(x, tiles, signs, scales, routes, grouped_routes, tile_descs, contract_sums, \
                                       output, p, g, sg, lane, shared);                                            \
  }
LATENT_TRELLIS_KERNEL(latent_trellis_expand_w32, true, true)
LATENT_TRELLIS_KERNEL(latent_trellis_expand_s32, true, false)
LATENT_TRELLIS_KERNEL(latent_trellis_contract_w32, false, true)
LATENT_TRELLIS_KERNEL(latent_trellis_contract_s32, false, false)
#undef LATENT_TRELLIS_KERNEL
