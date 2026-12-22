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

// Elementwise SwiGLU activation for dense Trellis FFN: up[i] = silu(gate[i]) * up[i].
kernel void trellis_swiglu_mul(device const bfloat *gate [[buffer(0)]], device bfloat *up [[buffer(1)]],
                               constant uint &count [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= count) return;
  const float g = float(gate[gid]);
  up[gid] = bfloat((g / (1.0f + exp(-g))) * float(up[gid]));
}

namespace latent_trellis {

inline float q8_dot_block(device const uint4 *xq, uint4 w_lo, uint4 w_hi) {
  float s = 0.0f;
  {
    const uint4 xv = xq[0];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.x))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.y)));
  }
  {
    const uint4 xv = xq[1];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_lo.z))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_lo.w)));
  }
  {
    const uint4 xv = xq[2];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.x))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.y)));
  }
  {
    const uint4 xv = xq[3];
    s += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<char4>(w_hi.z))) +
         dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<char4>(w_hi.w)));
  }
  return s;
}

} // namespace latent_trellis

// Split-Q8 projection writing into a strided destination buffer at [r * out_stride + out_offset + col].
// Used when an oMLX GDP layer keeps wqkv_gate in MLX 8-bit affine (converted to split-Q8)
// alongside BF16 w_decay_beta. Grid ((outputs + 7) / 8, (rows + 7) / 8, 1), 256 threads (8 simdgroups).
kernel void text_project_q8_strided(device const bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                    device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                    constant TextStridedProjectionParams &p [[buffer(4)]],
                                    uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = g.x * 8u + sg;
  if (col >= p.outputs) return;
  const uint row0 = g.y * 8u;
  if (row0 >= p.rows) return;
  const uint live = min(8u, p.rows - row0);
  const uint blocks = p.inputs / 32u;
  const uint row_quads = blocks * 4u;
  device const uint4 *xb = reinterpret_cast<device const uint4 *>(x + ulong(row0) * p.inputs);
  device const uint4 *w = reinterpret_cast<device const uint4 *>(codes + ulong(col) * p.inputs);
  device const bfloat *s = scales + ulong(col) * blocks;
  float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  for (uint j = lane; j < blocks; j += 32u) {
    const uint4 w_lo = w[j * 2u + 0u], w_hi = w[j * 2u + 1u];
    const float sc = float(s[j]);
    const uint q0 = j * 4u;
    a0 += latent_trellis::q8_dot_block(xb + q0, w_lo, w_hi) * sc;
    if (live > 1u) a1 += latent_trellis::q8_dot_block(xb + row_quads + q0, w_lo, w_hi) * sc;
    if (live > 2u) a2 += latent_trellis::q8_dot_block(xb + 2u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 3u) a3 += latent_trellis::q8_dot_block(xb + 3u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 4u) a4 += latent_trellis::q8_dot_block(xb + 4u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 5u) a5 += latent_trellis::q8_dot_block(xb + 5u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 6u) a6 += latent_trellis::q8_dot_block(xb + 6u * row_quads + q0, w_lo, w_hi) * sc;
    if (live > 7u) a7 += latent_trellis::q8_dot_block(xb + 7u * row_quads + q0, w_lo, w_hi) * sc;
  }
  { const float v = simd_sum(a0); if (!lane) y[ulong(row0 + 0u) * p.out_stride + p.out_offset + col] = bfloat(v); }
  if (live > 1u) { const float v = simd_sum(a1); if (!lane) y[ulong(row0 + 1u) * p.out_stride + p.out_offset + col] = bfloat(v); }
  if (live > 2u) { const float v = simd_sum(a2); if (!lane) y[ulong(row0 + 2u) * p.out_stride + p.out_offset + col] = bfloat(v); }
  if (live > 3u) { const float v = simd_sum(a3); if (!lane) y[ulong(row0 + 3u) * p.out_stride + p.out_offset + col] = bfloat(v); }
  if (live > 4u) { const float v = simd_sum(a4); if (!lane) y[ulong(row0 + 4u) * p.out_stride + p.out_offset + col] = bfloat(v); }
  if (live > 5u) { const float v = simd_sum(a5); if (!lane) y[ulong(row0 + 5u) * p.out_stride + p.out_offset + col] = bfloat(v); }
  if (live > 6u) { const float v = simd_sum(a6); if (!lane) y[ulong(row0 + 6u) * p.out_stride + p.out_offset + col] = bfloat(v); }
  if (live > 7u) { const float v = simd_sum(a7); if (!lane) y[ulong(row0 + 7u) * p.out_stride + p.out_offset + col] = bfloat(v); }
}

// MPP 64x64x64 split-Q8 prefill tile writing into a strided destination buffer.
// Grid (outputs / 64, (rows + 63) / 64, 1), 128 threads (4 simdgroups).
kernel void text_project_q8_strided_m64(device bfloat *x [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                                        device const bfloat *scales [[buffer(2)]], device bfloat *y [[buffer(3)]],
                                        constant TextStridedProjectionParams &p [[buffer(4)]],
                                        uint2 g [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat w_stage[64 * 64];
  const uint c0 = g.x * 64u;
  const uint r0 = g.y * 64u;
  if (r0 >= p.rows || c0 >= p.outputs) return;
  auto a = tensor(x + ulong(r0) * p.inputs, dextents<int, 2>{int(p.inputs), 64}, array<int, 2>{1, int(p.inputs)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(w_stage, dextents<int, 2>{64, 64}, array<int, 2>{1, 64});
  auto b = bt.template slice<64, 64>(0, 0);
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false,
                                            matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(a.template slice<64, 64>(0, 0)), decltype(b), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const uint col_local = tid >> 1;
  const uint half_k = tid & 1u;
  const uint blocks = p.inputs / 32u;
  const ulong row_idx = ulong(c0 + col_local);
  device const uint4 *w_q = reinterpret_cast<device const uint4 *>(codes + row_idx * p.inputs);
  device const bfloat *s_row = scales + row_idx * blocks;
  threadgroup bfloat4 *dst = reinterpret_cast<threadgroup bfloat4 *>(w_stage + col_local * 64u + half_k * 32u);
  const uint steps = p.inputs / 64u;

  uint4 lo = w_q[half_k * 2u + 0u];
  uint4 hi = w_q[half_k * 2u + 1u];
  bfloat sc_bf = s_row[half_k];

  for (uint s = 0; s < steps; ++s) {
    const float fsc = float(sc_bf);
    dst[0] = bfloat4(float4(as_type<char4>(lo.x)) * fsc);
    dst[1] = bfloat4(float4(as_type<char4>(lo.y)) * fsc);
    dst[2] = bfloat4(float4(as_type<char4>(lo.z)) * fsc);
    dst[3] = bfloat4(float4(as_type<char4>(lo.w)) * fsc);
    dst[4] = bfloat4(float4(as_type<char4>(hi.x)) * fsc);
    dst[5] = bfloat4(float4(as_type<char4>(hi.y)) * fsc);
    dst[6] = bfloat4(float4(as_type<char4>(hi.z)) * fsc);
    dst[7] = bfloat4(float4(as_type<char4>(hi.w)) * fsc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s + 1u < steps) {
      const uint blk = (s + 1u) * 2u + half_k;
      lo = w_q[blk * 2u + 0u];
      hi = w_q[blk * 2u + 1u];
      sc_bf = s_row[blk];
    }
    auto as = a.template slice<64, 64>(int(s * 64u), 0);
    op.run(as, b, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint row = r0 + uint(idx[1]);
    if (row < p.rows) y[ulong(row) * p.out_stride + p.out_offset + c0 + uint(idx[0])] = bfloat(acc[i]);
  }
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

template <bool Up, bool Wide, bool Streamed>
inline void latent_trellis_pass_impl(device const uchar *x_bytes, device const uint *tiles,
                                     device const uint *slot_table, constant ulong *chunk_addrs,
                                     device const uint *signs, device const float *scales, device const uint *routes,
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
    device const uint *expert_tiles;
    if constexpr (Streamed) {
      const uint slot = slot_table[expert];
      const uint chunk = slot >> 24u;
      const uint local = slot & 0xFFFFFFu;
      expert_tiles =
          reinterpret_cast<device const uint *>(chunk_addrs[chunk] + ulong(local) * p.slot_stride + p.tile_offset);
    } else {
      expert_tiles = tiles + ulong(expert) * (N / 16u) * strip_words;
    }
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

#define LATENT_TRELLIS_KERNEL(Name, Up, Wide)                                                                          \
  kernel void Name(device const uchar *x [[buffer(0)]], device const uint *tiles [[buffer(1)]],                        \
                   device const uint *signs [[buffer(2)]], device const float *scales [[buffer(3)]],                   \
                   device const uint *routes [[buffer(4)]], device const uint *grouped_routes [[buffer(5)]],           \
                   device const uint4 *tile_descs [[buffer(6)]], device const float *contract_sums [[buffer(7)]],      \
                   device bfloat *output [[buffer(8)]], constant LatentTrellisParams &p [[buffer(9)]],                 \
                   uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],               \
                   uint lane [[thread_index_in_simdgroup]]) {                                                          \
    threadgroup conditional_t<Wide, latent_trellis::WideSums, latent_trellis::StagedShared> shared;                    \
    latent_trellis_pass_impl<Up, Wide, false>(x, tiles, nullptr, nullptr, signs, scales, routes, grouped_routes,       \
                                              tile_descs, contract_sums, output, p, g, sg, lane, shared);              \
  }                                                                                                                    \
  kernel void Name##_stream(                                                                                           \
      device const uchar *x [[buffer(0)]], device const uint *slot_table [[buffer(1)]],                                \
      device const uint *signs [[buffer(2)]], device const float *scales [[buffer(3)]],                                \
      device const uint *routes [[buffer(4)]], device const uint *grouped_routes [[buffer(5)]],                        \
      device const uint4 *tile_descs [[buffer(6)]], device const float *contract_sums [[buffer(7)]],                   \
      device bfloat *output [[buffer(8)]], constant LatentTrellisParams &p [[buffer(9)]],                              \
      constant ulong *chunk_addrs [[buffer(10)]], uint2 g [[threadgroup_position_in_grid]],                            \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {                           \
    threadgroup conditional_t<Wide, latent_trellis::WideSums, latent_trellis::StagedShared> shared;                    \
    latent_trellis_pass_impl<Up, Wide, true>(x, nullptr, slot_table, chunk_addrs, signs, scales, routes,               \
                                             grouped_routes, tile_descs, contract_sums, output, p, g, sg, lane,        \
                                             shared);                                                                  \
  }
LATENT_TRELLIS_KERNEL(latent_trellis_expand_w32, true, true)
LATENT_TRELLIS_KERNEL(latent_trellis_expand_s32, true, false)
LATENT_TRELLIS_KERNEL(latent_trellis_contract_w32, false, true)
LATENT_TRELLIS_KERNEL(latent_trellis_contract_s32, false, false)
#undef LATENT_TRELLIS_KERNEL
