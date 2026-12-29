#include "metal/abi/KernelABI.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/hadamard.h"
#include "metal/kernels/common/quant_formats.h"
#include "metal/kernels/common/trellis.h"

// The GPU side of a dense FFN split with the ANE. Blocks of values are rotated by diag(sign) H v / sqrt(n) first:
// that keeps dot products and spreads outliers before the int8 scales are taken.

// One block of K * 128 values, four per lane in each 128: value k * 128 + lane * 4 + e.
template <uint K>
inline void ane_ffn_rotate_block(thread float (&value)[K][4], uint lane, device const float *sign) {
  for (uint k = 0; k < K; ++k) {
    thread float (&v)[4] = value[k];
    const float4 block = hadamard32(hadamard4(float4(v[0], v[1], v[2], v[3])), lane);
    for (uint e = 0; e < 4; ++e) v[e] = block[e];
  }
  for (uint half_span = 1; half_span < K; half_span <<= 1)
    for (uint k = 0; k < K; ++k)
      if (!(k & half_span))
        for (uint e = 0; e < 4; ++e) {
          const float a = value[k][e], b = value[k + half_span][e];
          value[k][e] = a + b;
          value[k + half_span][e] = a - b;
        }
  const float norm = rsqrt(float(K * ANE_FFN_ROTATION_UNIT));
  for (uint k = 0; k < K; ++k)
    for (uint e = 0; e < 4; ++e) value[k][e] *= sign[k * ANE_FFN_ROTATION_UNIT + lane * 4 + e] * norm;
}

// One threadgroup per token. The token scale includes ANE_FFN_INT8_UNIT, the ANE's own factor.
static_assert(ANE_FFN_INPUT_BLOCK == ANE_FFN_ROTATION_UNIT, "ane_ffn_rotate rotates an input block per unit");
kernel void ane_ffn_rotate(device const bfloat *input [[buffer(0)]],
                           device const float *sign [[buffer(1)]],
                           device char *codes [[buffer(2)]],
                           device half *token_scale [[buffer(3)]],
                           constant AneFfnRotateParams &params [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint simd_group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_groups [[simdgroups_per_threadgroup]]) {
  threadgroup float peaks[ANE_FFN_ROTATE_SIMDGROUPS];
  const uint blocks = params.hidden / ANE_FFN_INPUT_BLOCK / simd_groups;
  float value[ANE_FFN_ROTATE_BLOCKS][1][4];
  float peak = 0.0f;
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + (simd_group * blocks + block) * ANE_FFN_INPUT_BLOCK + lane * 4;
    for (uint e = 0; e < 4; ++e) value[block][0][e] = float(input[origin + e]);
    ane_ffn_rotate_block<1>(value[block], lane, sign);
    for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[block][0][e]));
  }
  peak = simd_max(peak);
  if (lane == 0) peaks[simd_group] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = 0.0f;
  for (uint group = 0; group < simd_groups; ++group) peak = max(peak, peaks[group]);
  const float scale = max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK, inverse = 1.0f / scale;
  for (uint block = 0; block < blocks; ++block) {
    const uint origin = row * params.hidden + (simd_group * blocks + block) * ANE_FFN_INPUT_BLOCK + lane * 4;
    const half4 rounded = rint(half4(float4(value[block][0][0], value[block][0][1], value[block][0][2],
                                            value[block][0][3]) * inverse));
    *(device char4 *)(codes + origin) = char4(clamp(rounded, -half(ANE_FFN_INT8_PEAK), half(ANE_FFN_INT8_PEAK)));
  }
  if (simd_group == 0 && lane == 0) token_scale[row] = half(scale * ANE_FFN_INT8_UNIT);
}

// Transposes ANE_FFN_TILE x ANE_FFN_TILE tiles, rows x channels, on ANE_FFN_TILE x ANE_FFN_TILE_ROWS threads.
kernel void ane_ffn_pack(device const char *codes [[buffer(0)]],
                         device char *packed [[buffer(1)]],
                         constant AneFfnPackParams &params [[buffer(2)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup char staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS)
    staged[j][position.x] = codes[(row + j) * params.hidden + params.channel + channel + position.x];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS)
    packed[(channel + j) * params.stride + row + position.x] = staged[position.x][j];
}

// The four values of `row` at inputs [input, input + 4): pairs 2h and 2h + 1 of chunk c of their group.
// Reads only that chunk, and chunk 0 for formats that keep their scale in the chunks.
template <class F>
inline void ane_ffn_gguf_values(thread float (&value)[4], device uchar *plane0, device uchar *plane1,
                                device uchar *meta, uint groups, uint row, uint input) {
  const uint group = input >> 5, h = (input >> 4) & 1;
  const ushort c = (input >> 2) & 3;
  const ulong unit = quant_tile_index(row, group, groups);
  device uchar *p0 = plane0 + unit * F::P0, *p1 = plane1 + unit * F::P1;
  const typename F::Meta header =
      F::loadMeta(meta + quant_tile_index(row, group / F::MetaGroups, groups / F::MetaGroups) * F::MetaBytes);
  const typename F::Chunk q = F::loadChunk(p0, p1, c);
  QuantCoef k;
  if constexpr (F::ScaleInChunk) k = F::coef(header, F::loadChunk(p0, p1, 0));
  else k = F::coef(header, ushort(group % F::MetaGroups));
  const float s = h ? k.s.y : k.s.x, m = h ? k.m.y : k.m.x;
  float4 v;
  if constexpr (F::Kind == QuantLinear) {
    const uint4 pairs = F::codes(q);
    const uint a = h ? pairs.z : pairs.x, b = h ? pairs.w : pairs.y;
    const float4 code = float4(a & 0xFFFFu, a >> 16, b & 0xFFFFu, b >> 16) - float(F::Zero);
    v = F::Zero ? code * s : fma(code, float4(s), float4(m));
  } else if constexpr (F::Kind == QuantCodebook) {
    const uchar4 bytes = as_type<uchar4>(F::indices(q));
    const uint a = h ? bytes.z : bytes.x, b = h ? bytes.w : bytes.y;
    v = float4(F::value(a & 15), F::value(a >> 4), F::value(b & 15), F::value(b >> 4)) * s;
  } else if constexpr (F::Kind == QuantFP4) {
    const uint idx = F::indices(q) >> (16 * h);
    const half2 p0 = quant_fp4_pair(idx), p1 = quant_fp4_pair(idx >> 4),
                p2 = quant_fp4_pair(idx >> 8), p3 = quant_fp4_pair(idx >> 12);
    v = float4(p0.x, p1.x, p2.x, p3.x) * s;
  } else if constexpr (F::Kind == QuantInt8) {
    const uint2 codes = F::values(q);
    v = float4(as_type<char4>(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat8) {
    const uint2 codes = F::values(q);
    v = float4(quant_e4m3_word(h ? codes.y : codes.x)) * s;
  } else if constexpr (F::Kind == QuantFloat16) {
    typedef vec<typename F::Value, 2> V2;
    const uint4 values = F::values(q);
    v = float4(float2(as_type<V2>(h ? values.z : values.x)), float2(as_type<V2>(h ? values.w : values.y))) * s;
  } else {
    const uint2 w = F::words(q);
    v = float4(as_type<half4>(F::halves(h ? w.y : w.x))) * s;
    v = select(v, -v, bool4(F::negated(q, 2 * h), F::negated(q, 2 * h + 1)));
  }
  for (uint e = 0; e < 4; ++e) value[e] = v[e];
}

// The ANE's channels lie in its surfaces in descending units of ANE_FFN_INTERMEDIATE_BLOCK, so that any share of them
// is the surface's leading rows. `index` is the place in the surface; returns the channel's offset within `span`.
inline uint ane_ffn_descending(uint index, uint span) {
  return span - (index / ANE_FFN_INTERMEDIATE_BLOCK + 1) * ANE_FFN_INTERMEDIATE_BLOCK +
         index % ANE_FFN_INTERMEDIATE_BLOCK;
}
template <uint K>
constexpr bool ane_ffn_rows_descend() {
  return K * ANE_FFN_ROTATION_UNIT == ANE_FFN_INPUT_BLOCK;
}

template <uint K, class F, bool Descend = true>
inline void ane_ffn_weight_rows(device uchar *a, device uchar *b, device uchar *c, device const half *row_scale,
                                device char *output, device half *scale, device const float *sign,
                                constant AneFfnWeightParams &params, uint2 tile, uint simd_group, uint lane) {
  constexpr uint kBlock = K * ANE_FFN_ROTATION_UNIT;
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group, begin = tile.y * ANE_FFN_INTERMEDIATE_BLOCK;
  const uint source =
      params.row + (Descend && ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row);
  const float inverse = ANE_FFN_INT8_UNIT / float(row_scale[row]);
#pragma unroll
  for (uint block = begin; block < begin + ANE_FFN_INTERMEDIATE_BLOCK; block += kBlock) {
    if (block >= params.width) break;
    const uint inputs =
        params.input + (Descend && !ane_ffn_rows_descend<K>() ? ane_ffn_descending(block, params.width) : block);
    float value[K][4];
    for (uint k = 0; k < K; ++k)
      ane_ffn_gguf_values<F>(value[k], a, b, c, params.groups, source, inputs + k * ANE_FFN_ROTATION_UNIT + lane * 4);
    ane_ffn_rotate_block<K>(value, lane, sign);
    for (uint k = 0; k < K; ++k)
      *(device char4 *)(output + ulong(row) * params.stride + block + k * ANE_FFN_ROTATION_UNIT + lane * 4) =
          char4(clamp(rint(float4(value[k][0], value[k][1], value[k][2], value[k][3]) * inverse), -ANE_FFN_INT8_PEAK,
                      ANE_FFN_INT8_PEAK));
  }
  if (tile.y == 0 && lane == 0) scale[row * params.scale_stride] = row_scale[row];
}

// Each row's shared int8 scale, times the ANE's ANE_FFN_INT8_UNIT.
template <uint K, class F, bool Descend = true>
inline void ane_ffn_row_scales(device uchar *a, device uchar *b, device uchar *c, device half *row_scale,
                               device const float *sign, constant AneFfnWeightParams &params, uint tile,
                               uint simd_group, uint lane) {
  const uint row = tile * ANE_FFN_WEIGHT_ROWS + simd_group;
  const uint source =
      params.row + (Descend && ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row);
  float peak = 0.0f;
  for (uint block = 0; block < params.width; block += K * ANE_FFN_ROTATION_UNIT) {
    float value[K][4];
    for (uint k = 0; k < K; ++k)
      ane_ffn_gguf_values<F>(value[k], a, b, c, params.groups, source,
                             params.input + block + k * ANE_FFN_ROTATION_UNIT + lane * 4);
    ane_ffn_rotate_block<K>(value, lane, sign);
    for (uint k = 0; k < K; ++k)
      for (uint e = 0; e < 4; ++e) peak = max(peak, fabs(value[k][e]));
  }
  peak = simd_max(peak);
  if (lane == 0) row_scale[row] = half(max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
}

constant uint kFormat [[function_constant(ANE_FFN_CONSTANT_FORMAT)]];
// a, b, c: a projection's plane0, plane1 and meta.
template <uint K, bool Descend = true>
kernel void ane_ffn_weights_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device const half *row_scale [[buffer(3)]], device char *output [[buffer(4)]],
    device half *scale [[buffer(5)]], device const float *sign [[buffer(6)]],
    constant AneFfnWeightParams &params [[buffer(7)]],
    uint2 tile [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_weight_rows<K, decltype(format), Descend>(a, b, c, row_scale, output, scale, sign, params, tile,
                                                      simd_group, lane);
  });
}
template <uint K, bool Descend = true>
kernel void ane_ffn_row_scale_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device half *row_scale [[buffer(3)]], device const float *sign [[buffer(4)]],
    constant AneFfnWeightParams &params [[buffer(5)]], uint tile [[threadgroup_position_in_grid]],
    uint simd_group [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_row_scales<K, decltype(format), Descend>(a, b, c, row_scale, sign, params, tile, simd_group, lane);
  });
}

using AneFfnWeightsKernel = void(device uchar *, device uchar *, device uchar *, device const half *, device char *,
                                 device half *, device const float *, constant AneFfnWeightParams &, uint2, uint, uint);
using AneFfnRowScaleKernel = void(device uchar *, device uchar *, device uchar *, device half *, device const float *,
                                  constant AneFfnWeightParams &, uint, uint, uint);
// _inputs: gate's and up's rows over the hidden inputs; _intermediate: down's rows over the ANE's channels.
constant constexpr uint kInputUnits = ANE_FFN_INPUT_BLOCK / ANE_FFN_ROTATION_UNIT;
constant constexpr uint kIntermediateUnits = ANE_FFN_INTERMEDIATE_BLOCK / ANE_FFN_ROTATION_UNIT;
template [[host_name("ane_ffn_weights_gguf_inputs")]] kernel AneFfnWeightsKernel ane_ffn_weights_gguf<kInputUnits>;
template [[host_name("ane_ffn_weights_gguf_intermediate")]] kernel AneFfnWeightsKernel
    ane_ffn_weights_gguf<kIntermediateUnits>;
template [[host_name("ane_ffn_row_scale_gguf_inputs")]] kernel AneFfnRowScaleKernel ane_ffn_row_scale_gguf<kInputUnits>;
template [[host_name("ane_ffn_row_scale_gguf_intermediate")]] kernel AneFfnRowScaleKernel
    ane_ffn_row_scale_gguf<kIntermediateUnits>;
template [[host_name("ane_moe_weights_gguf")]] kernel AneFfnWeightsKernel ane_ffn_weights_gguf<kInputUnits, false>;
template [[host_name("ane_moe_row_scale_gguf")]] kernel AneFfnRowScaleKernel
    ane_ffn_row_scale_gguf<kInputUnits, false>;

// Max across each 8-lane subgroup (lanes 0..7, 8..15, 16..23, 24..31 = 32 values at 4 per lane).
inline float ane_ffn_sub8_max(float v) {
  v = max(v, simd_shuffle_xor(v, 1));
  v = max(v, simd_shuffle_xor(v, 2));
  v = max(v, simd_shuffle_xor(v, 4));
  return v;
}

// GGUF -> packed 4-bit weights (two symmetric [-7..7] nibbles per int8 byte, group_size = ANE_FFN_INT4_GROUP = 32).
// half_pass == 0 writes low nibbles for cols [0, width/2); half_pass == 1 merges high nibbles for cols [width/2, width).
template <uint K, class F, bool Descend = true>
inline void ane_ffn_weight_rows_int4(device uchar *a, device uchar *b, device uchar *c, device const half *row_scale,
                                     device char *output, device half *scale, device half *group_scale,
                                     device const float *sign, constant AneFfnInt4WeightParams &params, uint2 tile,
                                     uint simd_group, uint lane) {
  constexpr uint kBlock = K * ANE_FFN_ROTATION_UNIT;
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group, begin = tile.y * ANE_FFN_INTERMEDIATE_BLOCK;
  const uint source =
      params.row + (Descend && ane_ffn_rows_descend<K>() ? ane_ffn_descending(row, params.rows) : row);
  const float rscale = float(row_scale[row]);
  const uint half_w = params.width / 2, half_g = half_w / ANE_FFN_INT4_GROUP;
#pragma unroll
  for (uint block = begin; block < begin + ANE_FFN_INTERMEDIATE_BLOCK; block += kBlock) {
    if (block >= params.width) break;
    if (params.half_pass == 0 && block >= half_w) continue;
    if (params.half_pass == 1 && block + kBlock <= half_w) continue;
    const uint inputs =
        params.input + (Descend && !ane_ffn_rows_descend<K>() ? ane_ffn_descending(block, params.width) : block);
    float value[K][4];
    for (uint k = 0; k < K; ++k)
      ane_ffn_gguf_values<F>(value[k], a, b, c, params.groups, source, inputs + k * ANE_FFN_ROTATION_UNIT + lane * 4);
    ane_ffn_rotate_block<K>(value, lane, sign);
    for (uint k = 0; k < K; ++k) {
      const uint col = block + k * ANE_FFN_ROTATION_UNIT + lane * 4;
      const float4 v = float4(value[k][0], value[k][1], value[k][2], value[k][3]);
      const float lmax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
      const float gpeak = ane_ffn_sub8_max(lmax);
      const bool in_lo = col < half_w;
      if ((params.half_pass == 0) != in_lo) continue;
      const float inv = ANE_FFN_INT4_PEAK / max(gpeak, ANE_FFN_PEAK_FLOOR);
      const int4 q = int4(clamp(rint(v * inv), -ANE_FFN_INT4_PEAK, ANE_FFN_INT4_PEAK)) + ANE_FFN_INT4_OFFSET;
      const uchar4 u = uchar4(q);
      if (params.half_pass == 0) {
        *(device char4 *)(output + ulong(row) * params.stride + col) = as_type<char4>(u);
        if ((lane & 7u) == 0u)
          group_scale[ulong(row) * params.group_scale_stride + col / ANE_FFN_INT4_GROUP] =
              half((gpeak / ANE_FFN_INT4_PEAK) * (16.0f / rscale));
      } else {
        const uint j = col - half_w;
        device char4 *dst = (device char4 *)(output + ulong(row) * params.stride + j);
        const uchar4 lo = as_type<uchar4>(*dst);
        const int4 packed = int4((u << 4) | lo) - 128;
        *dst = char4(packed);
        if ((lane & 7u) == 0u)
          group_scale[ulong(row) * params.group_scale_stride + half_g + j / ANE_FFN_INT4_GROUP] =
              half((gpeak / ANE_FFN_INT4_PEAK) / rscale);
      }
    }
  }
  if (params.half_pass == 0 && tile.y == 0 && lane == 0) scale[row * params.scale_stride] = row_scale[row];
}

template <uint K, bool Descend = true>
kernel void ane_ffn_weights_gguf_int4(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
    device uchar *c [[buffer(2)]], device const half *row_scale [[buffer(3)]], device char *output [[buffer(4)]],
    device half *scale [[buffer(5)]], device half *group_scale [[buffer(6)]], device const float *sign [[buffer(7)]],
    constant AneFfnInt4WeightParams &params [[buffer(8)]],
    uint2 tile [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_weight_rows_int4<K, decltype(format), Descend>(a, b, c, row_scale, output, scale, group_scale, sign,
                                                           params, tile, simd_group, lane);
  });
}

using AneFfnInt4WeightsKernel = void(device uchar *, device uchar *, device uchar *, device const half *, device char *,
                                     device half *, device half *, device const float *,
                                     constant AneFfnInt4WeightParams &, uint2, uint, uint);
template [[host_name("ane_ffn_weights_gguf_int4_inputs")]] kernel AneFfnInt4WeightsKernel
    ane_ffn_weights_gguf_int4<kInputUnits>;
template [[host_name("ane_ffn_weights_gguf_int4_intermediate")]] kernel AneFfnInt4WeightsKernel
    ane_ffn_weights_gguf_int4<kIntermediateUnits>;
template [[host_name("ane_moe_weights_gguf_int4")]] kernel AneFfnInt4WeightsKernel
    ane_ffn_weights_gguf_int4<kInputUnits, false>;

// ============================================================================
// oQh v2 (Trellis) -> ANE unrotation & packing kernels
// ============================================================================

// Pass 1: Decode one 128-row x 64-col Trellis unit, multiply by row scales, apply 128-row output WHT and osign,
// and write fp16 values into scratch[chunk_row, col]. Grid: (chunk_rows / 128, cols / 64, 1), Threads: 128.
kernel void ane_ffn_oqh_unrotate_cols(device const uint *tiles [[buffer(0)]],
                                      device const uint *signs [[buffer(1)]],
                                      device const float *scales [[buffer(2)]],
                                      device half *scratch [[buffer(3)]],
                                      constant AneFfnOqhUnrotateParams &p [[buffer(4)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
  // 128 rows x 32 cols per half-unit (padded to 33 to avoid bank conflicts): 16.5 KiB threadgroup memory.
  threadgroup float buf[TRELLIS_OUTPUT_BLOCK][33];
  const uint dst_row_base = p.chunk_row0 + group.x * TRELLIS_OUTPUT_BLOCK;
  const uint src_row_base =
      p.row_base + (p.rows_descend ? ane_ffn_descending(dst_row_base, p.total_rows) : dst_row_base);
  const uint dst_col_base = group.y * 64u;
  const uint src_col_base =
      p.col_base + (p.cols_descend ? ane_ffn_descending(dst_col_base, p.cols) : dst_col_base);
  const uint code = kFormat;
  const uint words = trellis_words(code);
  const float centre = trellis_centre(code);
  const uint strip_words = (p.full_k / 16u) * words;
  const uint r = tid; // 0..127
  const uint src_row = src_row_base + r;
  const float rscale = scales[src_row];
  device const uint *strip = tiles + ulong(src_row / 16u) * strip_words;
  const auto unit = reinterpret_cast<device const uint4 *>(strip + ulong(src_col_base / 64u) * 4u * words);
  device const uint *osign = signs + p.full_k / 32u;
  const float norm128 = rsqrt(float(TRELLIS_OUTPUT_BLOCK));

  // Decode all 4 quads (each returns uint4 for the 4 16-col tiles t=0..3).
  uint4 qbits[4];
#pragma unroll
  for (uint quad = 0; quad < 4u; ++quad) qbits[quad] = trellis_bytes(unit, code, r % 16u, quad);

  // Process two 32-column halves (t = 0,1 then t = 2,3) to stay within 16.5 KiB threadgroup memory.
  for (uint half_t = 0; half_t < 2u; ++half_t) {
#pragma unroll
    for (uint lt = 0; lt < 2u; ++lt) {
      const uint t = half_t * 2u + lt;
#pragma unroll
      for (uint quad = 0; quad < 4u; ++quad) {
        const uchar4 b = as_type<uchar4>(qbits[quad][t]);
        const uint c0 = lt * 16u + quad * 4u;
        buf[r][c0 + 0u] = (float(b.x) - centre) * rscale;
        buf[r][c0 + 1u] = (float(b.y) - centre) * rscale;
        buf[r][c0 + 2u] = (float(b.z) - centre) * rscale;
        buf[r][c0 + 3u] = (float(b.w) - centre) * rscale;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each of the 4 simdgroups transforms 8 columns across all 128 rows in registers via hadamard4(hadamard32).
    const uint out_row_off = group.x * TRELLIS_OUTPUT_BLOCK;
    for (uint k = 0; k < 8u; ++k) {
      const uint c = sg * 8u + k;
      float4 v = float4(buf[lane][c], buf[32u + lane][c], buf[64u + lane][c], buf[96u + lane][c]);
      v = hadamard4(hadamard32(v, lane)) * norm128;
      const uint col = dst_col_base + half_t * 32u + c;
#pragma unroll
      for (uint j = 0; j < 4u; ++j) {
        const uint rr = j * 32u + lane;
        const uint sr = src_row_base + rr;
        const float val = ((osign[sr / 32u] >> (sr % 32u)) & 1u) ? -v[j] : v[j];
        scratch[ulong(out_row_off + rr) * p.scratch_stride + col] = half(val);
      }
    }
    if (half_t == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Simdgroup-register WHT + isign + ANE rotation over 512 or 128 columns (layout: v[i] = col i * 32 + lane).
// Transforms sub-blocks of `sub_m * 32` values (sub_m in {2, 4, 8, 16}).
template <uint M>
inline void ane_ffn_wht_lane_order(thread float (&v)[M], uint sub_m, uint lane) {
#pragma unroll
  for (uint i = 0; i < M; ++i) v[i] = hadamard32(v[i], lane);
  for (uint span = 1; span < sub_m; span <<= 1) {
    for (uint base = 0; base < M; base += sub_m) {
      for (uint i = 0; i < sub_m; ++i) {
        if (!(i & span)) {
          const float a = v[base + i], b = v[base + i + span];
          v[base + i] = a + b;
          v[base + i + span] = a - b;
        }
      }
    }
  }
  const float norm = rsqrt(float(sub_m * 32u));
#pragma unroll
  for (uint i = 0; i < M; ++i) v[i] *= norm;
}

// Applies inverse oQh input rotation (H_rot_in + isign) then ANE rotation (H_{AneM*32} + ane_sign) to up to M*32 values
// loaded from scratch[local_row, scratch_col .. min(scratch_col + M*32, limit) - 1], where rot_in <= M*32 and
// max(rot_in, AneM*32) divides limit.
template <uint M, uint AneM>
inline void ane_ffn_oqh_transform_small(thread float (&v)[M], device const half *scratch_row, device const uint *isign,
                                        device const float *ane_sign, uint scratch_col, uint src_col_base,
                                        uint total_cols, uint cols_descend, uint rot_in, uint limit, uint lane) {
#pragma unroll
  for (uint i = 0; i < M; ++i)
    v[i] = (scratch_col + i * 32u < limit) ? float(scratch_row[scratch_col + i * 32u + lane]) : 0.0f;
  const uint sub_m = rot_in / 32u;
  ane_ffn_wht_lane_order<M>(v, sub_m, lane);
  const uint block_src =
      src_col_base + (cols_descend ? ane_ffn_descending(scratch_col, total_cols) : scratch_col);
#pragma unroll
  for (uint i = 0; i < M; ++i) {
    if (scratch_col + i * 32u < limit) {
      const uint sc = block_src + i * 32u + lane;
      if ((isign[sc / 32u] >> (sc % 32u)) & 1u) v[i] = -v[i];
    }
  }
  ane_ffn_wht_lane_order<M>(v, AneM, lane);
#pragma unroll
  for (uint i = 0; i < M; ++i) v[i] *= ane_sign[(i % AneM) * 32u + lane];
}

// Unrotates one wide rot_in block (1024, 2048, or 4096) of a single row into threadgroup float tg[rot_in],
// applies isign, and leaves each 128-col ANE block ready for ane_ffn_wht_lane_order<4>.
// Grid uses 256 threads (8 simdgroups) per row.
inline void ane_ffn_oqh_unrotate_wide_tg(threadgroup float *tg, device const half *scratch_row,
                                         device const uint *isign, uint col0, uint rot_in, uint tid, uint sg,
                                         uint lane) {
  constexpr uint Threads = 256u;
  const uint V = rot_in / Threads; // 4, 8, or 16
  float v[16];
  for (uint i = 0; i < V; ++i) {
    const uint j = tid + i * Threads;
    v[i] = hadamard32(float(scratch_row[col0 + j]), lane);
  }
  for (uint stride = 1; stride < V; stride <<= 1)
    for (uint i = 0; i < V; ++i)
      if (!(i & stride)) {
        const float a = v[i], b = v[i + stride];
        v[i] = a + b;
        v[i + stride] = a - b;
      }
  for (uint i = 0; i < V; ++i) tg[tid + i * Threads] = v[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float norm = rsqrt(float(rot_in));
  // Transform across the 8 simdgroups (S = 8).
  for (uint i = sg; i < V; i += 8u) {
    float w[8];
#pragma unroll
    for (uint s = 0; s < 8u; ++s) w[s] = tg[lane + 32u * s + Threads * i];
#pragma unroll
    for (uint stride = 1; stride < 8u; stride <<= 1)
#pragma unroll
      for (uint s = 0; s < 8u; ++s)
        if (!(s & stride)) {
          const float a = w[s], b = w[s + stride];
          w[s] = a + b;
          w[s + stride] = a - b;
        }
#pragma unroll
    for (uint s = 0; s < 8u; ++s) {
      const uint j = lane + 32u * s + Threads * i;
      const uint sc = col0 + j;
      const float val = w[s] * norm;
      tg[j] = ((isign[sc / 32u] >> (sc % 32u)) & 1u) ? -val : val;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Pass 2 (row scales): one simdgroup per row when rot_in <= 512 (8 rows/TG), or 1 TG per row when rot_in > 512.
template <uint AneM>
kernel void ane_ffn_oqh_row_scale(device const half *scratch [[buffer(0)]],
                                  device const uint *isign [[buffer(1)]],
                                  device half *row_scale [[buffer(2)]],
                                  device const float *ane_sign [[buffer(3)]],
                                  constant AneFfnOqhPackParams &p [[buffer(4)]],
                                  uint tile [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kSmallCols = 512u; // 16 * 32, holds both Inputs (4x128) and Intermediate (1x512)
  constexpr uint kSmallM = kSmallCols / 32u;
  if (p.rot_in <= kSmallCols) {
    const uint local_row = tile * ANE_FFN_WEIGHT_ROWS + sg;
    if (local_row >= p.chunk_rows) return;
    const uint row = p.chunk_row0 + local_row;
    device const half *srow = scratch + ulong(local_row) * p.scratch_stride;
    float peak = 0.0f;
    for (uint col = 0; col < p.width; col += kSmallCols) {
      float v[kSmallM];
      ane_ffn_oqh_transform_small<kSmallM, AneM>(v, srow, isign, ane_sign, p.scratch_col0 + col, p.src_col_base,
                                                 p.width, p.cols_descend, p.rot_in, p.scratch_col0 + p.width, lane);
#pragma unroll
      for (uint i = 0; i < kSmallM; ++i)
        if (col + i * 32u < p.width) peak = max(peak, fabs(v[i]));
    }
    peak = simd_max(peak);
    if (lane == 0) {
      const half computed = half(max(peak, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
      row_scale[row] = p.flag ? max(row_scale[row], computed) : computed;
    }
  } else {
    // Wide rot_in (1024, 2048, 4096) — only occurs for Inputs (AneM == 4, 128-col ANE blocks).
    threadgroup float tg[4096];
    threadgroup float sg_peaks[8];
    const uint local_row = tile;
    if (local_row >= p.chunk_rows) return;
    const uint row = p.chunk_row0 + local_row;
    device const half *srow = scratch + ulong(local_row) * p.scratch_stride;
    float peak = 0.0f;
    for (uint b0 = 0; b0 < p.width; b0 += p.rot_in) {
      ane_ffn_oqh_unrotate_wide_tg(tg, srow, isign, p.src_col_base + b0, p.rot_in, tid, sg, lane);
      const uint blocks128 = p.rot_in / ANE_FFN_INPUT_BLOCK;
      for (uint b = sg; b < blocks128; b += 8u) {
        float v[4];
#pragma unroll
        for (uint i = 0; i < 4u; ++i) v[i] = tg[b * ANE_FFN_INPUT_BLOCK + i * 32u + lane];
        ane_ffn_wht_lane_order<4>(v, 4u, lane);
#pragma unroll
        for (uint i = 0; i < 4u; ++i) peak = max(peak, fabs(v[i] * ane_sign[i * 32u + lane]));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    peak = simd_max(peak);
    if (lane == 0) sg_peaks[sg] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float total = 0.0f;
      for (uint s = 0; s < 8u; ++s) total = max(total, sg_peaks[s]);
      const half computed = half(max(total, ANE_FFN_PEAK_FLOOR) / ANE_FFN_INT8_PEAK * ANE_FFN_INT8_UNIT);
      row_scale[row] = p.flag ? max(row_scale[row], computed) : computed;
    }
  }
}

// Pass 2 (int8 packing): reads scratch, applies input WHT + isign + ANE rotation, quantizes to int8.
// When rot_in <= 512: Grid = (chunk_rows / 8, width / 512, 1), Threads = 256 (8 rows/TG).
// When rot_in > 512:  Grid = (chunk_rows, num_rot_in_blocks_overlapping_seg, 1), Threads = 256 (1 row/TG).
template <uint AneM>
kernel void ane_ffn_oqh_weights_int8(device const half *scratch [[buffer(0)]],
                                     device const uint *isign [[buffer(1)]],
                                     device const half *row_scale [[buffer(2)]],
                                     device char *output [[buffer(3)]],
                                     device half *scale [[buffer(4)]],
                                     device const float *ane_sign [[buffer(5)]],
                                     constant AneFfnOqhPackParams &p [[buffer(6)]],
                                     uint2 tile [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kSmallCols = 512u;
  constexpr uint kSmallM = kSmallCols / 32u;
  if (p.rot_in <= kSmallCols) {
    const uint local_row = tile.x * ANE_FFN_WEIGHT_ROWS + sg;
    if (local_row >= p.chunk_rows) return;
    const uint row = p.chunk_row0 + local_row;
    const uint col = tile.y * kSmallCols;
    if (col >= p.width) return;
    device const half *srow = scratch + ulong(local_row) * p.scratch_stride;
    float v[kSmallM];
    ane_ffn_oqh_transform_small<kSmallM, AneM>(v, srow, isign, ane_sign, p.scratch_col0 + col, p.src_col_base,
                                               p.width, p.cols_descend, p.rot_in, p.scratch_col0 + p.width, lane);
    const float inv = ANE_FFN_INT8_UNIT / float(row_scale[row]);
#pragma unroll
    for (uint i = 0; i < kSmallM; ++i)
      if (col + i * 32u < p.width)
        output[ulong(row) * p.stride + col + i * 32u + lane] =
            char(clamp(rint(v[i] * inv), -ANE_FFN_INT8_PEAK, ANE_FFN_INT8_PEAK));
    if (p.flag && tile.y == 0 && lane == 0) scale[row * p.scale_stride] = row_scale[row];
  } else {
    threadgroup float tg[4096];
    const uint local_row = tile.x;
    if (local_row >= p.chunk_rows) return;
    const uint row = p.chunk_row0 + local_row;
    const uint first_block = (p.scratch_col0 / p.rot_in) * p.rot_in;
    const uint b0 = first_block + tile.y * p.rot_in;
    device const half *srow = scratch + ulong(local_row) * p.scratch_stride;
    ane_ffn_oqh_unrotate_wide_tg(tg, srow, isign, b0, p.rot_in, tid, sg, lane);
    const float inv = ANE_FFN_INT8_UNIT / float(row_scale[row]);
    const uint blocks128 = p.rot_in / ANE_FFN_INPUT_BLOCK;
    for (uint b = sg; b < blocks128; b += 8u) {
      const uint abs_col = b0 + b * ANE_FFN_INPUT_BLOCK;
      if (abs_col < p.scratch_col0 || abs_col >= p.scratch_col0 + p.width) continue;
      const uint dst_col = abs_col - p.scratch_col0;
      float v[4];
#pragma unroll
      for (uint i = 0; i < 4u; ++i) v[i] = tg[b * ANE_FFN_INPUT_BLOCK + i * 32u + lane];
      ane_ffn_wht_lane_order<4>(v, 4u, lane);
#pragma unroll
      for (uint i = 0; i < 4u; ++i)
        output[ulong(row) * p.stride + dst_col + i * 32u + lane] =
            char(clamp(rint(v[i] * ane_sign[i * 32u + lane] * inv), -ANE_FFN_INT8_PEAK, ANE_FFN_INT8_PEAK));
    }
    if (p.flag && tile.y == 0 && tid == 0) scale[row * p.scale_stride] = row_scale[row];
  }
}

inline void ane_ffn_oqh_emit32(device char *output, device half *group_scale, constant AneFfnOqhPackParams &p,
                               uint row, float rscale, uint dst_col, float val, uint half_w, uint half_g, uint lane) {
  const bool in_lo = dst_col < half_w;
  if ((p.flag == 0u) != in_lo) return;
  const float gpeak = simd_max(fabs(val));
  const float inv = ANE_FFN_INT4_PEAK / max(gpeak, ANE_FFN_PEAK_FLOOR);
  const uchar u = uchar(int(clamp(rint(val * inv), -ANE_FFN_INT4_PEAK, ANE_FFN_INT4_PEAK)) + ANE_FFN_INT4_OFFSET);
  if (p.flag == 0u) {
    output[ulong(row) * p.stride + dst_col + lane] = char(u);
    if (lane == 0u)
      group_scale[ulong(row) * p.group_scale_stride + dst_col / ANE_FFN_INT4_GROUP] =
          half((gpeak / ANE_FFN_INT4_PEAK) * (16.0f / rscale));
  } else {
    const uint j = dst_col - half_w;
    device char *dst = output + ulong(row) * p.stride + j + lane;
    const uchar lo = uchar(*dst);
    *dst = char(int((u << 4) | lo) - 128);
    if (lane == 0u)
      group_scale[ulong(row) * p.group_scale_stride + half_g + j / ANE_FFN_INT4_GROUP] =
          half((gpeak / ANE_FFN_INT4_PEAK) / rscale);
  }
}

// Pass 2 (int4 packing): identical transform, quantizes each 32-weight group (1 simdgroup lane-vector) to symmetric
// [-7..7] nibbles (p.flag == 0 writes low nibbles for [0, width/2); p.flag == 1 merges high nibbles for [width/2, width)).
template <uint AneM>
kernel void ane_ffn_oqh_weights_int4(device const half *scratch [[buffer(0)]],
                                     device const uint *isign [[buffer(1)]],
                                     device const half *row_scale [[buffer(2)]],
                                     device char *output [[buffer(3)]],
                                     device half *scale [[buffer(4)]],
                                     device half *group_scale [[buffer(5)]],
                                     device const float *ane_sign [[buffer(6)]],
                                     constant AneFfnOqhPackParams &p [[buffer(7)]],
                                     uint2 tile [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kSmallCols = 512u;
  constexpr uint kSmallM = kSmallCols / 32u;
  const uint half_w = p.width / 2u, half_g = half_w / ANE_FFN_INT4_GROUP;
  if (p.rot_in <= kSmallCols) {
    const uint local_row = tile.x * ANE_FFN_WEIGHT_ROWS + sg;
    if (local_row >= p.chunk_rows) return;
    const uint row = p.chunk_row0 + local_row;
    const uint col = tile.y * kSmallCols;
    if (col >= p.width) return;
    if (p.flag == 0u && col >= half_w) return;
    if (p.flag == 1u && col + kSmallCols <= half_w) return;
    device const half *srow = scratch + ulong(local_row) * p.scratch_stride;
    float v[kSmallM];
    ane_ffn_oqh_transform_small<kSmallM, AneM>(v, srow, isign, ane_sign, p.scratch_col0 + col, p.src_col_base,
                                               p.width, p.cols_descend, p.rot_in, p.scratch_col0 + p.width, lane);
    const float rscale = float(row_scale[row]);
#pragma unroll
    for (uint i = 0; i < kSmallM; ++i)
      if (col + i * 32u < p.width)
        ane_ffn_oqh_emit32(output, group_scale, p, row, rscale, col + i * 32u, v[i], half_w, half_g, lane);
    if (p.flag == 0u && tile.y == 0 && lane == 0) scale[row * p.scale_stride] = row_scale[row];
  } else {
    threadgroup float tg[4096];
    const uint local_row = tile.x;
    if (local_row >= p.chunk_rows) return;
    const uint row = p.chunk_row0 + local_row;
    const uint first_block = (p.scratch_col0 / p.rot_in) * p.rot_in;
    const uint b0 = first_block + tile.y * p.rot_in;
    device const half *srow = scratch + ulong(local_row) * p.scratch_stride;
    ane_ffn_oqh_unrotate_wide_tg(tg, srow, isign, b0, p.rot_in, tid, sg, lane);
    const float rscale = float(row_scale[row]);
    const uint blocks128 = p.rot_in / ANE_FFN_INPUT_BLOCK;
    for (uint b = sg; b < blocks128; b += 8u) {
      const uint abs_col = b0 + b * ANE_FFN_INPUT_BLOCK;
      if (abs_col < p.scratch_col0 || abs_col >= p.scratch_col0 + p.width) continue;
      const uint dst_col = abs_col - p.scratch_col0;
      float v[4];
#pragma unroll
      for (uint i = 0; i < 4u; ++i) v[i] = tg[b * ANE_FFN_INPUT_BLOCK + i * 32u + lane];
      ane_ffn_wht_lane_order<4>(v, 4u, lane);
#pragma unroll
      for (uint i = 0; i < 4u; ++i)
        ane_ffn_oqh_emit32(output, group_scale, p, row, rscale, dst_col + i * 32u, v[i] * ane_sign[i * 32u + lane],
                           half_w, half_g, lane);
    }
    if (p.flag == 0u && tile.y == 0 && tid == 0) scale[row * p.scale_stride] = row_scale[row];
  }
}

using AneFfnOqhRowScaleKernel = void(device const half *, device const uint *, device half *, device const float *,
                                     constant AneFfnOqhPackParams &, uint, uint, uint, uint);
using AneFfnOqhInt8Kernel = void(device const half *, device const uint *, device const half *, device char *,
                                 device half *, device const float *, constant AneFfnOqhPackParams &, uint2, uint,
                                 uint, uint);
using AneFfnOqhInt4Kernel = void(device const half *, device const uint *, device const half *, device char *,
                                 device half *, device half *, device const float *, constant AneFfnOqhPackParams &,
                                 uint2, uint, uint, uint);
constant constexpr uint kAneInputM = ANE_FFN_INPUT_BLOCK / 32u;
constant constexpr uint kAneIntermediateM = ANE_FFN_INTERMEDIATE_BLOCK / 32u;
template [[host_name("ane_ffn_oqh_row_scale_inputs")]] kernel AneFfnOqhRowScaleKernel
    ane_ffn_oqh_row_scale<kAneInputM>;
template [[host_name("ane_ffn_oqh_row_scale_intermediate")]] kernel AneFfnOqhRowScaleKernel
    ane_ffn_oqh_row_scale<kAneIntermediateM>;
template [[host_name("ane_ffn_oqh_weights_int8_inputs")]] kernel AneFfnOqhInt8Kernel
    ane_ffn_oqh_weights_int8<kAneInputM>;
template [[host_name("ane_ffn_oqh_weights_int8_intermediate")]] kernel AneFfnOqhInt8Kernel
    ane_ffn_oqh_weights_int8<kAneIntermediateM>;
template [[host_name("ane_ffn_oqh_weights_int4_inputs")]] kernel AneFfnOqhInt4Kernel
    ane_ffn_oqh_weights_int4<kAneInputM>;
template [[host_name("ane_ffn_oqh_weights_int4_intermediate")]] kernel AneFfnOqhInt4Kernel
    ane_ffn_oqh_weights_int4<kAneIntermediateM>;

// Tests the exponent bits: fast math may fold isfinite() to true.
inline bool ane_ffn_not_finite(half value) { return (as_type<ushort>(value) & 0x7c00) == 0x7c00; }

// Adds the ANE's partial to the GPU's output, which rounds to bf16 once more than the GPU alone would.
// A value that is not finite sets `status`, which the host reads once the command completes.
kernel void ane_ffn_join(device bfloat *output [[buffer(0)]],
                         device const half *partial [[buffer(1)]],
                         device const half *token_scale [[buffer(2)]],
                         device atomic_uint *status [[buffer(3)]],
                         constant AneFfnJoinParams &params [[buffer(4)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[ANE_FFN_TILE];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE, token = row + position.x;
  const bool chunk = token < params.rows;
  bool finite = true;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const half value = partial[(channel + j) * params.stride + token];
    finite &= !(chunk && ane_ffn_not_finite(value));
    staged[j][position.x] = float(value);
  }
  if (position.y == 0) {
    const half intermediate = partial[params.hidden * params.stride + token], input = token_scale[token];
    finite &= !(chunk && (ane_ffn_not_finite(intermediate) || ane_ffn_not_finite(input)));
    scale[position.x] = float(intermediate) * float(input);
  }
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    if (row + j >= params.rows) continue;
    const uint index = (row + j) * params.hidden + channel + position.x;
    output[index] = bfloat(float(output[index]) + staged[position.x][j] * scale[j]);
  }
}

// Writes the ANE mixer projection slice [out_offset, out_offset + width) directly into the packed mixer output.
kernel void ane_moe_write_mixer(device bfloat *output [[buffer(0)]],
                                device const half *partial [[buffer(1)]],
                                device const half *token_scale [[buffer(2)]],
                                device atomic_uint *status [[buffer(3)]],
                                constant AneMoeWriteMixerParams &params [[buffer(4)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[ANE_FFN_TILE];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE, token = row + position.x;
  const bool chunk = token < params.rows;
  bool finite = true;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const half value = partial[ulong(channel + j) * params.partial_stride + token];
    finite &= !(chunk && ane_ffn_not_finite(value));
    staged[j][position.x] = float(value);
  }
  if (position.y == 0) {
    const half input = token_scale[token];
    finite &= !(chunk && ane_ffn_not_finite(input));
    scale[position.x] = float(input);
  }
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    if (row + j >= params.rows) continue;
    const ulong index = ulong(row + j) * params.out_stride + params.out_offset + channel + position.x;
    output[index] = bfloat(staged[position.x][j] * scale[j]);
  }
}

// Adds the ANE shared expert output weighted by the router's shared scalar gate weight into the combined MoE output.
kernel void ane_moe_join_shared(device bfloat *output [[buffer(0)]],
                                device const half *partial [[buffer(1)]],
                                device const half *token_scale [[buffer(2)]],
                                device const float *routing_weights [[buffer(3)]],
                                device atomic_uint *status [[buffer(4)]],
                                constant AneMoeJoinSharedParams &params [[buffer(5)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint2 position [[thread_position_in_threadgroup]]) {
  threadgroup float staged[ANE_FFN_TILE][ANE_FFN_TILE + 1];
  threadgroup float scale[ANE_FFN_TILE];
  const uint row = tile.x * ANE_FFN_TILE, channel = tile.y * ANE_FFN_TILE, token = row + position.x;
  const bool chunk = token < params.rows;
  bool finite = true;
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    const half value = partial[ulong(channel + j) * params.partial_stride + token];
    finite &= !(chunk && ane_ffn_not_finite(value));
    staged[j][position.x] = float(value);
  }
  if (position.y == 0) {
    const half intermediate = partial[ulong(params.hidden) * params.partial_stride + token];
    const half input = token_scale[token];
    finite &= !(chunk && (ane_ffn_not_finite(intermediate) || ane_ffn_not_finite(input)));
    const float gate = chunk ? routing_weights[ulong(token) * params.routes_per_row + params.shared_slot] : 0.0f;
    scale[position.x] = float(intermediate) * float(input) * gate;
  }
  if (!finite) atomic_store_explicit(status, 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint j = position.y; j < ANE_FFN_TILE; j += ANE_FFN_TILE_ROWS) {
    if (row + j >= params.rows) continue;
    const ulong index = ulong(row + j) * params.hidden + channel + position.x;
    output[index] = bfloat(float(output[index]) + staged[position.x][j] * scale[j]);
  }
}

// The mixers' output projections on the ANE (ops/AneMoe.cpp), in fp16 and without a rotation: with each row scaled to
// its largest magnitude they come as near the exact projections as the GPU's do, within 0.2%.
kernel void ane_mixer_weights_gguf(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                                   device uchar *c [[buffer(2)]], device half *output [[buffer(3)]],
                                   constant AneMixerWeightParams &params [[buffer(4)]],
                                   uint2 tile [[threadgroup_position_in_grid]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tile.x * ANE_FFN_WEIGHT_ROWS + simd_group, column = tile.y * ANE_FFN_ROTATION_UNIT + lane * 4;
  if (row >= params.rows || column >= params.width) return;
  float v[4];
  quant_format_switch(kFormat, [&](auto format) {
    ane_ffn_gguf_values<decltype(format)>(v, a, b, c, params.groups, params.row + row, params.input + column);
  });
  *(device half4 *)(output + ulong(row) * params.stride + column) =
      half4(float4(v[0], v[1], v[2], v[3]) * params.factor);
}

// The same of a segment of plain rows; `groups` is the values from one row to the next.
template <class T>
kernel void ane_mixer_weights_rows(device const T *input [[buffer(0)]], device half *output [[buffer(1)]],
                                   constant AneMixerWeightParams &params [[buffer(2)]],
                                   uint2 at [[thread_position_in_grid]]) {
  output[ulong(at.y) * params.stride + at.x] =
      half(float(input[ulong(params.row + at.y) * params.groups + params.input + at.x]) * params.factor);
}
template [[host_name("ane_mixer_weights_f32")]] kernel void ane_mixer_weights_rows<float>(
    device const float *, device half *, constant AneMixerWeightParams &, uint2);
template [[host_name("ane_mixer_weights_bf16")]] kernel void ane_mixer_weights_rows<bfloat>(
    device const bfloat *, device half *, constant AneMixerWeightParams &, uint2);
template [[host_name("ane_mixer_weights_f16")]] kernel void ane_mixer_weights_rows<half>(
    device const half *, device half *, constant AneMixerWeightParams &, uint2);

// The largest magnitude of each row of `width` values, `stride` apart: of normalized rows, which it scales to at most
// one for fp16, and of a layer's weights.
template <class T>
kernel void ane_mixer_peaks(device const T *input [[buffer(0)]], device float *scale [[buffer(1)]],
                            constant AneMixerRowsParams &params [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  device const vec<T, 4> *values = (device const vec<T, 4> *)(input + ulong(row) * params.stride);
  float4 peak = 0;
  for (uint i = lane; i < params.width / 4; i += 32) peak = max(peak, fabs(float4(values[i])));
  const float2 half_peak = max(peak.xy, peak.zw);
  const float most = simd_max(max(half_peak.x, half_peak.y));
  if (lane == 0) scale[row] = max(most, ANE_FFN_PEAK_FLOOR);
}
template [[host_name("ane_mixer_peaks_bf16")]] kernel void ane_mixer_peaks<bfloat>(
    device const bfloat *, device float *, constant AneMixerRowsParams &, uint, uint);
template [[host_name("ane_mixer_peaks_f16")]] kernel void ane_mixer_peaks<half>(
    device const half *, device float *, constant AneMixerRowsParams &, uint, uint);

// A simdgroup transposes 32 x 32 values through threadgroup memory, so that every lane loads and stores whole vectors:
// 2,048 x 16,384 values take an M3 Ultra 0.15 ms, as a plain copy does, and one value at a time 0.23.
kernel void ane_mixer_pack(device const bfloat *input [[buffer(0)]], device const float *scale [[buffer(1)]],
                           device half *output [[buffer(2)]], constant AneMixerRowsParams &params [[buffer(3)]],
                           uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half staged[ANE_FFN_TILE * ANE_FFN_TILE];
  const uint row = tile.y * ANE_FFN_TILE + lane, column = tile.x * ANE_FFN_TILE;
  if (row < params.rows) {
    const float inverse = 1.0f / scale[row];
    device const bfloat4 *values = (device const bfloat4 *)(input + ulong(row) * params.width + params.channel + column);
    for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) {
      const half4 v = half4(float4(values[i]) * inverse);
      for (uint e = 0; e < 4; ++e) staged[(i * 4 + e) * ANE_FFN_TILE + lane] = v[e];
    }
  } else {
    for (uint i = 0; i < ANE_FFN_TILE; ++i) staged[i * ANE_FFN_TILE + lane] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device half4 *channel = (device half4 *)(output + ulong(column + lane) * params.stride + tile.y * ANE_FFN_TILE);
  threadgroup const half4 *values = (threadgroup const half4 *)(staged + lane * ANE_FFN_TILE);
  for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) channel[i] = values[i];
}

// The ANE's channels into the projection's columns from `channel` on. Sets `status` where a value is not finite.
// `residual` rows, of the output's width, are added where kAdds.
template <bool kAdds>
kernel void ane_mixer_join(device const half *input [[buffer(0)]], device const float *scale [[buffer(1)]],
                           device bfloat *output [[buffer(2)]], device atomic_uint *status [[buffer(3)]],
                           device const bfloat *residual [[buffer(4)]], constant AneMixerRowsParams &params [[buffer(5)]],
                           uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half staged[ANE_FFN_TILE * ANE_FFN_TILE];
  const uint column = tile.x * ANE_FFN_TILE, row = tile.y * ANE_FFN_TILE + lane;
  device const half4 *channel =
      (device const half4 *)(input + ulong(column + lane) * params.stride + tile.y * ANE_FFN_TILE);
  for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) {
    const half4 v = channel[i];
    for (uint e = 0; e < 4; ++e) staged[(i * 4 + e) * ANE_FFN_TILE + lane] = v[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bool finite = true;
  if (row < params.rows) {
    threadgroup const half4 *values = (threadgroup const half4 *)(staged + lane * ANE_FFN_TILE);
    const ulong at = ulong(row) * params.width + params.channel + column;
    device bfloat4 *to = (device bfloat4 *)(output + at);
    device const bfloat4 *added = (device const bfloat4 *)(residual + at);
    for (uint i = 0; i < ANE_FFN_TILE / 4; ++i) {
      const float4 v = float4(values[i]) * (scale[row] * params.factor);
      const bfloat4 result = bfloat4(kAdds ? float4(added[i]) + v : v);
      finite &= all((as_type<ushort4>(result) & ushort4(0x7f80)) != ushort4(0x7f80));
      to[i] = result;
    }
  }
  if (!simd_all(finite) && simd_is_first()) atomic_store_explicit(status, 1u, memory_order_relaxed);
}
#define ANE_MIXER_JOIN(name, adds)                                                                                     \
  template [[host_name(name)]] kernel void ane_mixer_join<adds>(                                                       \
      device const half *, device const float *, device bfloat *, device atomic_uint *, device const bfloat *,         \
      constant AneMixerRowsParams &, uint2, uint);
ANE_MIXER_JOIN("ane_mixer_join", false)
ANE_MIXER_JOIN("ane_mixer_join_residual", true)
#undef ANE_MIXER_JOIN
