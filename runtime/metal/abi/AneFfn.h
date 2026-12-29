#pragma once

// GPU side of the Neural Engine splits (ops/AneFfn.cpp and ops/AneMoe.cpp).
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Hadamard rotation blocks, in values; a simdgroup rotates ANE_FFN_ROTATION_UNIT at a time.
#define ANE_FFN_ROTATION_UNIT 128u
#define ANE_FFN_INPUT_BLOCK 128u
#define ANE_FFN_INTERMEDIATE_BLOCK 512u
// The fewest threads per row, the most simdgroups, and the most input blocks a simdgroup rotates.
#define ANE_FFN_ROTATE_THREADS 256u
#define ANE_FFN_ROTATE_SIMDGROUPS 32u
#define ANE_FFN_ROTATE_BLOCKS 8u
// One simdgroup per weight row, over ANE_FFN_INTERMEDIATE_BLOCK of its inputs.
#define ANE_FFN_WEIGHT_ROWS 8u
#define ANE_FFN_WEIGHT_THREADS (ANE_FFN_WEIGHT_ROWS * 32u)
// Tiles of ANE_FFN_TILE rows by ANE_FFN_TILE channels.
#define ANE_FFN_TILE 32u
#define ANE_FFN_TILE_ROWS 8u
// The ANE dequantizes by 1 / ANE_FFN_INT8_UNIT so that fp16 cannot overflow; scales carry it back.
#define ANE_FFN_INT8_PEAK 127.0f
#define ANE_FFN_INT8_UNIT 128.0f
// Packed symmetric 4-bit weights ([-7, 7] biased by +8 in [1, 15]), two per int8 byte, with fp16 group scales.
#define ANE_FFN_INT4_GROUP 32u
#define ANE_FFN_INT4_PEAK 7.0f
#define ANE_FFN_INT4_OFFSET 8
// Rows unrotated per chunk from oQh v2 Trellis blocks into scratch (multiple of TRELLIS_OUTPUT_BLOCK = 128).
#define ANE_FFN_OQH_CHUNK_ROWS 512u
// fp16's least normal value: every scale stays a normal half with a finite inverse.
#define ANE_FFN_PEAK_FLOOR 0x1p-14f

struct AneFfnRotateParams {
  uint32_t hidden;
};

// Rows [rows][hidden] to channel-major int8 from `channel` on, stride bytes per channel.
struct AneFfnPackParams {
  uint32_t hidden;
  uint32_t channel;
  uint32_t stride;
};

#define ANE_FFN_CONSTANT_FORMAT 0
// Output rows [row, row + rows), inputs [input, input + width), in `groups` of 32; stride bytes, scale_stride halves.
struct AneFfnWeightParams {
  uint32_t groups;
  uint32_t row;
  uint32_t input;
  uint32_t width;
  uint32_t stride;
  uint32_t scale_stride;
  uint32_t rows;
};

// Packed 4-bit weights: output holds width/2 bytes (lo nibble [0, width/2), hi nibble [width/2, width)),
// group_scale holds width/ANE_FFN_INT4_GROUP halves per row.
struct AneFfnInt4WeightParams {
  uint32_t groups;
  uint32_t row;
  uint32_t input;
  uint32_t width;
  uint32_t stride;
  uint32_t scale_stride;
  uint32_t group_scale_stride;
  uint32_t rows;
  uint32_t half_pass;
};

// Pass 1 of oQh v2 -> ANE: decode Trellis tiles, apply row scales, 128-row output WHT and osign into fp16 scratch.
struct AneFfnOqhUnrotateParams {
  uint32_t full_k;
  uint32_t row_base;
  uint32_t total_rows;
  uint32_t chunk_row0;
  uint32_t col_base;
  uint32_t cols;
  uint32_t scratch_stride;
  uint32_t rows_descend;
  uint32_t cols_descend;
};

// Pass 2 of oQh v2 -> ANE: read fp16 scratch, apply input WHT (rot_in) + isign, ANE rotation, and write scales or
// int8/int4 weight surfaces.
struct AneFfnOqhPackParams {
  uint32_t rot_in;
  uint32_t chunk_row0;
  uint32_t chunk_rows;
  uint32_t src_col_base;
  uint32_t scratch_col0;
  uint32_t scratch_stride;
  uint32_t width;
  uint32_t stride;
  uint32_t scale_stride;
  uint32_t group_scale_stride;
  uint32_t cols_descend;
  uint32_t flag; // row_scale: accumulate (0/1); int4: half_pass (0/1); int8: write_row_scale (0/1)
};

// output[t][c] += partial[c][t] * partial[hidden][t] * token_scale[t]; stride in halves.
struct AneFfnJoinParams {
  uint32_t hidden;
  uint32_t stride;
  uint32_t rows;
};

// output[t][out_offset + c] = partial[c][t] * token_scale[t]; partial_stride in halves, out_stride in bfloats.
struct AneMoeWriteMixerParams {
  uint32_t width;
  uint32_t out_stride;
  uint32_t out_offset;
  uint32_t partial_stride;
  uint32_t rows;
};

// output[t][c] += routing_weights[t * routes_per_row + shared_slot] * partial[c][t] * partial[hidden][t] * token_scale[t].
struct AneMoeJoinSharedParams {
  uint32_t hidden;
  uint32_t partial_stride;
  uint32_t rows;
  uint32_t routes_per_row;
  uint32_t shared_slot;
};

// A mixer's fp16 output projection. Rows [row, row + rows), inputs [input, input + width), scaled by factor;
// groups of 32 inputs on block planes, or elements per plain row. Stride in halves.
struct AneMixerWeightParams {
  uint32_t groups;
  uint32_t row;
  uint32_t input;
  uint32_t width;
  uint32_t stride;
  uint32_t rows;
  float factor;
};

// Rows [rows][width] from channel on, in a surface of stride halves per channel.
struct AneMixerRowsParams {
  uint32_t width;
  uint32_t rows;
  uint32_t stride;
  uint32_t channel;
  float factor;
};

static_assert(sizeof(AneMixerWeightParams) == 28, "ANE mixer weight parameters are 28 bytes");
static_assert(sizeof(AneMixerRowsParams) == 20, "ANE mixer rows parameters are 20 bytes");
static_assert(sizeof(AneFfnRotateParams) == 4, "ANE FFN rotate parameters are 4 bytes");
static_assert(sizeof(AneFfnPackParams) == 12, "ANE FFN pack parameters are 12 bytes");
static_assert(sizeof(AneFfnWeightParams) == 28, "ANE FFN weight parameters are 28 bytes");
static_assert(sizeof(AneFfnInt4WeightParams) == 36, "ANE FFN int4 weight parameters are 36 bytes");
static_assert(sizeof(AneFfnOqhUnrotateParams) == 36, "ANE FFN oQh unrotate parameters are 36 bytes");
static_assert(sizeof(AneFfnOqhPackParams) == 48, "ANE FFN oQh pack parameters are 48 bytes");
static_assert(sizeof(AneFfnJoinParams) == 12, "ANE FFN join parameters are 12 bytes");
static_assert(sizeof(AneMoeWriteMixerParams) == 20, "ANE MoE write mixer parameters are 20 bytes");
static_assert(sizeof(AneMoeJoinSharedParams) == 20, "ANE MoE join shared parameters are 20 bytes");
