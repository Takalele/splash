#pragma once

#include "metal/abi/GDN.h"

// The updates of a token, and the dimensions of a head's keys and values.
#define DELTA_PRODUCT_UPDATES 3u
#define DELTA_PRODUCT_KEY 128u
#define DELTA_PRODUCT_VALUE 64u

// Fixed-width snapshot kernels use the same head layout but keep separate convolution histories.
#define GDP_HEADS 24u
#define GDP_KEY DELTA_PRODUCT_KEY
#define GDP_VALUE DELTA_PRODUCT_VALUE
#define GDP_STEPS DELTA_PRODUCT_UPDATES
#define GDP_TAPS SPLASH_GDN_CONVOLUTION_TAPS
#define GDP_Q (GDP_HEADS * GDP_KEY)
#define GDP_K (GDP_HEADS * GDP_STEPS * GDP_KEY)
#define GDP_V (GDP_HEADS * GDP_STEPS * GDP_VALUE)
#define GDP_OUTPUT (GDP_HEADS * GDP_VALUE)

#define GDP_PACKED_WIDTH 18560u
#define GDP_PACKED_Q_OFFSET 0u
#define GDP_PACKED_K_OFFSET GDP_Q
#define GDP_PACKED_V_OFFSET (GDP_Q + GDP_K)
#define GDP_PACKED_GATE_OFFSET (GDP_Q + GDP_K + GDP_V)
#define GDP_PACKED_BETA_OFFSET (GDP_PACKED_GATE_OFFSET + GDP_OUTPUT)
#define GDP_PACKED_DECAY_OFFSET (GDP_PACKED_BETA_OFFSET + GDP_HEADS * GDP_STEPS)

struct DeltaScanParams {
  uint32_t rows;
  uint32_t snapshots;
  uint32_t read_slot;
  uint32_t strength_stride;
  uint32_t strength_offset;
  uint32_t decay_stride;
  uint32_t decay_offset;
  uint32_t gate_stride;
  uint32_t gate_offset;
};

struct DeltaConvParams {
  uint32_t rows;
  uint32_t width;
  uint32_t head_width;
  float query_scale;
  uint32_t snapshots;
  uint32_t read_slot;
  uint32_t input_stride;
  uint32_t input_offset;
};

struct DeltaGateParams {
  uint32_t gate_stride;
  uint32_t gate_offset;
};

#define GDP_MAX_BATCH_LANES 8u

struct DeltaLaneMeta {
  uint32_t row_offset;
  uint32_t rows;
  uint32_t snapshots;
  uint32_t read_slot;
};

struct DeltaBatchConvParams {
  uint32_t lanes;
  float query_scale;
  DeltaLaneMeta lane[GDP_MAX_BATCH_LANES];
};

struct DeltaBatchScanParams {
  uint32_t lanes;
  DeltaLaneMeta lane[GDP_MAX_BATCH_LANES];
};

// The tokens of a prompt's block, whose updates are its steps, and its bytes a head (kernels/common/delta_blocks.h).
#define DELTA_PRODUCT_BLOCK_TOKENS 16u
#define DELTA_PRODUCT_BLOCK_BYTES 35344u
// The tokens of a run, which a dispatch solves and the next one scans: the scratch holds the blocks of two.
#define DELTA_PRODUCT_RUN_TOKENS 128u
static_assert(DELTA_PRODUCT_RUN_TOKENS % DELTA_PRODUCT_BLOCK_TOKENS == 0, "a run is whole blocks");
// The values of a prompt's row that a simdgroup gates.
#define DELTA_PRODUCT_GATE_VALUES 512u

// Of a prompt's `tokens` rows, the run before token `first` is scanned and the one from there on solved.
struct DeltaProductPrefillParams {
  uint32_t tokens;
  uint32_t first;
};
static_assert(sizeof(DeltaProductPrefillParams) == 8, "delta product prefill parameters are 8 bytes on both sides");

// Function constant indices of every kernel.
#define DELTA_PRODUCT_CONSTANT_HEADS 0
#define DELTA_PRODUCT_CONSTANT_PACKED_WIDTH 1

// Convolved: q [heads][KEY], then k [heads][UPDATES][KEY], then v [heads][UPDATES][VALUE].
inline constexpr uint32_t delta_product_channels(uint32_t heads) {
  return heads * (DELTA_PRODUCT_KEY + DELTA_PRODUCT_UPDATES * (DELTA_PRODUCT_KEY + DELTA_PRODUCT_VALUE));
}

// One layer's decode tape: for SPLASH_TARGET_VERIFY_ROWS rows each, the convolution inputs (bf16), k then v (bf16), the
// decays (fp32) and the betas (fp32).
inline constexpr uint64_t delta_product_tape_kv_offset(uint32_t heads) {
  return uint64_t(SPLASH_TARGET_VERIFY_ROWS) * delta_product_channels(heads) * 2;
}
inline constexpr uint64_t delta_product_tape_decay_offset(uint32_t heads) {
  return delta_product_tape_kv_offset(heads) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * DELTA_PRODUCT_UPDATES *
             (DELTA_PRODUCT_KEY + DELTA_PRODUCT_VALUE) * 2;
}
inline constexpr uint64_t delta_product_tape_beta_offset(uint32_t heads) {
  return delta_product_tape_decay_offset(heads) + uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * 4;
}
inline constexpr uint64_t delta_product_tape_layer_bytes(uint32_t heads) {
  return delta_product_tape_beta_offset(heads) +
         uint64_t(SPLASH_TARGET_VERIFY_ROWS) * heads * DELTA_PRODUCT_UPDATES * 4;
}
