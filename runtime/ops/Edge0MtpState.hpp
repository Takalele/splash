#pragma once

#include "metal/abi/Edge0MtpState.h"
#include "ops/DraftSelector.hpp"

#include <cstdint>

namespace splash::ops {

// Prefill: tokens starts at this span, residuals at compact row `first`. Decode: the retained mask selects
// rows of both buffers relative to laneRows[lane].first; `rows` is the lane cap and `first` is unused.
struct Edge0MtpRows final {
  metal::MetalBuffer tokens;
  metal::MetalBuffer residuals;
  metal::MetalBuffer retainedRows;
  metal::MetalBuffer laneRows;
  uint32_t first = 0;
  uint32_t rows = 0;
  uint32_t position = 0;
  uint32_t lane = 0;
  // When prefill skipped earlier rows, there is no predecessor residual or older KV to read.
  bool reset = false;

  [[nodiscard]] constexpr uint32_t kvRows() const noexcept { return rows - (!position && rows); }
  [[nodiscard]] constexpr uint32_t firstCell() const noexcept { return position ? position - 1 : 0; }
};

// One lane's persistent window is two row-major BF16 rings and the last committed target residual.
struct Edge0MtpState final {
  static constexpr uint64_t ringBytes = SPLASH_EDGE0_MTP_WINDOW * SPLASH_EDGE0_MTP_KV * sizeof(uint16_t);
  static constexpr uint64_t residualBytes = SPLASH_EDGE0_MTP_RESIDUAL * sizeof(uint16_t);
  static constexpr uint64_t windowBytes = 2 * ringBytes + residualBytes;

  [[nodiscard]] static metal::MetalBuffer keys(const metal::MetalBuffer &window) { return window; }
  [[nodiscard]] static metal::MetalBuffer values(const metal::MetalBuffer &window) { return window.from(ringBytes); }
  [[nodiscard]] static metal::MetalBuffer residual(const metal::MetalBuffer &window) { return window.from(2 * ringBytes); }

  // Packs kvRows() pairs (token[p], R[p - 1]) from position 1 onwards. Decode pads past retained rows.
  static void addGather(metal::CommandGraph &graph, const metal::MetalBuffer &window, const Edge0MtpRows &rows,
                        const metal::MetalBuffer &tokensOut, const metal::MetalBuffer &shiftedOut);
  // Keys and values were staged at absolute cell % window. A nonzero cut keeps at most that many input
  // tokens, including position 0. For a checkpoint, copy the old window and commit the prefix to that copy.
  static void addCommit(metal::CommandGraph &graph, const metal::MetalBuffer &window, const Edge0MtpRows &rows,
                        const metal::MetalBuffer &keys, const metal::MetalBuffer &values, uint32_t cut = 0);
  // Rebuilds the state at token length `length`, or seeds a speculative working ring without touching its source.
  static void addCopy(metal::CommandGraph &graph, const metal::MetalBuffer &source, const metal::MetalBuffer &destination,
                      uint32_t length);

  // One step per proposal (or step 0 alone at depth 0). Reads a full fp32 logits row through the vocabulary's
  // uint32 token IDs. The next step can read treeTokens[lane * SPLASH_TARGET_VERIFY_ROWS + step + 1].
  // Scratch: partialIds and partialValues hold SPLASH_EDGE0_MTP_SHARDS uint32 and float2 entries, respectively.
  static void addSelect(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers, uint32_t lane,
                        uint32_t anchor, uint32_t depth, uint32_t step, const metal::MetalBuffer &logits,
                        const metal::MetalBuffer &vocabIds, uint32_t vocabCount, StopTokens stopTokens,
                        const DraftCalibration &calibration = {});
};

} // namespace splash::ops
