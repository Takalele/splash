#pragma once

#include "metal/abi/PaddleText.h"
#include "ops/DenseLinear.hpp"
#include "ops/PaddleTensor.hpp"
#include "ops/Vision.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace splash::ops {

// BF16 rows of 1024, replacing input embeddings starting at `first` within this call.
struct PaddleOverlay final {
  uint32_t first;
  uint32_t rows;
  metal::MetalBuffer embeddings;
};

struct PaddleDecodeRow final {
  uint32_t lane;
  uint32_t position;
};

// Each lane holds its own prefix [0, position) on entry. Encoding at zero starts a new sequence in that lane.
class PaddleText final {
  static constexpr uint32_t kLayers = 18;

public:
  static constexpr uint32_t kvTokenBytes = kLayers * PADDLE_TEXT_KV_WIDTH * sizeof(uint16_t);
  [[nodiscard]] static uint64_t workspaceBytes(uint32_t context, uint32_t lanes);

  PaddleText(metal::MetalBackend &backend, const PaddleTensor &tensor, uint32_t context, uint32_t lanes);
  PaddleText(const PaddleText &) = delete;
  PaddleText &operator=(const PaddleText &) = delete;

  // inputs: uint32 [rows][token, time, height, width]. An empty logits buffer requests KV only; otherwise it
  // receives the last row's FP32 scores. Embedding ranges are disjoint, in prompt order.
  void encode(metal::CommandGraph &graph, const metal::MetalBuffer &inputs, std::span<const PaddleOverlay> images,
              uint32_t rows, uint32_t position, const metal::MetalBuffer &logits, uint32_t lane) const;

  // One token per distinct lane. Both the input tuples and FP32 logits [rows][vocab] follow the supplied order.
  void decode(metal::CommandGraph &graph, const metal::MetalBuffer &inputs, std::span<const PaddleDecodeRow> rows,
              const metal::MetalBuffer &logits) const;

private:
  void layers(metal::CommandGraph &graph, uint32_t count, PaddleTextAttention layout,
              const metal::MetalBuffer &logits) const;
  struct Layer final {
    metal::MetalBuffer inputNorm, postNorm, kv;
    DenseWeights qkv, output, gate, up, down;
  };
  uint32_t context_, lanes_;
  DenseLinear dense_;
  ScratchArena scratch_;
  PaddleTextFrequencies frequencies_;
  metal::MetalBuffer embeddings_, norm_, head_;
  std::array<Layer, kLayers> layers_;
};

} // namespace splash::ops
