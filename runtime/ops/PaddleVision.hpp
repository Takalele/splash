#pragma once

#include "ops/PaddleTensor.hpp"
#include "ops/Vision.hpp"

#include <cstdint>
#include <vector>

namespace splash::ops {

class PaddleVision final {
public:
  [[nodiscard]] static uint64_t workspaceBytes(uint32_t maxPatches);
  PaddleVision(metal::MetalBackend &backend, const PaddleTensor &tensor, uint32_t maxPatches);

  // One interleaved uint8 RGB raster, 14 pixels per patch, to 1024 bf16 values per 2 x 2 patch group in row order.
  // The embedding output may reuse the input buffer.
  void encode(metal::CommandGraph &graph, ImageGrid grid, const metal::MetalBuffer &pixels,
              const metal::MetalBuffer &embeddings) const;

private:
  enum class Scratch : uint32_t { Hidden, RopeCos, RopeSin, Rows, Wide, Keys, Values, Count };
  [[nodiscard]] const metal::MetalBuffer &scratch(Scratch tensor) const noexcept {
    return arena_[static_cast<uint32_t>(tensor)];
  }

  uint32_t maxPatches_;
  DenseLinear dense_;
  DenseAttention attention_;
  ScratchArena arena_;
  DenseWeights patch_;
  metal::MetalBuffer positions_;
  std::vector<VisionBlock> blocks_;
  LayerNormWeights postNorm_, projectorNorm_;
  DenseWeights projectorUp_, projectorDown_;
};

} // namespace splash::ops
