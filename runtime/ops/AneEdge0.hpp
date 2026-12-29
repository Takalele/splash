#pragma once

#include "ane/Program.hpp"
#include "metal/abi/AneEdge0.h"
#include "ops/Edge0.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace splash::ane {
class Constants;
}

namespace splash::ops {

// One evaluation for all eight groups. D and U share their surfaces; the caller orders evaluations with
// the other ANE jobs. U input slots can be filled as each chunk consumes its slice of D's output.
class AneEdge0 final {
public:
  static constexpr uint32_t kRows = ANE_EDGE0_ROWS;
  AneEdge0(metal::MetalBackend &backend, uint32_t latent, ane::Program::Limits limits);
  [[nodiscard]] static uint64_t plannedBytes(uint32_t latent);
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] ane::Program &program() noexcept { return program_; }
  [[nodiscard]] const ane::Program::Binding &binding(bool up) const noexcept { return bindings_[up]; }
  // Consumes the non-finite flag once all work in the command has completed.
  [[nodiscard]] bool finite() noexcept;

  // Setup uses the dynamic weight scratch. Scatters take one layer's unpadded row scales: D then U.
  void appendPrepared(std::string &functions, ane::Constants &constants, metal::MetalBackend &backend,
                      const Edge0Weights &weights, std::vector<float> &scales) const;
  [[nodiscard]] ane::Program::Binding bindPrepared(const ane::Program &program, bool up) const;

  void packD(metal::CommandGraph &graph, const Edge0Weights &weights, const metal::MetalBuffer &input,
             uint32_t first, bool prepared = false) const;
  void scatterD(metal::CommandGraph &graph, const Edge0Weights &weights, const metal::MetalBuffer &latentOut,
                uint32_t chunk, const metal::MetalBuffer &scales = {}) const;
  // Must follow the last scatterD, which still reads D's weight scales.
  void packUWeights(metal::CommandGraph &graph, const Edge0Weights &weights) const;
  void packU(metal::CommandGraph &graph, const metal::MetalBuffer &chunkData, const metal::MetalBuffer &down,
             uint32_t chunk) const;
  void scatterU(metal::CommandGraph &graph, const metal::MetalBuffer &output, uint32_t first,
                const metal::MetalBuffer &scales = {}) const;

private:
  struct Memory final {
    ane::Surface weights, input, output;
    metal::MetalBuffer weightScales, inputScales, slots, status;
  };
  template <class Buffer, class Surface>
  static Memory allocate(uint32_t latent, Buffer &&buffer, Surface &&surface);
  [[nodiscard]] std::string function(bool up, ane::Constants *constants = nullptr) const;
  [[nodiscard]] ane::Program::Binding bind(bool up) const;
  void packWeights(metal::CommandGraph &graph, const Edge0Weights &weights, bool up) const;

  uint32_t latent_;
  uint64_t allocatedBytes_ = 0;
  Memory memory_;
  ane::Program program_;
  std::array<ane::Program::Binding, 2> bindings_;
};

} // namespace splash::ops
