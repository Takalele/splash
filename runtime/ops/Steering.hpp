// Modified for activation steering. See NOTICE.
#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/LaneRows.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

namespace splash::ops {

// Loaded unit-normalized BF16 direction vector for residual-stream ablation:
// h <- h - scale * (h . q) * q.
struct SteeringVector final {
  metal::MetalBuffer direction;
  uint32_t hidden = 0;
  // -1 applies across the middle third of layers [L/3, 2*L/3); >= 0 targets one layer.
  int32_t layer = -1;
  float scale = 1.0f;
  std::string sha256;
};

// Applies runtime activation steering (additive and/or orthogonal projection)
// in place on bf16 or fp32 rows, with bf16 directions (kernels/shared/steering.metal).
class Steering final {
public:
  // Loads raw BF16 (hidden * 2 bytes) or SPLS-headered BF16 (magic "SPLS", uint32 hidden,
  // int32 layer, bf16[hidden]) and normalizes to unit L2 norm on CPU before uploading.
  [[nodiscard]] static SteeringVector loadVector(metal::MetalBackend &backend,
                                                 const std::filesystem::path &path,
                                                 uint32_t expectedHidden,
                                                 float scale = 1.0f);
  [[nodiscard]] static bool shouldSteerLayer(const SteeringVector &vector,
                                             uint32_t layer,
                                             uint32_t totalLayers) noexcept;
  static void apply(metal::CommandGraph &graph, metal::MetalBuffer activations,
                    const SteeringVector &vector, uint32_t rows, bool fp32 = false);

  struct Direction {
    metal::MetalBuffer buffer;
    float proj, add;
  };
  struct Lane {
    metal::MetalBuffer layout;
    uint32_t index, streams;
  };
  // Fused mixer projections add the skip connection in their epilogue.
  // Supply zero there for selected lanes and put the skip back after steering.
  enum class Residual { Stage, Join, JoinLast };
  static void addMixerResidual(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                               metal::MetalBuffer layout, LayoutRows rows, uint32_t hidden, uint64_t active,
                               Residual action);

  // rows is the token cap when lane is present, otherwise the physical row count.
  static void addSequence(metal::CommandGraph &graph, metal::MetalBuffer activations,
                          std::span<const Direction> directions, uint32_t rows, uint32_t hidden,
                          bool fp32, std::optional<Lane> lane = std::nullopt);

  static void add(metal::CommandGraph &graph, metal::MetalBuffer activations,
                  metal::MetalBuffer direction, uint32_t rows, uint32_t hidden,
                  float projScale, float addScale, bool fp32 = false);

  static void addLane(metal::CommandGraph &graph, metal::MetalBuffer activations,
                      metal::MetalBuffer direction, metal::MetalBuffer laneRows,
                      uint32_t lane, uint32_t laneCap, uint32_t hidden,
                      float projScale, float addScale, uint32_t streams = 1,
                      bool fp32 = false);
};

// Optional env-gated hidden-state capture for Splash-native refusal vector
// extraction (zero dependency on mlx-lm or BF16 checkpoints).
// Enabled only when SPLASH_DUMP_HIDDEN_FILE is set; optional
// SPLASH_DUMP_HIDDEN_LAYER selects the layer (default -1 = totalLayers / 2).
class HiddenDump final {
public:
  [[nodiscard]] static bool enabled() noexcept;
  [[nodiscard]] static bool shouldCaptureLayer(uint32_t layer, uint32_t totalLayers) noexcept;
  static HiddenDump &instance();
  void setBackend(metal::MetalBackend &backend) noexcept;
  void record(metal::CommandGraph &graph, metal::MetalBuffer activations,
              uint32_t row, uint32_t hidden, bool fp32, uint32_t count = 1);
  void flush();

private:
  HiddenDump();
  std::string path_;
  int32_t layer_ = -1;
  metal::MetalBackend *backend_ = nullptr;
  metal::MetalBuffer buffer_{};
  uint32_t hidden_ = 0;
  uint32_t count_ = 0;
  bool pending_ = false;
};

} // namespace splash::ops
