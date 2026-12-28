#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneFfn.hpp"
#include "ops/HybridText.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ops {

// One NemoChonk shared expert (ungated clamped squared-ReLU: w1 4096x3072, w2 3072x4096).
struct AneNemoShared final {
  const TextMatrix *up = nullptr;
  const TextMatrix *down = nullptr;
};

// One NemoChonk GDP mixer input projection (wqkv_gate 18432x3072); ANE runs rows [aneOffset, aneOffset + aneWidth).
struct AneNemoMixer final {
  const TextMatrix *input = nullptr;
  uint32_t aneOffset = 0;
  uint32_t aneWidth = 0;
};

// Offloads NemoChonk-Nano-95B's 32 GDP mixer slices (6144x3072) and 28 gated-less clamped-ReLU^2 shared experts
// (4096x3072 + 3072x4096) to the Apple Neural Engine during prefill chunks of 512..4096 rows (up to two overlapped
// 2048-row slices per evaluation). Supports oQh v2 Trellis checkpoints in both int8 and int4 ANE weight precision.
class AneNemoChonk final {
public:
  static constexpr uint32_t kMinimumRows = 512;
  static constexpr uint32_t kProgramStep = 256;
  static constexpr uint32_t kMaxSingleRows = SPLASH_PREFILL_TOKEN_BUDGET; // 2048
  static constexpr uint32_t kMaximumRows = 2 * kMaxSingleRows;            // 4096
  static constexpr uint32_t kSlots = 2;
  static constexpr uint32_t kMixerAneWidth = 6144;
  static constexpr uint32_t kMixerAneOffset = 12288;
  static constexpr uint32_t kMostInFlight = AneFfn::kMostInFlight;
  static_assert((kMaxSingleRows - kMinimumRows) % kProgramStep == 0 &&
                    2 * ((kMaxSingleRows - kMinimumRows) / kProgramStep + 1) <= 15,
                "mixer and shared procedures fit inside Apple9's 15-function ANE program limit");
  using Precision = AneFfn::Precision;

  AneNemoChonk(metal::MetalBackend &backend, std::span<const AneNemoMixer> mixers,
               std::span<const AneNemoShared> shared, std::function<bool()> interrupted,
               Precision precision = Precision::Int8);
  AneNemoChonk(const AneNemoChonk &) = delete;
  AneNemoChonk &operator=(const AneNemoChonk &) = delete;

  [[nodiscard]] static std::optional<std::string> unavailable();
  [[nodiscard]] static const char *unsupported(std::span<const AneNemoMixer> mixers,
                                               std::span<const AneNemoShared> shared);
  [[nodiscard]] static uint64_t plannedBytes(std::span<const AneNemoMixer> mixers,
                                             std::span<const AneNemoShared> shared,
                                             Precision precision = Precision::Int8);

  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] Precision precision() const noexcept { return precision_; }
  [[nodiscard]] uint32_t minimumRows() const noexcept { return kMinimumRows; }
  [[nodiscard]] uint32_t mixerWidth() const noexcept { return shape_.mixerWidth; }
  [[nodiscard]] uint32_t sharedIntermediate() const noexcept { return shape_.sharedIntermediate; }
  [[nodiscard]] bool splits(uint32_t rows) const noexcept {
    return rows >= kMinimumRows && rows <= kMaximumRows && !handoff_.retired();
  }
  [[nodiscard]] bool hasPendingJobs() const noexcept { return !jobs_.empty(); }
  [[nodiscard]] uint32_t remainingEvaluations() const noexcept {
    return handoff_.retired() || jobs_.size() >= kMostInFlight
               ? 0u
               : static_cast<uint32_t>(kMostInFlight - jobs_.size());
  }
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  struct Served final {
    uint64_t commands = 0, evaluations = 0;
    double milliseconds = 0.0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }

  // Verifies both a GDP mixer slice and a shared expert against GPU HybridText references at 512 and 2048 rows.
  [[nodiscard]] double verify(const HybridText &text, std::span<const AneNemoMixer> mixers,
                              std::span<const AneNemoShared> shared);

  bool begin();
  // Starts ANE computation for mixer `mixerIndex`'s slice [aneOffset, +aneWidth); GPU runs [0, aneOffset) in parallel.
  void launchMixer(metal::CommandGraph &graph, uint32_t mixerIndex, const metal::MetalBuffer &input, uint32_t rows);
  // Waits for the pending mixer slice(s) and writes them into `packedOutput` at [aneOffset, +aneWidth).
  void finishMixer(metal::CommandGraph &graph, const metal::MetalBuffer &packedOutput, uint32_t outStride);
  // Starts ANE computation for shared expert `sharedIndex` (overlapped with GPU routed latent experts).
  void addShared(metal::CommandGraph &graph, uint32_t sharedIndex, const metal::MetalBuffer &input, uint32_t rows);
  // Waits for the pending shared expert evaluation(s) and adds them into `output` (`text.update`).
  void joinShared(metal::CommandGraph &graph, const metal::MetalBuffer &output);

  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  [[nodiscard]] bool finish();

  [[nodiscard]] bool release();
  void restore() noexcept;

private:
  struct Shape final {
    uint32_t hidden = 0, mixerWidth = 0, sharedIntermediate = 0;
    uint32_t mixers = 0, shared = 0;
    std::vector<uint32_t> inputSegments, downSegments;
  };
  struct SourceMatrix final {
    metal::MetalBuffer words, signs, scales;
    uint32_t rowOffset = 0, rows = 0, cols = 0;
    uint32_t code = 0, rotIn = 0;
  };
  struct WeightSet final {
    std::vector<ane::Surface> mixer, mixerGroupScale;
    ane::Surface mixerScale;
    std::vector<ane::Surface> up, down;
    std::vector<ane::Surface> upGroupScale, downGroupScale;
    ane::Surface upScale, downScale;
  };
  struct Slot final {
    std::vector<ane::Surface> inputs;
    ane::Surface tokenScale, mixerPartial, sharedPartial;
  };
  struct Memory final {
    metal::MetalBuffer signs, codes, status, oqhScratch, onesScale;
    metal::MetalBuffer mixerRowScales, sharedRowScales;
    std::array<Slot, kSlots> slots;
    std::array<WeightSet, 2> sets;
  };
  struct Input final {
    std::string name;
    std::array<const ane::Surface *, 2> surfaces;
    uint32_t rows = 0, width = 0; // width == 0 means per-slot activation input
  };
  struct Evaluation final {
    uint32_t rows = 0;
    // [set][slot]
    std::array<std::array<ane::Program::Binding, kSlots>, 2> bindings;
  };
  struct Job final {
    bool shared = false;
    uint32_t evaluation = 0, set = 0, slot = 0;
    uint64_t ready = 0, done = 0;
  };
  struct PendingSlice final {
    uint32_t rowBegin = 0, rows = 0, slot = 0;
    uint64_t done = 0;
  };

  [[nodiscard]] static Shape shapeOf(std::span<const AneNemoMixer> mixers, std::span<const AneNemoShared> shared);
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(const Shape &shape, Precision precision, MakeBuffer &&buffer,
                                       MakeSurface &&surface);
  [[nodiscard]] static std::vector<Input> mixerInputs(const Shape &shape, const Memory &memory, Precision precision);
  [[nodiscard]] static std::vector<Input> sharedInputs(const Shape &shape, const Memory &memory, Precision precision);
  [[nodiscard]] static std::string mixerFunction(const Shape &shape, std::span<const Input> inputs,
                                                 const ane::Surface &output, uint32_t rows, Precision precision);
  [[nodiscard]] static std::string sharedFunction(const Shape &shape, std::span<const Input> inputs,
                                                  const ane::Surface &output, uint32_t rows, Precision precision);

  [[nodiscard]] metal::MetalBuffer mixerScales(uint32_t index) const;
  [[nodiscard]] metal::MetalBuffer sharedScales(uint32_t index, bool down) const;
  void addPackInputs(metal::CommandGraph &graph, const metal::MetalBuffer &input, uint32_t rowBegin, uint32_t rows,
                     uint32_t slot) const;
  void addStageMatrix(metal::CommandGraph &graph, const SourceMatrix &src, const metal::MetalBuffer &rowScales,
                      std::span<const ane::Surface> outputs, std::span<const ane::Surface> groupScales,
                      const ane::Surface &scale, std::span<const uint32_t> segs) const;
  void stageMixer(metal::CommandGraph &graph, uint32_t index, uint32_t set) const;
  void stageShared(metal::CommandGraph &graph, uint32_t index, uint32_t set) const;
  [[nodiscard]] uint32_t bucketIndex(uint32_t rows) const;
  void queue(const Job &job);
  [[nodiscard]] std::optional<ane::Handoff::Ran> completed();
  void warnStopped();

  metal::MetalBackend &backend_;
  Precision precision_;
  Shape shape_;
  uint32_t mixerAneOffset_ = 0;
  std::vector<SourceMatrix> mixers_;
  std::vector<std::pair<SourceMatrix, SourceMatrix>> shared_;
  Memory memory_;
  std::unique_ptr<ane::Program> program_;
  std::vector<Evaluation> mixerEvals_, sharedEvals_;
  std::vector<Job> jobs_;
  std::array<uint32_t, 2> mixerStagedLayer_{~0u, ~0u};
  std::array<uint32_t, 2> sharedStagedLayer_{~0u, ~0u};
  std::vector<PendingSlice> pendingMixer_, pendingShared_;
  uint32_t committedEvaluations_ = 0;
  Served served_;
  bool unfinished_ = false;
  bool released_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  ane::Handoff handoff_;
};

} // namespace splash::ops
