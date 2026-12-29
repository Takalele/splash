#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneEdge0.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace splash::ane {
class Constants;
}

namespace splash::ops {

// One Sparse-MoE layer's mixer input projection and gated shared expert for Neural Engine prefill offloading.
// Every layer must expose the same mixer ANE slice width (typically attentionWidth: GDN-z on GDN layers, and the
// second half of attn-q on full-attention layers) and the same shared expert intermediate width.
struct AneMoeLayer final {
  const Projection *mixerInput = nullptr;
  uint32_t mixerAneOffset = 0;
  uint32_t mixerAneWidth = 0;
  const QuantizedSegment *sharedGate = nullptr;
  const QuantizedSegment *sharedUp = nullptr;
  const QuantizedSegment *sharedDown = nullptr;
  bool sharedLora = false;
  uint32_t edge0Latent = 0;
  // Optional [hidden, mixerAneWidth]. Unsupported output projections stay on the GPU independently.
  const Projection *mixerOutput = nullptr;
  const Edge0Weights *edge0 = nullptr;
};

// Offloads each Sparse-MoE layer's mixer gate slice (parallel to the GPU's remaining mixer projections) and gated
// shared expert (parallel to the GPU's routed experts) to the Neural Engine during prefill chunks.
// Any failure stops the split for the life of the process and the caller reruns on the GPU alone.
class AneMoe final {
public:
  // 7 row buckets x 2 procedures (mixer + shared) = 14 functions <= Apple9's 15-function program limit.
  static constexpr uint32_t kMinimumRows = 512;
  static constexpr uint32_t kProgramStep = 256;
  static constexpr uint32_t kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
  static_assert((kMaximumRows - kMinimumRows) % kProgramStep == 0 &&
                    2 * ((kMaximumRows - kMinimumRows) / kProgramStep + 1) <= 15,
                "mixer and shared procedures fit inside the 15-function ANE program limit");
  static constexpr uint32_t kMostInFlight = AneFfn::kMostInFlight;
  using Precision = AneFfn::Precision;

  AneMoe(metal::MetalBackend &backend, const Linear &linear, std::span<const AneMoeLayer> layers,
         std::function<bool()> interrupted, Precision precision = Precision::Int8, uint32_t gateColumns = 0);
  AneMoe(const AneMoe &) = delete;
  AneMoe &operator=(const AneMoe &) = delete;

  // Why the split does not take `layers`, or null when it does.
  [[nodiscard]] static const char *unsupported(std::span<const AneMoeLayer> layers);
  [[nodiscard]] static uint64_t plannedBytes(std::span<const AneMoeLayer> layers,
                                             Precision precision = Precision::Int8);
  [[nodiscard]] static uint64_t preparedBytes(std::span<const AneMoeLayer> layers);

  [[nodiscard]] uint64_t allocatedBytes() const noexcept;
  [[nodiscard]] Precision precision() const noexcept { return precision_; }
  [[nodiscard]] uint32_t minimumRows() const noexcept { return kMinimumRows; }
  [[nodiscard]] uint32_t mixerWidth() const noexcept { return shape_.mixerWidth; }
  [[nodiscard]] uint32_t sharedIntermediate() const noexcept { return shape_.sharedIntermediate; }
  [[nodiscard]] bool splits(uint32_t rows) const noexcept {
    return rows >= kMinimumRows && rows <= kMaximumRows && !handoff_.retired();
  }
  [[nodiscard]] const Projection &gpuMixer(uint32_t layer) const { return layers_.at(layer).gpuMixer; }
  [[nodiscard]] bool hasPendingJobs() const noexcept { return !jobs_.empty(); }
  [[nodiscard]] AneEdge0 *edge0() const noexcept { return edge0_.get(); }
  void addEdge0Projection(metal::CommandGraph &graph, uint32_t layer, bool up);
  [[nodiscard]] const metal::MetalBuffer &edgeScales(uint32_t layer) const;
  [[nodiscard]] bool canPrepare() const noexcept {
    return precision_ == Precision::Int8 && (!shape_.edge0Latent || edge0_);
  }
  [[nodiscard]] bool prepared() const noexcept { return bool(prepared_); }
  // Prepare a prefix for calibration, then extend it for use. Each command visits layers in model order;
  // chunks of one layer and the independent output projection jobs may interleave.
  void prepareLayers(std::span<const AneMoeLayer> layers, std::string_view identity, uint32_t count,
                     const std::function<bool()> &interrupted);
  void dropPrepared();
  // Gate, shared and Edge0 jobs retain their budget. Output jobs use a separate program's queue.
  [[nodiscard]] uint32_t remainingEvaluations() const noexcept {
    const auto queued = jobs_.size() - outputJobs_;
    return handoff_.retired() || queued >= kMostInFlight ? 0u : static_cast<uint32_t>(kMostInFlight - queued);
  }
  [[nodiscard]] bool takesOutputs() const noexcept { return bool(outputProgram_); }
  [[nodiscard]] bool canQueueOutput(uint32_t layer, uint32_t rows) const noexcept;
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  struct Served final {
    uint64_t commands = 0, evaluations = 0;
    double milliseconds = 0.0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }

  // Checks mixer gates, shared experts and eligible output projections against the GPU across layer layouts.
  // Throws ane::Refused (stopping the split) on failure or excessive error.
  [[nodiscard]] double verify(std::span<const AneMoeLayer> layers);

  // Command encoding lifecycle (mirrors AneFfn).
  ~AneMoe();
  bool begin();
  // Splits `layer`'s mixer input projection: launches ANE on the slice [mixerAneOffset, +mixerAneWidth), runs the
  // remaining segments on the GPU in parallel, waits for ANE, and writes the ANE slice into `output`.
  void addMixer(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized,
                const metal::MetalBuffer &output, uint32_t rows, const LinearScratch &linearScratch,
                PreparedInput prepared = {});
  // Up to two chunks of the same layer may be pending. Join in order before moving to the next layer.
  // Input and projected rows are plain bf16; add the optional bf16 residual before rounding.
  void addOutput(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &input, uint32_t rows);
  void joinOutput(metal::CommandGraph &graph, const metal::MetalBuffer &projected,
                  const metal::MetalBuffer &residual = {});
  // Launches `layer`'s shared expert on the ANE from `normalized`; runs concurrently with GPU routed experts.
  void addShared(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized, uint32_t rows);
  // Waits for the pending shared expert ANE evaluation and adds it weighted by `routingWeights` into `output`.
  void joinShared(metal::CommandGraph &graph, const metal::MetalBuffer &output,
                  const metal::MetalBuffer &routingWeights, uint32_t routesPerRow, uint32_t sharedSlot, uint32_t rows);
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  [[nodiscard]] bool finish();

  // Idle release / restore of the compiled ANE program (keeps surfaces allocated).
  [[nodiscard]] bool release();
  void restore() noexcept;

private:
  struct Shape final {
    uint32_t hidden = 0, mixerWidth = 0, sharedIntermediate = 0, layers = 0;
    std::vector<uint32_t> inputSegments, downSegments;
    uint32_t outputSegments = 0, edge0Latent = 0;
    uint64_t oqhScratchBytes = 0;
  };
  struct SourceSlice final {
    std::array<metal::MetalBuffer, 3> buffers;
    uint32_t rowOffset = 0, rows = 0, cols = 0;
    uint32_t groups = 0, format = 0;
    bool trellis = false;
    uint32_t trellisCode = 0, rotIn = 0, fullK = 0;
  };
  struct LayerData final {
    Projection gpuMixer;
    uint32_t mixerOutStride = 0;
    uint32_t mixerAneOffset = 0;
    SourceSlice mixer, sharedGate, sharedUp, sharedDown;
    std::optional<Projection> output{};
    float outputFactor = 1.0f;
  };
  struct WeightSet final {
    std::vector<ane::Surface> mixer, mixerGroupScale;
    ane::Surface mixerScale;
    std::vector<ane::Surface> gate, up, down;
    std::vector<ane::Surface> gateGroupScale, upGroupScale, downGroupScale;
    ane::Surface gateScale, upScale, downScale;
  };
  static constexpr uint32_t kOutputSlots = 2;
  static constexpr uint32_t kEdgeLane = kOutputSlots + 1;
  static_assert(ane::Handoff::kLanes > kEdgeLane);
  struct OutputSlot final {
    std::vector<ane::Surface> inputs;
    ane::Surface partial;
    metal::MetalBuffer scales;
    uint32_t rows = 0;
    uint64_t ready = 0, done = 0;
  };
  struct Memory final {
    metal::MetalBuffer signs, codes, status, oqhScratch;
    metal::MetalBuffer mixerRowScales, sharedRowScales;
    std::vector<ane::Surface> inputs;
    ane::Surface tokenScale, mixerPartial, sharedPartial;
    std::array<WeightSet, 2> sets;
    std::vector<ane::Surface> outputWeights;
    std::array<OutputSlot, kOutputSlots> outputs;
  };
  struct Input final {
    std::string name;
    std::array<const ane::Surface *, 2> surfaces;
    uint32_t rows = 0, width = 0;
  };
  struct Evaluation final {
    uint32_t rows = 0;
    std::array<ane::Program::Binding, 2> bindings;
  };
  struct Prepared;
  enum class Operation : uint8_t { Dynamic, Mixer, Shared, D, U };
  struct Job final {
    ane::Program *program;
    const ane::Program::Binding *binding;
    uint64_t ready = 0, done = 0;
    uint32_t lane = 0;
    uint32_t layer = 0;
    Operation operation = Operation::Dynamic;
    uint32_t rows = 0;
  };
  enum class SharedMatrix : uint8_t { Gate, Up, Down };

  [[nodiscard]] static Shape shapeOf(std::span<const AneMoeLayer> layers, uint32_t gateColumns = 0);
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(const Shape &shape, Precision precision, MakeBuffer &&buffer,
                                       MakeSurface &&surface);
  [[nodiscard]] static std::vector<Input> mixerInputs(const Shape &shape, const Memory &memory, Precision precision);
  [[nodiscard]] static std::vector<Input> sharedInputs(const Shape &shape, const Memory &memory, Precision precision);
  [[nodiscard]] static std::string mixerFunction(const Shape &shape, std::span<const Input> inputs,
                                                 const ane::Surface &output, uint32_t rows, Precision precision,
                                                 ane::Constants *constants = nullptr);
  [[nodiscard]] static std::string sharedFunction(const Shape &shape, std::span<const Input> inputs,
                                                  const ane::Surface &output, uint32_t rows, Precision precision,
                                                  ane::Constants *constants = nullptr);
  [[nodiscard]] static std::vector<uint8_t> rotation(uint32_t channels);
  [[nodiscard]] static ane::Program::Binding bind(const ane::Program &program, uint32_t proc,
                                                 std::span<const Input> inputs, const ane::Surface &output, uint32_t set);
  [[nodiscard]] uint32_t preparedCount() const noexcept;
  void requirePrepared(uint32_t layer);
  void queuePrepared();
  void drainPrepared(bool success);
  void restPrepared();

  [[nodiscard]] metal::MetalBuffer mixerScales(uint32_t layer) const;
  [[nodiscard]] metal::MetalBuffer sharedScales(uint32_t layer, SharedMatrix matrix) const;
  void addPackInputs(metal::CommandGraph &graph, const metal::MetalBuffer &normalized, uint32_t rows) const;
  void addStageMatrix(metal::CommandGraph &graph, const SourceSlice &src, const metal::MetalBuffer &rowScales,
                      std::span<const ane::Surface> outputs, std::span<const ane::Surface> groupScales,
                      const ane::Surface &scale, std::span<const uint32_t> segments) const;
  void stageMixer(metal::CommandGraph &graph, uint32_t layer, uint32_t set) const;
  void stageShared(metal::CommandGraph &graph, uint32_t layer, uint32_t set) const;
  void prepareOutputs(const std::function<bool()> &interrupted);
  [[nodiscard]] std::string outputFunction(uint32_t rows) const;
  void stageOutput(metal::CommandGraph &graph, uint32_t layer) const;
  [[nodiscard]] float outputFactor(uint32_t layer) const;
  [[nodiscard]] double verifyOutputs(const metal::MetalBuffer &input, const metal::MetalBuffer &reference,
                                     const std::array<metal::MetalBuffer, kOutputSlots> &outputs,
                                     const Linear &linear, const LinearScratch &scratch);
  [[nodiscard]] uint32_t bucketIndex(uint32_t rows) const;
  void queue(const Job &job);
  [[nodiscard]] std::optional<ane::Handoff::Ran> completed();
  void warnStopped();

  metal::MetalBackend &backend_;
  const Linear linear_;
  Precision precision_;
  Shape shape_;
  std::vector<LayerData> layers_;
  Memory memory_;
  std::unique_ptr<ane::Program> program_, outputProgram_;
  std::unique_ptr<AneEdge0> edge0_;
  std::vector<Evaluation> mixerEvals_, sharedEvals_, outputEvals_;
  std::vector<Job> jobs_;
  std::array<uint32_t, 2> mixerStagedLayer_{~0u, ~0u};
  std::array<uint32_t, 2> sharedStagedLayer_{~0u, ~0u};
  uint64_t pendingSharedDone_ = 0;
  uint32_t pendingSharedRows_ = 0;
  uint32_t outputStagedLayer_ = ~0u, outputJobs_ = 0, pendingOutputs_ = 0;
  uint32_t committedEvaluations_ = 0;
  Served served_;
  bool unfinished_ = false;
  bool released_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  std::shared_ptr<Prepared> prepared_;
  uint32_t lastPreparedLayer_ = 0;
  // Destroyed first: waits for in-flight ANE evaluations.
  ane::Handoff handoff_;
};

} // namespace splash::ops
