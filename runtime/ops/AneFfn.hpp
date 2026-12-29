#pragma once

#include "ane/Handoff.hpp"
#include "ane/Program.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/AneFfnCalibration.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ane {
class Constants;
}

namespace splash::ops {

namespace ane_ffn {
class Measurement;
} // namespace ane_ffn

// A prefill command's dense FFN split by intermediate channel between the GPU and the Neural Engine. Any failure of
// the ANE's work stops the split for the life of the process, and the caller reruns the command on the GPU alone.
class AneFfn final {
public:
  // The program has a function every kProgramStep rows; a step runs on the smallest that holds it.
  static constexpr uint32_t kProgramStep = 128, kMinimumRows = 512, kMaximumRows = SPLASH_PREFILL_TOKEN_BUDGET;
  static_assert(kMaximumRows >= kMinimumRows && (kMaximumRows - kMinimumRows) % kProgramStep == 0,
                "the functions cover the chunks the split takes");
  // The least rows of a command run in two steps, so that each half fills the least function.
  static constexpr uint32_t kTwoStepRows = 2 * kMinimumRows;
  static_assert(kTwoStepRows <= kMaximumRows && (kTwoStepRows - kMinimumRows) / kProgramStep +
                                                        (kMaximumRows / 2 - kMinimumRows) / kProgramStep + 2 <=
                                                    15,
                "a program of both kinds holds at most the 15 functions Apple9 compiles");
  // The GPU part's down projection views leading inputs, which only the prefill residual tiles run.
  static_assert(kMinimumRows > kMaximumStagedRows, "the split's chunks run the prefill residual tiles");

  // A command runs as one step, or as two pipelined halves of its rows.
  enum class Steps : uint8_t { One, Two };
  // A post norm is nonlinear in the whole output, so it runs once join() has added the ANE's part.
  enum class End : uint8_t { Residual, PostNorm };
  // Weight storage on the Neural Engine: Int8 (W8A8) or packed Int4 (group_size = 32, ~44% smaller weight surfaces).
  enum class Precision : uint8_t { Int8, Int4 };
  [[nodiscard]] static constexpr const char *precisionName(Precision p) noexcept {
    return p == Precision::Int4 ? "int4" : "int8";
  }
  // The queue depth of the ANE's client: a command of more evaluations stalls on it and fails.
  static constexpr uint32_t kMostInFlight = 127;
  // A command's last layer runs on the GPU alone.
  [[nodiscard]] static constexpr bool fits(uint32_t layers, Steps steps) noexcept {
    return layers && uint64_t{layers - 1} * (steps == Steps::Two ? 2 : 1) <= kMostInFlight;
  }
  // The ANE's units for each kind of command; 0 for a kind the split takes none of.
  struct Shares final {
    uint32_t oneStep = 0, twoSteps = 0;
    [[nodiscard]] uint32_t most() const noexcept { return oneStep > twoSteps ? oneStep : twoSteps; }
    [[nodiscard]] uint32_t steps() const noexcept { return twoSteps ? 2 : 1; }
    [[nodiscard]] uint32_t stepRows() const noexcept { return twoSteps ? kMaximumRows / 2 : kMaximumRows; }
  };
  // The least rows of a command taken in one step, and in two; 0 for a kind the split takes none of.
  struct Rows final {
    uint32_t oneStep = 0, twoSteps = 0;
  };

  // Compiles and loads until `interrupted` (ane::Interrupted). `blocks` overrides whether gate and up run in blocks.
  AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
         Shares shares, Rows rows, std::function<bool()> interrupted, std::optional<bool> blocks = std::nullopt,
         End end = End::Residual, Precision precision = Precision::Int8);
  ~AneFfn();
  AneFfn(const AneFfn &) = delete;
  AneFfn &operator=(const AneFfn &) = delete;

  // Why the split does not take `layers`, or null when it does.
  [[nodiscard]] static const char *unsupported(std::span<const SwiGluProjections> layers);
  // A simdgroup per run of whole input blocks of a row; 0 for a hidden size the split does not take.
  [[nodiscard]] static uint32_t rotateThreads(uint32_t hidden) noexcept;
  // The ANE takes from one to all but one of these units.
  [[nodiscard]] static uint32_t units(std::span<const SwiGluProjections> layers);
  // Some Neural Engine compilers refuse a dimension past 16,384; the channels are the only one the share sets.
  static constexpr uint32_t kMostAneChannels = 16384;
  // The most of `units` the ANE takes within kMostAneChannels, all but one at most.
  [[nodiscard]] static uint32_t limitedUnits(uint32_t units) noexcept;
  [[nodiscard]] static uint64_t plannedBytes(std::span<const SwiGluProjections> layers, Shares shares,
                                             End end = End::Residual, Precision precision = Precision::Int8);
  // Extra space over plannedBytes() for the resident window and compilation of INT8 layer programs.
  [[nodiscard]] static uint64_t preparedBytes(std::span<const SwiGluProjections> layers, Shares shares);
  // The functions' rows, ascending, by kind of command; splits of the same shares run the same program.
  [[nodiscard]] static std::array<std::vector<uint32_t>, 2> programRows(Shares shares);
  // Tells calibrations apart by the layers' shapes and formats, by the Int8Activations of `linear`, and by `precision`.
  [[nodiscard]] static std::string calibrationKey(std::span<const SwiGluProjections> layers, const Linear &linear,
                                                  Precision precision = Precision::Int8);

  // The fraction of intermediate channels the ANE takes; 0 for a kind the split takes none of.
  [[nodiscard]] double share(Steps steps) const noexcept;
  [[nodiscard]] Precision precision() const noexcept { return precision_; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  [[nodiscard]] uint32_t minimumRows() const noexcept;
  [[nodiscard]] const Rows &rows() const noexcept { return rows_; }
  [[nodiscard]] const ane_ffn::Breaker &breaker() const noexcept { return breaker_; }
  // Throws std::invalid_argument for rows its shares and functions do not hold.
  void setRows(Rows rows);
  // Until this is called, losing to the GPU alone neither pauses nor stops the split.
  void setBreaker(ane_ffn::Breaker breaker, AwakeClock::duration pause = ane_ffn::Pause::kLength) noexcept {
    breaker_ = std::move(breaker);
    pause_ = ane_ffn::Pause(pause);
  }

  // Prepare a prefix for verification, then extend it before serving. Only prepared layers may be added until
  // dropPrepared() switches back to the dynamic program. No command may be in flight during a change.
  [[nodiscard]] bool prepared() const noexcept { return preparedCount_ != 0; }
  void prepareLayers(std::string_view identity, uint32_t count, const std::function<bool()> &interrupted);
  void dropPrepared();

  // Over the commands finish() found split; the milliseconds are the Neural Engine's.
  struct Served final {
    uint64_t commands = 0, evaluations = 0;
    double milliseconds = 0.0;
  };
  [[nodiscard]] const Served &served() const noexcept { return served_; }

  // The functions' largest error, and the milliseconds they took the Neural Engine.
  struct Verified final {
    double error = 0.0, milliseconds = 0.0;
    // Only with timingRuns: median wall milliseconds per FFN layer at kMaximumRows, including both pipelined steps.
    double gpuMilliseconds = 0.0, splitMilliseconds = 0.0;
  };
  // Checks every function on the first two layers against the GPU alone, overwriting `ffn` and `hidden`.
  // Optionally times a full chunk on the first four, without mixer or post norm. Both stop at the available prefix.
  // Throws ane::Refused, which stops the split, if an error passes its bound or the ANE's work fails.
  [[nodiscard]] Verified verify(std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                                const std::array<metal::MetalBuffer, 2> &hidden, uint32_t timingRuns = 0);

  // False while the split pauses and once it stopped.
  [[nodiscard]] bool splits(uint32_t rows) const;
  [[nodiscard]] Steps steps(uint32_t rows) const noexcept;
  [[nodiscard]] uint32_t firstStepRows(uint32_t rows) const;
  [[nodiscard]] bool retired() const { return handoff_.retired(); }
  [[nodiscard]] std::string reason() const { return handoff_.reason(); }

  // False once the split stopped.
  bool begin(Steps steps);
  // Each step adds its layers in order from layer 0, the steps of a layer in turn, and joins each before its next.
  // output = residual + FFN, or with `postNorm` residual += postNorm(FFN) in place.
  void add(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
           metal::MetalBuffer output, uint32_t rows, const PostNorm *postNorm = nullptr);
  // Joins a step of the command, if not joined: waits for its ANE evaluation and adds its part to the output.
  void join(metal::CommandGraph &graph, uint32_t step = 0);
  // Submits the command, then starts its evaluations; a submission that throws stops the split.
  [[nodiscard]] metal::CommandTicket commit(const metal::CommandGraph &graph, metal::CommandCompletion completion);
  // After the command committed last completed: false if its ANE work failed, so that its outputs are unusable.
  [[nodiscard]] bool finish(const metal::CommandTiming &timing = {});

  // Between commands: unloads the program, not the split's memory. True once unloaded; a failure stops the split.
  [[nodiscard]] bool release();
  // Loads the program release() unloaded; one that does not load stops the split.
  void restore() noexcept;

private:
  friend class ane_ffn::Measurement;

  // Channels, and the segments of the hidden inputs and of down's inputs the ANE takes.
  struct Shape final {
    uint32_t hidden = 0, intermediate = 0, layers = 0, gpu = 0, ane = 0;
    std::vector<uint32_t> inputSegments, downSegments;
  };
  // The ANE's int8 (or packed int4 + group-scale) weight rows by input segment, and their per-row scales.
  struct Weights final {
    std::vector<ane::Surface> gate, up, down;
    std::vector<ane::Surface> gateGroupScale, upGroupScale, downGroupScale;
    ane::Surface gateScale, upScale, downScale;
  };
  struct StepSurfaces final {
    std::vector<ane::Surface> inputs;
    ane::Surface tokenScale, partial;
  };
  // A join that reads a value that is not finite sets `status`. The GPU's part adds to `zeros` where a post norm
  // follows. Each step has surfaces of its own, as its evaluation overlaps the other's join. `oqhScratch` is allocated
  // only when any projection uses oQh v2 Trellis weights.
  struct Memory final {
    metal::MetalBuffer signs, codes, status, zeros, oqhScratch;
    std::vector<StepSurfaces> steps;
    std::array<Weights, 2> sets;
  };
  // An image tensor's plane0, plane1 and meta (GGUF) or tiles, signs and scales (oQh v2 Trellis).
  struct Planes final {
    // Throws unless the planes hold all of the projection's weights.
    explicit Planes(const Projection &projection);
    std::array<metal::MetalBuffer, 3> buffers;
    uint32_t groups = 0, format = 0;
    bool trellis = false;
    uint32_t trellisCode = 0, rotIn = 0, fullK = 0;
  };
  // In the order of a layer's planes.
  enum class Matrix : uint8_t { Gate, Up, Down };
  // Views of gate's and up's leading rows and of down's leading inputs.
  struct GpuPart final {
    Projection gate, up, down;
  };
  // What the functions read of the surface each step binds, of a width of 0 and the chunk's rows, or each weight set.
  struct Input final {
    std::string name;
    std::array<const ane::Surface *, 2> surfaces;
    uint32_t rows = 0, width = 0;
  };
  // The GPU's work alone, or with the ANE's evaluation between its packing and its join.
  enum class Parts : uint8_t { Gpu, Both };
  // By weight set and step.
  struct Evaluation final {
    uint32_t rows = 0;
    std::array<std::vector<ane::Program::Binding>, 2> bindings;
  };
  // Starts once the event reaches `ready`, and raises it to `done`.
  struct Job final {
    uint32_t evaluation, layer, step;
    uint64_t ready, done;
  };
  // `done` is none for the GPU's part alone; `residual` is the post norm's, where there is one.
  struct Join final {
    metal::MetalBuffer output;
    uint32_t rows = 0;
    uint64_t done = 0;
    metal::MetalBuffer residual{};
    std::optional<NormWeights> postNorm{};
  };

  // What one kind of command uses, its functions ascending by rows.
  struct Share final {
    Shape shape;
    std::vector<GpuPart> layers;
    metal::MetalBuffer rowScales;
    std::vector<Evaluation> evaluations;
  };

  // Takes commands of any function's rows until setRows().
  AneFfn(metal::MetalBackend &backend, const Linear &linear, std::span<const SwiGluProjections> layers,
         Shares shares, std::function<bool()> interrupted, const std::array<std::vector<uint32_t>, 2> &functionRows,
         std::optional<bool> blocks = std::nullopt, End end = End::Residual, Precision precision = Precision::Int8);
  [[nodiscard]] static Shape shapeOf(std::span<const SwiGluProjections> layers, uint32_t aneUnits);
  // plannedBytes() counts these allocations, and the constructor makes them.
  template <class MakeBuffer, class MakeSurface>
  [[nodiscard]] static Memory allocate(const Shape &shape, End end, uint32_t steps, uint32_t stepRows, bool hasTrellis,
                                       Precision precision, MakeBuffer &&buffer, MakeSurface &&surface);
  [[nodiscard]] static uint64_t rowScaleBytes(const Shape &shape);
  [[nodiscard]] static std::vector<Input> programInputs(const Shape &shape, const Memory &memory, Precision precision);
  [[nodiscard]] static std::vector<uint8_t> rotation(uint32_t channels);
  [[nodiscard]] static std::string functionName(uint32_t channels, uint32_t rows);
  [[nodiscard]] static std::string function(const Shape &shape, std::span<const Input> inputs,
                                            const ane::Surface &output, uint32_t rows, bool blocks,
                                            Precision precision, ane::Constants *constants = nullptr);
  [[nodiscard]] ane::Program::Binding bind(const ane::Program &program, uint32_t procedure,
                                           std::span<const Input> inputs, uint32_t step, uint32_t set) const;
  [[nodiscard]] const Share &share() const;
  // The same values each time, of a normalized row's magnitude.
  static void fillNormalized(const metal::MetalBuffer &normalized);
  Join &encode(metal::CommandGraph &graph, uint32_t layer, const PrefillFfnBuffers &ffn, metal::MetalBuffer residual,
               metal::MetalBuffer output, uint32_t rows, Parts parts);
  void addPack(metal::CommandGraph &graph, const metal::MetalBuffer &normalized, uint32_t rows, uint32_t step) const;
  void addWeights(metal::CommandGraph &graph, const Share &current, uint32_t layer, uint32_t set) const;
  [[nodiscard]] metal::MetalBuffer rowScales(const Share &share, uint32_t layer, Matrix matrix) const;
  void queue(const Job &job);
  struct Prepared;
  void queuePrepared(std::vector<Job> jobs);
  void drainPrepared(bool success);
  void restPrepared();
  void timeFullChunk(Verified &verified, std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                     const std::array<metal::MetalBuffer, 2> &hidden, uint32_t runs);
  // finish() without its log line and judgment; none if the command failed, which stops the split.
  [[nodiscard]] std::optional<ane::Handoff::Ran> completed();
  void warnStopped();

  metal::MetalBackend &backend_;
  const Linear linear_;
  End end_;
  Precision precision_;
  bool hasTrellis_ = false;
  bool blocks_;
  // Of the most units of the shares.
  Shape shape_;
  uint32_t stepRows_;
  Rows rows_;
  std::vector<std::array<Planes, 3>> planes_;
  Memory memory_;
  std::unique_ptr<ane::Program> program_;
  // None for a kind the split takes none of.
  std::array<std::optional<Share>, 2> shares_;
  std::shared_ptr<Prepared> prepared_;
  uint32_t preparedCount_ = 0;
  Steps steps_ = Steps::One;
  // Of the command being encoded; `pending_` holds each step's add until join() encodes it.
  std::vector<Job> jobs_;
  uint32_t layersAdded_ = 0, layersStaged_ = 0;
  std::array<std::optional<Join>, ane::Handoff::kLanes> pending_;
  // Of the command committed last; the rows are its evaluations' function rows over a layer.
  uint32_t committedLayers_ = 0, committedEvaluations_ = 0, committedRows_ = 0;
  ane_ffn::Breaker breaker_;
  ane_ffn::Pause pause_;
  Served served_;
  // A command committed jobs that finish() has not judged.
  bool unfinished_ = false;
  // From a release() that unloaded the program until restore().
  bool released_ = false;
  bool warned_ = false;
  uint64_t allocatedBytes_ = 0;
  // Destroyed first: it waits for the evaluations the ANE has not reported.
  ane::Handoff handoff_;
};

} // namespace splash::ops
