#include "model/PaddleDecoder.hpp"

#include "AwakeClock.hpp"
#include "model/PaddleWeights.hpp"
#include "model/Thinking.hpp"
#include "ops/PaddleText.hpp"
#include "ops/PaddleVision.hpp"
#include "ops/Sampling.hpp"

#include <cstring>
#include <unordered_map>

namespace splash::model {
namespace {

constexpr uint32_t kRows = 512;
constexpr uint64_t kEmbeddingBytes = PADDLE_TEXT_HIDDEN * ops::kBf16Bytes;
constexpr uint64_t kPixelBytes = 4 * ops::kImageChannels * PaddleDecoder::imagePatchPixels * PaddleDecoder::imagePatchPixels;
constexpr uint32_t kVocabulary = PaddleDecoder::vocabulary;
constexpr uint32_t kMaskWords = maskWordsPerToken(kVocabulary);
static_assert(kVocabulary == PADDLE_TEXT_VOCAB && kEmbeddingBytes <= kPixelBytes);
static_assert(sizeof(PaddlePositions::Row) == 4 * sizeof(uint32_t));

// A single row of the runtime's ordinary sampling kernels, including their penalty and grammar buffers.
enum Buffer : uint32_t {
  Inputs, Logits, Penalties, Mask, Selected, Masses, VocabularyRows, MaxValues, MaxIndices, Tree, Lane, Cutoff, Count
};

std::array<uint64_t, Count> layout() {
  const auto sampling = ops::Sampling::workspace(1);
  return {kRows * sizeof(PaddlePositions::Row), kVocabulary * sizeof(float), kVocabulary * sizeof(uint32_t),
          kMaskWords * sizeof(uint32_t), sizeof(uint32_t), sampling.partialMassesBytes, sampling.vocabularyRowsBytes,
          sampling.argmaxValuesBytes, sampling.argmaxIndicesBytes, sizeof(ops::TreeRow), sizeof(ops::LaneRows),
          SPLASH_TARGET_VERIFY_ROWS * sizeof(uint32_t)};
}

// The engine drops the RGB data on admission. Keep room for every image the prompt can hold, not just the
// largest one. The first dispatch consumes RGB; the final projection reuses its space for the smaller BF16 rows.
uint64_t imageBytes(uint32_t context) {
  return ops::ScratchArena::bytes(std::array{context * kPixelBytes});
}

ops::PaddleTensor tensors(const PaddleWeights &weights) {
  return [&weights](std::string_view name, std::initializer_list<uint32_t> shape) { return weights.tensor(name, shape); };
}

struct Sequence final {
  explicit Sequence(const ModelRequest &request)
      : id(request.id), sampling(request.sampling), flags(request.flags), constraint(request.constraint),
        thinking(startThinking(request.thinkingBudget, flags, request.prompt)),
        scoreTokens(request.scoreTokens.begin(), request.scoreTokens.end()) {
    if (thinking && (flags & RequestThinkingHeader)) {
      const auto tail = request.prompt.last(std::min(request.prompt.size(), thinking->budget.start.size()));
      header.assign(tail.begin(), tail.end());
    }
  }

  ops::SamplingPenalties penalties() const {
    return {sampling.repetitionPenalty, sampling.presencePenalty, sampling.frequencyPenalty};
  }

  void accept(uint32_t token) {
    ++generated;
    if (!thinking) return;
    commitThinking(thinking, flags, constraint, header, {}, {&token, 1});
    if (thinking && (flags & RequestThinkingHeader)) {
      if (header.size() == thinking->budget.start.size()) header.erase(header.begin());
      header.push_back(token);
    }
  }

  uint64_t id;
  SamplingParameters sampling;
  uint32_t flags;
  ConstraintMode constraint;
  std::optional<Thinking> thinking;
  std::vector<uint32_t> header, scoreTokens;
  uint32_t generated = 0, limit = 0;
  // Selected but not committed. It survives suspension, so replay neither samples nor asks for its mask twice.
  std::optional<uint32_t> pending;
  std::vector<uint32_t> suspendedMask;
};

class Step final : public ModelBatchTicket {
public:
  Step(uint64_t id, WorkKind kind, ModelTelemetry &metrics) : kind_(kind), metrics_(metrics) {
    result().requestId = id;
  }

  ModelStepResult &result() { return results_.front(); }
  bool ready() const noexcept override { return !command || command->ready(); }
  std::vector<ModelStepResult> wait() override {
    const double gpu = command ? command->wait().gpuSeconds : 0;
    if (finish) finish(result());
    timing.wallMilliseconds = awakeMilliseconds() - started_;
    if (kind_ == WorkKind::Prefill) {
      metrics_.targetPrefillRows += result().consumedPromptTokens;
      metrics_.totalPrefillGpuSeconds += metrics_.lastPrefillGpuSeconds = gpu;
      metrics_.totalPrefillWallSeconds += metrics_.lastPrefillWallSeconds = timing.wallMilliseconds / 1000;
    } else if (command) {
      metrics_.totalDecodeGpuSeconds += metrics_.lastDecodeGpuSeconds = gpu;
      metrics_.totalDecodeWallSeconds += metrics_.lastDecodeWallSeconds = timing.wallMilliseconds / 1000;
    }
    return std::move(results_);
  }
  CommandSample sample() const noexcept override { return timing; }

  CommandSample timing;
  std::optional<metal::CommandTicket> command;
  std::function<void(ModelStepResult &)> finish;

private:
  WorkKind kind_;
  ModelTelemetry &metrics_;
  double started_ = awakeMilliseconds();
  std::vector<ModelStepResult> results_{1};
};

} // namespace

struct PaddleDecoder::Impl final {
  Impl(metal::MetalBackend &backend, const std::filesystem::path &root, uint32_t context, uint32_t maxPatches)
      : backend(backend), weights(backend, root / "target"), text(backend, tensors(weights), context),
        scratch(backend, layout()),
        buffers{.logits = scratch[Logits], .partialMasses = scratch[Masses], .vocabularyRows = scratch[VocabularyRows],
                .constraintMasks = scratch[Mask], .outputTokens = scratch[Selected], .argmaxValues = scratch[MaxValues],
                .argmaxIndices = scratch[MaxIndices], .inputTokens = scratch[Inputs], .treeRows = scratch[Tree],
                .laneRows = scratch[Lane], .cutoffTokens = scratch[Cutoff]} {
    if (maxPatches) {
      vision.emplace(backend, tensors(weights), maxPatches);
      pixels = backend.allocateBuffer(imageBytes(context), metal::BufferStorage::Shared, "paddle-images");
      metrics.visionArenaBytes = ops::PaddleVision::workspaceBytes(maxPatches) + pixels.allocatedBytes();
    }
  }

  Sequence &resident(uint64_t id) const {
    if (!active || active->id != id) throw std::logic_error("unknown PaddleOCR lane");
    return *active;
  }

  std::span<uint32_t> penaltyWords() const {
    return {static_cast<uint32_t *>(scratch[Penalties].contents()), kVocabulary};
  }

  StateAdmission activate(Sequence &sequence, const ModelRequest &request) {
    if (request.restoredTokens) throw std::logic_error("PaddleOCR requires replay from token zero");
    sequence.limit = request.maxNewTokens;
    prefill = static_cast<uint32_t>(request.prompt.size());
    positions = {};
    images.assign(request.images.begin(), request.images.end());
    encoded = 0;
    if (!images.empty()) {
      if (!vision || imageSpansValidationError(images, prefill, imagePatchPixels, 0, imageRowSeparators))
        return {.lane = {}, .failure = StateFailure::VisionUnreadable};
      auto remaining = request.imagePixels;
      for (const ImageSpan &span : images) {
        const uint64_t bytes = span.pixelBytes(imagePatchPixels);
        if (span.pixelsOmitted || bytes > remaining.size())
          return {.lane = {}, .failure = StateFailure::VisionUnreadable};
        std::memcpy(static_cast<uint8_t *>(pixels.contents()) + span.offset * kPixelBytes, remaining.data(), bytes);
        remaining = remaining.subspan(bytes);
      }
    }
    if (sequence.penalties().active())
      ops::Sampling::rebuildPenaltyWords(penaltyWords(), request.prompt, sequence.generated, {},
                                         sequence.sampling.repetitionPenalty != 1);
    masked = !sequence.suspendedMask.empty();
    if (masked) {
      std::memcpy(scratch[Mask].contents(), sequence.suspendedMask.data(), scratch[Mask].sizeBytes());
      sequence.suspendedMask.clear();
    }
    active = &sequence;
    return {.lane = 0};
  }

  // An unconstrained row selects in the same graph as its head. With a grammar, that row waits in Logits until
  // ApplyInitialMask. Neither selection commits the token: its next regular decode owns the KV write.
  void select(metal::CommandGraph &graph, Step &step, Sequence &sequence) {
    const auto &p = sequence.sampling;
    ops::SamplingPolicy policy{.topK = p.topK,
                               .temperature = p.temperature,
                               .topP = p.topP,
                               .constrained = sequence.constraint == ConstraintMode::TokenMask,
                               .excludesStopTokens = (sequence.flags & RequestIgnoreEndOfSequence) ||
                                                     thinksStrictly(sequence.thinking, sequence.flags),
                               .penalties = sequence.penalties(),
                               .minP = p.minP,
                               .noise = ops::samplingNoise(p.seed, positions.logical)};
    thinkingPolicy(policy, sequence.thinking, sequence.flags, sequence.constraint, sequence.header, {});
    constexpr std::array<uint32_t, 1> row{0};
    sampling.addInitial(graph, {&policy, 1}, buffers, row, {endToken}, {scratch[Penalties], row});
    masked = false;
    step.finish = [this, &sequence](ModelStepResult &result) {
      const auto token = *static_cast<const uint32_t *>(scratch[Selected].contents());
      if (token >= vocabulary) {
        result.failure = "no finite token satisfies the output constraint";
      } else if (token == endToken) {
        result.finished = true;
      } else {
        sequence.pending = token;
        if (!sequence.generated) result.firstToken = token;
      }
    };
  }

  void forward(metal::CommandGraph &graph, Step &step, Sequence &sequence, std::span<const uint32_t> tokens,
               bool last) {
    const uint32_t first = positions.logical;
    overlays.clear();
    positions.write(tokens, images, static_cast<PaddlePositions::Row *>(scratch[Inputs].contents()),
                    [&](size_t index, uint32_t at, uint32_t local, uint32_t count) {
                      if (index >= encoded) throw std::logic_error("PaddleOCR image rows were not encoded");
                      const auto offset = images[index].offset * kPixelBytes + local * kEmbeddingBytes;
                      overlays.push_back({at, count, pixels.from(offset)});
                    });
    const bool project = last && !sequence.pending;
    text.encode(graph, scratch[Inputs], overlays, static_cast<uint32_t>(tokens.size()), first,
                project ? scratch[Logits] : metal::MetalBuffer{});
    if (!project) return;
    if (!sequence.scoreTokens.empty()) {
      step.finish = [this, &sequence](ModelStepResult &result) {
        const auto *logits = static_cast<const float *>(scratch[Logits].contents());
        result.scoreLogits.reserve(sequence.scoreTokens.size());
        for (const auto token : sequence.scoreTokens) {
          if (!std::isfinite(logits[token])) {
            result.failure = "nonfinite PaddleOCR score";
            return;
          }
          result.scoreLogits.push_back(logits[token]);
        }
        result.finished = true;
      };
    } else if (sequence.constraint == ConstraintMode::TokenMask && !masked) {
      step.result().nextDecodeStage = DecodeStage::ApplyInitialMask;
    } else {
      select(graph, step, sequence);
    }
  }

  metal::MetalBackend &backend;
  PaddleWeights weights;
  ops::PaddleText text;
  std::optional<ops::PaddleVision> vision;
  ops::ScratchArena scratch;
  ops::SamplingBuffers buffers;
  ops::Sampling sampling{kVocabulary};
  metal::MetalBuffer pixels;
  ModelTelemetry metrics;
  std::unordered_map<uint64_t, Sequence> sequences;
  Sequence *active = nullptr;
  PaddlePositions positions;
  std::vector<ImageSpan> images;
  std::vector<ops::PaddleOverlay> overlays;
  size_t encoded = 0;
  uint32_t prefill = 0;
  bool masked = false;
};

uint64_t PaddleDecoder::requiredBytes(uint32_t context, uint32_t maxPatches) {
  return PaddleWeights::weightBytes + ops::PaddleText::workspaceBytes(context) + ops::ScratchArena::bytes(layout()) +
         (maxPatches ? ops::PaddleVision::workspaceBytes(maxPatches) + imageBytes(context) : 0);
}

PaddleDecoder::PaddleDecoder(metal::MetalBackend &backend, const std::filesystem::path &root, uint32_t context,
                             uint32_t maxPatches)
    : impl_(std::make_unique<Impl>(backend, root, context, maxPatches)),
      pages_(kv::pagesOf(context + ExecutionLimits::speculativeScratchTokens)) {}

PaddleDecoder::~PaddleDecoder() = default;
WeightMemory &PaddleDecoder::weightMemory() noexcept { return impl_->weights.weightMemory(); }
ModelTelemetry PaddleDecoder::telemetry() const noexcept { return impl_->metrics; }
void PaddleDecoder::checkHealth() { impl_->backend.checkHealth(); }
CommandLimits PaddleDecoder::commandLimits() const noexcept { return {.commandRows = kRows, .lanes = maximumLanes}; }

StateAdmission PaddleDecoder::begin(const ModelRequest &request) {
  if (impl_->active) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  const auto [it, inserted] = impl_->sequences.try_emplace(request.id, request);
  if (!inserted) throw std::logic_error("duplicate PaddleOCR request");
  auto admission = impl_->activate(it->second, request);
  if (!admission.granted()) impl_->sequences.erase(it);
  return admission;
}

void PaddleDecoder::suspend(uint64_t id) {
  auto &sequence = impl_->resident(id);
  if (impl_->masked) {
    const auto *mask = static_cast<const uint32_t *>(impl_->scratch[Mask].contents());
    sequence.suspendedMask.assign(mask, mask + kMaskWords);
  }
  impl_->active = nullptr;
}

StateAdmission PaddleDecoder::resume(const ModelRequest &request) {
  if (impl_->active) return {.lane = {}, .failure = StateFailure::ConcurrencyLimit};
  return impl_->activate(impl_->sequences.at(request.id), request);
}

void PaddleDecoder::end(uint64_t id) {
  if (impl_->active && impl_->active->id == id) impl_->active = nullptr;
  impl_->sequences.erase(id);
}

bool PaddleDecoder::awaitsImages(const BatchItem &item) const {
  impl_->resident(item.requestId);
  return impl_->encoded < impl_->images.size() && impl_->images[impl_->encoded].offset < item.promptOffset + item.tokenCount;
}

std::unique_ptr<ModelBatchTicket> PaddleDecoder::encodeImages(std::span<const BatchItem> items, double,
                                                              std::function<void()> completion) {
  if (items.size() != 1) throw std::logic_error("PaddleOCR encodes one lane");
  if (!awaitsImages(items.front())) return {};
  auto step = std::make_unique<Step>(items.front().requestId, WorkKind::Prefill, impl_->metrics);
  const auto &span = impl_->images[impl_->encoded];
  const auto image = impl_->pixels.from(span.offset * kPixelBytes);
  metal::CommandGraph graph;
  impl_->vision->encode(graph, span.grid(), image, image);
  step->command = impl_->backend.submitCommandAsync(graph.command(), std::move(completion));
  step->finish = [this](ModelStepResult &) {
    ++impl_->encoded;
    ++impl_->metrics.imageEncodes;
  };
  return step;
}

std::optional<std::string> PaddleDecoder::provideMask(uint64_t id, std::span<const uint32_t> words,
                                                      std::span<const uint32_t>) {
  if (!impl_->active || impl_->active->id != id || impl_->active->constraint != ConstraintMode::TokenMask ||
      words.size() != kMaskWords || impl_->active->pending || impl_->masked)
    return "invalid mask for one PaddleOCR row";
  std::memcpy(impl_->scratch[Mask].contents(), words.data(), words.size_bytes());
  impl_->masked = true;
  return {};
}

std::unique_ptr<ModelBatchTicket> PaddleDecoder::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                        std::function<void()> completion) {
  if (items.size() != 1 || items.front().logicalPosition != impl_->positions.logical || !items.front().stateCaptures.empty())
    throw std::logic_error("unexpected PaddleOCR lane, position or capture");
  const ModelBatchItem &item = items.front();
  auto &sequence = impl_->resident(item.requestId);
  auto step = std::make_unique<Step>(item.requestId, plan.kind, impl_->metrics);
  auto &result = step->result();
  metal::CommandGraph graph;
  if (plan.kind == WorkKind::Prefill) {
    if (item.inputTokens.size() != item.tokenCount || !item.tokenCount || item.tokenCount > kRows ||
        item.logicalPosition + item.tokenCount > impl_->prefill)
      throw std::logic_error("invalid PaddleOCR prefill span");
    const PrefillLane lane{impl_->positions.logical, item.tokenCount};
    step->timing.work = prefillWork({&lane, 1});
    result.consumedPromptTokens = item.tokenCount;
    impl_->forward(graph, *step, sequence, item.inputTokens, item.logicalPosition + item.tokenCount == impl_->prefill);
  } else if (!sequence.pending) {
    if (!impl_->masked) throw std::logic_error("PaddleOCR decode without a token or mask");
    impl_->select(graph, *step, sequence);
  } else {
    const uint32_t token = *sequence.pending;
    sequence.pending.reset();
    result.outputTokens.push_back(token);
    sequence.accept(token);
    if (sequence.generated == sequence.limit) {
      result.outputTokensWithoutKv = 1;
      return step;
    }
    if (sequence.penalties().active()) ops::Sampling::countPenaltyTokens(impl_->penaltyWords(), result.outputTokens);
    impl_->forward(graph, *step, sequence, result.outputTokens, true);
  }
  step->command = impl_->backend.submitCommandAsync(graph.command(), std::move(completion));
  return step;
}

std::unique_ptr<StateRestore> PaddleDecoder::beginRestore(uint64_t, uint32_t, std::shared_ptr<const CompositeState>,
                                                          bool, std::function<void()>) {
  throw std::logic_error("PaddleOCR has no reusable checkpoint");
}

std::shared_ptr<StateReservation> PaddleDecoder::reserveState(uint64_t, uint32_t, metal::AllocationFailure &refusal) {
  refusal = metal::AllocationFailure::EngineBudget;
  return {};
}

uint64_t PaddleDecoder::bytesPerPage(kv::PageForm form) const noexcept {
  return form == kv::PageForm::Full ? uint64_t{kv::kPageTokens} * ops::PaddleText::kvTokenBytes : 0;
}

metal::AllocationResult PaddleDecoder::allocateExtent(uint32_t extent, kv::PageForm form) {
  if (form != kv::PageForm::Full) throw std::invalid_argument("PaddleOCR KV cannot spill");
  if (extent || allocated_) throw std::logic_error("invalid PaddleOCR extent");
  allocated_ = true;
  return {};
}

void PaddleDecoder::releaseExtent(uint32_t extent) {
  if (extent || !allocated_ || impl_->backend.commandInFlight()) throw std::logic_error("invalid PaddleOCR extent");
  allocated_ = false;
}

void PaddleDecoder::copyPages(std::span<const kv::PageCopy> copies) {
  if (!copies.empty()) throw std::logic_error("a single contiguous PaddleOCR lane cannot share pages");
}

void PaddleDecoder::clearPages(std::span<const uint32_t> pages) {
  // PaddleText reads only the prefix through the row it just wrote. The unused tail is never a key or value.
  if (!allocated_ || std::ranges::any_of(pages, [&](uint32_t page) { return page >= pages_; }))
    throw std::logic_error("clear of an unallocated PaddleOCR page");
}

} // namespace splash::model
