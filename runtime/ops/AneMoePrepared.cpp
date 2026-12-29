#include "ops/AneMoe.hpp"

#include "Checked.hpp"
#include "StderrLine.hpp"
#include "ane/Constants.hpp"
#include "ane/LayerCache.hpp"
#include "ane/LayerQueue.hpp"
#include "metal/abi/AneFfn.h"
#include "ops/Edge0.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <utility>

namespace splash::ops {
namespace {
constexpr uint32_t kAhead = 3;
constexpr auto kLoad = std::chrono::seconds(5);
constexpr auto kCompile = std::chrono::seconds(210);
// Non-Edge0 uses the dynamic buckets. Leave room for D and U in Edge0's 15-procedure program.
constexpr uint32_t kEdgeStep = AneMoe::kMinimumRows;
static_assert(AneMoe::kMaximumRows % kEdgeStep == 0 && 2 * (AneMoe::kMaximumRows / kEdgeStep + 1) <= 15);

uint64_t constantBytes(uint32_t hidden, uint32_t mixer, uint32_t shared, uint32_t latent) {
  const uint64_t codes = uint64_t{hidden} * (mixer + 3 * shared + 2 * EDGE0_GROUPS * latent);
  const uint64_t scales = uint64_t{mixer + 2 * shared + hidden} * sizeof(_Float16);
  const uint64_t rotation = uint64_t{shared} * ANE_FFN_INPUT_BLOCK * sizeof(_Float16);
  return codes + scales + rotation + kHostPageBytes; // Includes blob record headers and padding.
}
} // namespace

struct AneMoe::Prepared final {
  struct Loaded final {
    std::unique_ptr<ane::Program> program;
    std::vector<ane::Program::Binding> bindings;
  };
  struct Layer final {
    metal::MetalBuffer scales; // Only Edge0 scatters need additional scales on the GPU.
    std::shared_ptr<Loaded> loaded;
    std::vector<Job> jobs;
  };
  std::string identity;
  ane::LayerCache cache;
  std::shared_ptr<std::vector<Layer>> layers;
  std::shared_ptr<ane::LayerQueue> queue;
  uint32_t step, count = 0;
  uint64_t bytes = 0;

  Prepared(AneMoe &owner, std::string key, uint32_t bucketStep)
      : identity(std::move(key)), cache(identity), layers(std::make_shared<std::vector<Layer>>(owner.shape_.layers)),
        step(bucketStep) {
    auto mixer = mixerInputs(owner.shape_, owner.memory_, owner.precision_);
    auto shared = sharedInputs(owner.shape_, owner.memory_, owner.precision_);
    const auto constant = [](const Input &input) { return input.width != 0; };
    std::erase_if(mixer, constant);
    std::erase_if(shared, constant);
    auto load = [this, &owner, mixer = std::move(mixer), shared = std::move(shared)](uint32_t index) {
      auto loaded = std::make_shared<Loaded>();
      loaded->program = cache.open(index, {kLoad, {}});
      auto &program = *loaded->program;
      auto &bindings = loaded->bindings;
      bindings.reserve(2 * ((kMaximumRows - kMinimumRows) / step + 1) + (owner.edge0_ ? 2 : 0));
      if (owner.edge0_) {
        bindings.push_back(owner.edge0_->bindPrepared(program, false));
        bindings.push_back(owner.edge0_->bindPrepared(program, true));
      }
      for (uint32_t rows = kMinimumRows; rows <= kMaximumRows; rows += step) {
        const auto suffix = std::to_string(rows);
        bindings.push_back(bind(program, program.procedure("mix_" + suffix), mixer, owner.memory_.mixerPartial, 0));
        bindings.push_back(bind(program, program.procedure("shr_" + suffix), shared, owner.memory_.sharedPartial, 0));
      }
      layers->at(index).loaded = std::move(loaded);
    };
    // A late completion can still hold the queue while the owner is being destroyed. Its final unload must
    // retain the slots, not the owner, and leave the program alive if a cancelled evaluation still owns it.
    queue = std::make_shared<ane::LayerQueue>(kAhead, std::move(load), [slots = layers](uint32_t index) {
      auto loaded = std::move(slots->at(index).loaded);
      if (loaded.use_count() == 1) loaded->program->unload({kLoad, {}});
    });
  }
};

AneMoe::~AneMoe() {
  // Stop issuing jobs before Handoff starts retiring its outstanding events.
  if (prepared_) prepared_->queue->cancel();
}

uint64_t AneMoe::allocatedBytes() const noexcept { return allocatedBytes_ + (prepared_ ? prepared_->bytes : 0); }

uint64_t AneMoe::preparedBytes(std::span<const AneMoeLayer> layers) {
  if (unsupported(layers)) return 0;
  const auto &first = layers.front();
  const uint32_t hidden = first.mixerInput->inputSize, latent = first.edge0Latent;
  const uint64_t scales = latent ? uint64_t{EDGE0_GROUPS} * (latent + hidden) * sizeof(float) : 0;
  const uint64_t constants = constantBytes(hidden, first.mixerAneWidth, first.sharedGate->outputSize, latent);
  // Reserve the live window plus a staging blob and driver scratch, outside the dynamic Metal surfaces.
  return layers.size() * alignUp(scales) + (kAhead + 2) * (constants + (1 << 20));
}

void AneMoe::prepareLayers(std::span<const AneMoeLayer> layers, std::string_view identity, uint32_t count,
                           const std::function<bool()> &interrupted) {
  if (!canPrepare()) throw ane::Refused("prepared MoE needs INT8 weights and, for Edge0, ANE D/U projections");
  if (layers.size() != shape_.layers || !count || count > shape_.layers)
    throw ane::Refused("invalid prepared MoE layer range");
  if (unfinished_ || !jobs_.empty()) throw std::logic_error("preparing a running MoE split");
  const uint32_t latent = shape_.edge0Latent, step = edge0_ ? kEdgeStep : kProgramStep;
  std::ostringstream key;
  key << "MoE/1 " << shape_.hidden << ' ' << shape_.mixerWidth << ' ' << shape_.sharedIntermediate << ' ' << latent
      << ' ' << kMinimumRows << ' ' << kMaximumRows << ' ' << step << ' ' << identity;
  auto state = prepared_;
  if (!state) state = std::make_shared<Prepared>(*this, std::move(key).str(), step);
  else if (state->identity != key.str()) throw ane::Refused("prepared MoE identity changed");
  if (state->count >= count) return;
  const auto mixer = mixerInputs(shape_, memory_, precision_), shared = sharedInputs(shape_, memory_, precision_);
  std::vector<uint8_t> rotate;
  uint32_t built = 0;
  for (uint32_t i = state->count; i < count; ++i) {
    if (interrupted && interrupted()) throw ane::Interrupted("interrupted preparing MoE layers");
    const auto *edge = layers[i].edge0;
    if (layers[i].edge0Latent != latent || bool(edge) != bool(edge0_) ||
        (edge && (shape_.hidden != EDGE0_HIDDEN || edge->latent != latent || !edge->d || !edge->u)))
      throw ane::Refused("inconsistent Edge0 D/U weights for prepared MoE layer");
    const auto &layer = layers_[i];
    std::vector<metal::MetalBuffer> inputs;
    inputs.reserve(14);
    if (edge) {
      inputs.push_back(edge->d);
      inputs.push_back(edge->u);
    }
    std::ostringstream layout;
    for (const auto *src : {&layer.mixer, &layer.sharedGate, &layer.sharedUp, &layer.sharedDown}) {
      layout << src->format << ':' << src->rowOffset << ':' << src->rows << ':' << src->cols << ':' << src->groups
             << ':' << src->trellisCode << ':' << src->rotIn << ';';
      inputs.push_back(src->buffers[0]);
      if (!src->buffers[1].sameView(src->buffers[2])) inputs.push_back(src->buffers[1]);
      inputs.push_back(src->buffers[2]);
    }
    state->cache.prepare(i, layout.str() + ane::layerDigest(inputs), {kCompile, interrupted}, [&] {
      ++built;
      metal::CommandGraph graph;
      stageMixer(graph, i, 0);
      stageShared(graph, i, 0);
      static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
      if (rotate.empty()) rotate = rotation(shape_.sharedIntermediate);
      ane::Constants constants(rotate);
      constants.reserve(constantBytes(shape_.hidden, shape_.mixerWidth, shape_.sharedIntermediate, latent));
      ane::LayerSource source;
      source.mil = "program(1.3)\n{\n";
      for (uint32_t rows = kMinimumRows; rows <= kMaximumRows; rows += step) {
        source.mil += mixerFunction(shape_, mixer, memory_.mixerPartial, rows, precision_, &constants);
        source.mil += sharedFunction(shape_, shared, memory_.sharedPartial, rows, precision_, &constants);
      }
      if (edge) edge0_->appendPrepared(source.mil, constants, backend_, *edge, source.scales);
      source.mil += "}\n";
      source.weights = std::move(constants).take();
      return source;
    });
    if (edge) {
      const auto scales = state->cache.scales(i);
      if (scales.size() != EDGE0_GROUPS * (latent + EDGE0_HIDDEN) ||
          !std::ranges::all_of(scales, [](float x) { return std::isfinite(x); }))
        throw ane::Refused("invalid Edge0 D/U scales in the prepared layer cache");
      auto &buffer = state->layers->at(i).scales;
      buffer = backend_.allocateBuffer(scales.size() * sizeof(float), metal::BufferStorage::Shared, "Edge0 D/U scales");
      std::memcpy(buffer.contents(), scales.data(), scales.size() * sizeof(float));
      state->bytes += buffer.allocatedBytes();
    }
    ++state->count;
  }
  prepared_ = std::move(state);
  logLine("MoE ANE: ", count, " layers ready, ", built, " newly prepared; at most ", kAhead, " programs loaded.");
}

uint32_t AneMoe::preparedCount() const noexcept { return prepared_->count; }

void AneMoe::requirePrepared(uint32_t layer) {
  if (layer >= preparedCount()) throw ane::Refused("unprepared MoE layer");
  // LayerQueue can evict a program only after its last evaluation. Revisiting a layer past the loading
  // window would leave the GPU waiting on a program that cannot load until that very evaluation completes.
  if (layer < lastPreparedLayer_) throw std::logic_error("prepared MoE layers must run in order");
  lastPreparedLayer_ = layer;
}

const metal::MetalBuffer &AneMoe::edgeScales(uint32_t layer) const {
  if (!edge0_ || !prepared_ || layer >= preparedCount()) throw std::logic_error("missing prepared Edge0 scales");
  return prepared_->layers->at(layer).scales;
}

void AneMoe::queuePrepared() {
  std::vector<uint32_t> order;
  for (const Job &job : jobs_) {
    // Mixer output jobs run on their own lanes and keep their original, dynamic bindings.
    if (job.operation == Operation::Dynamic) {
      queue(job);
      continue;
    }
    auto &layer = prepared_->layers->at(job.layer);
    if (layer.jobs.empty()) order.push_back(job.layer);
    layer.jobs.push_back(job);
  }
  if (order.empty()) return;
  prepared_->queue->start(std::move(order), [this](uint32_t index) {
    auto &layer = prepared_->layers->at(index);
    const auto pending = std::make_shared<std::atomic<size_t>>(layer.jobs.size());
    std::weak_ptr<ane::LayerQueue> queue = prepared_->queue;
    for (const auto &job : layer.jobs) {
      if (handoff_.retired()) throw ane::Refused(handoff_.reason());
      uint32_t slot;
      if (job.operation == Operation::D || job.operation == Operation::U) {
        slot = job.operation == Operation::U;
      } else {
        const uint32_t bucket = (job.rows - kMinimumRows + prepared_->step - 1) / prepared_->step;
        slot = (edge0_ ? 2 : 0) + 2 * bucket + (job.operation == Operation::Shared);
      }
      const auto &binding = layer.loaded->bindings.at(slot);
      handoff_.queue(job.ready, job.done, [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal,
                                            ane::Handoff::Report report) {
        layer.loaded->program->enqueue(binding, event, wait, signal,
            [queue, index, pending, keep = layer.loaded, report = std::move(report)](bool ok) mutable {
              report(ok);
              keep.reset();
              if (--*pending == 0)
                if (auto q = queue.lock()) q->ended(index);
            });
      }, job.lane);
    }
  }, [this](const std::string &why) { handoff_.retire("prepared MoE: " + why); });
}

void AneMoe::drainPrepared(bool success) {
  if (success) prepared_->queue->drain();
  else prepared_->queue->cancel();
  for (auto &layer : *prepared_->layers) layer.jobs.clear();
}

void AneMoe::restPrepared() { prepared_->queue->rest(); }

void AneMoe::dropPrepared() {
  if (!prepared_) return;
  if (unfinished_ || !jobs_.empty()) throw std::logic_error("dropping a running MoE split");
  prepared_->queue->cancel();
  prepared_.reset();
}

} // namespace splash::ops
