#include "ops/AneFfn.hpp"

#include "StderrLine.hpp"
#include "ane/Constants.hpp"
#include "ane/LayerCache.hpp"
#include "ane/LayerQueue.hpp"
#include "metal/abi/AneFfn.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <numeric>
#include <sstream>
#include <utility>

namespace splash::ops {
namespace {

constexpr uint32_t kAhead = 3;
constexpr auto kLoad = std::chrono::seconds(2);
constexpr auto kCompile = std::chrono::seconds(210);

uint64_t blobBytes(uint32_t hidden, uint32_t channels) {
  // Three INT8 matrices, FP16 row scales and rotation, with room for aligned record headers.
  return uint64_t{channels} * (3 * hidden + 2 * ANE_FFN_INTERMEDIATE_BLOCK) +
         (2 * channels + hidden) * sizeof(_Float16) + 4096;
}

} // namespace

struct AneFfn::Prepared final {
  // A command uses only one width. Equal shares use the same files, procedures and resident programs.
  struct Variant final {
    const Share &share;
    uint32_t lanes;
    std::vector<Input> inputs;
    ane::LayerCache cache;
  };
  struct Loaded final {
    std::unique_ptr<ane::Program> program;
    std::vector<ane::Program::Binding> bindings;
    std::atomic<uint32_t> pending = 0;
  };
  using Window = std::vector<std::shared_ptr<Loaded>>;

  // Register every event before loading. A stalled load must expire just like a stalled evaluation, and a
  // refusal even before the first enqueue must keep raising Metal's waits until the command ends.
  struct Pass final {
    explicit Pass(std::vector<Job> jobs) : jobs(std::move(jobs)), reports(this->jobs.size()) {}
    std::vector<Job> jobs;
    std::vector<ane::Handoff::Report> reports;
    size_t next = 0;

    void abandon() {
      for (; next < reports.size(); ++next)
        if (reports[next]) reports[next](false);
    }
  };

  std::string identity;
  std::vector<Variant> variants;
  std::array<uint32_t, 2> base{};
  std::shared_ptr<Window> window;
  std::shared_ptr<ane::LayerQueue> queue;
  std::shared_ptr<Pass> pass;

  Prepared(AneFfn &owner, std::string_view id) : identity(id) {
    const auto &[one, two] = owner.shares_;
    const bool same = one && two && one->shape.ane == two->shape.ane;
    const uint32_t layers = owner.shape_.layers;
    for (uint32_t kind = 0; kind < owner.shares_.size(); ++kind) {
      if (!owner.shares_[kind] || (same && kind == 1)) continue;
      // Both lists are ascending prefixes of the same row grid.
      const Share &share = same && two->evaluations.size() > one->evaluations.size() ? *two : *owner.shares_[kind];
      const Shape &shape = share.shape;
      std::ostringstream key;
      key << "dense-int8/2 " << id.size() << ':' << id << ' ' << shape.hidden << ' ' << shape.intermediate << ' '
          << shape.ane << ' ' << owner.blocks_ << ' ' << owner.stepRows_;
      key << ' ' << share.evaluations.back().rows;
      base[kind] = static_cast<uint32_t>(variants.size()) * layers;
      variants.push_back({share, same ? 2u : kind + 1, programInputs(shape, owner.memory_, Precision::Int8),
                          ane::LayerCache(key.str())});
    }
    window = std::make_shared<Window>(variants.size() * layers);
    queue = std::make_shared<ane::LayerQueue>(kAhead, [this, &owner, layers](uint32_t slot) {
      const auto &variant = variants.at(slot / layers);
      auto loaded = std::make_shared<Loaded>();
      loaded->program = variant.cache.open(slot % layers, {kLoad, {}});
      const auto &share = variant.share;
      const auto activations = std::span(variant.inputs).first(share.shape.inputSegments.size() + 1);
      const auto procedure = loaded->program->procedure(functionName(share.shape.ane, share.evaluations.back().rows));
      for (uint32_t step = 0; step < variant.lanes; ++step)
        loaded->bindings.push_back(owner.bind(*loaded->program, procedure, activations, step, 0));
      window->at(slot) = std::move(loaded);
    }, [window = window](uint32_t slot) {
      auto loaded = std::move(window->at(slot));
      // After cancellation a late callback can still own the program and its bound surfaces.
      if (loaded.use_count() == 1) loaded->program->unload({kLoad, {}});
    });
  }
};

AneFfn::~AneFfn() {
  if (prepared()) drainPrepared(false);
}

uint64_t AneFfn::preparedBytes(std::span<const SwiGluProjections> layers, Shares shares) {
  if (!shares.most() || layers.empty()) return 0;
  const auto shape = shapeOf(layers, shares.most());
  // At most kAhead programs of either width in total, a staging blob and driver scratch.
  return (kAhead + 2) * (blobBytes(shape.hidden, shape.ane) + (1 << 20));
}

void AneFfn::prepareLayers(std::string_view identity, uint32_t count, const std::function<bool()> &interrupted) {
  if (precision_ != Precision::Int8 || !count || count > shape_.layers)
    throw ane::Refused("prepared ANE FFN layers need a nonempty prefix of INT8 weights");
  if (unfinished_ || !jobs_.empty()) throw std::logic_error("preparing a running ANE FFN split");
  if (prepared() && prepared_->identity != identity) throw std::invalid_argument("ANE FFN layer identity changed");
  if (count <= preparedCount_) return;
  auto state = prepared() ? prepared_ : std::make_shared<Prepared>(*this, identity);
  std::array<std::vector<uint8_t>, 2> rotations;
  uint32_t built = 0;
  for (uint32_t layer = preparedCount_; layer < count; ++layer) {
    if (interrupted && interrupted()) throw ane::Interrupted("interrupted preparing ANE FFN layers");
    std::ostringstream layout;
    std::array<metal::MetalBuffer, 9> buffers;
    size_t used = 0;
    for (const auto &matrix : planes_[layer]) {
      // GGUF projections without plane1 bind their meta plane in both slots. Preserve all matrix boundaries.
      const auto &[first, second, meta] = matrix.buffers;
      const bool distinct = !second.sameView(meta);
      layout << matrix.trellis << ':' << matrix.format << ':' << matrix.groups << ':' << matrix.trellisCode << ':'
             << matrix.rotIn << ':' << matrix.fullK << ':' << distinct << ';';
      buffers[used++] = first;
      if (distinct) buffers[used++] = second;
      buffers[used++] = meta;
    }
    const std::string digest = layout.str() + ane::layerDigest(std::span(buffers).first(used));
    for (size_t index = 0; index < state->variants.size(); ++index) {
      auto &variant = state->variants[index];
      variant.cache.prepare(layer, digest, {kCompile, interrupted}, [&] {
        ++built;
        metal::CommandGraph graph;
        addWeights(graph, variant.share, layer, 0);
        static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
        const auto &shape = variant.share.shape;
        auto &rotate = rotations[index];
        if (rotate.empty()) rotate = rotation(shape.ane);
        ane::Constants constants(rotate);
        constants.reserve(blobBytes(shape.hidden, shape.ane));
        ane::LayerSource source;
        source.mil = "program(1.3)\n{\n";
        // Every operation is token-local and join consumes only live rows. Compiling a separate
        // procedure for each 128-row bucket duplicates the embedded weights in the ANE service.
        source.mil += function(shape, variant.inputs, memory_.steps.front().partial,
                               variant.share.evaluations.back().rows, blocks_, Precision::Int8, &constants);
        source.mil += "}\n";
        source.weights = std::move(constants).take();
        return source;
      });
    }
  }
  prepared_ = std::move(state);
  preparedCount_ = count;
  logLine("Dense ANE: ", count, " layers ready, ", built, " new programs; at most ", kAhead, " programs loaded.");
}

void AneFfn::queuePrepared(std::vector<Job> jobs) {
  auto &state = *prepared_;
  auto pass = std::make_shared<Prepared::Pass>(std::move(jobs));
  state.pass = pass;
  for (size_t i = 0; i < pass->jobs.size(); ++i) {
    const auto &job = pass->jobs[i];
    handoff_.queue(job.ready, job.done, [&](const metal::SharedEvent &, uint64_t, uint64_t, ane::Handoff::Report report) {
      pass->reports[i] = std::move(report);
    }, job.step);
    if (handoff_.retired()) throw ane::Refused(handoff_.reason());
  }
  const uint32_t base = state.base[static_cast<size_t>(steps_)];
  std::vector<uint32_t> order(committedLayers_);
  std::iota(order.begin(), order.end(), base);
  std::weak_ptr<ane::LayerQueue> queue = state.queue;
  state.queue->start(std::move(order), [this, pass, queue, base](uint32_t slot) {
    const auto &loaded = prepared_->window->at(slot);
    size_t end = pass->next;
    while (end < pass->jobs.size() && pass->jobs[end].layer == slot - base) ++end;
    loaded->pending = static_cast<uint32_t>(end - pass->next);
    for (; pass->next < end; ++pass->next) {
      if (handoff_.retired()) throw ane::Refused(handoff_.reason());
      const auto &job = pass->jobs[pass->next];
      const auto &binding = loaded->bindings.at(job.step);
      loaded->program->enqueue(binding, handoff_.event(job.step), job.ready, job.done,
          [pass, i = pass->next, keep = loaded, queue, slot](bool ok) mutable {
            pass->reports[i](ok);
            const bool last = --keep->pending == 0;
            keep.reset();
            if (last)
              if (auto q = queue.lock()) q->ended(slot);
          });
    }
  }, [this, pass](const std::string &why) {
    handoff_.retire("prepared ANE FFN: " + why);
    pass->abandon();
  });
}

void AneFfn::drainPrepared(bool success) {
  if (!prepared_->pass) return;
  if (success) prepared_->queue->drain();
  else {
    prepared_->queue->cancel();
    prepared_->pass->abandon();
  }
  prepared_->pass.reset();
}

void AneFfn::restPrepared() { prepared_->queue->rest(); }

void AneFfn::dropPrepared() {
  if (!prepared()) return;
  if (unfinished_ || !jobs_.empty()) throw std::logic_error("dropping a running ANE FFN split");
  prepared_.reset();
  preparedCount_ = 0;
}

void AneFfn::timeFullChunk(Verified &verified, std::span<const SwiGluProjections> layers, const PrefillFfnBuffers &ffn,
                           const std::array<metal::MetalBuffer, 2> &hidden, uint32_t runs) {
  const Steps kind = steps(kMaximumRows);
  const uint32_t lanes = kind == Steps::Two ? 2 : 1, rows = kMaximumRows / lanes;
  const uint64_t offset = uint64_t{rows} * shape_.hidden * sizeof(uint16_t);
  PrefillFfnBuffers second = ffn;
  auto tail = hidden;
  if (lanes == 2) {
    second.normalized = ffn.normalized.from(offset);
    for (auto &buffer : tail) buffer = buffer.from(offset);
  }
  metal::CommandGraph gpu;
  for (uint32_t layer = 0; layer < layers.size(); ++layer)
    linear_.addSwiGlu(gpu, layers[layer], ffn, hidden[layer & 1], hidden[(layer & 1) ^ 1], kMaximumRows);
  std::vector<double> alone(runs), split(runs);
  for (uint32_t run = 0; run < runs; ++run) {
    if (!begin(kind)) throw ane::Refused(reason());
    metal::CommandGraph graph;
    for (uint32_t layer = 0; layer < layers.size(); ++layer)
      for (uint32_t step = 0; step < lanes; ++step) {
        const auto &buffers = step ? tail : hidden;
        join(graph, step);
        encode(graph, layer, step ? second : ffn, buffers[layer & 1], buffers[(layer & 1) ^ 1], rows, Parts::Both);
      }
    for (uint32_t step = 0; step < lanes; ++step) join(graph, step);
    std::memset(hidden[0].contents(), 0, hidden[0].sizeBytes());
    auto start = AwakeClock::now();
    static_cast<void>(backend_.submitCommandAsync(gpu.command()).wait());
    alone[run] = millisecondsSince(start);
    std::memset(hidden[0].contents(), 0, hidden[0].sizeBytes());
    start = AwakeClock::now();
    static_cast<void>(commit(graph, {}).wait());
    if (!completed()) throw ane::Refused("ANE FFN full chunk failed (" + reason() + ")");
    split[run] = millisecondsSince(start);
  }
  const auto median = [&](std::vector<double> &times) {
    std::ranges::nth_element(times, times.begin() + runs / 2);
    return ane_ffn::usable(times[runs / 2] / layers.size());
  };
  verified.gpuMilliseconds = median(alone);
  verified.splitMilliseconds = median(split);
}

} // namespace splash::ops
