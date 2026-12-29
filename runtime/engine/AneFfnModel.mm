#include "engine/AneFfnModel.hpp"
#include "StderrLine.hpp"
#include "metal/abi/AneFfn.h"
#include "ops/AneFfnMeasurement.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <variant>

namespace splash::engine {

AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                        const ops::ExecutionPlans &operators, kv::Format format, std::string_view buildId,
                        AneFfnTiming timing) {
  auto layers = std::make_shared<const std::vector<ops::SwiGluProjections>>(model::aneFfnLayers(loaded));
  AneFfnModel model;
  model.dense = !layers->empty();
  if (!model.dense) return model;
  if (const char *reason = ops::AneFfn::unsupported(*layers)) {
    model.unsupported = reason;
    return model;
  }
  model.unavailable = [] { return ane::unavailable(); };
  model.units = ops::AneFfn::units(*layers);
  model.layers = static_cast<uint32_t>(layers->size());
  const ops::AneFfn::End end =
      std::visit([](const auto &layout) { return layout.ffnEndsOnResidual; }, loaded.descriptor.target)
          ? ops::AneFfn::End::Residual
          : ops::AneFfn::End::PostNorm;
  const ops::AneFfn::Precision precision = timing.weights;
  model.plannedBytes = [layers, end, precision](uint32_t aneUnits) {
    // Commands of one step alone hold twice the rows a step, of one step's surfaces.
    return std::max(ops::AneFfn::plannedBytes(*layers, {aneUnits, aneUnits}, end, precision),
                    ops::AneFfn::plannedBytes(*layers, {aneUnits, 0}, end, precision));
  };
  const auto on = [&backend, &loaded, &operators, format, buffers = timing.buffers](const AneFfnTiming::Use &use) {
    if (buffers)
      buffers(use);
    else
      model::withPrefillArena(backend, loaded, operators, format, use);
  };
  const ops::Linear &linear = operators.linear();
  const std::function<bool()> cancelled = timing.cancelled;
  const auto measured = [&backend, &linear, layers, cancelled, on, precision](const auto &measure) {
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      ops::ane_ffn::Measurement measurement(backend, linear, *layers, ffn, hidden, cancelled, precision);
      measure(measurement);
    });
  };
  model.time = [measured](uint32_t most) {
    ops::ane_ffn::Timings timings;
    measured([&](ops::ane_ffn::Measurement &measurement) { timings = measurement.timeWithin(most); });
    return timings;
  };
  model.timeAlone = [measured] {
    double milliseconds = 0.0;
    measured([&](ops::ane_ffn::Measurement &measurement) { milliseconds = measurement.alone(); });
    return milliseconds;
  };
  model.timeAt = [measured](uint32_t aneUnits) {
    ops::ane_ffn::Timing timing;
    measured([&](ops::ane_ffn::Measurement &measurement) { timing = measurement.time(aneUnits); });
    return timing;
  };
  model.prepare = [&backend, &linear, layers, cancelled, on, end, precision](ops::AneFfn::Shares shares,
                                                                             ops::AneFfn::Rows rows,
                                                                             bool timeChunks) {
    AneFfnPrepared prepared;
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      // Timed on a split of its own before this one is made, so that no two splits are held at once.
      if (timeChunks)
        prepared.chunks =
            ops::ane_ffn::Measurement(backend, linear, *layers, ffn, hidden, cancelled, precision).chunks(shares);
      prepared.split = std::make_unique<ops::AneFfn>(backend, linear, *layers, shares, rows, cancelled, std::nullopt,
                                                     end, precision);
      prepared.verified = prepared.split->verify(*layers, ffn, hidden);
    });
    return prepared;
  };
  const std::string key = ops::AneFfn::calibrationKey(*layers, linear, precision) + " device " +
                          backend.capabilities().deviceName + " macos " +
                          [[NSProcessInfo processInfo] operatingSystemVersionString].UTF8String + " build " +
                          std::string(buildId) + " most ";
  model.recall = [key](uint32_t maxAneUnits) -> std::optional<ops::ane_ffn::Calibration> {
    const std::optional<std::string> line = ane::recall(key + std::to_string(maxAneUnits));
    return line ? ops::ane_ffn::Calibration::parse(*line) : std::nullopt;
  };
  model.remember = [key](uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration) {
    return ane::remember(key + std::to_string(maxAneUnits), calibration.text());
  };
  model.healthy = [&backend] { return backend.healthy(); };
  return model;
}

void selectDensePrograms(AneFfnFinished &result, const AneFfnModel &model, const AneFfnStart &start,
                         const model::LoadedModel &loaded, const AneFfnTiming &timing,
                         std::string_view identity, std::string_view mode, const std::string &key,
                         const std::function<double(ops::AneFfn *)> &prefill) {
  using Ffn = ops::AneFfn;
  using Kind = AneFfnOutcome::Kind;
  if (!preparesLayers(mode) || (!result.split && result.outcome.kind != Kind::NoGain)) return;
  const bool compare = mode == "auto";
  const auto layers = model::aneFfnLayers(loaded);
  // Share one program per layer across one- and two-step commands. Bound source weights per
  // model: the service also needs space for compiled code and its private weight images.
  constexpr uint64_t sourceBudget = uint64_t{2} << 30;
  const uint32_t full = model.layers - 1;
  const uint64_t perUnit = uint64_t{layers.front().gate->outputSize / model.units} *
                           (3 * layers.front().gate->inputSize + 2 * ANE_FFN_INTERMEDIATE_BLOCK);
  const uint32_t units = std::min({Ffn::limitedUnits(model.units), start.maxAneUnits,
                                   static_cast<uint32_t>(sourceBudget / full / perUnit)});
  if (!units) return;
  const bool two = Ffn::fits(model.layers, Ffn::Steps::Two);
  const auto previous = result.split ? Ffn::Shares{
      static_cast<uint32_t>(std::lround(result.split->share(Ffn::Steps::One) * model.units)),
      static_cast<uint32_t>(std::lround(result.split->share(Ffn::Steps::Two) * model.units))} : Ffn::Shares{};
  const auto oldRows = result.split ? result.split->rows() : Ffn::Rows{};
  const auto breaker = result.split ? result.split->breaker() : ops::ane_ffn::Breaker{};
  try {
    const auto measure = [&](Ffn &split, uint32_t runs) {
      Ffn::Verified check;
      timing.buffers([&](const auto &ffn, const auto &hidden) { check = split.verify(layers, ffn, hidden, runs); });
      return check;
    };
    Ffn::Verified dynamic;
    // A layer-only timing cannot measure how much of the mixer a pipelined split hides.
    // Compare real prompt commands before accepting a win predicted by the sample.
    const double gpuTime = compare ? prefill(nullptr) : 0;
    const double dynamicTime = compare && result.split ? prefill(result.split.get()) : 0;
    if (compare && result.split) dynamic = measure(*result.split, 3);
    result.split.reset(); // The memory plan never reserves two simultaneous splits.
    auto trial = model.prepare({units, two ? units : 0}, {Ffn::kMinimumRows, two ? Ffn::kTwoStepRows : 0}, false).split;
    if (compare) {
      if (!previous.most()) dynamic = measure(*trial, 3);
      trial->prepareLayers(identity, std::min(4u, full), timing.cancelled);
      const auto prepared = measure(*trial, 3);
      const double gpu = std::min(dynamic.gpuMilliseconds, prepared.gpuMilliseconds);
      const bool candidate = prepared.splitMilliseconds < 0.99 * std::min(gpu, dynamic.splitMilliseconds);
      const bool useDynamic = previous.most() && dynamicTime < gpuTime;
      double preparedTime = 0;
      if (candidate) {
        trial->prepareLayers(identity, full, timing.cancelled);
        preparedTime = prefill(trial.get());
      }
      const bool choose = candidate && preparedTime < 0.99 * (useDynamic ? dynamicTime : gpuTime);
      const char *winner = choose ? "prepared" : useDynamic ? "dynamic" : "gpu";
      logLine("Dense prefill calibration (2048 rows): GPU ", gpuTime, " ms, dynamic ",
              previous.most() ? std::to_string(dynamicTime) + " ms" : "declined",
              ", prepared ", candidate ? std::to_string(preparedTime) + " ms" : "slower in sample", "; using ", winner, ".");
      if (!choose) {
        trial.reset();
        if (useDynamic) {
          result.split = model.prepare(previous, oldRows, false).split;
          result.split->setBreaker(breaker);
        } else {
          result.outcome.kind = Kind::NoGain;
          result.outcome.reason = "GPU prefill won the dense calibration";
        }
        ane::remember(key, winner);
        return;
      }
    } else {
      trial->prepareLayers(identity, full, timing.cancelled);
    }
    const auto check = measure(*trial, 0);
    result.split = std::move(trial);
    // Only the full 2048-row command was timed. Padding a short prompt up to a full activation
    // surface can lose to Metal and pause an otherwise useful split during startup warmup.
    if (mode != "prepared") {
      result.split->setRows(two ? Ffn::Rows{0, Ffn::kMaximumRows} : Ffn::Rows{Ffn::kMaximumRows, 0});
      result.split->setBreaker(breaker);
    }
    result.outcome.kind = Kind::Split;
    result.outcome.reason = "prepared INT8 FFN layers";
    if (compare) ane::remember(key, "prepared");
    logLine("Neural Engine: ", full, " prepared INT8 FFN layers, error ", check.error * 100, "% of its contribution.");
  } catch (const std::exception &error) {
    if ((timing.cancelled && timing.cancelled()) || !model.healthy()) throw;
    if (result.split && result.split->retired()) result.split.reset();
    if (result.outcome.kind == Kind::Split && !result.split) {
      result.outcome.kind = Kind::Unavailable;
      result.outcome.reason = error.what();
    }
    logWarning("Prepared FFN programs unavailable: ", error.what(), result.split ? "; using dynamic ANE." : "; using GPU.");
  }
}

} // namespace splash::engine
