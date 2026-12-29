#pragma once

#include "engine/AneFfnStartup.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <functional>
#include <string_view>

namespace splash::engine {

// In the engine's own prefill buffers, lent by `buffers`, else in an arena a call. `cancelled` ends the wait.
struct AneFfnTiming final {
  using Use = std::function<void(const ops::PrefillFfnBuffers &, const std::array<metal::MetalBuffer, 2> &)>;
  std::function<bool()> cancelled;
  std::function<void(const Use &)> buffers;
  ops::AneFfn::Precision weights = ops::AneFfn::Precision::Int8;
};

// Valid while `backend`, `loaded` and `operators` are. Calibrations are cached by shape, device, macOS and `buildId`.
[[nodiscard]] AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::LoadedModel &loaded,
                                      const ops::ExecutionPlans &operators, kv::Format format,
                                      std::string_view buildId, AneFfnTiming timing);

[[nodiscard]] constexpr bool preparesLayers(std::string_view mode) noexcept {
  return mode == "auto" || mode == "prepared" || mode == "calibrated";
}

// Compare whole FFN layers including loading/binding, not just ANE evaluation time.
void selectDensePrograms(AneFfnFinished &result, const AneFfnModel &model, const AneFfnStart &start,
                         const model::LoadedModel &loaded, const AneFfnTiming &timing,
                         std::string_view identity, std::string_view mode, const std::string &key,
                         const std::function<double(ops::AneFfn *)> &prefill);

} // namespace splash::engine
