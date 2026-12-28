#pragma once

#include "model/WeightImages.hpp"
#include "ops/Edge0.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace splash::model {

// The full resident allocation of the routed path, including the group projections and image padding.
[[nodiscard]] uint64_t edge0WeightBytes(const std::filesystem::path &directory, uint32_t latent, bool nvfp4);

[[nodiscard]] std::vector<ops::Edge0Weights>
loadEdge0Weights(WeightImages &images, const std::filesystem::path &directory,
                 uint32_t latent, bool nvfp4, std::vector<WeightFileRecord> &records);

} // namespace splash::model
