#pragma once

#include "model/ExpertStore.hpp"
#include "model/WeightImages.hpp"
#include "ops/Edge0.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace splash::model {

struct StreamableWeights;

void sizeEdge0Weights(StreamableWeights &weights, const std::filesystem::path &directory, ops::MoeShape shape,
                      bool nvfp4, bool streamExperts);
[[nodiscard]] StreamedBlocks edge0ExpertBlocks(const std::filesystem::path &directory, uint32_t latent, bool nvfp4);
void checkEdge0Expert(uint32_t latent, bool nvfp4, std::span<const uint8_t> expert);

[[nodiscard]] std::vector<ops::Edge0Weights>
loadEdge0Weights(WeightImages &images, const std::filesystem::path &directory,
                 uint32_t latent, bool nvfp4, bool streamExperts, std::vector<WeightFileRecord> &records);

} // namespace splash::model
