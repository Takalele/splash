#pragma once

#include "model/WeightImages.hpp"
#include "ops/Edge0Mtp.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace splash::model {

using ops::Edge0MtpWeights;

[[nodiscard]] uint64_t edge0MtpWeightBytes(const std::filesystem::path &directory);
[[nodiscard]] Edge0MtpWeights loadEdge0MtpWeights(WeightImages &images, const std::filesystem::path &directory,
                                                 std::vector<WeightFileRecord> &records);

} // namespace splash::model
