#pragma once

#include "model/GgufImage.hpp"
#include "model/SparseRowStore.hpp"

#include <cstdint>
#include <memory>

namespace splash::model {

// Edge0's standalone ple-fp8.gguf. Only the requested rows become BF16; the image never loads.
[[nodiscard]] gguf::Image edge0PleImage(const GgufFile &file, uint32_t layer, uint32_t columns);
[[nodiscard]] std::shared_ptr<SparseRowStore> edge0PleStore(const gguf::Image &image,
                                                           std::shared_ptr<const WeightSource> source,
                                                           SparseRowStoreOptions options);

} // namespace splash::model
