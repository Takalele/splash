#pragma once

#include <filesystem>

namespace splash::model {

// Stream from the source volume unless an explicit local cache directory was requested.
[[nodiscard]] std::filesystem::path edge0ExpertPath(const std::filesystem::path &path);

// Stage a source on a local volume, sharing the copy across assemblies that link the same file.
[[nodiscard]] std::filesystem::path cacheEdge0Experts(const std::filesystem::path &path,
                                                     const std::filesystem::path &root);

} // namespace splash::model
