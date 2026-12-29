#pragma once

#include "ane/Program.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace splash::ane {

struct LayerSource final {
  std::string mil;
  std::vector<uint8_t> weights;
  std::vector<float> scales;
};

// Hashes each shared view's length and bytes, in order. For private buffers use the source's content digest instead.
[[nodiscard]] std::string layerDigest(std::span<const metal::MetalBuffer> inputs);

class LayerCache final {
public:
  // identity names the generator and all non-weight options, including the dimensions and formats of its matrices.
  explicit LayerCache(std::string_view identity, std::filesystem::path cache = cacheDirectory());
  // At setup, before concurrent opens. digest names the actual source bytes of this layer. Only misses call build.
  void prepare(uint32_t layer, std::string_view digest, Program::Limits limits, const std::function<LayerSource()> &build);
  // Returns the loaded program, ready for binding. The service may have dropped the compilation since prepare().
  [[nodiscard]] std::unique_ptr<Program> open(uint32_t layer, Program::Limits limits) const;
  [[nodiscard]] std::vector<float> scales(uint32_t layer) const;
  [[nodiscard]] const std::filesystem::path &directory() const noexcept { return directory_; }

private:
  struct Entry final {
    Program::Kept kept;
    std::string stamp;
    std::vector<float> scales;
  };
  std::filesystem::path directory_;
  std::string identity_;
  std::map<uint32_t, Entry> entries_;
};

} // namespace splash::ane
