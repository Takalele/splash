#pragma once

#include "model/WeightImages.hpp"
#include "model/WeightSource.hpp"

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>

namespace splash::model {

class PaddleWeights final {
public:
  // Text and vision images, including aligned starts and the vision projections' zero padding.
  static constexpr uint64_t weightBytes = 933'838'848 + 886'833'152;

  static void inspect(const std::filesystem::path &target, SourceContents contents);
  PaddleWeights(metal::MetalBackend &backend, const std::filesystem::path &target);
  [[nodiscard]] WeightMemory &weightMemory() noexcept { return images_; }
  [[nodiscard]] metal::MetalBuffer tensor(std::string_view name, std::initializer_list<uint32_t> shape) const;

private:
  struct Tensor {
    metal::MetalBuffer view;
    uint32_t rows, columns;
  };
  std::map<std::string, Tensor, std::less<>> tensors_;
  WeightImages images_;
};

} // namespace splash::model
