#pragma once

#include "ane/Program.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::ane {

// One weights.bin shared by all procedures. An initial constantBlob keeps its original rotation offset.
class Constants final {
public:
  explicit Constants(std::span<const uint8_t> rotationBlob = {})
      : blob_(rotationBlob.begin(), rotationBlob.end()), count_(!rotationBlob.empty()) {}

  void reserve(size_t bytes) { blob_.reserve(bytes); }
  // Snapshots the leading rows and columns on first use and returns a complete [1, 1, rows, columns] MIL line.
  // A variable on the same surface denotes the same values across procedures. Use distinct names when repacking
  // the same scratch surface (e.g. Edge0 D and U).
  [[nodiscard]] std::string tensor(std::string_view variable, const Surface &surface, uint32_t rows, uint32_t columns);
  [[nodiscard]] std::span<const uint8_t> bytes() const noexcept { return blob_; }
  [[nodiscard]] std::vector<uint8_t> take() && noexcept { return std::move(blob_); }

private:
  struct Record final {
    std::string variable;
    const void *source;
    Surface::Element element;
    uint32_t rows, columns;
    uint64_t offset;
  };
  std::vector<Record> records_;
  std::vector<uint8_t> blob_;
  uint32_t count_;
};

} // namespace splash::ane
