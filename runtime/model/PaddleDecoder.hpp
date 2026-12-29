#pragma once

#include "model/Model.hpp"

#include <filesystem>

namespace splash::model {

// get_rope_index for still images. The cache advances one row per token, but the next text position advances
// only by the longer side of a merged image. Keep the image's origin until its last row, even across commands.
struct PaddlePositions final {
  using Row = std::array<uint32_t, 4>; // token, time, height, width
  uint32_t logical = 0;
  uint32_t next = 0;
  size_t image = 0;

  // overlay(image index, first row in this command, first row in image, count).
  template <class Overlay>
  void write(std::span<const uint32_t> tokens, std::span<const ImageSpan> images, Row *out, Overlay overlay) {
    uint32_t at = 0;
    while (at < tokens.size()) {
      if (image == images.size() || logical < images[image].offset) {
        out[at] = {tokens[at], next, next, next};
        ++at;
        ++logical;
        ++next;
        continue;
      }
      const ImageSpan &span = images[image];
      const uint32_t local = logical - span.offset, width = span.grid().mergedWidth();
      const uint32_t count = std::min(span.tokens - local, static_cast<uint32_t>(tokens.size()) - at);
      overlay(image, at, local, count);
      for (uint32_t i = 0; i < count; ++i)
        out[at + i] = {tokens[at + i], next, next + (local + i) / width, next + (local + i) % width};
      logical += count;
      at += count;
      if (local + count == span.tokens) {
        next += std::max(span.gridHeight / 2, width);
        ++image;
      }
    }
  }
};

// Contiguous BF16 KV per resident lane. Pages account for capacity, not reusable prefixes. A preempted
// request keeps its host sampling state and replays its committed tokens (including the images) from zero.
class PaddleDecoder final : public Model, public kv::ExtentStorage {
public:
  static constexpr std::string_view family = "PaddleOCR-VL-1.8";
  static constexpr uint32_t maximumContext = 131072;
  static constexpr uint32_t maximumLanes = 8;
  static constexpr uint32_t vocabulary = 103424;
  static constexpr uint32_t endToken = 2;
  static constexpr uint32_t imageToken = 100295;
  static constexpr uint32_t imagePatchPixels = 14;
  static constexpr uint32_t maximumImagePatches = 8192;
  static constexpr bool imageRowSeparators = false;

  [[nodiscard]] static uint64_t requiredBytes(uint32_t context, uint32_t maxPatches, uint32_t lanes);
  PaddleDecoder(metal::MetalBackend &backend, const std::filesystem::path &root, uint32_t context, uint32_t maxPatches,
                uint32_t lanes);
  ~PaddleDecoder() override;
  [[nodiscard]] WeightMemory &weightMemory() noexcept;
  [[nodiscard]] ModelTelemetry telemetry() const noexcept;
  void checkHealth() override;
  [[nodiscard]] CommandLimits commandLimits() const noexcept override;
  [[nodiscard]] StateAdmission begin(const ModelRequest &request) override;
  void suspend(uint64_t id) override;
  [[nodiscard]] StateAdmission resume(const ModelRequest &request) override;
  void end(uint64_t id) override;
  [[nodiscard]] bool awaitsImages(const BatchItem &item) const override;
  [[nodiscard]] std::unique_ptr<ModelBatchTicket> encodeImages(std::span<const BatchItem> items, double milliseconds,
                                                               std::function<void()> completion) override;
  [[nodiscard]] std::optional<std::string> provideMask(uint64_t id, std::span<const uint32_t> words,
                                                       std::span<const uint32_t> forced) override;
  [[nodiscard]] std::unique_ptr<ModelBatchTicket> submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                                                        std::function<void()> completion) override;
  std::unique_ptr<StateRestore> beginRestore(uint64_t, uint32_t, std::shared_ptr<const CompositeState>, bool,
                                            std::function<void()>) override;
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::shared_ptr<StateReservation> reserveState(uint64_t, uint32_t, metal::AllocationFailure &refusal) override;
  std::shared_ptr<const CompositeState> snapshot(uint64_t) override { return {}; }
  uint64_t releaseIdleBuffer(bool) noexcept override { return 0; }

  uint32_t pageCount() const noexcept override { return pages_; }
  uint32_t extentPages() const noexcept override { return pages_; }
  uint64_t bytesPerPage(kv::PageForm form) const noexcept override;
  metal::AllocationResult allocateExtent(uint32_t extent, kv::PageForm form) override;
  void releaseExtent(uint32_t extent) override;
  void copyPages(std::span<const kv::PageCopy> copies) override;
  void clearPages(std::span<const uint32_t> pages) override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  uint32_t pages_;
  bool allocated_ = false;
};

} // namespace splash::model
