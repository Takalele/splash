#include "model/Edge0Ple.hpp"

#include "Bfloat16.hpp"
#include "metal/abi/QuantFormat.h"

#include <array>
#include <cmath>
#include <cstring>
#include <utility>

namespace splash::model {
namespace {

// The store addresses a logical file of BF16 rows. The underlying reader addresses the E4M3 file,
// including its header, so cached spans and aligned block reads stay in the source's coordinates.
class PleReader final : public RowReader {
public:
  PleReader(std::shared_ptr<const WeightSource> source, const gguf::TensorRows &rows, TableFileCache cache)
      : offset_(source->dataOffset() + rows.offset), bytes_(rows.rows * rows.rowBytes),
        reader_(openRowReader(std::move(source), cache,
                              {rows.name, rows.rows, static_cast<uint32_t>(rows.fileRowBytes), offset_})) {
    // One scale for the entire table. Round once, as in the FP8 embedding gather.
    for (unsigned i = 0; i < values_.size(); ++i)
      if ((i & 0x7f) != 0x7f) values_[i] = roundBfloat16(widenFloat8(uint8_t(i)) * *rows.scale.value);
  }

  WeightReads read(uint64_t offset, std::span<uint8_t> bytes) override {
    // Expand from the back half of the destination. Each code is read before its bytes are overwritten.
    const auto codes = bytes.last(bytes.size() / 2);
    const WeightReads reads = reader_->read(offset_ + offset / 2, codes);
    for (size_t i = 0; i < codes.size(); ++i) {
      const uint8_t code = codes[i];
      if ((code & 0x7f) == 0x7f) throw SparseRowError("Edge0 PLE table holds a NaN");
      std::memcpy(bytes.data() + 2 * i, &values_[code], 2);
    }
    return reads;
  }
  void checkUnchanged() override { reader_->checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return bytes_; }
  [[nodiscard]] CachedSpans *cachedSpans() noexcept override { return reader_->cachedSpans(); }

private:
  uint64_t offset_, bytes_;
  std::unique_ptr<RowReader> reader_;
  std::array<uint16_t, 256> values_;
};

} // namespace

gguf::Image edge0PleImage(const GgufFile &file, uint32_t layer, uint32_t columns) {
  const GgufMetadata &metadata = file.metadata();
  if (metadata.architecture() != "strata-ple" || metadata.stringValue("strata.ple.format") != "f8_e4m3")
    throw GgufError("expected a strata-ple sidecar in f8_e4m3 format");
  const float scale = static_cast<float>(metadata.floatValue("strata.ple.scale").value_or(0));
  if (!(scale > 0) || !std::isfinite(scale)) throw GgufError("missing or invalid strata.ple.scale");
  const GgufTensor &tensor = file.require("per_layer_token_embd.weight");
  constexpr uint32_t kI8 = 24; // the GGUF container holds raw E4M3 codes
  if (file.tensors().size() != 1 || tensor.type != kI8 || tensor.dims.size() != 2 || tensor.columns() != columns ||
      columns > kSparseRowMaximumBytes / 2)
    throw GgufError("expected one I8 PLE table with " + std::to_string(columns) + " columns");

  const uint32_t rowBytes = columns * 2;
  gguf::TensorRows rows{tensor.name, ggml::kBF16, tensor.offset, tensor.rows(), rowBytes};
  rows.file = &file.source(tensor.file);
  rows.origin = gguf::RowOrigin::ScaledFloat8;
  rows.fileRowBytes = columns;
  rows.scale.value = scale;
  gguf::ImageBuilder builder("ple.bin", layer, gguf::kTableImageType);
  builder.descriptor(rows.type, rows.rows, columns, {}, {rows.rows * rowBytes, 0, 0}, rows.name);
  builder.copy(std::move(rows));
  gguf::Image image = builder.finish();
  image.streamedRows = gguf::StreamedRows{tensor.name, tensor.file, 0, tensor.rows(), rowBytes, GGUF_FMT_BF16, columns};
  return image;
}

std::shared_ptr<SparseRowStore> edge0PleStore(const gguf::Image &image, std::shared_ptr<const WeightSource> source,
                                             SparseRowStoreOptions options) {
  source->checkUnchanged();
  const gguf::StreamedRows &rows = *image.streamedRows;
  auto reader = std::make_unique<PleReader>(std::move(source), image.copies.front().source, options.fileCache);
  return std::make_shared<SparseRowStore>(SparseRowTable{rows.tensor, rows.rows, rows.rowBytes, 0},
                                          std::move(reader), std::move(options));
}

} // namespace splash::model
