#include "model/Edge0.hpp"

#include "model/Edge0Cache.hpp"
#include "model/ModelSizing.hpp"
#include "model/GgufImage.hpp"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>

namespace splash::model {
namespace {

constexpr uint32_t kLayers = 48, kExperts = EDGE0_EXPERTS, kMaxLatent = 1792;
constexpr uint64_t kLabels = kExperts * sizeof(int32_t);
constexpr char kMagic[] = "EDGE0001";

struct Layout {
  uint32_t latent;
  bool nvfp4;
  bool streamExperts;
  uint64_t projection = ops::edge0ProjectionBytes(latent);
  uint64_t blob = ops::edge0ExpertBytes(latent, nvfp4);
  uint64_t experts = kExperts * blob;
  uint64_t scales = nvfp4 ? 0 : latent * sizeof(float);

  // D and U are consecutive both on disk and in the image.
  uint64_t d = kWeightFileAlignment;
  uint64_t packed = d + 2 * projection;
  uint64_t labels = alignWeightOffset(packed + (streamExperts ? 0 : experts));
  uint64_t inverse = labels + alignWeightOffset(kLabels);
  uint64_t bytes = inverse + alignWeightOffset(scales);
};

void requireBytes(const WeightSource &source, uint64_t bytes) {
  if (source.bytes() != bytes)
    throw WeightStoreError("Edge0 expected " + std::to_string(bytes) + " bytes in " + source.path().string());
}

void checkManifest(const WeightSource &source, const Layout &layout) {
  if (source.bytes() > kBlockReadBytes) throw WeightStoreError("oversized Edge0 native_experts.txt");
  std::string text(source.bytes(), '\0');
  source.readFile(0, {reinterpret_cast<uint8_t *>(text.data()), text.size()});
  source.checkUnchanged();
  std::istringstream input(std::move(text));
  std::string line;
  const std::string header = std::string("# strata native experts v6: latent A-only") +
                             (layout.nvfp4 ? "" : ", Q3_K gu + shared colscale") +
                             " (expert_embd " + std::to_string(layout.latent) + ", expert_ff 640)";
  if (!std::getline(input, line) || (line != header && line != header + '\r'))
    throw WeightStoreError("incompatible Edge0 native_experts.txt header");
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    uint32_t index, gateUp, down;
    uint64_t offset, blob;
    if (!(input >> index >> gateUp >> down >> offset >> blob) || index != layer ||
        gateUp != (layout.nvfp4 ? 40u : 11u) || down != (layout.nvfp4 ? 40u : 20u) ||
        offset != layer * layout.experts || blob != layout.blob)
      throw WeightStoreError("invalid Edge0 native_experts.txt entry for layer " + std::to_string(layer));
  }
  if (input >> line) throw WeightStoreError("unexpected data after Edge0 expert table");
}

void readPacked(const WeightSource &source, uint32_t layer, std::span<uint8_t> bytes) {
  const uint64_t start = layer * bytes.size();
  parallelFor((bytes.size() + kLoadStepBytes - 1) / kLoadStepBytes, [&](size_t i, unsigned) {
    const uint64_t at = i * kLoadStepBytes;
    source.readFile(start + at, bytes.subspan(at, std::min<size_t>(kLoadStepBytes, bytes.size() - at)));
  });
  source.checkUnchanged();
}

// A half scale with every exponent bit set is infinite or NaN. Q8_0 and IQ4_NL put it first, Q3_K last.
void checkHalfScales(std::span<const uint8_t> data, size_t stride, size_t highByte) {
  for (size_t i = highByte; i < data.size(); i += stride)
    if ((data[i] & 0x7c) == 0x7c) throw WeightStoreError("non-finite Edge0 block scale");
}

StreamedBlocks blocksFor(const Layout &layout, const WeightSource &file) {
  StreamedBlocks result;
  result.blocks.resize(kLayers);
  for (uint32_t layer = 0; layer < kLayers; ++layer)
    result.blocks[layer].edge0 = {&file, layer * layout.experts, static_cast<uint32_t>(layout.blob)};
  return result;
}

} // namespace

void checkEdge0Expert(uint32_t latent, bool nvfp4, std::span<const uint8_t> expert) {
  if (expert.size() != ops::edge0ExpertBytes(latent, nvfp4)) throw WeightStoreError("invalid Edge0 expert length");
  if (nvfp4) {
    // v6 carries its own gate, up and down scales in a padded float4, not the trunk's dense.bin.
    std::array<float, 3> scales;
    std::memcpy(scales.data(), expert.data() + expert.size() - 4 * sizeof(float), sizeof(scales));
    for (float scale : scales)
      if (!std::isfinite(scale)) throw WeightStoreError("non-finite Edge0 NVFP4 scale");
  } else {
    const size_t gateUp = 2 * EDGE0_INTERMEDIATE * edge0_gate_row_bytes(latent, false);
    checkHalfScales(expert.first(gateUp), 110, 109);
    checkHalfScales(expert.subspan(gateUp), 18, 1);
  }
}

namespace {
struct Pack {
  Layout layout;
  WeightSource manifest, experts, projections, labels;
  std::array<std::optional<WeightSource>, kLayers> scales;

  Pack(const std::filesystem::path &directory, uint32_t latent, bool nvfp4, bool streamExperts)
      : layout{latent, nvfp4, streamExperts}, manifest(directory / "native_experts.txt"), experts(directory / "experts.bin"),
        projections(directory / "latent_dense_q8.bin"), labels(directory / "labels.bin") {
    if (latent != 1280 && latent != kMaxLatent) throw WeightStoreError("unsupported Edge0 latent width");
    checkManifest(manifest, layout);
    requireBytes(experts, kLayers * layout.experts);
    requireBytes(projections, kLayers * 2 * layout.projection);
    requireBytes(labels, kLayers * kLabels);
    if (!nvfp4)
      for (uint32_t layer = 0; layer < kLayers; ++layer) {
        auto &file = scales[layer].emplace(directory / "scales" / ("l" + std::to_string(layer) + ".f32"));
        requireBytes(file, layout.scales);
      }
  }

  void readTables(uint32_t layer, std::span<uint8_t> groups, std::span<uint8_t> inverse) const {
    labels.readFile(layer * kLabels, groups);
    labels.checkUnchanged();
    for (uint32_t group : std::span(reinterpret_cast<const uint32_t *>(groups.data()), kExperts))
      if (group >= EDGE0_GROUPS) throw WeightStoreError("invalid Edge0 group label in layer " + std::to_string(layer));
    if (layout.nvfp4) return;
    const auto &file = *scales[layer];
    file.readFile(0, inverse);
    file.checkUnchanged();
    for (float &value : std::span(reinterpret_cast<float *>(inverse.data()), layout.latent)) {
      if (!(value > 0) || !std::isfinite(value) || !std::isfinite(1.0f / value))
        throw WeightStoreError("invalid Edge0 column scale in " + file.path().string());
      value = 1.0f / value;
    }
  }

  void checkTables() const {
    alignas(uint32_t) std::array<uint8_t, kLabels> groups;
    alignas(float) std::array<uint8_t, kMaxLatent * sizeof(float)> inverse;
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      readTables(layer, groups, std::span(inverse).first(layout.scales));
  }

  void write(uint32_t layer, std::span<uint8_t> image) const {
    const auto header = weightFileHeader(kMagic, layer, layout.nvfp4);
    std::memcpy(image.data(), header.data(), header.size());
    readTables(layer, image.subspan(layout.labels, kLabels), image.subspan(layout.inverse, layout.scales));
    auto du = image.subspan(layout.d, 2 * layout.projection);
    readPacked(projections, layer, du);
    checkHalfScales(du, 34, 1);
    const auto packed = image.subspan(layout.packed, layout.streamExperts ? 0 : layout.experts);
    if (!packed.empty()) {
      readPacked(experts, layer, packed);
      parallelFor(kExperts, [&](size_t expert, unsigned) {
        checkEdge0Expert(layout.latent, layout.nvfp4, packed.subspan(expert * layout.blob, layout.blob));
      });
    }
    manifest.checkUnchanged();
    zeroUnwritten(image, {{0, header.size()}, {layout.d, du.size() + packed.size()}, {layout.labels, kLabels},
                          {layout.inverse, layout.scales}});
  }
};

} // namespace

void sizeEdge0Weights(StreamableWeights &weights, const std::filesystem::path &directory, ops::MoeShape shape,
                      bool nvfp4, bool streamExperts) {
  const Pack pack(directory, shape.edge0Latent, nvfp4, streamExperts);
  pack.checkTables();
  weights.loadedBytes += kLayers * pack.layout.bytes;
  if (!streamExperts) return;
  const Layout resident{shape.edge0Latent, nvfp4, false};
  // Resident packs use the router id directly, without a separate slot map.
  weights.expertBytes = kLayers * (resident.bytes - pack.layout.bytes);
  const auto blocks = blocksFor(pack.layout, pack.experts);
  weights.expertMinimumBytes = ExpertStore::minimumBytes(blocks, shape);
  weights.expertWholeStoreBytes = ExpertStore::wholeBytes(blocks, shape);
}

StreamedBlocks edge0ExpertBlocks(const std::filesystem::path &directory, uint32_t latent, bool nvfp4) {
  const Layout layout{latent, nvfp4, true};
  const WeightSource manifest(directory / "native_experts.txt");
  checkManifest(manifest, layout);
  auto file = std::make_shared<const WeightSource>(edge0ExpertPath(directory / "experts.bin"));
  requireBytes(*file, kLayers * layout.experts);
  auto blocks = blocksFor(layout, *file);
  blocks.checks.emplace_back([file] { file->checkUnchanged(); });
  blocks.sources = std::move(file);
  return blocks;
}

std::vector<ops::Edge0Weights>
loadEdge0Weights(WeightImages &images, const std::filesystem::path &directory,
                 uint32_t latent, bool nvfp4, bool streamExperts, std::vector<WeightFileRecord> &records) {
  auto pack = std::make_shared<const Pack>(directory, latent, nvfp4, streamExperts);
  if (images.released()) pack->checkTables();
  const Layout &layout = pack->layout;
  std::vector<ops::Edge0Weights> weights;
  weights.reserve(kLayers);
  for (uint32_t layer = 0; layer < kLayers; ++layer) {
    ImagePlan plan{.component = "target/edge0-" + std::to_string(layer) + ".bin",
                   .magic = kMagic,
                   .layer = layer,
                   .type = nvfp4,
                   .bytes = layout.bytes,
                   .write = [pack, layer](std::span<uint8_t> image, const metal::MetalBuffer &) {
                     pack->write(layer, image);
                   }};
    if (images.released()) {
      const auto header = weightFileHeader(plan.magic, layer, plan.type);
      auto fills = std::make_shared<std::vector<gguf::Fill>>();
      fills->push_back({0, {header.begin(), header.end()}});
      plan.planned = std::move(fills);
    }
    auto file = images.load(std::move(plan));
    auto &weight = weights.emplace_back();
    weight.d = file.section(layout.projection, "edge0-d");
    weight.u = file.section(layout.projection, "edge0-u");
    if (!streamExperts) weight.experts = file.section(layout.experts, "edge0-experts");
    weight.labels = file.section(kLabels, "edge0-labels");
    if (!nvfp4) weight.inverse = file.section(layout.scales, "edge0-inverse");
    weight.latent = latent;
    weight.nvfp4 = nvfp4;
    records.push_back(file.finish());
  }
  return weights;
}

} // namespace splash::model
