#include "model/Edge0MtpWeights.hpp"

#include "model/GgufImage.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <cstring>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace splash::model {
namespace {

constexpr char kMagic[] = "EMTP0001";
constexpr uint32_t kVocabulary = Qwen4ExpLayout{}.vocabularySize;

struct Field {
  std::string_view name, kind;
  uint32_t rows, cols;
  metal::MetalBuffer &view;

  uint64_t bytes() const {
    const uint64_t elements = uint64_t{rows} * cols;
    return kind == "q8_0" ? elements / 32 * 34 : elements * (kind == "bf16" ? 2 : 4);
  }
};

// Keep the shape checks and the bindings together. Only the ranges on disk survive in the image writer.
using Fields = std::array<Field, 29>;
Fields denseFields(Edge0MtpWeights &w) {
  return {{
      {"fc_embedding.weight", "q8_0", 2560, 2560, w.fcEmbedding},
      {"fc_hidden.weight", "q8_0", 2560, 2560, w.fcHidden},
      {"hyper_connection_mixer.hc_norm.weight", "f32", 1, 10240, w.mixerHyper.norm},
      {"hyper_connection_mixer.input_mix_weight_down.weight", "bf16", 320, 10240, w.mixerHyper.down},
      {"hyper_connection_mixer.input_mix_weight_up.weight", "bf16", 10240, 320, w.mixerHyper.up},
      {"attn_hyper_connection.block_inject_weight.weight", "bf16", 4, 10240, w.attnHyper.inject},
      {"attn_hyper_connection.hc_norm.weight", "f32", 1, 10240, w.attnHyper.norm},
      {"attn_hyper_connection.input_mix_weight_down.weight", "bf16", 320, 10240, w.attnHyper.down},
      {"attn_hyper_connection.input_mix_weight_up.weight", "bf16", 10240, 320, w.attnHyper.up},
      {"mlp.gate.weight", "bf16", 512, 2560, w.moe.router},
      {"mlp.shared_expert.down_proj.weight", "q8_0", 2560, 640, w.moe.down},
      {"mlp.shared_expert.gate_proj.weight", "q8_0", 640, 2560, w.moe.gate},
      {"mlp.shared_expert.up_proj.weight", "q8_0", 640, 2560, w.moe.up},
      {"mlp.shared_expert_gate.weight", "bf16", 1, 2560, w.moe.sharedGate},
      {"mlp_hyper_connection.block_inject_weight.weight", "bf16", 4, 10240, w.mlpHyper.inject},
      {"mlp_hyper_connection.hc_norm.weight", "f32", 1, 10240, w.mlpHyper.norm},
      {"mlp_hyper_connection.input_mix_weight_down.weight", "bf16", 320, 10240, w.mlpHyper.down},
      {"mlp_hyper_connection.input_mix_weight_up.weight", "bf16", 10240, 320, w.mlpHyper.up},
      {"self_attn.indexer.index_qk_proj.weight", "q8_0", 640, 2560, w.indexQk},
      {"self_attn.indexer.k_layernorm.weight", "f32", 1, 128, w.indexKeyNorm},
      {"self_attn.indexer.q_layernorm.weight", "f32", 1, 128, w.indexQueryNorm},
      {"self_attn.k_norm.weight", "f32", 1, 256, w.keyNorm},
      {"self_attn.k_proj.weight", "q8_0", 512, 2560, w.key},
      {"self_attn.o_proj.weight", "q8_0", 2560, 6144, w.output},
      {"self_attn.q_norm.weight", "f32", 1, 256, w.queryNorm},
      {"self_attn.q_proj.weight", "q8_0", 12288, 2560, w.query},
      {"self_attn.v_proj.weight", "q8_0", 512, 2560, w.value},
      {"pre_fc_norm_embedding.weight", "f32", 1, 2560, w.preFcNormEmbedding},
      {"pre_fc_norm_hidden.weight", "f32", 1, 10240, w.preFcNormHidden},
  }};
}

struct Range {
  uint64_t offset = 0, bytes = 0;
  std::string_view kind;
};
using Ranges = std::array<Range, std::tuple_size_v<Fields>>;

uint64_t readManifest(const WeightSource &source, const Fields &fields, Ranges &ranges) {
  if (source.bytes() > kBlockReadBytes) throw WeightStoreError("oversized Edge0 MTP dense.txt");
  std::string text(source.bytes(), '\0');
  source.readFile(0, {reinterpret_cast<uint8_t *>(text.data()), text.size()});
  source.checkUnchanged();
  std::istringstream input(std::move(text));
  std::string line, name, kind, extra;
  uint64_t end = 0;
  while (std::getline(input, line)) {
    std::istringstream row(std::move(line));
    int64_t rows, cols, offset, bytes;
    if (!(row >> name >> kind >> rows >> cols >> offset >> bytes) || row >> extra)
      throw WeightStoreError("invalid Edge0 MTP dense.txt row");
    const auto field = std::find_if(fields.begin(), fields.end(), [&](const Field &f) { return f.name == name; });
    if (field == fields.end()) throw WeightStoreError("unknown Edge0 MTP dense.txt tensor: " + name);
    Range &range = ranges[field - fields.begin()];
    // The packer aligns each successive tensor to 256 bytes. Advance by checked shapes, not untrusted sizes.
    const uint64_t start = (end + 255) & ~uint64_t{255};
    if (range.bytes || field->kind != kind || field->rows != rows || field->cols != cols ||
        start != uint64_t(offset) || field->bytes() != uint64_t(bytes))
      throw WeightStoreError("invalid Edge0 MTP dense.txt entry: " + name);
    range = {start, field->bytes(), field->kind};
    end = start + range.bytes;
  }
  for (size_t i = 0; i < fields.size(); ++i)
    if (!ranges[i].bytes) throw WeightStoreError("missing Edge0 MTP dense.txt tensor: " + std::string(fields[i].name));
  return end;
}

void readPacked(const WeightSource &file, std::span<uint8_t> bytes) {
  parallelFor((bytes.size() + kLoadStepBytes - 1) / kLoadStepBytes, [&](size_t i, unsigned) {
    const uint64_t offset = i * kLoadStepBytes;
    file.readFile(offset, bytes.subspan(offset, std::min<size_t>(kLoadStepBytes, bytes.size() - offset)));
  });
}

// All-ones exponents denote NaNs and infinities. For F32, inspect the high word as BF16.
void checkFinite(std::span<const uint8_t> data, size_t stride, uint16_t exponent) {
  const auto words = std::span(reinterpret_cast<const uint16_t *>(data.data()), data.size() / sizeof(uint16_t));
  for (size_t i = 0; i < words.size(); i += stride)
    if ((words[i] & exponent) == exponent) throw WeightStoreError("non-finite Edge0 MTP weight or scale");
}

struct Pack {
  WeightSource manifest, dense, experts, vocab;
  Ranges ranges{};
  const uint64_t denseStart = kWeightFileAlignment;
  const uint64_t expertsStart = denseStart + alignWeightOffset(dense.bytes());
  const uint64_t vocabStart = expertsStart + alignWeightOffset(ops::kEdge0MtpExpertsBytes);
  const uint64_t bytes = vocabStart + alignWeightOffset(vocab.bytes());

  Pack(const std::filesystem::path &directory, const Fields &fields)
      : manifest(directory / "dense.txt"), dense(directory / "dense.bin"), experts(directory / "experts.bin"),
        vocab(directory / "draft_vocab.bin") {
    if (readManifest(manifest, fields, ranges) != dense.bytes()) throw WeightStoreError("wrong Edge0 MTP dense.bin size");
    if (experts.bytes() != ops::kEdge0MtpExpertsBytes) throw WeightStoreError("wrong Edge0 MTP experts.bin size");
    if (!vocab.bytes() || vocab.bytes() % sizeof(uint32_t) || vocab.bytes() > kVocabulary * sizeof(uint32_t))
      throw WeightStoreError("wrong Edge0 MTP draft_vocab.bin size");
  }

  uint32_t vocabCount() const { return static_cast<uint32_t>(vocab.bytes() / sizeof(uint32_t)); }

  void readVocab(std::span<uint8_t> data) const {
    vocab.readFile(0, data);
    vocab.checkUnchanged();
    std::bitset<kVocabulary> seen;
    for (uint32_t id : std::span(reinterpret_cast<const uint32_t *>(data.data()), vocabCount())) {
      if (id >= kVocabulary) throw WeightStoreError("out-of-range Edge0 MTP draft_vocab.bin id");
      if (seen[id]) throw WeightStoreError("duplicate Edge0 MTP draft_vocab.bin id");
      seen.set(id);
    }
  }

  void checkVocab() const {
    const auto ids = std::make_unique_for_overwrite<uint8_t[]>(vocab.bytes());
    readVocab({ids.get(), vocab.bytes()});
  }

  void checkUnchanged() const {
    manifest.checkUnchanged();
    dense.checkUnchanged();
    experts.checkUnchanged();
    vocab.checkUnchanged();
  }

  void write(std::span<uint8_t> image) const {
    const auto header = weightFileHeader(kMagic, 0, vocabCount());
    std::memcpy(image.data(), header.data(), header.size());
    readVocab(image.subspan(vocabStart, vocab.bytes()));
    const auto rows = image.subspan(denseStart, dense.bytes());
    readPacked(dense, rows);
    parallelFor(ranges.size(), [&](size_t i, unsigned) {
      const Range &range = ranges[i];
      const auto data = rows.subspan(range.offset, range.bytes);
      if (range.kind == "q8_0") checkFinite(data, 17, 0x7c00);
      else if (range.kind == "bf16") checkFinite(data, 1, 0x7f80);
      else checkFinite(data.subspan(2), 2, 0x7f80);
    });
    const auto packed = image.subspan(expertsStart, experts.bytes());
    readPacked(experts, packed);
    parallelFor(EDGE0_EXPERTS, [&](size_t i, unsigned) {
      const auto expert = packed.subspan(i * sizeof(Edge0MtpExpert), sizeof(Edge0MtpExpert));
      checkFinite(expert.subspan(offsetof(Edge0MtpExpert, gate_up_scales)), 1, 0x7c00);
    });
    checkUnchanged();
    zeroUnwritten(image, {{0, header.size()}, {denseStart, rows.size()}, {expertsStart, packed.size()},
                          {vocabStart, vocab.bytes()}});
  }
};

} // namespace

uint64_t edge0MtpWeightBytes(const std::filesystem::path &directory) {
  Edge0MtpWeights weights;
  const Pack pack(directory, denseFields(weights));
  pack.checkVocab();
  return pack.bytes;
}

Edge0MtpWeights loadEdge0MtpWeights(WeightImages &images, const std::filesystem::path &directory,
                                   std::vector<WeightFileRecord> &records) {
  Edge0MtpWeights weights;
  const Fields fields = denseFields(weights);
  auto pack = std::make_shared<const Pack>(directory, fields);
  weights.vocabCount = pack->vocabCount();
  ImagePlan plan{.component = "draft/edge0-mtp.bin",
                 .magic = kMagic,
                 .type = weights.vocabCount,
                 .bytes = pack->bytes,
                 .write = [pack](std::span<uint8_t> image, const metal::MetalBuffer &) { pack->write(image); },
                 .validateSource = [pack] { pack->checkUnchanged(); }};
  if (images.released()) {
    pack->checkVocab();
    const auto header = weightFileHeader(plan.magic, plan.layer, plan.type);
    auto fills = std::make_shared<std::vector<gguf::Fill>>();
    fills->push_back({0, {header.begin(), header.end()}});
    plan.planned = std::move(fills);
  }
  auto file = images.load(std::move(plan));
  const auto dense = file.section(pack->dense.bytes(), "edge0-mtp-dense");
  for (size_t i = 0; i < fields.size(); ++i) {
    const Range &range = pack->ranges[i];
    fields[i].view = file.view(dense, range.offset, range.bytes);
  }
  weights.moe.experts = file.section(pack->experts.bytes(), "edge0-mtp-experts");
  weights.vocabIds = file.section(pack->vocab.bytes(), "edge0-mtp-vocabulary");
  records.push_back(file.finish());
  return weights;
}

} // namespace splash::model
