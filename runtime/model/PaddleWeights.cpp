#include "model/PaddleWeights.hpp"

#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace splash::model {
namespace {

struct Inputs {
  const SafetensorsCheckpoint &checkpoint;
  std::unordered_set<const SourceTensor *> used{};

  const SourceTensor &require(const std::string &name, std::initializer_list<uint32_t> shape) {
    const SourceTensor &source = checkpoint.require(name);
    if (source.dtype != "BF16") throw WeightStoreError("PaddleOCR-VL tensor must be BF16: " + name);
    if (!std::equal(shape.begin(), shape.end(), source.shape.begin(), source.shape.end()))
      throw WeightStoreError("PaddleOCR-VL tensor shape mismatch: " + name);
    used.insert(&source);
    return source;
  }

  void checkRemaining() {
    // Interpolated positions and last_hidden_state bypass the packing table and the SigLIP pooling head.
    const auto unused = [&](const char *name, std::initializer_list<uint32_t> shape) {
      const std::string key = std::string("visual.vision_model.") + name;
      if (checkpoint.find(key)) require(key, shape);
    };
    unused("embeddings.packing_position_embedding.weight", {32768, 1152});
    unused("head.probe", {1, 1, 1152});
    unused("head.attention.in_proj_weight", {3456, 1152});
    unused("head.attention.in_proj_bias", {3456});
    unused("head.attention.out_proj.weight", {1152, 1152});
    unused("head.attention.out_proj.bias", {1152});
    unused("head.layernorm.weight", {1152});
    unused("head.layernorm.bias", {1152});
    unused("head.mlp.fc1.weight", {4304, 1152});
    unused("head.mlp.fc1.bias", {4304});
    unused("head.mlp.fc2.weight", {1152, 4304});
    unused("head.mlp.fc2.bias", {1152});
    for (const auto &name : checkpoint.names(""))
      if (!used.contains(checkpoint.find(name))) throw WeightStoreError("unexpected PaddleOCR-VL tensor: " + name);
    checkpoint.checkUnchanged();
  }
};

// Read straight into a disjoint batch of output rows. Where DenseLinear needs a wider stride, expand that batch
// backwards in place, keeping neither a CPU copy of the checkpoint nor per-thread staging buffers.
struct Read {
  const SourceTensor *source;
  uint64_t from, to;
  uint32_t rows, rowBytes, stride;
  uint64_t trailing = 0;

  void write(std::span<uint8_t> image) const {
    source->read(from, image.subspan(to, uint64_t{rows} * rowBytes));
    uint8_t *base = image.data() + to;
    if (stride != rowBytes) {
      for (uint32_t r = rows; r-- > 0;) {
        uint8_t *out = base + r * stride;
        if (r) std::memmove(out, base + r * rowBytes, rowBytes);
        std::memset(out + rowBytes, 0, stride - rowBytes);
      }
    }
    std::memset(base + rows * stride, 0, trailing);
  }
};

struct Section {
  std::string name;
  uint64_t offset;
  uint32_t rows, columns;
  uint64_t bytes() const { return kBFloat16Bytes * rows * columns; }
};

struct Image {
  Inputs &inputs;
  uint64_t bytes = 0;
  std::vector<Section> sections{};
  std::vector<Read> reads{};

  void append(const SourceTensor &source, uint32_t rows, uint32_t columns, uint32_t storedColumns) {
    const uint32_t rowBytes = columns * kBFloat16Bytes, stride = storedColumns * kBFloat16Bytes;
    const uint32_t batch = kLoadStepBytes / stride;
    for (uint32_t row = 0; row < rows; row += batch) {
      const uint32_t count = std::min(rows - row, batch);
      reads.push_back({&source, uint64_t{row} * rowBytes, bytes, count, rowBytes, stride});
      bytes += count * stride;
    }
  }

  void finish() {
    const Section &section = sections.back();
    const uint64_t next = alignWeightOffset(section.offset + section.bytes());
    reads.back().trailing = next - bytes; // padded rows and alignment
    bytes = next;
  }

  void add(std::string name, uint32_t rows, uint32_t columns = 1, uint32_t storedRows = 0,
           uint32_t storedColumns = 0) {
    const auto &source = columns == 1 ? inputs.require(name, {rows}) : inputs.require(name, {rows, columns});
    sections.push_back({std::move(name), bytes, storedRows ? storedRows : rows, storedColumns ? storedColumns : columns});
    append(source, rows, columns, sections.back().columns);
    finish();
  }

  void patch(const std::string &name) {
    // The convolution's input dimensions are already in flattened channel, row, column order.
    sections.push_back({name, bytes, 1152, 640});
    append(inputs.require(name, {1152, 3, 14, 14}), 1152, 3 * 14 * 14, 640);
    finish();
  }

  void qkv(const std::string &prefix, uint32_t q, uint32_t kv, uint32_t columns) {
    const char *suffix = columns == 1 ? "_proj.bias" : "_proj.weight";
    sections.push_back({prefix + "qkv" + suffix, bytes, q + 2 * kv, columns});
    for (char part : {'q', 'k', 'v'}) {
      const std::string name = prefix + part + suffix;
      const uint32_t rows = part == 'q' ? q : kv;
      const auto &source = columns == 1 ? inputs.require(name, {rows}) : inputs.require(name, {rows, columns});
      append(source, rows, columns, columns);
    }
    finish();
  }
};

struct Plan {
  Inputs inputs;
  Image text{inputs}, vision{inputs};

  explicit Plan(const SafetensorsCheckpoint &checkpoint) : inputs{checkpoint} {
    text.add("lm_head.weight", 103424, 1024);
    text.add("model.embed_tokens.weight", 103424, 1024);
    for (uint32_t i = 0; i < 18; ++i) {
      const std::string layer = "model.layers." + std::to_string(i) + ".";
      text.add(layer + "input_layernorm.weight", 1024);
      text.qkv(layer + "self_attn.", 2048, 256, 1024);
      text.add(layer + "self_attn.o_proj.weight", 1024, 2048);
      text.add(layer + "post_attention_layernorm.weight", 1024);
      text.add(layer + "mlp.gate_proj.weight", 3072, 1024);
      text.add(layer + "mlp.up_proj.weight", 3072, 1024);
      text.add(layer + "mlp.down_proj.weight", 1024, 3072);
    }
    text.add("model.norm.weight", 1024);

    const std::string tower = "visual.vision_model.";
    vision.patch(tower + "embeddings.patch_embedding.weight");
    vision.add(tower + "embeddings.patch_embedding.bias", 1152);
    vision.add(tower + "embeddings.position_embedding.weight", 729, 1152);
    for (uint32_t i = 0; i < 27; ++i) {
      const std::string layer = tower + "encoder.layers." + std::to_string(i) + ".";
      vision.add(layer + "layer_norm1.weight", 1152);
      vision.add(layer + "layer_norm1.bias", 1152);
      vision.qkv(layer + "self_attn.", 1152, 1152, 1152);
      vision.qkv(layer + "self_attn.", 1152, 1152, 1);
      vision.add(layer + "self_attn.out_proj.weight", 1152, 1152);
      vision.add(layer + "self_attn.out_proj.bias", 1152);
      vision.add(layer + "layer_norm2.weight", 1152);
      vision.add(layer + "layer_norm2.bias", 1152);
      vision.add(layer + "mlp.fc1.weight", 4304, 1152, 4352);
      vision.add(layer + "mlp.fc1.bias", 4304, 1, 4352);
      vision.add(layer + "mlp.fc2.weight", 1152, 4304, 0, 4352);
      vision.add(layer + "mlp.fc2.bias", 1152);
    }
    vision.add(tower + "post_layernorm.weight", 1152);
    vision.add(tower + "post_layernorm.bias", 1152);
    vision.add("mlp_AR.pre_norm.weight", 1152);
    vision.add("mlp_AR.pre_norm.bias", 1152);
    vision.add("mlp_AR.linear_1.weight", 4608, 4608);
    vision.add("mlp_AR.linear_1.bias", 4608);
    vision.add("mlp_AR.linear_2.weight", 1024, 4608);
    vision.add("mlp_AR.linear_2.bias", 1024);
    inputs.checkRemaining();
    if (text.bytes + vision.bytes != PaddleWeights::weightBytes)
      throw std::logic_error("PaddleOCR-VL image sizes differ from the memory plan");
  }
};

} // namespace

void PaddleWeights::inspect(const std::filesystem::path &target, SourceContents contents) {
  const SafetensorsCheckpoint checkpoint(target, contents);
  const Plan plan(checkpoint);
}

PaddleWeights::PaddleWeights(metal::MetalBackend &backend, const std::filesystem::path &target)
    : images_(backend, {}) {
  auto checkpoint = std::make_shared<const SafetensorsCheckpoint>(target);
  Plan plan(*checkpoint);
  const auto load = [&](Image &image, const char *label) {
    auto buffer = images_.loadBuffer(label, image.bytes,
        [checkpoint, reads = std::move(image.reads)](std::span<uint8_t> bytes, const metal::MetalBuffer &) {
          checkpoint->checkUnchanged();
          parallelFor(reads.size(), [&](size_t i, unsigned) { reads[i].write(bytes); });
          checkpoint->checkUnchanged();
        });
    for (Section &section : image.sections) {
      auto view = backend.view(buffer, section.offset, section.bytes());
      tensors_.emplace(std::move(section.name), Tensor{std::move(view), section.rows, section.columns});
    }
  };
  load(plan.text, "PaddleOCR-VL text");
  load(plan.vision, "PaddleOCR-VL vision");
}

metal::MetalBuffer PaddleWeights::tensor(std::string_view name, std::initializer_list<uint32_t> shape) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end()) throw WeightStoreError("missing PaddleOCR-VL image tensor: " + std::string(name));
  const Tensor &tensor = found->second;
  if (shape.size() != (tensor.columns == 1 ? 1u : 2u) || *shape.begin() != tensor.rows ||
      (tensor.columns != 1 && shape.begin()[1] != tensor.columns))
    throw WeightStoreError("PaddleOCR-VL image tensor shape mismatch: " + std::string(name));
  return tensor.view;
}

} // namespace splash::model
