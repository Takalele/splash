#include "PaddleText.hpp"

#include "ops/BufferExtent.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint32_t kHidden = PADDLE_TEXT_HIDDEN, kWide = 3072, kBlock = 512;
constexpr uint32_t kQkv = PADDLE_TEXT_QKV_WIDTH, kQueries = PADDLE_TEXT_QUERY_WIDTH;
constexpr uint32_t kVocab = PADDLE_TEXT_VOCAB;
constexpr uint64_t kRowBytes = kHidden * kBf16Bytes;
static_assert(kWide >= kQkv);

enum Scratch : uint32_t { Hidden, Rotation, First, Second, ZeroBias };

std::array<uint64_t, 5> scratchLayout(uint32_t context) {
  if (!context || context > 131072) throw std::invalid_argument("invalid PaddleOCR text context");
  const uint64_t rows = DenseLinear::paddedRows(std::min(kBlock, context));
  const uint64_t work = rows * kWide * kBf16Bytes;
  return {rows * kRowBytes, rows * PADDLE_TEXT_HEAD * kBf16Bytes, work, work, kWide * kBf16Bytes};
}

void attention(CommandGraph &graph, const MetalBuffer &qkv, const MetalBuffer &kv, const MetalBuffer &out,
               uint32_t position, uint32_t rows) {
  graph.add("paddle_text_attention", {qkv, kv, out}, PaddleTextAttention{position, rows},
            {rows, rows == 1 ? PADDLE_TEXT_QUERY_HEADS : PADDLE_TEXT_KV_HEADS, 1});
}

} // namespace

uint64_t PaddleText::workspaceBytes(uint32_t context) {
  return ScratchArena::bytes(scratchLayout(context)) + uint64_t{context} * kvTokenBytes;
}

PaddleText::PaddleText(metal::MetalBackend &backend, const PaddleTensor &tensor, uint32_t context)
    : context_(context), dense_(backend.capabilities()), scratch_(backend, scratchLayout(context)),
      embeddings_(tensor("model.embed_tokens.weight", {kVocab, kHidden})),
      norm_(tensor("model.norm.weight", {kHidden})), head_(tensor("lm_head.weight", {kVocab, kHidden})) {
  for (uint32_t i = 0; i < PADDLE_TEXT_HEAD / 2; ++i)
    frequencies_.inverse[i] = 1.0F / std::pow(500000.0F, float(2 * i) / PADDLE_TEXT_HEAD);
  for (uint32_t index = 0; index < kLayers; ++index) {
    const std::string prefix = "model.layers." + std::to_string(index) + ".";
    const auto projection = [&](const char *name, uint32_t outputs, uint32_t inputs) {
      const std::string key = prefix + name + ".weight";
      DenseWeights weights{tensor(key, {outputs, inputs}), scratch_[ZeroBias]};
      DenseLinear::requireWeights(weights, outputs, inputs, key);
      return weights;
    };
    Layer &layer = layers_[index];
    layer.inputNorm = tensor(prefix + "input_layernorm.weight", {kHidden});
    layer.postNorm = tensor(prefix + "post_attention_layernorm.weight", {kHidden});
    layer.qkv = projection("self_attn.qkv_proj", kQkv, kHidden);
    layer.output = projection("self_attn.o_proj", kHidden, kQueries);
    layer.gate = projection("mlp.gate_proj", kWide, kHidden);
    layer.up = projection("mlp.up_proj", kWide, kHidden);
    layer.down = projection("mlp.down_proj", kHidden, kWide);
    layer.kv = backend.allocateBuffer(uint64_t{context} * PADDLE_TEXT_KV_WIDTH * kBf16Bytes,
                                      metal::BufferStorage::Private, "paddle-text-kv");
  }
}

void PaddleText::encode(CommandGraph &graph, const MetalBuffer &inputs, std::span<const PaddleOverlay> images,
                        uint32_t rows, uint32_t position, const MetalBuffer &logits) const {
  if (!rows || position > context_ || rows > context_ - position)
    throw std::invalid_argument("PaddleOCR text rows exceed context");
  constexpr uint64_t inputBytes = 4 * sizeof(uint32_t);
  requireBytes(inputs, rows * inputBytes, "PaddleOCR token and position");
  if (logits) requireBytes(logits, kVocab * sizeof(float), "PaddleOCR logits");
  uint32_t previous = 0;
  for (const PaddleOverlay &image : images) {
    if (!image.rows || image.first < previous || image.first >= rows || image.rows > rows - image.first)
      throw std::invalid_argument("invalid PaddleOCR image embedding range");
    requireBytes(image.embeddings, image.rows * kRowBytes, "PaddleOCR image embedding");
    previous = image.first + image.rows;
  }

  const auto project = [&](const DenseWeights &weights, uint32_t outputs, uint32_t width, const MetalBuffer &input,
                           const MetalBuffer &output, uint32_t count, DenseEpilogue epilogue = DenseEpilogue::None) {
    const char *vector = epilogue == DenseEpilogue::SiluGated ? "paddle_text_up" : "paddle_text_vector";
    if (count == 1 && !graph.preparesAlternates()) {
      graph.add(vector, {input, weights.weight, output}, width, {outputs / 8, 1, 1});
    } else {
      dense_.add(graph, weights, outputs, width, input, output, count, epilogue);
      graph.alternate(vector);
    }
  };
  const MetalBuffer &hidden = scratch_[Hidden], &rotation = scratch_[Rotation];
  for (uint32_t first = 0; first < rows; first += kBlock) {
    const uint32_t count = std::min(kBlock, rows - first), end = first + count;
    graph.add("paddle_text_embed", {inputs.from(first * inputBytes), embeddings_, hidden, rotation}, frequencies_,
              {count, 1, 1});
    while (!images.empty() && images.front().first < end) {
      const PaddleOverlay &image = images.front();
      const uint32_t start = std::max(first, image.first);
      const uint32_t stop = std::min(end, image.first + image.rows);
      RowCopy::add(graph, image.embeddings, {start - image.first, kHidden}, hidden, {start - first, kHidden},
                   stop - start, kHidden);
      if (stop < image.first + image.rows) break;
      images = images.subspan(1);
    }
    // Norm consumes the preceding projection in place. Each buffer alternates between narrow and wide rows.
    const MetalBuffer *a = &scratch_[First], *b = &scratch_[Second];
    graph.add("paddle_text_norm", {hidden, layers_.front().inputNorm, *a}, 0U, {count, 1, 1});
    for (uint32_t index = 0; index < kLayers; ++index) {
      const Layer &layer = layers_[index];
      project(layer.qkv, kQkv, kHidden, *a, *b, count);
      graph.add("paddle_text_rope", {*b, rotation, layer.kv}, position + first,
                {PADDLE_TEXT_QUERY_HEADS + PADDLE_TEXT_KV_HEADS, count, 1}, {PADDLE_TEXT_HEAD / 2, 1, 1});

      // Only the final token needs to pass the final layer's attention and MLP. A prefix needs only its KV.
      const bool last = index + 1 == kLayers;
      if (last && (end != rows || !logits)) break;
      const uint32_t skip = last ? count - 1 : 0, active = count - skip;
      const MetalBuffer residual = skip ? hidden.from(skip * kRowBytes) : hidden;
      attention(graph, skip ? b->from(uint64_t{skip} * kQkv * kBf16Bytes) : *b, layer.kv, *a,
                position + first + skip, active);
      project(layer.output, kHidden, kQueries, *a, *b, active);
      graph.add("paddle_text_norm", {residual, layer.postNorm, *b}, 1U, {active, 1, 1});
      project(layer.gate, kWide, kHidden, *b, *a, active);
      project(layer.up, kWide, kHidden, *b, *a, active, DenseEpilogue::SiluGated);
      project(layer.down, kHidden, kWide, *a, *b, active);
      graph.add("paddle_text_norm", {residual, last ? norm_ : layers_[index + 1].inputNorm, *b}, 1U, {active, 1, 1});
      if (last) graph.add("paddle_text_logits", {*b, head_, logits}, {kVocab / 8, 1, 1});
      std::swap(a, b);
    }
  }
}

} // namespace splash::ops
