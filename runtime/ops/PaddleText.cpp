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
constexpr uint64_t kInputBytes = 4 * sizeof(uint32_t), kLogitBytes = kVocab * sizeof(float);
static_assert(kWide >= kQkv);

enum Scratch : uint32_t { Hidden, Rotation, First, Second, ZeroBias };

std::array<uint64_t, 5> scratchLayout(uint32_t context, uint32_t lanes) {
  if (!context || context > 131072) throw std::invalid_argument("invalid PaddleOCR text context");
  if (!lanes || lanes > PADDLE_TEXT_MAX_LANES) throw std::invalid_argument("invalid PaddleOCR lane count");
  const uint64_t rows = DenseLinear::paddedRows(std::max(lanes, std::min(kBlock, context)));
  const uint64_t work = rows * kWide * kBf16Bytes;
  return {rows * kRowBytes, rows * PADDLE_TEXT_HEAD * kBf16Bytes, work, work, kWide * kBf16Bytes};
}

} // namespace

uint64_t PaddleText::workspaceBytes(uint32_t context, uint32_t lanes) {
  return ScratchArena::bytes(scratchLayout(context, lanes)) + uint64_t{context} * lanes * kvTokenBytes;
}

PaddleText::PaddleText(metal::MetalBackend &backend, const PaddleTensor &tensor, uint32_t context, uint32_t lanes)
    : context_(context), lanes_(lanes), dense_(backend.capabilities()), scratch_(backend, scratchLayout(context, lanes)),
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
    layer.kv = backend.allocateBuffer(uint64_t{context} * lanes * PADDLE_TEXT_KV_WIDTH * kBf16Bytes,
                                      metal::BufferStorage::Private, "paddle-text-kv");
  }
}

void PaddleText::encode(CommandGraph &graph, const MetalBuffer &inputs, std::span<const PaddleOverlay> images,
                        uint32_t rows, uint32_t position, const MetalBuffer &logits, uint32_t lane) const {
  if (lane >= lanes_) throw std::invalid_argument("invalid PaddleOCR lane");
  if (!rows || position > context_ || rows > context_ - position)
    throw std::invalid_argument("PaddleOCR text rows exceed context");
  requireBytes(inputs, rows * kInputBytes, "PaddleOCR token and position");
  if (logits) requireBytes(logits, kLogitBytes, "PaddleOCR logits");
  uint32_t previous = 0;
  for (const PaddleOverlay &image : images) {
    if (!image.rows || image.first < previous || image.first >= rows || image.rows > rows - image.first)
      throw std::invalid_argument("invalid PaddleOCR image embedding range");
    requireBytes(image.embeddings, image.rows * kRowBytes, "PaddleOCR image embedding");
    previous = image.first + image.rows;
  }

  const MetalBuffer noLogits;
  const MetalBuffer &hidden = scratch_[Hidden], &rotation = scratch_[Rotation];
  for (uint32_t first = 0; first < rows; first += kBlock) {
    const uint32_t count = std::min(kBlock, rows - first), end = first + count;
    graph.add("paddle_text_embed", {inputs.from(first * kInputBytes), embeddings_, hidden, rotation}, frequencies_,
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
    layers(graph, count, {count, {{lane * context_, position + first}}}, end == rows ? logits : noLogits);
  }
}

void PaddleText::decode(CommandGraph &graph, const MetalBuffer &inputs, std::span<const PaddleDecodeRow> rows,
                        const MetalBuffer &logits) const {
  if (rows.empty() || rows.size() > lanes_) throw std::invalid_argument("invalid PaddleOCR decode batch");
  const uint32_t count = static_cast<uint32_t>(rows.size());
  requireBytes(inputs, count * kInputBytes, "PaddleOCR token and position");
  requireBytes(logits, count * kLogitBytes, "PaddleOCR logits");
  PaddleTextAttention layout{1, {}};
  uint32_t used = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const auto [lane, position] = rows[i];
    if (lane >= lanes_ || position >= context_ || (used & (1u << lane)))
      throw std::invalid_argument("invalid or duplicate PaddleOCR decode lane or position");
    used |= 1u << lane;
    layout.cache[i] = {lane * context_, position};
  }
  graph.add("paddle_text_embed", {inputs, embeddings_, scratch_[Hidden], scratch_[Rotation]}, frequencies_,
            {count, 1, 1});
  layers(graph, count, layout, logits);
}

void PaddleText::layers(CommandGraph &graph, uint32_t count, PaddleTextAttention layout,
                        const MetalBuffer &logits) const {
  const auto project = [&](const DenseWeights &weights, uint32_t outputs, uint32_t width, const MetalBuffer &input,
                           const MetalBuffer &output, uint32_t rows, DenseEpilogue epilogue = DenseEpilogue::None) {
    const char *vector = epilogue == DenseEpilogue::SiluGated ? "paddle_text_up" : "paddle_text_vector";
    if (layout.rowsPerLane == 1 && !graph.preparesAlternates()) {
      graph.add(vector, {input, weights.weight, output}, PaddleTextProjection{width, outputs, rows},
                {outputs / 8, 1, 1});
    } else {
      dense_.add(graph, weights, outputs, width, input, output, rows, epilogue);
      graph.alternate(vector);
    }
  };
  // Norm consumes the preceding projection in place. Each buffer alternates between narrow and wide rows.
  const MetalBuffer &hidden = scratch_[Hidden];
  const MetalBuffer *a = &scratch_[First], *b = &scratch_[Second];
  graph.add("paddle_text_norm", {hidden, layers_.front().inputNorm, *a}, 0U, {count, 1, 1});
  for (uint32_t index = 0; index < kLayers; ++index) {
    const Layer &layer = layers_[index];
    project(layer.qkv, kQkv, kHidden, *a, *b, count);
    graph.add("paddle_text_rope", {*b, scratch_[Rotation], layer.kv}, layout,
              {PADDLE_TEXT_QUERY_HEADS + PADDLE_TEXT_KV_HEADS, count, 1}, {PADDLE_TEXT_HEAD / 2, 1, 1});

    // Only the last token of each lane needs final-layer attention and MLP. A prefix needs only its KV.
    const bool last = index + 1 == kLayers;
    if (last && !logits) break;
    const uint32_t skip = last ? layout.rowsPerLane - 1 : 0, active = count - skip;
    if (skip) {
      layout.cache[0].position += skip;
      layout.rowsPerLane = 1;
    }
    const MetalBuffer residual = skip ? hidden.from(skip * kRowBytes) : hidden;
    graph.add("paddle_text_attention", {skip ? b->from(uint64_t{skip} * kQkv * kBf16Bytes) : *b, layer.kv, *a},
              layout, {active, layout.rowsPerLane == 1 ? PADDLE_TEXT_QUERY_HEADS : PADDLE_TEXT_KV_HEADS, 1});
    project(layer.output, kHidden, kQueries, *a, *b, active);
    graph.add("paddle_text_norm", {residual, layer.postNorm, *b}, 1U, {active, 1, 1});
    project(layer.gate, kWide, kHidden, *b, *a, active);
    project(layer.up, kWide, kHidden, *b, *a, active, DenseEpilogue::SiluGated);
    project(layer.down, kHidden, kWide, *a, *b, active);
    graph.add("paddle_text_norm", {residual, last ? norm_ : layers_[index + 1].inputNorm, *b}, 1U, {active, 1, 1});
    if (last)
      graph.add("paddle_text_logits", {*b, head_, logits}, PaddleTextProjection{kHidden, kVocab, active},
                {kVocab / 8, 1, 1});
    std::swap(a, b);
  }
}

} // namespace splash::ops
