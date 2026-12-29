#include "PaddleVision.hpp"

#include "metal/abi/DenseAttention.h"
#include "metal/abi/PaddleVision.h"
#include "metal/abi/Vision.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;

constexpr uint32_t kHidden = SPLASH_PADDLE_VISION_HIDDEN, kHeadDim = SPLASH_PADDLE_VISION_HEAD_DIM;
constexpr uint32_t kHeads = kHidden / kHeadDim, kQkDim = splash_dense_attention_padded(kHeadDim);
constexpr uint32_t kPatchColumns = SPLASH_PADDLE_VISION_PATCH_COLUMNS;
constexpr uint32_t kPositionSide = SPLASH_PADDLE_VISION_POSITION_SIDE;
constexpr uint32_t kLayers = 27, kMlp = 4352, kMerged = 4 * kHidden, kOutput = 1024;
static_assert(kHeads == 16 && kHeadDim == 72 && kHidden == 1152, "vision_qkv_prepare geometry");

// Rows holds the patches, normalized rows, queries and residual updates in turn. Wide holds the qkv projection,
// attention output and MLP activations. Both must fit full tiles of the 2 x 2 projector even for the smallest grid.
std::array<uint64_t, 7> scratchLayout(uint32_t maxPatches) {
  requireEncoderPatches(maxPatches);
  if (maxPatches > 8192) throw std::invalid_argument("PaddleOCR vision takes at most 8192 patches");
  const uint64_t rows = DenseLinear::paddedRows(maxPatches);
  const uint64_t heads = uint64_t{kHeads} * DenseAttention::paddedKeys(maxPatches);
  const uint64_t merged = uint64_t{kMerged} * DenseLinear::paddedRows(maxPatches / 4);
  return {
      uint64_t{maxPatches} * kHidden * kBf16Bytes,    // Hidden
      uint64_t{maxPatches} * kHeadDim * kFloatBytes,  // RopeCos
      uint64_t{maxPatches} * kHeadDim * kFloatBytes,  // RopeSin
      std::max(heads * kQkDim, merged) * kBf16Bytes,  // Rows
      std::max(rows * kMlp, merged) * kBf16Bytes,     // Wide
      heads * kQkDim * kBf16Bytes,                    // Keys
      heads * kHeadDim * kBf16Bytes,                  // Values
  };
}

} // namespace

uint64_t PaddleVision::workspaceBytes(uint32_t maxPatches) {
  static_assert(std::tuple_size_v<decltype(scratchLayout(maxPatches))> == static_cast<size_t>(Scratch::Count));
  return ScratchArena::bytes(scratchLayout(maxPatches));
}

PaddleVision::PaddleVision(metal::MetalBackend &backend, const PaddleTensor &tensor, uint32_t maxPatches)
    : maxPatches_(maxPatches), dense_(backend.capabilities()), attention_(backend.capabilities()),
      arena_(backend, scratchLayout(maxPatches)) {
  const auto layerNorm = [&](const std::string &name) {
    LayerNormWeights weights{tensor(name + ".weight", {kHidden}), tensor(name + ".bias", {kHidden})};
    Normalization::requireLayer(weights, kHidden, name);
    return weights;
  };
  // The loader stacks Q, K, V in that order and pads the 588 patch features and 4304 MLP units to whole tiles.
  const auto linear = [&](const std::string &name, uint32_t outputs, uint32_t inputs) {
    DenseWeights weights{tensor(name + ".weight", {outputs, inputs}), tensor(name + ".bias", {outputs})};
    DenseLinear::requireWeights(weights, outputs, inputs, name);
    return weights;
  };
  const std::string tower = "visual.vision_model.";
  patch_ = linear(tower + "embeddings.patch_embedding", kHidden, kPatchColumns);
  positions_ = tensor(tower + "embeddings.position_embedding.weight", {kPositionSide * kPositionSide, kHidden});
  blocks_.reserve(kLayers);
  for (uint32_t i = 0; i < kLayers; ++i) {
    const std::string prefix = tower + "encoder.layers." + std::to_string(i) + ".";
    VisionBlock &block = blocks_.emplace_back();
    block.norm1 = layerNorm(prefix + "layer_norm1");
    block.qkv = linear(prefix + "self_attn.qkv_proj", 3 * kHidden, kHidden);
    block.projection = linear(prefix + "self_attn.out_proj", kHidden, kHidden);
    block.norm2 = layerNorm(prefix + "layer_norm2");
    block.upProjection = linear(prefix + "mlp.fc1", kMlp, kHidden);
    block.downProjection = linear(prefix + "mlp.fc2", kHidden, kMlp);
  }
  postNorm_ = layerNorm(tower + "post_layernorm");
  projectorNorm_ = layerNorm("mlp_AR.pre_norm");
  projectorUp_ = linear("mlp_AR.linear_1", kMerged, kMerged);
  projectorDown_ = linear("mlp_AR.linear_2", kOutput, kMerged);
}

void PaddleVision::encode(CommandGraph &graph, ImageGrid grid, const MetalBuffer &pixels,
                          const MetalBuffer &embeddings) const {
  if (!grid.valid() || grid.frames != 1 || grid.patches() > maxPatches_)
    throw std::invalid_argument("invalid PaddleOCR image grid");
  const auto patches = static_cast<uint32_t>(grid.patches());
  const uint32_t padded = DenseAttention::paddedKeys(patches), merged = grid.mergedTokens();
  requireBytes(pixels, grid.pixelBytes(SPLASH_PADDLE_VISION_PATCH), "image pixel");
  requireBytes(embeddings, uint64_t{merged} * kOutput * kBf16Bytes, "image embedding");

  const MetalBuffer &hidden = scratch(Scratch::Hidden), &rows = scratch(Scratch::Rows), &wide = scratch(Scratch::Wide);
  const MetalBuffer &cos = scratch(Scratch::RopeCos), &sin = scratch(Scratch::RopeSin);
  const MetalBuffer &keys = scratch(Scratch::Keys), &values = scratch(Scratch::Values);
  const DenseAttentionTensors planes{{rows, padded * kQkDim, kQkDim}, {keys, padded * kQkDim, kQkDim},
                                     {values, padded * kHeadDim, kHeadDim}, {wide, kHeadDim, kHidden}};
  const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
  const auto norm = [&](const MetalBuffer &input, const LayerNormWeights &weights, const MetalBuffer &output,
                        float epsilon = 1e-6F) {
    Normalization::addLayer(graph, input, weights, output, kHidden, patches, epsilon,
                            FloatOutput::BFloat16, FloatOutput::BFloat16);
  };
  const auto addResidual = [&](const MetalBuffer &update) {
    graph.add("paddle_vision_residual", {hidden, update}, {patches, 1, 1});
  };

  // Consume the entire raster first so the caller may reuse its bytes for the final embeddings.
  graph.add("paddle_vision_prepare", {pixels, positions_, rows, hidden, cos, sin},
            VisionGridParams{grid.height, grid.width}, {patches, 1, 1});
  dense_.add(graph, patch_, kHidden, kPatchColumns, rows, wide, patches);
  addResidual(wide);
  for (const VisionBlock &block : blocks_) {
    norm(hidden, block.norm1, rows);
    dense_.add(graph, block.qkv, 3 * kHidden, kHidden, rows, wide, patches);
    graph.add("vision_qkv_prepare", {wide, cos, sin, rows, keys, values}, VisionQkvParams{patches, padded},
              {padded, 1, 1});
    attention_.add(graph, planes, kHeads, kHeadDim, patches, scale);
    dense_.add(graph, block.projection, kHidden, kHidden, wide, rows, patches);
    addResidual(rows);
    norm(hidden, block.norm2, rows);
    dense_.add(graph, block.upProjection, kMlp, kHidden, rows, wide, patches, DenseEpilogue::GeluTanh);
    dense_.add(graph, block.downProjection, kHidden, kMlp, wide, rows, patches);
    addResidual(rows);
  }

  // Generation asks for the unpooled last hidden state. Normalize each patch twice before viewing every four
  // consecutive rows as [top left, top right, bottom left, bottom right] in one projector input.
  norm(hidden, postNorm_, wide);
  norm(wide, projectorNorm_, rows, 1e-5F);
  dense_.add(graph, projectorUp_, kMerged, kMerged, rows, wide, merged, DenseEpilogue::GeluErf);
  dense_.add(graph, projectorDown_, kOutput, kMerged, wide, embeddings, merged);
}

} // namespace splash::ops
