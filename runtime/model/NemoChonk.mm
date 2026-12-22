#include "model/NemoChonk.hpp"

#include "metal/abi/DraftAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Sampling.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/trellis.h"
#include "model/DFlashDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/LatentExpertStore.hpp"
#include "model/Model.hpp"
#include "model/SafetensorsCheckpoint.hpp"
#include "model/WeightImages.hpp"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/Embedding.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/HybridText.hpp"
#include "ops/Pixtral.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"
#include "ops/SparseSelect.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace splash::model {
namespace {

using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using ops::TextMatrix;

constexpr std::string_view kLayers = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

struct Delta final {
  TextMatrix input, output;
  ops::DeltaProductWeights weights;
  TextMatrix decayBeta{};
};

struct Mixer final {
  ops::WideReader reader;
  ops::WideWriter writer;
  std::variant<Delta, ops::SparseWeights> attention;
};

struct Shortcut final {
  ops::WideReader reader;
  ops::LatentWeights weights;
};

struct FeedForward final {
  ops::WideReader reader;
  ops::WideWriter writer;
  TextMatrix up, down;
  std::optional<Shortcut> shortcut;
};

struct Layer final {
  std::optional<Mixer> mixer;
  std::optional<FeedForward> ffn;
};

struct Weights final {
  TextMatrix embedding;
  std::vector<Layer> layers;
  ops::WideReader readout;
  TextMatrix output;
  ops::DraftHeadMatrix draftOutput;
  ops::PredictionWeights predictor;
};

void checkParameters(const std::filesystem::path &directory, bool vision) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@((directory / "params.json").c_str())];
    id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![root isKindOfClass:NSDictionary.class]) throw WeightStoreError("invalid Nano params.json");
    auto section = [&](NSString *key) -> NSDictionary * {
      if (![root[key] isKindOfClass:NSDictionary.class]) throw WeightStoreError("missing Nano configuration");
      return root[key];
    };
    if (vision) {
      NSDictionary *v = section(@"vision_encoder");
      if (![v[@"image_token_id"] isEqual:@10] || ![v[@"image_break_token_id"] isEqual:@12] ||
          ![v[@"image_end_token_id"] isEqual:@13] || ![v[@"patch_size"] isEqual:@(ops::Pixtral::patch)] ||
          ![v[@"hidden_size"] isEqual:@(ops::Pixtral::hidden)] || ![v[@"num_hidden_layers"] isEqual:@30] ||
          ![v[@"num_attention_heads"] isEqual:@16] || ![v[@"intermediate_size"] isEqual:@(ops::Pixtral::intermediate)] ||
          ![v[@"max_image_size"] isEqual:@1540] || ![v[@"mm_projector_id"] isEqual:@"patch_merge"] ||
          ![v[@"spatial_merge_size"] isEqual:@2] || ![v[@"rope_theta"] isEqual:@10000] ||
          ![v[@"add_pre_mm_projector_layer_norm"] isEqual:@YES] || ![v[@"adapter_bias"] isEqual:@NO] ||
          ![v[@"projector_gelu_tanh_approximate"] isEqual:@YES])
        throw WeightStoreError("unsupported Pixtral configuration");
    }
    NSDictionary *index = section(@"dsa"), *delta = section(@"gdp"), *moe = section(@"moe");
    NSDictionary *mtp = section(@"mtp");
    id mtpIndex = mtp[@"dsa"];
    if (![mtpIndex isKindOfClass:NSDictionary.class] || ![mtp[@"n_layers"] isEqual:@1] ||
        ![mtp[@"depth"] isEqual:@(NemoChonk::predictionDepth)] || ![mtp[@"is_moe"] isEqual:@YES] ||
        ![mtp[@"norm_strategy"] isEqual:@"megatron"] || ![mtp[@"target_activation_layers"] isEqual:@"-1"] ||
        ![mtp[@"shortcut_moe"] isEqual:@YES] || ![mtp[@"nope"] isEqual:@"nope"] ||
        ![mtpIndex[@"fp8_kv_cache"] isEqual:@NO] || ![mtpIndex[@"fp8_indexer"] isEqual:@YES] ||
        ![mtpIndex[@"topk"] isEqual:@(SPARSE_KEYS)] || ![mtpIndex[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] ||
        ![mtpIndex[@"n_heads"] isEqual:@(SPARSE_INDEX_HEADS)] || ![mtpIndex[@"norm_eps"] isEqual:@1e-6])
      throw WeightStoreError("unsupported Nano predictor configuration");
    if (![root[@"dim"] isEqual:@(WIDE_WIDTH)] || ![root[@"vocab_size"] isEqual:@(NemoChonk::vocabulary)] ||
        ![root[@"n_layers"] isEqual:@(kLayers.size())] || ![root[@"hybrid_layer_pattern"] isEqual:@(kLayers.data())] ||
        ![root[@"max_position_embeddings"] isEqual:@(NemoChonk::maximumContext)] ||
        ![root[@"head_dim"] isEqual:@(SPARSE_MQA_WIDTH)] || ![root[@"n_heads"] isEqual:@(SPARSE_QUERY_HEADS)] ||
        ![root[@"n_kv_heads"] isEqual:@1] || ![root[@"nope"] isEqual:@"nope"] ||
        ![root[@"norm_eps"] isEqual:@1e-5] || ![root[@"squared_relu_tanh_clamp_scale"] isEqual:@16] ||
        ![index[@"topk"] isEqual:@(SPARSE_KEYS)] || ![index[@"n_heads"] isEqual:@(SPARSE_INDEX_HEADS)] ||
        ![index[@"head_dim"] isEqual:@(SPARSE_INDEX_WIDTH)] || ![index[@"norm_eps"] isEqual:@1e-6] ||
        ![index[@"fp8_indexer"] isEqual:@YES] || ![index[@"fp8_kv_cache"] isEqual:@YES] ||
        ![delta[@"num_householder"] isEqual:@(GDP_STEPS)] || ![delta[@"conv_kernel_size"] isEqual:@(GDP_TAPS)] ||
        ![delta[@"n_qk_heads"] isEqual:@(GDP_HEADS)] || ![delta[@"n_v_heads"] isEqual:@(GDP_HEADS)] ||
        ![delta[@"qk_head_dim"] isEqual:@(GDP_KEY)] || ![delta[@"v_head_dim"] isEqual:@(GDP_VALUE)] ||
        ![moe[@"num_experts"] isEqual:@(LATENT_EXPERTS)] || ![moe[@"num_experts_per_tok"] isEqual:@(LATENT_ROUTES)] ||
        ![moe[@"expert_latent_dim"] isEqual:@(LATENT_WIDTH)] || ![moe[@"expert_hidden_dim"] isEqual:@(LATENT_HIDDEN)] ||
        ![moe[@"routed_scale"] isEqual:@3.16] || ![moe[@"shortcut_moe_pos1"] isEqual:@YES])
      throw WeightStoreError("unsupported Nano checkpoint geometry");
  }
}

MetalBuffer shared(MetalBackend &backend, uint64_t bytes, std::string_view label) {
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
}

uint16_t floatToBf16(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}

float bf16ToFloat(uint16_t b) noexcept {
  const uint32_t u = uint32_t{b} << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void quantizeBf16RowToSplitQ8(const uint16_t *src, int8_t *dstCode, uint16_t *dstScale, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    float vals[32];
    float maxAbs = 0.0f;
    for (uint32_t k = 0; k < 32u; ++k) {
      const float f = bf16ToFloat(src[b * 32u + k]);
      vals[k] = f;
      const float a = std::fabs(f);
      if (a > maxAbs) maxAbs = a;
    }
    const uint16_t bfScale = floatToBf16(maxAbs / 127.0f);
    dstScale[b] = bfScale;
    const float roundedScale = bf16ToFloat(bfScale);
    const float inv = roundedScale > 0.0f ? 1.0f / roundedScale : 0.0f;
    int8_t *outBlk = dstCode + b * 32u;
    for (uint32_t k = 0; k < 32u; ++k)
      outBlk[k] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(vals[k] * inv)), -127, 127));
  }
}

// Inspection and loading walk the same tensor manifest. Only the latter
// allocates Metal buffers and reads payloads.
class Loader final {
public:
  Loader(const SafetensorsCheckpoint &source, WeightImages *storage, MetalBackend *backend = nullptr,
         bool quantizeTrunk = false, std::vector<std::vector<LatentExpertSource>> *streamSources = nullptr)
      : source_(source), storage_(storage), backend_(backend), quantizeTrunk_(quantizeTrunk),
        streamSources_(streamSources) {}

  Layer loadLayer(size_t i) const {
    const std::string p = "layers." + std::to_string(i) + ".";
    Layer layer;
    if (kLayers[i] != '-') {
      auto &m = layer.mixer.emplace();
      m.reader = reader(p + "attention_connection.reader.", p + "attention_norm.");
      m.writer = writer(p + "attention_connection.writer.");
      if (kLayers[i] == 'M') m.attention = delta(p + "attention.");
      else m.attention = sparse(p + "attention.");
    }
    const bool routed = i + 1 < kLayers.size() && kLayers[i + 1] == 'E';
    if (kLayers[i] == '-' || routed) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = reader(p + "ffn_connection.reader.", p + "ffn_norm.");
      ffn.writer = writer(p + "ffn_connection.writer.");
      const auto f = p + (routed ? "shared_experts." : "ffn.ffn.");
      const uint32_t hidden = routed ? LATENT_HIDDEN : 12288;
      ffn.up = trunkMatrix(f + "w1", hidden, WIDE_WIDTH);
      ffn.down = trunkMatrix(f + "w2", WIDE_WIDTH, hidden);
      if (routed)
        ffn.shortcut = Shortcut{reader(p + "shortcut_moe_reader.", p + "shortcut_moe_pre_norm."), latent(p)};
    }
    return layer;
  }

  ops::PixtralWeights vision() const {
    ops::PixtralWeights result;
    constexpr uint32_t width = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    result.patches = tensor("vision_encoder.patch_conv.weight", {width, 3, 14, 14});
    result.inputNorm = tensor("vision_encoder.ln_pre.weight", {width});
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const auto p = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
      auto attention = [&](const char *name) { return tensor(p + "attention." + name + ".weight", {width, width}); };
      result.blocks[i] = {tensor(p + "attention_norm.weight", {width}),
                          attention("wq"), attention("wk"), attention("wv"), attention("wo"),
                          tensor(p + "ffn_norm.weight", {width}),
                          tensor(p + "feed_forward.w1.weight", {ff, width}),
                          tensor(p + "feed_forward.w3.weight", {ff, width}),
                          tensor(p + "feed_forward.w2.weight", {width, ff})};
    }
    result.mergerNorm = tensor("pre_mm_projector_norm.weight", {width});
    result.merge = tensor("patch_merger.merging_layer.weight", {width, width * 4});
    result.adaptIn = tensor("vision_language_adapter.w_in.weight", {WIDE_WIDTH, width});
    result.adaptOut = tensor("vision_language_adapter.w_out.weight", {WIDE_WIDTH, WIDE_WIDTH});
    source_.checkUnchanged();
    return result;
  }

  Weights load(bool skipPredictor = false) const {
    Weights result;
    result.embedding = trunkMatrix("tok_embeddings", NemoChonk::vocabulary, WIDE_WIDTH);
    for (size_t i = 0; i < kLayers.size(); ++i) {
      if (kLayers[i] == 'E') continue;
      result.layers.push_back(loadLayer(i));
    }
    result.readout = reader("wide_residual_readout.", "norm.");
    result.output = trunkMatrix("output", NemoChonk::vocabulary, WIDE_WIDTH);
    if (!skipPredictor) {
      result.draftOutput = draftHead("output", NemoChonk::vocabulary, WIDE_WIDTH);
      const std::string p = "mtp_layers.0.";
      auto norm = [&](const std::string &name) { return tensor(name + ".weight", {WIDE_WIDTH}); };
      result.predictor = {norm("mtp_norm_e"), norm("mtp_norm_h"), trunkMatrix("mtp_linear", WIDE_WIDTH, 2 * WIDE_WIDTH),
                          norm(p + "attention_norm"), norm(p + "shortcut_moe_pre_norm"), norm(p + "ffn_norm"),
                          norm("mtp_norm"), sparse(p + "attention."),
                          trunkMatrix(p + "shared_experts.w1", LATENT_HIDDEN, WIDE_WIDTH),
                          trunkMatrix(p + "shared_experts.w2", WIDE_WIDTH, LATENT_HIDDEN), latent(p)};
    }
    source_.checkUnchanged();
    return result;
  }

private:
  const SafetensorsCheckpoint &source_;
  WeightImages *storage_;
  MetalBackend *backend_;
  bool quantizeTrunk_;
  std::vector<std::vector<LatentExpertSource>> *streamSources_;

  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape, const char *type) const {
    const auto &t = source_.require(name);
    if (t.dtype != type || t.shape != shape) throw WeightStoreError("unexpected type or shape for " + name);
    return t;
  }

  MetalBuffer tensor(const std::string &name, const std::vector<uint64_t> &shape, const char *type = "BF16") const {
    const auto &t = require(name, shape, type);
    if (!storage_) return {};
    return storage_->loadBuffer(name, t.bytes, [&t](std::span<uint8_t> bytes, const MetalBuffer &) {
      t.read(0, bytes);
      t.file->checkUnchanged();
    });
  }

  TextMatrix matrix(const std::string &name, uint32_t out, uint32_t in) const {
    return {tensor(name + ".weight", {out, in}), out, in};
  }

  TextMatrix quantizeQ8Parts(const std::string &label, std::span<const SourceTensor *const> parts, uint32_t totalRows,
                             uint32_t in) const {
    if (!storage_) return {{}, totalRows, in};
    const uint64_t codeBytes = uint64_t{totalRows} * in;
    const uint64_t scaleBytes = uint64_t{totalRows} * (in / 32u) * 2u;
    std::vector<const SourceTensor *> list(parts.begin(), parts.end());
    auto combined = storage_->loadBuffer(
        label, codeBytes + scaleBytes,
        [list = std::move(list), totalRows, in, codeBytes, &source = source_](std::span<uint8_t> data,
                                                                               const MetalBuffer &) {
          std::vector<uint16_t> raw(uint64_t{totalRows} * in, 0u);
          uint64_t offBytes = 0;
          for (const auto *part : list) {
            part->read(0, {reinterpret_cast<uint8_t *>(raw.data()) + offBytes, part->bytes});
            offBytes += part->bytes;
          }
          source.checkUnchanged();
          auto *codes = reinterpret_cast<int8_t *>(data.data());
          auto *scales = reinterpret_cast<uint16_t *>(data.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto quantizeRows = [&](uint32_t rBegin, uint32_t rEnd) {
            for (uint32_t r = rBegin; r < rEnd; ++r)
              quantizeBf16RowToSplitQ8(raw.data() + uint64_t{r} * in, codes + uint64_t{r} * in,
                                       scales + uint64_t{r} * blocks, in);
          };
          std::vector<std::thread> threads;
          const uint32_t chunk = (totalRows + workers - 1u) / workers;
          for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t b = w * chunk, e = std::min(totalRows, b + chunk);
            if (b < e) threads.emplace_back(quantizeRows, b, e);
          }
          for (auto &th : threads) th.join();
        });
    return {backend_->view(combined, 0, codeBytes), totalRows, in, backend_->view(combined, codeBytes, scaleBytes)};
  }

  TextMatrix trunkMatrix(const std::string &name, uint32_t out, uint32_t in) const {
    if (!quantizeTrunk_) return matrix(name, out, in);
    const auto *t = &require(name + ".weight", {out, in}, "BF16");
    const std::array<const SourceTensor *, 1> parts{t};
    return quantizeQ8Parts(name + ".q8", parts, out, in);
  }

  ops::DraftHeadMatrix draftHead(const std::string &name, uint32_t out, uint32_t in) const {
    const auto &t = require(name + ".weight", {out, in}, "BF16");
    if (!storage_) return {{}, {}, out, in};
    const uint64_t codeBytes = uint64_t{out} * (in / 2);
    const uint64_t scaleBytes = uint64_t{out} * (in / 32) * 2;
    auto combined = storage_->loadBuffer(
        name + ".draft_q4", codeBytes + scaleBytes,
        [&t, out, in, codeBytes](std::span<uint8_t> data, const MetalBuffer &) {
          std::vector<uint16_t> raw(uint64_t{out} * in);
          t.read(0, {reinterpret_cast<uint8_t *>(raw.data()), raw.size() * 2});
          t.file->checkUnchanged();
          auto *codes = data.data();
          auto *scales = reinterpret_cast<uint16_t *>(data.data() + codeBytes);
          const uint32_t blocks = in / 32;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto quantizeRows = [&](uint32_t rBegin, uint32_t rEnd) {
            for (uint32_t r = rBegin; r < rEnd; ++r) {
              const uint16_t *src = raw.data() + uint64_t{r} * in;
              uint8_t *dstCode = codes + uint64_t{r} * (in / 2);
              uint16_t *dstScale = scales + uint64_t{r} * blocks;
              for (uint32_t b = 0; b < blocks; ++b) {
                float vals[32];
                float maxAbs = 0.0f;
                for (uint32_t k = 0; k < 32; ++k) {
                  uint32_t u = uint32_t{src[b * 32 + k]} << 16;
                  float f;
                  std::memcpy(&f, &u, sizeof(f));
                  vals[k] = f;
                  const float a = std::fabs(f);
                  if (a > maxAbs) maxAbs = a;
                }
                const float scale = maxAbs / 7.0f;
                uint32_t su;
                std::memcpy(&su, &scale, sizeof(su));
                su += 0x7fffu + ((su >> 16) & 1u);
                dstScale[b] = static_cast<uint16_t>(su >> 16);
                const float inv = maxAbs > 0.0f ? 7.0f / maxAbs : 0.0f;
                uint8_t *outBlk = dstCode + b * 16;
                for (uint32_t k = 0; k < 16; ++k) {
                  const int q0 = std::clamp<int>(static_cast<int>(std::lround(vals[2 * k] * inv)), -7, 7) + 8;
                  const int q1 = std::clamp<int>(static_cast<int>(std::lround(vals[2 * k + 1] * inv)), -7, 7) + 8;
                  outBlk[k] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
              }
            }
          };
          std::vector<std::thread> threads;
          const uint32_t chunk = (out + workers - 1) / workers;
          for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t b = w * chunk, e = std::min(out, b + chunk);
            if (b < e) threads.emplace_back(quantizeRows, b, e);
          }
          for (auto &th : threads) th.join();
        });
    return {backend_->view(combined, 0, codeBytes), backend_->view(combined, codeBytes, scaleBytes), out, in};
  }

  ops::WideReader reader(const std::string &p, const std::string &norm) const {
    return {tensor(p + "read_logit", {3}), tensor(norm + "weight", {WIDE_WIDTH})};
  }

  ops::WideWriter writer(const std::string &p) const {
    return {tensor(p + "write_logit", {3}), tensor(p + "discount.retention_logit", {3})};
  }

  Delta delta(const std::string &p) const {
    Delta result;
    std::array<const SourceTensor *, 6> parts{};
    for (uint32_t j = 0; j < 3; ++j) {
      const auto width = ops::DeltaProduct::widths[j];
      const char key = "qkv"[j];
      parts[j] = &require(p + "w" + key + ".weight", {width, WIDE_WIDTH}, "BF16");
      result.weights.convolution[j] = tensor(p + key + "_conv1d.weight", {width, GDP_TAPS});
    }
    parts[3] = &require(p + "wo_gate.weight", {GDP_OUTPUT, WIDE_WIDTH}, "BF16");
    parts[4] = &require(p + "w_beta.weight", {GDP_HEADS * GDP_STEPS, WIDE_WIDTH}, "BF16");
    parts[5] = &require(p + "w_decay.weight", {GDP_HEADS, WIDE_WIDTH}, "BF16");
    if (quantizeTrunk_) {
      result.input = quantizeQ8Parts(p + "in_proj.q8", parts, GDP_PACKED_WIDTH, WIDE_WIDTH);
    } else if (storage_) {
      const uint64_t packedBytes = uint64_t{GDP_PACKED_WIDTH} * WIDE_WIDTH * 2;
      result.input = {
          storage_->loadBuffer(p + "in_proj.weight", packedBytes,
                               [parts, &source = source_](std::span<uint8_t> data, const MetalBuffer &) {
                                 uint64_t off = 0;
                                 for (const auto *part : parts) {
                                   part->read(0, data.subspan(off, part->bytes));
                                   off += part->bytes;
                                 }
                                 std::memset(data.data() + off, 0, data.size() - off);
                                 source.checkUnchanged();
                               }),
          GDP_PACKED_WIDTH, WIDE_WIDTH};
    } else {
      result.input = {{}, GDP_PACKED_WIDTH, WIDE_WIDTH};
    }
    result.weights.logA = tensor(p + "decay.A_log", {GDP_HEADS});
    result.weights.bias = tensor(p + "decay.dt_bias", {GDP_HEADS});
    result.weights.norm = tensor(p + "o_norm.weight", {GDP_OUTPUT});
    result.output = trunkMatrix(p + "wo", WIDE_WIDTH, GDP_OUTPUT);
    return result;
  }

  MetalBuffer concatBf16(const std::string &label, std::span<const SourceTensor *const> parts) const {
    if (!storage_) return {};
    uint64_t total = 0;
    for (const auto *part : parts) total += part->bytes;
    std::vector<const SourceTensor *> list(parts.begin(), parts.end());
    return storage_->loadBuffer(label, total, [list = std::move(list), &source = source_](std::span<uint8_t> data,
                                                                                           const MetalBuffer &) {
      uint64_t off = 0;
      for (const auto *part : list) {
        part->read(0, data.subspan(off, part->bytes));
        off += part->bytes;
      }
      source.checkUnchanged();
    });
  }

  ops::SparseWeights sparse(const std::string &p) const {
    const auto ix = p + "indexer.";
    constexpr uint32_t query = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
    const auto *tq = &require(p + "wq.weight", {query, WIDE_WIDTH}, "BF16");
    const auto *tk = &require(p + "wk.weight", {SPARSE_MQA_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *tv = &require(p + "wv.weight", {SPARSE_MQA_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *tik = &require(ix + "wk.weight", {SPARSE_INDEX_WIDTH, WIDE_WIDTH}, "BF16");
    const auto *th = &require(ix + "weights_proj.weight", {SPARSE_INDEX_HEADS, WIDE_WIDTH}, "BF16");
    const std::array<const SourceTensor *, 3> kvikParts{tk, tv, tik};
    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    if (quantizeTrunk_) {
      constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
      auto kvik = quantizeQ8Parts(p + "kv_ik.q8", kvikParts, kvikOut, WIDE_WIDTH);
      auto sliceQ8 = [&](uint32_t rowOff, uint32_t rows) -> TextMatrix {
        return {viewOrEmpty(kvik.values, uint64_t{rowOff} * WIDE_WIDTH, uint64_t{rows} * WIDE_WIDTH), rows, WIDE_WIDTH,
                viewOrEmpty(kvik.scales, uint64_t{rowOff} * (WIDE_WIDTH / 32u) * 2u,
                            uint64_t{rows} * (WIDE_WIDTH / 32u) * 2u)};
      };
      return {trunkMatrix(p + "wq", query, WIDE_WIDTH),
              sliceQ8(0u, SPARSE_MQA_WIDTH),
              sliceQ8(SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH),
              trunkMatrix(p + "wo", WIDE_WIDTH, query),
              trunkMatrix(ix + "wq_b", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
              sliceQ8(SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH),
              matrix(ix + "weights_proj", SPARSE_INDEX_HEADS, WIDE_WIDTH),
              tensor(ix + "q_input_norm.weight", {WIDE_WIDTH}),
              tensor(ix + "q_input_norm.bias", {WIDE_WIDTH}),
              tensor(ix + "k_norm.weight", {SPARSE_INDEX_WIDTH}),
              tensor(ix + "k_norm.bias", {SPARSE_INDEX_WIDTH}),
              kvik,
              {}};
    }
    const std::array<const SourceTensor *, 2> qhParts{tq, th};
    auto kvikBuf = concatBf16(p + "kv_ik.weight", kvikParts);
    auto qhBuf = concatBf16(p + "q_heads.weight", qhParts);
    const uint64_t kBytes = tk->bytes, vBytes = tv->bytes, ikBytes = tik->bytes;
    const uint64_t qBytes = tq->bytes, hBytes = th->bytes;
    return {{viewOrEmpty(qhBuf, 0, qBytes), query, WIDE_WIDTH},
            {viewOrEmpty(kvikBuf, 0, kBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH},
            {viewOrEmpty(kvikBuf, kBytes, vBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH},
            matrix(p + "wo", WIDE_WIDTH, query),
            matrix(ix + "wq_b", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
            {viewOrEmpty(kvikBuf, kBytes + vBytes, ikBytes), SPARSE_INDEX_WIDTH, WIDE_WIDTH},
            {viewOrEmpty(qhBuf, qBytes, hBytes), SPARSE_INDEX_HEADS, WIDE_WIDTH},
            tensor(ix + "q_input_norm.weight", {WIDE_WIDTH}),
            tensor(ix + "q_input_norm.bias", {WIDE_WIDTH}),
            tensor(ix + "k_norm.weight", {SPARSE_INDEX_WIDTH}),
            tensor(ix + "k_norm.bias", {SPARSE_INDEX_WIDTH}),
            {kvikBuf, SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH, WIDE_WIDTH},
            {qhBuf, query + SPARSE_INDEX_HEADS, WIDE_WIDTH}};
  }

  ops::ExpertMatrix experts(const std::string &p, const std::string &name, uint32_t out, uint32_t in) const {
    auto bank = [&](const char *suffix, uint32_t columns) {
      std::vector<const SourceTensor *> tensors;
      for (uint32_t i = 0; i < LATENT_EXPERTS; ++i) {
        const auto key = p + "experts." + std::to_string(i) + "." + name + suffix;
        tensors.push_back(&require(key, {out, columns}, "U8"));
      }
      if (!storage_) return MetalBuffer{};
      const uint64_t bytes = uint64_t{out} * columns;
      return storage_->loadBuffer(p + name + suffix, bytes * LATENT_EXPERTS,
          [tensors = std::move(tensors), bytes, &source = source_](std::span<uint8_t> data, const MetalBuffer &) {
            for (const auto *tensor : tensors) {
              tensor->read(0, data.first(bytes));
              data = data.subspan(bytes);
            }
            source.checkUnchanged();
          });
    };
    return {bank(".weight", in / 2), bank(".weight_scale", in / 32)};
  }

  uint32_t collectStreamedExperts(const std::string &p) const {
    std::vector<LatentExpertSource> layerSources;
    layerSources.reserve(LATENT_EXPERTS);
    for (uint32_t i = 0; i < LATENT_EXPERTS; ++i) {
      const auto ep = p + "experts." + std::to_string(i) + ".";
      layerSources.push_back({&require(ep + "w1.weight", {LATENT_HIDDEN, LATENT_WIDTH / 2}, "U8"),
                              &require(ep + "w1.weight_scale", {LATENT_HIDDEN, LATENT_WIDTH / 32}, "U8"),
                              &require(ep + "w2.weight", {LATENT_WIDTH, LATENT_HIDDEN / 2}, "U8"),
                              &require(ep + "w2.weight_scale", {LATENT_WIDTH, LATENT_HIDDEN / 32}, "U8")});
    }
    const uint32_t index = static_cast<uint32_t>(streamSources_->size());
    streamSources_->push_back(std::move(layerSources));
    return index;
  }

  ops::LatentWeights latent(const std::string &p) const {
    ops::ExpertMatrix w1{};
    ops::ExpertMatrix w2{};
    uint32_t streamLayer = 0;
    if (streamSources_) {
      streamLayer = collectStreamedExperts(p);
    } else {
      w1 = experts(p, "w1", LATENT_HIDDEN, LATENT_WIDTH);
      w2 = experts(p, "w2", LATENT_WIDTH, LATENT_HIDDEN);
    }
    if (quantizeTrunk_) {
      // Keep router gate in exact BF16 while quantizing routed down/up to Q8_0.
      return {matrix(p + "gate", LATENT_EXPERTS, WIDE_WIDTH),
              trunkMatrix(p + "routed_expert_down_proj", LATENT_WIDTH, WIDE_WIDTH),
              trunkMatrix(p + "routed_expert_up_proj", WIDE_WIDTH, LATENT_WIDTH),
              tensor(p + "router_biases", {LATENT_EXPERTS}, "F32"),
              tensor(p + "routed_expert_norm.weight", {LATENT_WIDTH}),
              std::move(w1),
              std::move(w2),
              {},
              nullptr,
              streamLayer};
    }
    const auto *tg = &require(p + "gate.weight", {LATENT_EXPERTS, WIDE_WIDTH}, "BF16");
    const auto *td = &require(p + "routed_expert_down_proj.weight", {LATENT_WIDTH, WIDE_WIDTH}, "BF16");
    const std::array<const SourceTensor *, 2> gdParts{tg, td};
    auto gdBuf = concatBf16(p + "gate_down.weight", gdParts);
    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    return {{viewOrEmpty(gdBuf, 0, tg->bytes), LATENT_EXPERTS, WIDE_WIDTH},
            {viewOrEmpty(gdBuf, tg->bytes, td->bytes), LATENT_WIDTH, WIDE_WIDTH},
            matrix(p + "routed_expert_up_proj", WIDE_WIDTH, LATENT_WIDTH),
            tensor(p + "router_biases", {LATENT_EXPERTS}, "F32"),
            tensor(p + "routed_expert_norm.weight", {LATENT_WIDTH}),
            std::move(w1),
            std::move(w2),
            {gdBuf, LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH},
            nullptr,
            streamLayer};
  }
};

struct GgufBlockSpec final {
  bool sparse;
  bool dense;
  bool moe;
};

constexpr std::array<GgufBlockSpec, 40> kGgufBlocks{{
    {false, true, false},  {false, true, false},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, false, true},  {false, false, true},
    {false, false, false}, {true, false, true},   {false, false, true},  {false, false, true},
    {false, false, true},  {false, false, false}, {true, false, true},   {false, false, true},
    {false, false, true},  {false, false, true},  {false, false, false}, {true, false, true},
    {false, false, true},  {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, false, true},  {false, false, false},
    {true, false, true},   {false, false, true},  {false, true, false},  {false, true, false},
}};

float fp16ToFloat(uint16_t h) noexcept {
  __fp16 v{};
  std::memcpy(&v, &h, sizeof(v));
  return static_cast<float>(v);
}

uint16_t probToLogitBf16(double p) noexcept {
  p = std::clamp(p, 1e-9, 1.0 - 1e-7);
  return floatToBf16(static_cast<float>(std::log(p / (1.0 - p))));
}

bool ggufShapeMatches(const std::vector<uint64_t> &dims, std::initializer_list<uint64_t> expected) {
  size_t gotLen = dims.size();
  while (gotLen > 1 && dims[gotLen - 1] == 1) --gotLen;
  size_t expLen = expected.size();
  const uint64_t *exp = expected.begin();
  while (expLen > 1 && exp[expLen - 1] == 1) --expLen;
  if (gotLen != expLen) return false;
  for (size_t i = 0; i < gotLen; ++i)
    if (dims[i] != exp[i]) return false;
  return true;
}

void permuteGdpRows(const uint8_t *src, uint8_t *dst, uint32_t dim, uint64_t rowBytes) noexcept {
  for (uint32_t s = 0; s < GDP_STEPS; ++s) {
    for (uint32_t h = 0; h < GDP_HEADS; ++h) {
      const uint64_t srcRow = (uint64_t{s} * GDP_HEADS + h) * dim;
      const uint64_t dstRow = (uint64_t{h} * GDP_STEPS + s) * dim;
      std::memcpy(dst + dstRow * rowBytes, src + srcRow * rowBytes, uint64_t{dim} * rowBytes);
    }
  }
}

void unpackGgmlQ8Row(const uint8_t *rowRaw, int8_t *dstCode, uint16_t *dstScale, uint32_t in,
                     bool keepFp16Scales = false) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *blk = rowRaw + uint64_t{b} * 34u;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    dstScale[b] = keepFp16Scales ? d16 : floatToBf16(fp16ToFloat(d16));
    std::memcpy(dstCode + b * 32u, blk + 2, 32u);
  }
}

void dequantGgmlQ8RowToBf16(const uint8_t *rowRaw, uint16_t *dstBf16, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint8_t *blk = rowRaw + uint64_t{b} * 34u;
    uint16_t d16 = 0;
    std::memcpy(&d16, blk, 2);
    const float d = fp16ToFloat(d16);
    const auto *qs = reinterpret_cast<const int8_t *>(blk + 2);
    for (uint32_t k = 0; k < 32u; ++k) dstBf16[b * 32u + k] = floatToBf16(d * static_cast<float>(qs[k]));
  }
}

void readGgufRaw(const GgufFile &file, const GgufTensor &t, std::span<uint8_t> dst) {
  if (dst.size() != t.bytes) throw WeightStoreError("unexpected GGUF byte count for " + t.name);
  const WeightSource &src = file.source(t.file);
  src.readData(t.offset, dst);
  src.checkUnchanged();
}

void convertRawToBf16(uint32_t type, const uint8_t *raw, uint16_t *dst, uint64_t rows, uint32_t cols) {
  const uint64_t elems = rows * cols;
  if (type == ggml::kBF16) {
    std::memcpy(dst, raw, elems * 2u);
  } else if (type == ggml::kF32) {
    const auto *src = reinterpret_cast<const float *>(raw);
    for (uint64_t i = 0; i < elems; ++i) dst[i] = floatToBf16(src[i]);
  } else if (type == ggml::kF16) {
    const auto *src = reinterpret_cast<const uint16_t *>(raw);
    for (uint64_t i = 0; i < elems; ++i) dst[i] = floatToBf16(fp16ToFloat(src[i]));
  } else if (type == ggml::kQ8_0) {
    const uint64_t rowBytes = uint64_t{cols / 32u} * 34u;
    const uint32_t workers =
        rows >= 1024 ? std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency())) : 1u;
    auto run = [&](uint64_t rBegin, uint64_t rEnd) {
      for (uint64_t r = rBegin; r < rEnd; ++r)
        dequantGgmlQ8RowToBf16(raw + r * rowBytes, dst + r * cols, cols);
    };
    if (workers == 1u) {
      run(0, rows);
    } else {
      std::vector<std::thread> threads;
      const uint64_t chunk = (rows + workers - 1u) / workers;
      for (uint32_t w = 0; w < workers; ++w) {
        const uint64_t b = w * chunk, e = std::min(rows, b + chunk);
        if (b < e) threads.emplace_back(run, b, e);
      }
      for (auto &th : threads) th.join();
    }
  } else {
    throw WeightStoreError("unsupported GGUF float/Q8 type " + ggmlTypeName(type));
  }
}

void checkGgufMetadata(const GgufFile &file) {
  const auto &m = file.metadata();
  if (m.architecture() != "nemochonk") throw WeightStoreError("expected nemochonk GGUF architecture");
  const uint64_t blocks = m.unsignedValue("nemochonk.block_count").value_or(0);
  const uint64_t mtp = m.unsignedValue("nemochonk.nextn_predict_layers").value_or(0);
  if (mtp > 1 || blocks != kGgufBlocks.size() + mtp)
    throw WeightStoreError("unsupported nemochonk GGUF block_count");
  auto reqU = [&](std::string_view key, uint64_t want) {
    if (m.unsignedValue(key) != want) throw WeightStoreError("unsupported GGUF metadata " + std::string(key));
  };
  auto reqF = [&](std::string_view key, double want, double tol) {
    const auto got = m.floatValue(key);
    if (!got || std::fabs(*got - want) > tol) throw WeightStoreError("unsupported GGUF metadata " + std::string(key));
  };
  reqU("nemochonk.embedding_length", WIDE_WIDTH);
  reqU("nemochonk.context_length", NemoChonk::maximumContext);
  reqU("nemochonk.attention.head_count", SPARSE_QUERY_HEADS);
  reqU("nemochonk.attention.key_length", SPARSE_MQA_WIDTH);
  reqU("nemochonk.attention.value_length", SPARSE_MQA_WIDTH);
  reqU("nemochonk.expert_count", LATENT_EXPERTS);
  reqU("nemochonk.expert_used_count", LATENT_ROUTES);
  reqU("nemochonk.expert_shared_count", 1);
  reqU("nemochonk.moe_latent_size", LATENT_WIDTH);
  reqU("nemochonk.hyper_connection.count", 3);
  reqU("nemochonk.expert_gating_func", 2);
  reqU("nemochonk.expert_weights_norm", 1);
  reqU("nemochonk.ssm.conv_kernel", GDP_TAPS);
  reqU("nemochonk.ssm.group_count", GDP_HEADS);
  reqU("nemochonk.ssm.state_size", GDP_KEY);
  reqU("nemochonk.ssm.time_step_rank", GDP_HEADS);
  reqU("nemochonk.ssm.inner_size", GDP_OUTPUT);
  reqU("nemochonk.attention.indexer.head_count", SPARSE_INDEX_HEADS);
  reqU("nemochonk.attention.indexer.key_length", SPARSE_INDEX_WIDTH);
  reqU("nemochonk.attention.indexer.top_k", SPARSE_KEYS);
  reqF("nemochonk.expert_weights_scale", 3.16, 1e-4);
  reqF("nemochonk.attention.layer_norm_rms_epsilon", 1e-5, 1e-7);

  const auto kv = file.numericArray("nemochonk.attention.head_count_kv");
  const auto ff = file.numericArray("nemochonk.feed_forward_length");
  const auto eff = file.numericArray("nemochonk.expert_feed_forward_length");
  if (!kv || !ff || !eff || kv->size() != kGgufBlocks.size() || ff->size() != kGgufBlocks.size() ||
      eff->size() != kGgufBlocks.size())
    throw WeightStoreError("unsupported nemochonk GGUF per-layer arrays");
  for (size_t i = 0; i < kGgufBlocks.size(); ++i) {
    const auto &spec = kGgufBlocks[i];
    if ((*kv)[i] != (spec.sparse ? 1.0 : 0.0) || (*ff)[i] != (spec.dense ? 12288.0 : 0.0) ||
        (*eff)[i] != (spec.moe ? double(LATENT_HIDDEN) : 0.0))
      throw WeightStoreError("unsupported nemochonk GGUF layer layout at block " + std::to_string(i));
  }
}

void checkPixtralGgufMetadata(const GgufFile &file) {
  const auto &m = file.metadata();
  if (m.architecture() != "clip") throw WeightStoreError("expected clip GGUF vision projector");
  const std::string proj = m.stringValue("clip.projector_type")
                               .value_or(m.stringValue("clip.vision.projector_type").value_or(""));
  if (proj != "pixtral" || m.unsignedValue("clip.use_silu") != 1)
    throw WeightStoreError("unsupported Pixtral GGUF projector type");
  auto reqU = [&](std::string_view key, uint64_t want) {
    if (m.unsignedValue(key) != want) throw WeightStoreError("unsupported Pixtral GGUF metadata " + std::string(key));
  };
  reqU("clip.vision.block_count", 30);
  reqU("clip.vision.embedding_length", ops::Pixtral::hidden);
  reqU("clip.vision.attention.head_count", 16);
  reqU("clip.vision.feed_forward_length", ops::Pixtral::intermediate);
  reqU("clip.vision.projection_dim", WIDE_WIDTH);
  reqU("clip.vision.patch_size", ops::Pixtral::patch);
  reqU("clip.vision.spatial_merge_size", 2);
  reqU("clip.vision.image_size", 1540);
  const auto theta = m.floatValue("clip.rope.freq_base");
  if (!theta || std::fabs(*theta - 10000.0) > 1e-2) throw WeightStoreError("unsupported Pixtral GGUF rope.freq_base");
}

class GgufLoader final {
public:
  GgufLoader(const GgufFile &target, const GgufFile *mtp, WeightImages *storage, MetalBackend *backend = nullptr,
             bool quantizeTrunk = false, std::vector<std::vector<LatentExpertSource>> *streamSources = nullptr)
      : target_(target), mtp_(mtp), storage_(storage), backend_(backend), quantizeTrunk_(quantizeTrunk),
        streamSources_(streamSources) {}

  [[nodiscard]] gguf::WeightModes weightModes() const noexcept {
    return {originalBytes_, autoBytes_, originalBytes_ != autoBytes_};
  }

  static ops::PixtralWeights loadVision(const GgufFile &visionFile, WeightImages *storage) {
    checkPixtralGgufMetadata(visionFile);
    auto loadBf16 = [&](const std::string &name, std::initializer_list<uint64_t> dims, uint64_t elems) -> MetalBuffer {
      const GgufTensor &t = visionFile.require(name);
      if (!ggufShapeMatches(t.dims, dims) ||
          (t.type != ggml::kBF16 && t.type != ggml::kF32 && t.type != ggml::kF16))
        throw WeightStoreError("unexpected Pixtral GGUF type or shape for " + name);
      if (!storage) return {};
      return storage->loadBuffer(name, elems * 2u, [&visionFile, t, elems](std::span<uint8_t> dst, const MetalBuffer &) {
        if (t.type == ggml::kBF16) {
          readGgufRaw(visionFile, t, dst);
          return;
        }
        std::vector<uint8_t> raw(t.bytes);
        readGgufRaw(visionFile, t, raw);
        convertRawToBf16(t.type, raw.data(), reinterpret_cast<uint16_t *>(dst.data()), 1u,
                         static_cast<uint32_t>(elems));
      });
    };
    ops::PixtralWeights result;
    constexpr uint32_t w = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    result.patches = loadBf16("v.patch_embd.weight", {14, 14, 3, w}, uint64_t{w} * 3u * 14u * 14u);
    result.inputNorm = loadBf16("v.pre_ln.weight", {w}, w);
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const std::string p = "v.blk." + std::to_string(i) + ".";
      auto attn = [&](const char *s) { return loadBf16(p + "attn_" + s + ".weight", {w, w}, uint64_t{w} * w); };
      result.blocks[i] = {loadBf16(p + "ln1.weight", {w}, w),
                          attn("q"), attn("k"), attn("v"), attn("out"),
                          loadBf16(p + "ln2.weight", {w}, w),
                          loadBf16(p + "ffn_gate.weight", {w, ff}, uint64_t{ff} * w),
                          loadBf16(p + "ffn_up.weight", {w, ff}, uint64_t{ff} * w),
                          loadBf16(p + "ffn_down.weight", {ff, w}, uint64_t{w} * ff)};
    }
    result.mergerNorm = loadBf16("mm.input_norm.weight", {w}, w);
    result.merge = loadBf16("mm.patch_merger.weight", {w * 4u, w}, uint64_t{w} * w * 4u);
    result.adaptIn = loadBf16("mm.1.weight", {w, WIDE_WIDTH}, uint64_t{WIDE_WIDTH} * w);
    result.adaptOut = loadBf16("mm.2.weight", {WIDE_WIDTH, WIDE_WIDTH}, uint64_t{WIDE_WIDTH} * WIDE_WIDTH);
    return result;
  }

  Weights load(bool *hasPredictorOut = nullptr, bool skipPredictor = false) {
    checkGgufMetadata(target_);
    const GgufFile *predFile =
        skipPredictor ? nullptr : (target_.find("blk.40.nextn.eh_proj.weight") ? &target_ : mtp_);
    const bool hasPred = predFile != nullptr;
    if (hasPredictorOut) *hasPredictorOut = hasPred;

    Weights result;
    result.embedding = embeddingMatrix(target_, "token_embd.weight", NemoChonk::vocabulary, WIDE_WIDTH);
    result.layers.reserve(kGgufBlocks.size());
    for (size_t b = 0; b < kGgufBlocks.size(); ++b) result.layers.push_back(loadBlock(b));
    result.readout = reader(target_, "hc_head_read.weight", "output_norm.weight");
    result.output = trunkMatrix(target_, "output.weight", NemoChonk::vocabulary, WIDE_WIDTH);
    if (hasPred) {
      result.draftOutput = draftHead(target_, "output.weight", NemoChonk::vocabulary, WIDE_WIDTH);
      const std::string p = "blk.40.";
      auto norm = [&](const std::string &name) { return tensorBf16(*predFile, name, {WIDE_WIDTH}, 1u, WIDE_WIDTH); };
      result.predictor = {norm(p + "nextn.enorm.weight"),
                          norm(p + "nextn.hnorm.weight"),
                          trunkMatrix(*predFile, p + "nextn.eh_proj.weight", WIDE_WIDTH, 2u * WIDE_WIDTH),
                          norm(p + "attn_norm.weight"),
                          norm(p + "ffn_pre_exp_norm.weight"),
                          norm(p + "ffn_norm.weight"),
                          norm(p + "nextn.shared_head_norm.weight"),
                          sparse(*predFile, p),
                          trunkMatrix(*predFile, p + "ffn_up_shexp.weight", LATENT_HIDDEN, WIDE_WIDTH),
                          trunkMatrix(*predFile, p + "ffn_down_shexp.weight", WIDE_WIDTH, LATENT_HIDDEN),
                          latent(*predFile, p)};
    }
    return result;
  }

private:
  const GgufFile &target_;
  const GgufFile *mtp_;
  WeightImages *storage_;
  MetalBackend *backend_;
  bool quantizeTrunk_;
  std::vector<std::vector<LatentExpertSource>> *streamSources_;
  uint64_t originalBytes_ = 0;
  uint64_t autoBytes_ = 0;

  void countFixed(uint64_t bytes) noexcept {
    originalBytes_ += bytes;
    autoBytes_ += bytes;
  }

  void countTrunk(uint32_t type, uint32_t out, uint32_t in) noexcept {
    const uint64_t q8 = uint64_t{out} * in + uint64_t{out} * (in / 32u) * 2u;
    const uint64_t bf = uint64_t{out} * in * 2u;
    originalBytes_ += (type == ggml::kQ8_0) ? q8 : bf;
    autoBytes_ += q8;
  }

  const GgufTensor &requireTensor(const GgufFile &file, const std::string &name,
                                  std::initializer_list<uint64_t> dims,
                                  std::initializer_list<uint32_t> types) const {
    const GgufTensor &t = file.require(name);
    if (!ggufShapeMatches(t.dims, dims)) throw WeightStoreError("unexpected GGUF shape for " + name);
    bool ok = false;
    for (uint32_t allowed : types)
      if (t.type == allowed) ok = true;
    if (!ok) throw WeightStoreError("unsupported GGUF type " + ggmlTypeName(t.type) + " for " + name);
    return t;
  }

  MetalBuffer tensorBf16(const GgufFile &file, const std::string &name, std::initializer_list<uint64_t> dims,
                         uint32_t rows, uint32_t cols, bool allowQ8 = false) {
    const GgufTensor &t = allowQ8 ? requireTensor(file, name, dims, {ggml::kBF16, ggml::kF32, ggml::kF16, ggml::kQ8_0})
                                  : requireTensor(file, name, dims, {ggml::kBF16, ggml::kF32, ggml::kF16});
    const uint64_t outBytes = uint64_t{rows} * cols * 2u;
    countFixed(outBytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, outBytes, [&file, t, rows, cols](std::span<uint8_t> dst, const MetalBuffer &) {
      if (t.type == ggml::kBF16) {
        readGgufRaw(file, t, dst);
        return;
      }
      std::vector<uint8_t> raw(t.bytes);
      readGgufRaw(file, t, raw);
      convertRawToBf16(t.type, raw.data(), reinterpret_cast<uint16_t *>(dst.data()), rows, cols);
    });
  }

  MetalBuffer tensorF32(const GgufFile &file, const std::string &name, std::initializer_list<uint64_t> dims,
                        uint64_t elems) {
    const GgufTensor &t = requireTensor(file, name, dims, {ggml::kF32});
    const uint64_t outBytes = elems * 4u;
    countFixed(outBytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, outBytes, [&file, t](std::span<uint8_t> dst, const MetalBuffer &) {
      readGgufRaw(file, t, dst);
    });
  }

  enum class HcTransform : uint8_t { Read, Write, MixDiag };

  MetalBuffer hcLogits(const GgufFile &file, const std::string &name, HcTransform kind) {
    const GgufTensor &t = (kind == HcTransform::MixDiag)
                              ? requireTensor(file, name, {3, 3}, {ggml::kF32, ggml::kBF16})
                              : requireTensor(file, name, {3}, {ggml::kF32, ggml::kBF16});
    countFixed(6u);
    if (!storage_) return {};
    return storage_->loadBuffer(name + ".logit", 6u, [&file, t, kind](std::span<uint8_t> dst, const MetalBuffer &) {
      std::vector<uint8_t> raw(t.bytes);
      readGgufRaw(file, t, raw);
      const size_t n = (kind == HcTransform::MixDiag) ? 9u : 3u;
      std::array<float, 9> vals{};
      if (t.type == ggml::kF32) {
        std::memcpy(vals.data(), raw.data(), n * sizeof(float));
      } else {
        const auto *bf = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < n; ++i) vals[i] = bf16ToFloat(bf[i]);
      }
      auto *out = reinterpret_cast<uint16_t *>(dst.data());
      for (size_t i = 0; i < 3u; ++i) {
        if (kind == HcTransform::Read) out[i] = probToLogitBf16(vals[i]);
        else if (kind == HcTransform::Write) out[i] = probToLogitBf16(vals[i] * 0.5);
        else out[i] = probToLogitBf16((vals[i * 3u + i] - 0.9) / 0.1);
      }
    });
  }

  ops::WideReader reader(const GgufFile &file, const std::string &hcRead, const std::string &normName) {
    return {hcLogits(file, hcRead, HcTransform::Read), tensorBf16(file, normName, {WIDE_WIDTH}, 1u, WIDE_WIDTH)};
  }

  ops::WideWriter writer(const GgufFile &file, const std::string &hcWrite, const std::string &hcMix) {
    return {hcLogits(file, hcWrite, HcTransform::Write), hcLogits(file, hcMix, HcTransform::MixDiag)};
  }

  struct MatrixPart final {
    GgufTensor tensor;
    uint32_t rows = 0;
    uint32_t gdpPermuteDim = 0;
  };

  MetalBuffer packBf16Parts(const GgufFile &file, const std::string &label, std::vector<MatrixPart> parts,
                             uint32_t totalRows, uint32_t in) {
    if (!storage_) return {};
    const uint64_t totalBytes = uint64_t{totalRows} * in * 2u;
    return storage_->loadBuffer(
        label, totalBytes,
        [&file, parts = std::move(parts), in](std::span<uint8_t> dst, const MetalBuffer &) {
          uint64_t rowOff = 0;
          auto *dstBf16 = reinterpret_cast<uint16_t *>(dst.data());
          for (const auto &part : parts) {
            const uint64_t partElems = uint64_t{part.rows} * in;
            if (part.tensor.type == ggml::kBF16 && part.gdpPermuteDim == 0) {
              readGgufRaw(file, part.tensor, dst.subspan(rowOff * in * 2u, partElems * 2u));
            } else {
              std::vector<uint8_t> raw(part.tensor.bytes);
              readGgufRaw(file, part.tensor, raw);
              std::vector<uint16_t> tmp(partElems);
              convertRawToBf16(part.tensor.type, raw.data(), tmp.data(), part.rows, in);
              if (part.gdpPermuteDim) {
                permuteGdpRows(reinterpret_cast<const uint8_t *>(tmp.data()),
                               reinterpret_cast<uint8_t *>(dstBf16 + rowOff * in), part.gdpPermuteDim,
                               uint64_t{in} * 2u);
              } else {
                std::memcpy(dstBf16 + rowOff * in, tmp.data(), partElems * 2u);
              }
            }
            rowOff += part.rows;
          }
          if (rowOff * in * 2u < dst.size())
            std::memset(dst.data() + rowOff * in * 2u, 0, dst.size() - rowOff * in * 2u);
        });
  }

  TextMatrix packQ8Parts(const GgufFile &file, const std::string &label, std::vector<MatrixPart> parts,
                         uint32_t totalRows, uint32_t in, bool keepFp16Scales = false) {
    if (!storage_) return {{}, totalRows, in, {}, keepFp16Scales};
    const uint64_t codeBytes = uint64_t{totalRows} * in;
    const uint64_t scaleBytes = uint64_t{totalRows} * (in / 32u) * 2u;
    auto combined = storage_->loadBuffer(
        label, codeBytes + scaleBytes,
        [&file, parts = std::move(parts), in, codeBytes, keepFp16Scales](std::span<uint8_t> dst, const MetalBuffer &) {
          std::memset(dst.data(), 0, dst.size());
          auto *codes = reinterpret_cast<int8_t *>(dst.data());
          auto *scales = reinterpret_cast<uint16_t *>(dst.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          uint64_t rowOff = 0;
          for (const auto &part : parts) {
            std::vector<uint8_t> raw(part.tensor.bytes);
            readGgufRaw(file, part.tensor, raw);
            if (part.tensor.type == ggml::kQ8_0) {
              const uint64_t rowBytes = uint64_t{blocks} * 34u;
              std::vector<uint8_t> perm;
              const uint8_t *srcBase = raw.data();
              if (part.gdpPermuteDim) {
                perm.resize(raw.size());
                permuteGdpRows(raw.data(), perm.data(), part.gdpPermuteDim, rowBytes);
                srcBase = perm.data();
              }
              auto run = [&](uint32_t rBegin, uint32_t rEnd) {
                for (uint32_t r = rBegin; r < rEnd; ++r)
                  unpackGgmlQ8Row(srcBase + uint64_t{r} * rowBytes, codes + (rowOff + r) * in,
                                  scales + (rowOff + r) * blocks, in, keepFp16Scales);
              };
              if (part.rows < 512u || workers == 1u) {
                run(0, part.rows);
              } else {
                std::vector<std::thread> threads;
                const uint32_t chunk = (part.rows + workers - 1u) / workers;
                for (uint32_t w = 0; w < workers; ++w) {
                  const uint32_t b = w * chunk, e = std::min(part.rows, b + chunk);
                  if (b < e) threads.emplace_back(run, b, e);
                }
                for (auto &th : threads) th.join();
              }
            } else {
              std::vector<uint16_t> bf(uint64_t{part.rows} * in);
              convertRawToBf16(part.tensor.type, raw.data(), bf.data(), part.rows, in);
              std::vector<uint16_t> perm;
              const uint16_t *srcBase = bf.data();
              if (part.gdpPermuteDim) {
                perm.resize(bf.size());
                permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data()), reinterpret_cast<uint8_t *>(perm.data()),
                               part.gdpPermuteDim, uint64_t{in} * 2u);
                srcBase = perm.data();
              }
              auto run = [&](uint32_t rBegin, uint32_t rEnd) {
                for (uint32_t r = rBegin; r < rEnd; ++r)
                  quantizeBf16RowToSplitQ8(srcBase + uint64_t{r} * in, codes + (rowOff + r) * in,
                                           scales + (rowOff + r) * blocks, in);
              };
              if (part.rows < 512u || workers == 1u) {
                run(0, part.rows);
              } else {
                std::vector<std::thread> threads;
                const uint32_t chunk = (part.rows + workers - 1u) / workers;
                for (uint32_t w = 0; w < workers; ++w) {
                  const uint32_t b = w * chunk, e = std::min(part.rows, b + chunk);
                  if (b < e) threads.emplace_back(run, b, e);
                }
                for (auto &th : threads) th.join();
              }
            }
            rowOff += part.rows;
          }
        });
    return {backend_->view(combined, 0, codeBytes), totalRows, in, backend_->view(combined, codeBytes, scaleBytes),
            keepFp16Scales};
  }

  TextMatrix embeddingMatrix(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t = requireTensor(file, name, {in, out}, {ggml::kBF16, ggml::kQ8_0});
    countTrunk(t.type, out, in);
    if (t.type == ggml::kQ8_0) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in, true);
    if (quantizeTrunk_) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in, false);
    return {packBf16Parts(file, name, {{t, out, 0u}}, out, in), out, in};
  }

  TextMatrix trunkMatrix(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t = requireTensor(file, name, {in, out}, {ggml::kBF16, ggml::kQ8_0});
    countTrunk(t.type, out, in);
    const bool useQ8 = quantizeTrunk_ || t.type == ggml::kQ8_0;
    if (useQ8) return packQ8Parts(file, name + ".q8", {{t, out, 0u}}, out, in);
    return {packBf16Parts(file, name, {{t, out, 0u}}, out, in), out, in};
  }

  ops::DraftHeadMatrix draftHead(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t = requireTensor(file, name, {in, out}, {ggml::kBF16, ggml::kQ8_0});
    const uint64_t codeBytes = uint64_t{out} * (in / 2u);
    const uint64_t scaleBytes = uint64_t{out} * (in / 32u) * 2u;
    countFixed(codeBytes + scaleBytes);
    if (!storage_) return {{}, {}, out, in};
    auto combined = storage_->loadBuffer(
        name + ".draft_q4", codeBytes + scaleBytes,
        [&file, t, out, in, codeBytes](std::span<uint8_t> data, const MetalBuffer &) {
          std::vector<uint8_t> raw(t.bytes);
          readGgufRaw(file, t, raw);
          auto *codes = data.data();
          auto *scales = reinterpret_cast<uint16_t *>(data.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto quantizeRows = [&](uint32_t rBegin, uint32_t rEnd) {
            for (uint32_t r = rBegin; r < rEnd; ++r) {
              uint8_t *dstCode = codes + uint64_t{r} * (in / 2u);
              uint16_t *dstScale = scales + uint64_t{r} * blocks;
              for (uint32_t b = 0; b < blocks; ++b) {
                float vals[32];
                float maxAbs = 0.0f;
                if (t.type == ggml::kBF16) {
                  const auto *src = reinterpret_cast<const uint16_t *>(raw.data()) + uint64_t{r} * in + b * 32u;
                  for (uint32_t k = 0; k < 32u; ++k) {
                    const float f = bf16ToFloat(src[k]);
                    vals[k] = f;
                    const float a = std::fabs(f);
                    if (a > maxAbs) maxAbs = a;
                  }
                } else {
                  const uint8_t *blk = raw.data() + (uint64_t{r} * blocks + b) * 34u;
                  uint16_t d16 = 0;
                  std::memcpy(&d16, blk, 2);
                  const float d = fp16ToFloat(d16);
                  const auto *qs = reinterpret_cast<const int8_t *>(blk + 2);
                  for (uint32_t k = 0; k < 32u; ++k) {
                    const float f = d * static_cast<float>(qs[k]);
                    vals[k] = f;
                    const float a = std::fabs(f);
                    if (a > maxAbs) maxAbs = a;
                  }
                }
                dstScale[b] = floatToBf16(maxAbs / 7.0f);
                const float inv = maxAbs > 0.0f ? 7.0f / maxAbs : 0.0f;
                uint8_t *outBlk = dstCode + b * 16u;
                for (uint32_t k = 0; k < 16u; ++k) {
                  const int q0 = std::clamp<int>(static_cast<int>(std::lround(vals[2u * k] * inv)), -7, 7) + 8;
                  const int q1 = std::clamp<int>(static_cast<int>(std::lround(vals[2u * k + 1u] * inv)), -7, 7) + 8;
                  outBlk[k] = static_cast<uint8_t>(q0 | (q1 << 4));
                }
              }
            }
          };
          std::vector<std::thread> threads;
          const uint32_t chunk = (out + workers - 1u) / workers;
          for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t b = w * chunk, e = std::min(out, b + chunk);
            if (b < e) threads.emplace_back(quantizeRows, b, e);
          }
          for (auto &th : threads) th.join();
        });
    return {backend_->view(combined, 0, codeBytes), backend_->view(combined, codeBytes, scaleBytes), out, in};
  }

  Delta delta(const GgufFile &file, const std::string &p) {
    Delta result;
    const auto &tq = requireTensor(file, p + "attn_q.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[0]},
                                   {ggml::kBF16, ggml::kQ8_0});
    const auto &tk = requireTensor(file, p + "attn_k.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[1]},
                                   {ggml::kBF16, ggml::kQ8_0});
    const auto &tv = requireTensor(file, p + "attn_v.weight", {WIDE_WIDTH, ops::DeltaProduct::widths[2]},
                                   {ggml::kBF16, ggml::kQ8_0});
    const auto &tg = requireTensor(file, p + "attn_gate.weight", {WIDE_WIDTH, GDP_OUTPUT}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tb =
        requireTensor(file, p + "ssm_beta.weight", {WIDE_WIDTH, GDP_HEADS * GDP_STEPS}, {ggml::kBF16, ggml::kQ8_0});
    const auto &ta = requireTensor(file, p + "ssm_alpha.weight", {WIDE_WIDTH, GDP_HEADS}, {ggml::kBF16, ggml::kQ8_0});
    const bool anyQ8 = tq.type == ggml::kQ8_0 || tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 ||
                       tg.type == ggml::kQ8_0 || tb.type == ggml::kQ8_0 || ta.type == ggml::kQ8_0;
    countTrunk(anyQ8 ? ggml::kQ8_0 : ggml::kBF16, GDP_PACKED_WIDTH, WIDE_WIDTH);
    std::vector<MatrixPart> parts{
        {tq, ops::DeltaProduct::widths[0], 0u},
        {tk, ops::DeltaProduct::widths[1], GDP_KEY},
        {tv, ops::DeltaProduct::widths[2], GDP_VALUE},
        {tg, GDP_OUTPUT, 0u},
        {tb, GDP_HEADS * GDP_STEPS, 1u},
        {ta, GDP_HEADS, 0u},
    };
    if (quantizeTrunk_ || anyQ8) {
      result.input = packQ8Parts(file, p + "in_proj.q8", std::move(parts), GDP_PACKED_WIDTH, WIDE_WIDTH);
    } else {
      result.input = {packBf16Parts(file, p + "in_proj.weight", std::move(parts), GDP_PACKED_WIDTH, WIDE_WIDTH),
                      GDP_PACKED_WIDTH, WIDE_WIDTH};
    }

    constexpr uint32_t convTotal = ops::DeltaProduct::widths[0] + ops::DeltaProduct::widths[1] + ops::DeltaProduct::widths[2];
    const auto &tc = requireTensor(file, p + "ssm_conv1d.weight", {GDP_TAPS, convTotal}, {ggml::kF32, ggml::kBF16});
    const uint64_t convBytes = uint64_t{convTotal} * GDP_TAPS * 2u;
    countFixed(convBytes);
    if (storage_) {
      auto convBuf = storage_->loadBuffer(
          p + "ssm_conv1d.bf16", convBytes, [&file, tc](std::span<uint8_t> dst, const MetalBuffer &) {
            std::vector<uint8_t> raw(tc.bytes);
            readGgufRaw(file, tc, raw);
            std::vector<uint16_t> bf(uint64_t{convTotal} * GDP_TAPS);
            convertRawToBf16(tc.type, raw.data(), bf.data(), convTotal, GDP_TAPS);
            constexpr uint64_t rowB = GDP_TAPS * 2u;
            const uint32_t w0 = ops::DeltaProduct::widths[0];
            const uint32_t w1 = ops::DeltaProduct::widths[1];
            const uint32_t w2 = ops::DeltaProduct::widths[2];
            std::memcpy(dst.data(), bf.data(), uint64_t{w0} * rowB);
            permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data() + uint64_t{w0} * GDP_TAPS),
                           dst.data() + uint64_t{w0} * rowB, GDP_KEY, rowB);
            permuteGdpRows(reinterpret_cast<const uint8_t *>(bf.data() + uint64_t{w0 + w1} * GDP_TAPS),
                           dst.data() + uint64_t{w0 + w1} * rowB, GDP_VALUE, rowB);
            (void)w2;
          });
      uint64_t off = 0;
      for (uint32_t j = 0; j < 3u; ++j) {
        const uint64_t len = uint64_t{ops::DeltaProduct::widths[j]} * GDP_TAPS * 2u;
        result.weights.convolution[j] = backend_->view(convBuf, off, len);
        off += len;
      }
    }

    const auto &tLogA = requireTensor(file, p + "ssm_a.weight", {GDP_HEADS}, {ggml::kF32, ggml::kBF16});
    countFixed(GDP_HEADS * 2u);
    if (storage_) {
      result.weights.logA = storage_->loadBuffer(
          p + "ssm_a.log", GDP_HEADS * 2u, [&file, tLogA](std::span<uint8_t> dst, const MetalBuffer &) {
            std::vector<uint8_t> raw(tLogA.bytes);
            readGgufRaw(file, tLogA, raw);
            auto *out = reinterpret_cast<uint16_t *>(dst.data());
            for (uint32_t h = 0; h < GDP_HEADS; ++h) {
              float a = 0.0f;
              if (tLogA.type == ggml::kF32) std::memcpy(&a, raw.data() + h * 4u, 4);
              else {
                uint16_t b = 0;
                std::memcpy(&b, raw.data() + h * 2u, 2);
                a = bf16ToFloat(b);
              }
              if (!(a < 0.0f)) throw WeightStoreError("invalid non-negative ssm_a in " + tLogA.name);
              out[h] = floatToBf16(static_cast<float>(std::log(-double(a))));
            }
          });
    }
    result.weights.bias = tensorBf16(file, p + "ssm_dt.bias", {GDP_HEADS}, 1u, GDP_HEADS);
    result.weights.norm = tensorBf16(file, p + "ssm_norm.weight", {GDP_OUTPUT}, 1u, GDP_OUTPUT);
    result.output = trunkMatrix(file, p + "attn_output.weight", WIDE_WIDTH, GDP_OUTPUT);
    return result;
  }

  ops::SparseWeights sparse(const GgufFile &file, const std::string &p) {
    constexpr uint32_t query = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
    constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
    const auto &tq = requireTensor(file, p + "attn_q.weight", {WIDE_WIDTH, query}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tk = requireTensor(file, p + "attn_k.weight", {WIDE_WIDTH, SPARSE_MQA_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tv = requireTensor(file, p + "attn_v.weight", {WIDE_WIDTH, SPARSE_MQA_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &tik =
        requireTensor(file, p + "indexer.attn_k.weight", {WIDE_WIDTH, SPARSE_INDEX_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    const auto &th =
        requireTensor(file, p + "indexer.proj.weight", {WIDE_WIDTH, SPARSE_INDEX_HEADS}, {ggml::kF32, ggml::kBF16});
    const bool kvikQ8 = quantizeTrunk_ || tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 || tik.type == ggml::kQ8_0;
    const bool qQ8 = quantizeTrunk_ || tq.type == ggml::kQ8_0;
    countTrunk((tk.type == ggml::kQ8_0 || tv.type == ggml::kQ8_0 || tik.type == ggml::kQ8_0) ? ggml::kQ8_0 : ggml::kBF16,
               kvikOut, WIDE_WIDTH);
    countTrunk(tq.type, query, WIDE_WIDTH);
    countFixed(uint64_t{SPARSE_INDEX_HEADS} * WIDE_WIDTH * 2u);

    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    TextMatrix kvik, kMat, vMat, ikMat;
    std::vector<MatrixPart> kvikParts{{tk, SPARSE_MQA_WIDTH, 0u}, {tv, SPARSE_MQA_WIDTH, 0u}, {tik, SPARSE_INDEX_WIDTH, 0u}};
    if (kvikQ8) {
      kvik = packQ8Parts(file, p + "kv_ik.q8", std::move(kvikParts), kvikOut, WIDE_WIDTH);
      auto sliceQ8 = [&](uint32_t rowOff, uint32_t rows) -> TextMatrix {
        return {viewOrEmpty(kvik.values, uint64_t{rowOff} * WIDE_WIDTH, uint64_t{rows} * WIDE_WIDTH), rows, WIDE_WIDTH,
                viewOrEmpty(kvik.scales, uint64_t{rowOff} * (WIDE_WIDTH / 32u) * 2u,
                            uint64_t{rows} * (WIDE_WIDTH / 32u) * 2u)};
      };
      kMat = sliceQ8(0u, SPARSE_MQA_WIDTH);
      vMat = sliceQ8(SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH);
      ikMat = sliceQ8(SPARSE_MQA_WIDTH * 2u, SPARSE_INDEX_WIDTH);
    } else {
      auto kvikBuf = packBf16Parts(file, p + "kv_ik.weight", std::move(kvikParts), kvikOut, WIDE_WIDTH);
      const uint64_t kBytes = uint64_t{SPARSE_MQA_WIDTH} * WIDE_WIDTH * 2u;
      const uint64_t ikBytes = uint64_t{SPARSE_INDEX_WIDTH} * WIDE_WIDTH * 2u;
      kMat = {viewOrEmpty(kvikBuf, 0, kBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH};
      vMat = {viewOrEmpty(kvikBuf, kBytes, kBytes), SPARSE_MQA_WIDTH, WIDE_WIDTH};
      ikMat = {viewOrEmpty(kvikBuf, 2u * kBytes, ikBytes), SPARSE_INDEX_WIDTH, WIDE_WIDTH};
      kvik = {kvikBuf, kvikOut, WIDE_WIDTH};
    }

    TextMatrix qMat, headsMat, qHeadsMat{};
    if (qQ8) {
      qMat = packQ8Parts(file, p + "attn_q.q8", {{tq, query, 0u}}, query, WIDE_WIDTH);
      headsMat = {packBf16Parts(file, p + "indexer.proj.bf16", {{th, SPARSE_INDEX_HEADS, 0u}}, SPARSE_INDEX_HEADS,
                                WIDE_WIDTH),
                  SPARSE_INDEX_HEADS, WIDE_WIDTH};
    } else {
      auto qhBuf = packBf16Parts(file, p + "q_heads.weight",
                                 {{tq, query, 0u}, {th, SPARSE_INDEX_HEADS, 0u}}, query + SPARSE_INDEX_HEADS, WIDE_WIDTH);
      const uint64_t qBytes = uint64_t{query} * WIDE_WIDTH * 2u;
      const uint64_t hBytes = uint64_t{SPARSE_INDEX_HEADS} * WIDE_WIDTH * 2u;
      qMat = {viewOrEmpty(qhBuf, 0, qBytes), query, WIDE_WIDTH};
      headsMat = {viewOrEmpty(qhBuf, qBytes, hBytes), SPARSE_INDEX_HEADS, WIDE_WIDTH};
      qHeadsMat = {qhBuf, query + SPARSE_INDEX_HEADS, WIDE_WIDTH};
    }

    return {std::move(qMat),
            std::move(kMat),
            std::move(vMat),
            trunkMatrix(file, p + "attn_output.weight", WIDE_WIDTH, query),
            trunkMatrix(file, p + "indexer.attn_q_b.weight", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
            std::move(ikMat),
            std::move(headsMat),
            tensorBf16(file, p + "indexer.q_norm.weight", {WIDE_WIDTH}, 1u, WIDE_WIDTH),
            tensorBf16(file, p + "indexer.q_norm.bias", {WIDE_WIDTH}, 1u, WIDE_WIDTH),
            tensorBf16(file, p + "indexer.k_norm.weight", {SPARSE_INDEX_WIDTH}, 1u, SPARSE_INDEX_WIDTH),
            tensorBf16(file, p + "indexer.k_norm.bias", {SPARSE_INDEX_WIDTH}, 1u, SPARSE_INDEX_WIDTH),
            std::move(kvik),
            std::move(qHeadsMat)};
  }

  ops::ExpertMatrix expertsResident(const GgufFile &file, const std::string &name, uint32_t out, uint32_t in) {
    const GgufTensor &t = requireTensor(file, name, {in, out, LATENT_EXPERTS}, {ggml::kMXFP4});
    const uint64_t codesPerExp = uint64_t{out} * (in / 2u);
    const uint64_t scalesPerExp = uint64_t{out} * (in / 32u);
    const uint64_t totalCodes = codesPerExp * LATENT_EXPERTS;
    const uint64_t totalScales = scalesPerExp * LATENT_EXPERTS;
    countFixed(totalCodes + totalScales);
    if (!storage_) return {};
    auto combined = storage_->loadBuffer(
        name + ".mxfp4", totalCodes + totalScales,
        [&file, t, codesPerExp, scalesPerExp, totalCodes](std::span<uint8_t> dst, const MetalBuffer &) {
          const uint64_t blocksPerExp = scalesPerExp;
          const uint64_t ggufBytesPerExp = blocksPerExp * 17u;
          const WeightSource &src = file.source(t.file);
          constexpr uint32_t kBatch = 16u;
          std::vector<uint8_t> chunkBuf(ggufBytesPerExp * kBatch);
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          uint8_t *codesBase = dst.data();
          uint8_t *scalesBase = dst.data() + totalCodes;
          for (uint32_t baseExp = 0; baseExp < LATENT_EXPERTS; baseExp += kBatch) {
            const uint32_t count = std::min<uint32_t>(kBatch, LATENT_EXPERTS - baseExp);
            src.readData(t.offset + uint64_t{baseExp} * ggufBytesPerExp, {chunkBuf.data(), ggufBytesPerExp * count});
            auto run = [&](uint32_t begin, uint32_t end) {
              for (uint32_t i = begin; i < end; ++i) {
                const uint32_t e = baseExp + i;
                unpackGgmlMxfp4Matrix(chunkBuf.data() + uint64_t{i} * ggufBytesPerExp,
                                      codesBase + uint64_t{e} * codesPerExp,
                                      scalesBase + uint64_t{e} * scalesPerExp, blocksPerExp);
              }
            };
            const uint32_t wCount = std::min(workers, count);
            if (wCount <= 1u) {
              run(0, count);
            } else {
              std::vector<std::thread> threads;
              const uint32_t step = (count + wCount - 1u) / wCount;
              for (uint32_t w = 0; w < wCount; ++w) {
                const uint32_t b = w * step, e = std::min(count, b + step);
                if (b < e) threads.emplace_back(run, b, e);
              }
              for (auto &th : threads) th.join();
            }
          }
          src.checkUnchanged();
        });
    return {backend_->view(combined, 0, totalCodes), backend_->view(combined, totalCodes, totalScales)};
  }

  uint32_t collectStreamedExperts(const GgufFile &file, const std::string &p) {
    const GgufTensor &tw1 =
        requireTensor(file, p + "ffn_up_exps.weight", {LATENT_WIDTH, LATENT_HIDDEN, LATENT_EXPERTS}, {ggml::kMXFP4});
    const GgufTensor &tw2 =
        requireTensor(file, p + "ffn_down_exps.weight", {LATENT_HIDDEN, LATENT_WIDTH, LATENT_EXPERTS}, {ggml::kMXFP4});
    constexpr uint64_t kPerExpBytes = uint64_t{LATENT_W1_SCALES_BYTES} * 17u;
    countFixed(uint64_t{LATENT_EXPERTS} * LATENT_EXPERT_SLOT_BYTES);
    const WeightSource &src1 = file.source(tw1.file);
    const WeightSource &src2 = file.source(tw2.file);
    std::vector<LatentExpertSource> layerSources;
    layerSources.reserve(LATENT_EXPERTS);
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
      LatentExpertSource entry{};
      entry.ggufW1 = {&src1, tw1.offset + uint64_t{e} * kPerExpBytes, kPerExpBytes};
      entry.ggufW2 = {&src2, tw2.offset + uint64_t{e} * kPerExpBytes, kPerExpBytes};
      layerSources.push_back(entry);
    }
    const uint32_t index = static_cast<uint32_t>(streamSources_->size());
    streamSources_->push_back(std::move(layerSources));
    return index;
  }

  ops::LatentWeights latent(const GgufFile &file, const std::string &p) {
    ops::ExpertMatrix w1{}, w2{};
    uint32_t streamLayer = 0;
    if (streamSources_) {
      streamLayer = collectStreamedExperts(file, p);
    } else {
      w1 = expertsResident(file, p + "ffn_up_exps.weight", LATENT_HIDDEN, LATENT_WIDTH);
      w2 = expertsResident(file, p + "ffn_down_exps.weight", LATENT_WIDTH, LATENT_HIDDEN);
    }
    const auto &tg =
        requireTensor(file, p + "ffn_gate_inp.weight", {WIDE_WIDTH, LATENT_EXPERTS}, {ggml::kF32, ggml::kBF16});
    const auto &td =
        requireTensor(file, p + "ffn_latent_down.weight", {WIDE_WIDTH, LATENT_WIDTH}, {ggml::kBF16, ggml::kQ8_0});
    countFixed(uint64_t{LATENT_EXPERTS} * WIDE_WIDTH * 2u);
    countTrunk(td.type, LATENT_WIDTH, WIDE_WIDTH);

    auto viewOrEmpty = [&](const MetalBuffer &buf, uint64_t off, uint64_t len) {
      return buf ? backend_->view(buf, off, len) : MetalBuffer{};
    };
    const bool downQ8 = quantizeTrunk_ || td.type == ggml::kQ8_0;
    TextMatrix gateMat, downMat, gateDownMat{};
    if (downQ8) {
      gateMat = {packBf16Parts(file, p + "ffn_gate_inp.bf16", {{tg, LATENT_EXPERTS, 0u}}, LATENT_EXPERTS, WIDE_WIDTH),
                 LATENT_EXPERTS, WIDE_WIDTH};
      downMat = packQ8Parts(file, p + "ffn_latent_down.q8", {{td, LATENT_WIDTH, 0u}}, LATENT_WIDTH, WIDE_WIDTH);
    } else {
      auto gdBuf = packBf16Parts(file, p + "gate_down.weight", {{tg, LATENT_EXPERTS, 0u}, {td, LATENT_WIDTH, 0u}},
                                 LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH);
      const uint64_t gBytes = uint64_t{LATENT_EXPERTS} * WIDE_WIDTH * 2u;
      const uint64_t dBytes = uint64_t{LATENT_WIDTH} * WIDE_WIDTH * 2u;
      gateMat = {viewOrEmpty(gdBuf, 0, gBytes), LATENT_EXPERTS, WIDE_WIDTH};
      downMat = {viewOrEmpty(gdBuf, gBytes, dBytes), LATENT_WIDTH, WIDE_WIDTH};
      gateDownMat = {gdBuf, LATENT_EXPERTS + LATENT_WIDTH, WIDE_WIDTH};
    }
    return {std::move(gateMat),
            std::move(downMat),
            trunkMatrix(file, p + "ffn_latent_up.weight", WIDE_WIDTH, LATENT_WIDTH),
            tensorF32(file, p + "exp_probs_b.bias", {LATENT_EXPERTS}, LATENT_EXPERTS),
            tensorBf16(file, p + "ffn_routed_norm.weight", {LATENT_WIDTH}, 1u, LATENT_WIDTH),
            std::move(w1),
            std::move(w2),
            std::move(gateDownMat),
            nullptr,
            streamLayer};
  }

  Layer loadBlock(size_t b) {
    const auto &spec = kGgufBlocks[b];
    const std::string p = "blk." + std::to_string(b) + ".";
    Layer layer;
    auto &m = layer.mixer.emplace();
    m.reader = reader(target_, p + "hc_attn_read.weight", p + "attn_norm.weight");
    m.writer = writer(target_, p + "hc_attn_write.weight", p + "hc_attn_mix.weight");
    if (spec.sparse) m.attention = sparse(target_, p);
    else m.attention = delta(target_, p);
    if (spec.dense || spec.moe) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = reader(target_, p + "hc_ffn_read.weight", p + "ffn_norm.weight");
      ffn.writer = writer(target_, p + "hc_ffn_write.weight", p + "hc_ffn_mix.weight");
      if (spec.dense) {
        ffn.up = trunkMatrix(target_, p + "ffn_up.weight", 12288u, WIDE_WIDTH);
        ffn.down = trunkMatrix(target_, p + "ffn_down.weight", WIDE_WIDTH, 12288u);
      } else {
        ffn.up = trunkMatrix(target_, p + "ffn_up_shexp.weight", LATENT_HIDDEN, WIDE_WIDTH);
        ffn.down = trunkMatrix(target_, p + "ffn_down_shexp.weight", WIDE_WIDTH, LATENT_HIDDEN);
        ffn.shortcut = Shortcut{reader(target_, p + "hc_moe_read.weight", p + "ffn_pre_exp_norm.weight"),
                                latent(target_, p)};
      }
    }
    return layer;
  }
};

// Coordinates idle release/restore across trunk WeightImages and streamed experts.
class NemoWeightMemory final : public WeightMemory {
public:
  NemoWeightMemory(WeightImages &storage, std::shared_ptr<LatentExpertStore> store) noexcept
      : storage_(storage), store_(std::move(store)) {}

  [[nodiscard]] bool released() const noexcept override {
    return storage_.released() || (store_ && store_->released());
  }
  void release() override {
    if (store_) store_->release();
    storage_.release();
  }
  [[nodiscard]] bool restore(const metal::AllocationAdmission &admit) override {
    if (storage_.released() || storage_.writing()) {
      if (!storage_.restore(admit)) return false;
    }
    if (store_ && store_->released()) return store_->restore(admit);
    return true;
  }
  [[nodiscard]] bool writing() const noexcept override { return storage_.writing(); }
  void setCompletionNotifier(std::function<void()> notifier) override {
    storage_.setCompletionNotifier(std::move(notifier));
  }

private:
  WeightImages &storage_;
  std::shared_ptr<LatentExpertStore> store_;
};

struct NemoDraftConfig final {
  DFlashDraftLayout layout;
  uint32_t maskToken = 0;
  bool blockReadoutTaps = false;
};

NemoDraftConfig readDraftConfig(const std::filesystem::path &configPath) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    id parsed = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![parsed isKindOfClass:NSDictionary.class])
      throw std::invalid_argument("invalid DFlash2 draft config.json");
    NSDictionary *d = parsed;
    auto reqObj = [](NSDictionary *dict, NSString *key, const char *label) -> NSDictionary * {
      id v = dict[key];
      if (![v isKindOfClass:NSDictionary.class])
        throw std::invalid_argument(std::string("missing or invalid ") + label);
      return v;
    };
    auto reqArr = [](NSDictionary *dict, NSString *key, const char *label) -> NSArray * {
      id v = dict[key];
      if (![v isKindOfClass:NSArray.class])
        throw std::invalid_argument(std::string("missing or invalid ") + label);
      return v;
    };
    auto reqWhole = [](id v, const char *label) -> uint32_t {
      if (![v isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)v) == CFBooleanGetTypeID())
        throw std::invalid_argument(std::string("invalid integer ") + label);
      const double x = [v doubleValue];
      if (!std::isfinite(x) || x < 0 || x != std::floor(x) || x > UINT32_MAX)
        throw std::invalid_argument(std::string("out-of-range integer ") + label);
      return static_cast<uint32_t>(x);
    };
    auto reqBool = [](NSDictionary *dict, NSString *key, const char *label) -> bool {
      id v = dict[key];
      if (![v isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)v) != CFBooleanGetTypeID())
        throw std::invalid_argument(std::string("missing or invalid boolean ") + label);
      return [v boolValue];
    };
    auto checkOptBool = [&](NSDictionary *dict, NSString *key, bool want, const char *label) {
      id v = dict[key];
      if (!v || v == [NSNull null]) return;
      if (reqBool(dict, key, label) != want) throw std::invalid_argument(std::string("unsupported ") + label);
    };

    NSArray *arch = reqArr(d, @"architectures", "draft architectures");
    if (arch.count != 1 || ![arch[0] isEqual:@"DFlash2DraftModel"])
      throw std::invalid_argument("draft is not a DFlash2DraftModel");
    const uint32_t slidingWindow = reqWhole(d[@"sliding_window"], "draft sliding_window");
    if (reqWhole(d[@"hidden_size"], "draft hidden_size") != WIDE_WIDTH ||
        reqWhole(d[@"vocab_size"], "draft vocab_size") != NemoChonk::vocabulary ||
        reqWhole(d[@"head_dim"], "draft head_dim") != SPLASH_DRAFT_HEAD_DIMENSION ||
        (slidingWindow != ExecutionLimits::draftContextTokens && slidingWindow != 4096u))
      throw std::invalid_argument("draft geometry does not match NemoChonk");
    if (![d[@"hidden_act"] isEqual:@"silu"] || reqBool(d, @"attention_bias", "draft attention_bias") ||
        reqBool(d, @"tie_word_embeddings", "draft tie_word_embeddings"))
      throw std::invalid_argument("unsupported draft activation, bias, or embedding tying");
    id epsObj = d[@"rms_norm_eps"];
    if (![epsObj isKindOfClass:NSNumber.class] || std::fabs([epsObj doubleValue] - SPLASH_RMS_EPSILON) > 1e-12)
      throw std::invalid_argument("draft rms_norm_eps must be 1e-6");
    checkOptBool(d, @"attention_sink_bias", false, "draft attention_sink_bias");
    checkOptBool(d, @"use_gemma_norm", false, "draft use_gemma_norm");
    checkOptBool(d, @"has_embed_tokens", false, "draft has_embed_tokens");
    checkOptBool(d, @"rope_is_neox_style", true, "draft rope_is_neox_style");
    checkOptBool(d, @"is_neox_style", true, "draft is_neox_style");
    if (d[@"draft_vocab_size"] && d[@"draft_vocab_size"] != [NSNull null] &&
        reqWhole(d[@"draft_vocab_size"], "draft_vocab_size") != NemoChonk::vocabulary)
      throw std::invalid_argument("draft_vocab_size must match NemoChonk vocabulary");
    std::optional<uint32_t> numTargetLayers;
    if (d[@"num_target_layers"] && d[@"num_target_layers"] != [NSNull null]) {
      numTargetLayers = reqWhole(d[@"num_target_layers"], "num_target_layers");
      if (*numTargetLayers != kLayers.size() && *numTargetLayers != kGgufBlocks.size())
        throw std::invalid_argument("draft num_target_layers must be 72 or 40 for NemoChonk");
    }

    NSDictionary *rope = reqObj(d, @"rope_parameters", "draft rope_parameters");
    if (![rope[@"rope_type"] isEqual:@"default"])
      throw std::invalid_argument("draft rope_parameters.rope_type must be default");
    id thetaObj = rope[@"rope_theta"];
    if (![thetaObj isKindOfClass:NSNumber.class] || !std::isfinite([thetaObj doubleValue]) ||
        [thetaObj doubleValue] <= 0.0)
      throw std::invalid_argument("draft rope_theta must be positive");
    const float theta = [thetaObj floatValue];
    checkOptBool(rope, @"use_fope", false, "draft rope_parameters.use_fope");

    NSDictionary *fc = reqObj(d, @"dflash_config", "draft dflash_config");
    if (fc[@"num_target_layers"] && fc[@"num_target_layers"] != [NSNull null]) {
      const uint32_t fcLayers = reqWhole(fc[@"num_target_layers"], "dflash_config.num_target_layers");
      if ((fcLayers != kLayers.size() && fcLayers != kGgufBlocks.size()) ||
          (numTargetLayers && *numTargetLayers != fcLayers))
        throw std::invalid_argument("dflash_config.num_target_layers must be 72 or 40 for NemoChonk");
      numTargetLayers = fcLayers;
    }
    checkOptBool(fc, @"attention_sink_bias", false, "dflash_config.attention_sink_bias");
    if (fc[@"attention_mode"] && fc[@"attention_mode"] != [NSNull null] && ![fc[@"attention_mode"] isEqual:@"gqa"])
      throw std::invalid_argument("dflash_config.attention_mode must be gqa");
    const uint32_t blockSize = reqWhole(fc[@"block_size"], "dflash_config.block_size");
    const uint32_t convTaps = reqWhole(fc[@"conv_kernel_size"], "dflash_config.conv_kernel_size");
    const uint32_t selectorTopK = reqWhole(fc[@"selector_top_k"], "dflash_config.selector_top_k");
    if ((blockSize != SPLASH_DRAFT_QUERY_ROWS && blockSize != SPLASH_TARGET_VERIFY_ROWS) ||
        reqWhole(fc[@"conv_group_size"], "dflash_config.conv_group_size") != SPLASH_DRAFT_CONVOLUTION_GROUP ||
        (convTaps != 2u && convTaps != 4u) ||
        reqWhole(fc[@"selector_rank"], "dflash_config.selector_rank") != SPLASH_DRAFT_SELECTOR_RANK ||
        (selectorTopK != SPLASH_DRAFT_CANDIDATES && selectorTopK != 32u))
      throw std::invalid_argument("unsupported dflash_config geometry");
    bool tapModeBlockReadout = false;
    if (fc[@"tap_mode"] && fc[@"tap_mode"] != [NSNull null]) {
      if ([fc[@"tap_mode"] isEqual:@"block_readout"]) tapModeBlockReadout = true;
      else throw std::invalid_argument("unsupported dflash_config.tap_mode");
    }
    const uint32_t maskToken = reqWhole(fc[@"mask_token_id"], "dflash_config.mask_token_id");
    if (maskToken >= NemoChonk::vocabulary)
      throw std::invalid_argument("dflash_config.mask_token_id exceeds vocabulary");

    NSArray *ids = reqArr(fc, @"target_layer_ids", "dflash_config.target_layer_ids");
    std::vector<uint32_t> targetLayers;
    targetLayers.reserve(ids.count);
    for (id v in ids) targetLayers.push_back(reqWhole(v, "dflash_config.target_layer_ids"));
    bool blockReadoutTaps = false;
    if (targetLayers.size() == NemoChonk::draftTapLayers.size() &&
        std::ranges::equal(targetLayers, NemoChonk::draftTapLayers) && !tapModeBlockReadout &&
        (!numTargetLayers || *numTargetLayers == kLayers.size())) {
      blockReadoutTaps = false;
    } else if (targetLayers.size() == NemoChonk::draftTapLayers.size() &&
               (tapModeBlockReadout || numTargetLayers == kGgufBlocks.size()) &&
               targetLayers.back() == kGgufBlocks.size() - 1 &&
               std::ranges::adjacent_find(targetLayers, std::ranges::greater_equal{}) == targetLayers.end()) {
      blockReadoutTaps = true;
    } else {
      throw std::invalid_argument(
          "NemoChonk DFlash2 draft target_layer_ids must be [5, 21, 39, 57, 72] or 5 ascending block_readout ids ending at 39");
    }

    const uint32_t numLayers = reqWhole(d[@"num_hidden_layers"], "draft num_hidden_layers");
    const uint32_t inter = reqWhole(d[@"intermediate_size"], "draft intermediate_size");
    NSArray *layerTypes = reqArr(d, @"layer_types", "draft layer_types");
    if (layerTypes.count != numLayers)
      throw std::invalid_argument("draft layer_types length must match num_hidden_layers");
    for (id lt in layerTypes)
      if (![lt isEqual:@"sliding_attention"] && ![lt isEqual:@"full_attention"])
        throw std::invalid_argument("draft layer_types must be sliding_attention or full_attention");

    uint32_t noRopeMask = 0;
    if (d[@"no_rope_layers"] && d[@"no_rope_layers"] != [NSNull null]) {
      NSArray *noRope = reqArr(d, @"no_rope_layers", "draft no_rope_layers");
      for (id v in noRope) {
        const uint32_t idx = reqWhole(v, "draft no_rope_layers");
        if (idx >= numLayers || idx >= 32u)
          throw std::invalid_argument("draft no_rope_layers index out of range");
        noRopeMask |= (1u << idx);
      }
    }

    const uint32_t qHeads = reqWhole(d[@"num_attention_heads"], "draft num_attention_heads");
    const uint32_t kvHeads = reqWhole(d[@"num_key_value_heads"], "draft num_key_value_heads");
    const uint32_t queryRows =
        draft_heads_compiled(qHeads, kvHeads, blockSize) ? blockSize : SPLASH_DRAFT_QUERY_ROWS;
    const DraftAttentionHeads heads{.query = qHeads,
                                    .kv = kvHeads,
                                    .causal = reqBool(d, @"is_causal", "draft is_causal"),
                                    .convTaps = convTaps,
                                    .queryRows = queryRows,
                                    .noRopeLayerMask = noRopeMask};
    return {draftLayout(WIDE_WIDTH, NemoChonk::vocabulary, numLayers, inter, theta, targetLayers, heads,
                        SPLASH_RMS_EPSILON),
            maskToken, blockReadoutTaps};
  }
}

ops::LinearScratch allocateLinearScratch(MetalBackend &backend, const ops::LinearScratchSize &size,
                                         const char *label) {
  ops::LinearScratch s{};
  auto alloc = [&](uint64_t bytes, const char *suffix) -> MetalBuffer {
    if (!bytes) return {};
    MetalBuffer buf = shared(backend, bytes, std::string(label) + " " + suffix);
    std::memset(buf.contents(), 0, bytes);
    return buf;
  };
  s.input = alloc(size.input, "input");
  s.sums = alloc(size.sums, "sums");
  s.partials = alloc(size.partials, "partials");
  s.counters = alloc(size.counters, "counters");
  s.rotated = alloc(size.rotated, "rotated");
  s.loraDown = alloc(size.loraDown, "lora-down");
  s.loraRows = alloc(size.loraRows, "lora-rows");
  return s;
}

ops::ProjectionShape af4g64Shape(uint32_t out, uint32_t in) {
  return ops::Projection(out, in,
                         ops::BlockWeights{{ops::QuantizedSegment::planes(GGUF_FMT_AF4G64, out, in, {}, {}, {})}})
      .shape();
}

// --- oMLX mistral_large5 / omlx_oqh v2 (Trellis) loader ---

void unpackTrellisWords(uint32_t *data, uint32_t columns, uint64_t tileRows, uint32_t code) {
  try {
    unpackTrellisWordsInPlace(data, columns, tileRows, code);
  } catch (const std::invalid_argument &e) {
    throw WeightStoreError(e.what());
  }
}

void quantizeFloatRowToSplitQ8(const float *src, int8_t *dstCode, uint16_t *dstScale, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    float maxAbs = 0.0f;
    for (uint32_t k = 0; k < 32u; ++k) {
      const float a = std::fabs(src[b * 32u + k]);
      if (a > maxAbs) maxAbs = a;
    }
    const uint16_t bfScale = floatToBf16(maxAbs / 127.0f);
    dstScale[b] = bfScale;
    const float roundedScale = bf16ToFloat(bfScale);
    const float inv = roundedScale > 0.0f ? 1.0f / roundedScale : 0.0f;
    int8_t *outBlk = dstCode + b * 32u;
    for (uint32_t k = 0; k < 32u; ++k)
      outBlk[k] = static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(src[b * 32u + k] * inv)), -127, 127));
  }
}

void quantizeFloatRowToDraftQ4(const float *src, uint8_t *dstCode, uint16_t *dstScale, uint32_t in) noexcept {
  const uint32_t blocks = in / 32u;
  for (uint32_t b = 0; b < blocks; ++b) {
    float maxAbs = 0.0f;
    for (uint32_t k = 0; k < 32u; ++k) {
      const float a = std::fabs(src[b * 32u + k]);
      if (a > maxAbs) maxAbs = a;
    }
    const uint16_t bfScale = floatToBf16(maxAbs / 7.0f);
    dstScale[b] = bfScale;
    const float inv = maxAbs > 0.0f ? 7.0f / maxAbs : 0.0f;
    uint8_t *outBlk = dstCode + b * 16u;
    for (uint32_t k = 0; k < 16u; ++k) {
      const int q0 = std::clamp<int>(static_cast<int>(std::lround(src[b * 32u + 2u * k] * inv)), -7, 7) + 8;
      const int q1 = std::clamp<int>(static_cast<int>(std::lround(src[b * 32u + 2u * k + 1u] * inv)), -7, 7) + 8;
      outBlk[k] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

void dequantizeMlxAffineRow(const uint32_t *words, const uint16_t *scales, const uint16_t *biases, bool fp16Scale,
                            uint32_t bits, uint32_t groupSize, uint32_t in, float *dst) noexcept {
  const uint32_t mask = (1u << bits) - 1u;
  const uint32_t perWord = 32u / bits;
  const uint32_t groups = in / groupSize;
  for (uint32_t g = 0; g < groups; ++g) {
    const float sc = fp16Scale ? fp16ToFloat(scales[g]) : bf16ToFloat(scales[g]);
    const float bi = fp16Scale ? fp16ToFloat(biases[g]) : bf16ToFloat(biases[g]);
    const uint32_t base = g * groupSize;
    for (uint32_t i = 0; i < groupSize; ++i) {
      const uint32_t col = base + i;
      const uint32_t q = (words[col / perWord] >> ((col % perWord) * bits)) & mask;
      dst[col] = static_cast<float>(q) * sc + bi;
    }
  }
}

bool isOmlxDirectory(const std::filesystem::path &directory) {
  std::error_code error;
  const auto configPath = directory / "config.json";
  if (!std::filesystem::is_regular_file(configPath, error)) return false;
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    id parsed = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![parsed isKindOfClass:NSDictionary.class]) return false;
    if ([parsed[@"model_type"] isEqual:@"mistral_large5"]) return true;
    id text = parsed[@"text_config"];
    return [text isKindOfClass:NSDictionary.class] && [text[@"model_type"] isEqual:@"mistral_large5"];
  }
}

struct OmlxConfig final {
  OqhManifest oqh;
  bool hasVisionConfig = false;
};

OmlxConfig readOmlxConfig(const std::filesystem::path &directory, bool vision) {
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@((directory / "config.json").c_str())];
    id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![root isKindOfClass:NSDictionary.class]) throw WeightStoreError("invalid oMLX mistral_large5 config.json");
    NSDictionary *text = [root[@"text_config"] isKindOfClass:NSDictionary.class] ? root[@"text_config"] : root;
    auto eqNum = [](id v, double expected, double tol = 1e-9) {
      return [v isKindOfClass:NSNumber.class] && std::fabs([v doubleValue] - expected) <= tol;
    };
    if (![text[@"model_type"] isEqual:@"mistral_large5"] || !eqNum(text[@"vocab_size"], NemoChonk::vocabulary) ||
        !eqNum(text[@"hidden_size"], WIDE_WIDTH) || !eqNum(text[@"num_hidden_layers"], kGgufBlocks.size()) ||
        ![text[@"hybrid_layer_pattern"] isEqual:@(kLayers.data())] ||
        !eqNum(text[@"max_position_embeddings"], NemoChonk::maximumContext) ||
        !eqNum(text[@"num_attention_heads"], SPARSE_QUERY_HEADS) || !eqNum(text[@"num_key_value_heads"], 1) ||
        !eqNum(text[@"head_dim"], SPARSE_MQA_WIDTH) || !eqNum(text[@"intermediate_size"], 12288) ||
        !eqNum(text[@"rms_norm_eps"], 1e-5, 1e-7) || !eqNum(text[@"activation_tanh_clamp_scale"], 16.0, 1e-4) ||
        !eqNum(text[@"num_residual_streams"], 3) || !eqNum(text[@"linear_num_key_heads"], GDP_HEADS) ||
        !eqNum(text[@"linear_num_value_heads"], GDP_HEADS) || !eqNum(text[@"linear_key_head_dim"], GDP_KEY) ||
        !eqNum(text[@"linear_value_head_dim"], GDP_VALUE) || !eqNum(text[@"linear_conv_kernel_dim"], GDP_TAPS) ||
        !eqNum(text[@"linear_num_householder"], GDP_STEPS) || !eqNum(text[@"n_routed_experts"], LATENT_EXPERTS) ||
        !eqNum(text[@"num_experts_per_tok"], LATENT_ROUTES) || !eqNum(text[@"moe_intermediate_size"], LATENT_HIDDEN) ||
        !eqNum(text[@"moe_latent_size"], LATENT_WIDTH) || !eqNum(text[@"n_shared_experts"], 1) ||
        !eqNum(text[@"routed_scaling_factor"], 3.16, 1e-4) || !eqNum(text[@"index_topk"], SPARSE_KEYS) ||
        !eqNum(text[@"index_n_heads"], SPARSE_INDEX_HEADS) || !eqNum(text[@"index_head_dim"], SPARSE_INDEX_WIDTH) ||
        !eqNum(text[@"indexer_norm_eps"], 1e-6, 1e-8))
      throw WeightStoreError("unsupported oMLX mistral_large5 text_config geometry");

    OmlxConfig result;
    id vis = root[@"vision_config"];
    result.hasVisionConfig = [vis isKindOfClass:NSDictionary.class];
    if (vision) {
      if (!result.hasVisionConfig || ![vis[@"model_type"] isEqual:@"pixtral"] ||
          !eqNum(vis[@"hidden_size"], ops::Pixtral::hidden) ||
          !eqNum(vis[@"intermediate_size"], ops::Pixtral::intermediate) || !eqNum(vis[@"num_hidden_layers"], 30) ||
          !eqNum(vis[@"num_attention_heads"], 16) || !eqNum(vis[@"patch_size"], ops::Pixtral::patch) ||
          !eqNum(vis[@"image_size"], 1540))
        throw WeightStoreError("unsupported oMLX mistral_large5 vision_config");
    }

    if (id oqh = root[@"omlx_oqh"]; oqh && oqh != [NSNull null]) {
      if (![oqh isKindOfClass:NSDictionary.class] || !eqNum(oqh[@"version"], 2))
        throw WeightStoreError("unsupported omlx_oqh version; expected version 2");
      id tensors = oqh[@"tensors"];
      if (![tensors isKindOfClass:NSDictionary.class] || ![tensors count])
        throw WeightStoreError("omlx_oqh tensors must be a non-empty object");
      for (id key in tensors) {
        if (![key isKindOfClass:NSString.class]) throw WeightStoreError("invalid omlx_oqh tensor key");
        id entry = tensors[key];
        NSString *codeStr = nil;
        if ([entry isKindOfClass:NSString.class]) codeStr = entry;
        else if ([entry isKindOfClass:NSDictionary.class] && [entry[@"code"] isKindOfClass:NSString.class])
          codeStr = entry[@"code"];
        else
          throw WeightStoreError(std::string("invalid omlx_oqh entry for ") + [key UTF8String]);
        result.oqh.emplace([key UTF8String], oqhCode([codeStr UTF8String]));
      }
    }
    return result;
  }
}

class OmlxLoader final {
public:
  OmlxLoader(const SafetensorsCheckpoint &source, const OmlxConfig &config, WeightImages *storage,
             MetalBackend *backend = nullptr, bool quantizeTrunk = false,
             std::vector<std::vector<LatentExpertSource>> *streamSources = nullptr)
      : source_(source), config_(config), storage_(storage), backend_(backend), quantizeTrunk_(quantizeTrunk),
        streamSources_(streamSources) {}

  [[nodiscard]] uint64_t totalBytes() const noexcept { return totalBytes_; }
  [[nodiscard]] OmlxWeightStats weightStats() const noexcept {
    return {.totalBytes = totalBytes_,
            .expertWordsBytes = expertWordsBytes_,
            .slotStride = maxSlotBytes_ ? ((maxSlotBytes_ + 15u) & ~uint64_t{15u}) : 0u,
            .expertLayers = expertLayers_};
  }

  ops::PixtralWeights vision() {
    ops::PixtralWeights result;
    constexpr uint32_t width = ops::Pixtral::hidden, ff = ops::Pixtral::intermediate;
    result.patches = loadPatchConv("vision_tower.patch_conv.weight");
    result.inputNorm = tensorBf16("vision_tower.ln_pre.weight", {width});
    for (size_t i = 0; i < result.blocks.size(); ++i) {
      const auto p = "vision_tower.transformer.layers." + std::to_string(i) + ".";
      result.blocks[i] = {tensorBf16(p + "attention_norm.weight", {width}),
                          loadVisionRopeProj(p + "attention.q_proj.weight", width),
                          loadVisionRopeProj(p + "attention.k_proj.weight", width),
                          tensorBf16(p + "attention.v_proj.weight", {width, width}),
                          tensorBf16(p + "attention.o_proj.weight", {width, width}),
                          tensorBf16(p + "ffn_norm.weight", {width}),
                          tensorBf16(p + "feed_forward.gate_proj.weight", {ff, width}),
                          tensorBf16(p + "feed_forward.up_proj.weight", {ff, width}),
                          tensorBf16(p + "feed_forward.down_proj.weight", {width, ff})};
    }
    result.mergerNorm = tensorBf16("multi_modal_projector.norm.weight", {width});
    result.merge = tensorBf16("multi_modal_projector.patch_merger.merging_layer.weight", {width, width * 4u});
    result.adaptIn = tensorBf16("multi_modal_projector.linear_1.weight", {WIDE_WIDTH, width});
    result.adaptOut = tensorBf16("multi_modal_projector.linear_2.weight", {WIDE_WIDTH, WIDE_WIDTH});
    source_.checkUnchanged();
    return result;
  }

  Weights load(bool *hasPredictor = nullptr, bool skipPredictor = false) {
    Weights result;
    result.embedding = loadFlexMatrix("language_model.model.embed_tokens", NemoChonk::vocabulary, WIDE_WIDTH);
    result.layers.reserve(kGgufBlocks.size());
    for (size_t b = 0; b < kGgufBlocks.size(); ++b) result.layers.push_back(loadBlock(b));
    result.readout = {loadF32AsBf16("language_model.model.wide_residual_readout.read_logit", {3}),
                      tensorBf16("language_model.model.norm.weight", {WIDE_WIDTH})};
    result.output = loadFlexMatrix("language_model.lm_head", NemoChonk::vocabulary, WIDE_WIDTH);

    const bool mtpPresent = !skipPredictor && source_.find("language_model.mtp.eagle_linear.weight") != nullptr;
    if (hasPredictor) *hasPredictor = mtpPresent;
    if (mtpPresent) {
      result.draftOutput = loadDraftHead("language_model.lm_head", NemoChonk::vocabulary, WIDE_WIDTH);
      const std::string p = "language_model.mtp.layers.0.";
      result.predictor = {tensorBf16("language_model.mtp.norm_e.weight", {WIDE_WIDTH}),
                          tensorBf16("language_model.mtp.norm_h.weight", {WIDE_WIDTH}),
                          loadFlexMatrix("language_model.mtp.eagle_linear", WIDE_WIDTH, 2u * WIDE_WIDTH),
                          tensorBf16(p + "input_layernorm.weight", {WIDE_WIDTH}),
                          tensorBf16(p + "mlp.shortcut_norm.weight", {WIDE_WIDTH}),
                          tensorBf16(p + "post_attention_layernorm.weight", {WIDE_WIDTH}),
                          tensorBf16("language_model.mtp.norm.weight", {WIDE_WIDTH}),
                          loadSparse(p + "self_attn."),
                          loadFlexMatrix(p + "mlp.shared_experts.w1", LATENT_HIDDEN, WIDE_WIDTH),
                          loadFlexMatrix(p + "mlp.shared_experts.w2", WIDE_WIDTH, LATENT_HIDDEN),
                          loadLatent(p + "mlp.")};
    }
    source_.checkUnchanged();
    return result;
  }

private:
  const SafetensorsCheckpoint &source_;
  const OmlxConfig &config_;
  WeightImages *storage_;
  MetalBackend *backend_;
  bool quantizeTrunk_;
  std::vector<std::vector<LatentExpertSource>> *streamSources_;
  uint64_t totalBytes_ = 0;
  uint64_t expertWordsBytes_ = 0;
  uint64_t maxSlotBytes_ = 0;
  uint32_t expertLayers_ = 0;

  void count(uint64_t bytes) noexcept { totalBytes_ += bytes; }

  const SourceTensor &require(const std::string &name, const std::vector<uint64_t> &shape, const char *type) const {
    const auto &t = source_.require(name);
    if (t.dtype != type || t.shape != shape) throw WeightStoreError("unexpected type or shape for " + name);
    return t;
  }

  MetalBuffer tensorBf16(const std::string &name, const std::vector<uint64_t> &shape) {
    const auto &t = require(name, shape, "BF16");
    count(t.bytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, t.bytes, [&t](std::span<uint8_t> bytes, const MetalBuffer &) {
      t.read(0, bytes);
      t.file->checkUnchanged();
    });
  }

  MetalBuffer loadF32AsBf16(const std::string &name, const std::vector<uint64_t> &shape) {
    const auto &t = source_.require(name);
    if ((t.dtype != "F32" && t.dtype != "BF16") || t.shape != shape)
      throw WeightStoreError("unexpected type or shape for " + name);
    uint64_t elems = 1;
    for (uint64_t d : shape) elems *= d;
    const uint64_t outBytes = elems * 2u;
    count(outBytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name + ".bf16", outBytes, [&t, elems](std::span<uint8_t> dst, const MetalBuffer &) {
      if (t.dtype == "BF16") {
        t.read(0, dst);
      } else {
        std::vector<float> tmp(elems);
        t.read(0, {reinterpret_cast<uint8_t *>(tmp.data()), tmp.size() * sizeof(float)});
        auto *out = reinterpret_cast<uint16_t *>(dst.data());
        for (uint64_t i = 0; i < elems; ++i) out[i] = floatToBf16(tmp[i]);
      }
      t.file->checkUnchanged();
    });
  }

  MetalBuffer loadPatchConv(const std::string &name) {
    constexpr uint32_t outC = ops::Pixtral::hidden, inC = 3u, kH = 14u, kW = 14u;
    const auto &t = source_.require(name);
    const bool nhwc = t.shape == std::vector<uint64_t>{outC, kH, kW, inC};
    const bool nchw = t.shape == std::vector<uint64_t>{outC, inC, kH, kW};
    if (t.dtype != "BF16" || (!nhwc && !nchw)) throw WeightStoreError("unexpected shape for " + name);
    count(t.bytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name, t.bytes, [&t, nhwc](std::span<uint8_t> dst, const MetalBuffer &) {
      if (!nhwc) {
        t.read(0, dst);
      } else {
        std::vector<uint16_t> raw(uint64_t{outC} * kH * kW * inC);
        t.read(0, {reinterpret_cast<uint8_t *>(raw.data()), raw.size() * 2u});
        auto *out = reinterpret_cast<uint16_t *>(dst.data());
        for (uint32_t o = 0; o < outC; ++o)
          for (uint32_t y = 0; y < kH; ++y)
            for (uint32_t x = 0; x < kW; ++x)
              for (uint32_t c = 0; c < inC; ++c)
                out[((o * inC + c) * kH + y) * kW + x] = raw[((o * kH + y) * kW + x) * inC + c];
      }
      t.file->checkUnchanged();
    });
  }

  MetalBuffer loadVisionRopeProj(const std::string &name, uint32_t width) {
    const auto &t = require(name, {width, width}, "BF16");
    count(t.bytes);
    if (!storage_) return {};
    return storage_->loadBuffer(name + ".interleaved", t.bytes,
                                [&t, width](std::span<uint8_t> dst, const MetalBuffer &) {
                                  std::vector<uint16_t> raw(uint64_t{width} * width);
                                  t.read(0, {reinterpret_cast<uint8_t *>(raw.data()), raw.size() * 2u});
                                  auto *out = reinterpret_cast<uint16_t *>(dst.data());
                                  constexpr uint32_t heads = 16u, halfHead = 64u;
                                  const uint64_t rowBytes = uint64_t{width} * 2u;
                                  for (uint32_t h = 0; h < heads; ++h)
                                    for (uint32_t p = 0; p < halfHead; ++p)
                                      for (uint32_t c = 0; c < 2u; ++c) {
                                        const uint32_t srcRow = h * (2u * halfHead) + c * halfHead + p;
                                        const uint32_t dstRow = h * (2u * halfHead) + p * 2u + c;
                                        std::memcpy(out + uint64_t{dstRow} * width, raw.data() + uint64_t{srcRow} * width,
                                                    rowBytes);
                                      }
                                  t.file->checkUnchanged();
                                });
  }

  std::optional<TrellisCode> trellisCodeFor(const std::string &path) const {
    if (const auto it = config_.oqh.find(path); it != config_.oqh.end()) return it->second;
    if (const SourceTensor *w = source_.find(path + ".tq_words")) {
      if (w->shape.size() >= 2 && w->dtype == "U32") {
        // Infer code from tq_words last dim when config.json omits omlx_oqh.
        if (const SourceTensor *isign = source_.find(path + ".tq_isign")) {
          if (isign->shape.size() >= 2) {
            const uint64_t k = isign->shape[isign->shape.size() - 2] * isign->shape.back() * 32u;
            if (k && (w->shape.back() * 256u) % k == 0) {
              const uint32_t c = static_cast<uint32_t>((w->shape.back() * 256u) / k);
              if (trellis_words(c)) return static_cast<TrellisCode>(c);
            }
          }
        }
      }
    }
    return std::nullopt;
  }

  struct AffineSpec final {
    const SourceTensor *weight;
    const SourceTensor *scales;
    const SourceTensor *biases;
    uint32_t bits;
    uint32_t groupSize;
    bool fp16Scale;
  };

  std::optional<AffineSpec> findAffine(const std::string &path, uint32_t out, uint32_t in) const {
    const SourceTensor *scales = source_.find(path + ".scales");
    const SourceTensor *biases = source_.find(path + ".biases");
    if (!scales || !biases) return std::nullopt;
    const SourceTensor &w = source_.require(path + ".weight");
    if (w.dtype != "U32" || w.shape.size() != 2 || w.shape[0] != out || scales->shape.size() != 2 ||
        scales->shape[0] != out || biases->shape != scales->shape || biases->dtype != scales->dtype ||
        (scales->dtype != "BF16" && scales->dtype != "F16"))
      throw WeightStoreError("invalid MLX affine tensor metadata for " + path);
    const uint64_t packedCols = w.shape[1], groups = scales->shape[1];
    if (!groups || in % groups != 0 || (packedCols * 32u) % in != 0)
      throw WeightStoreError("invalid MLX affine dimensions for " + path);
    const uint32_t bits = static_cast<uint32_t>((packedCols * 32u) / in);
    const uint32_t groupSize = static_cast<uint32_t>(in / groups);
    if ((bits != 8u && bits != 4u) || (groupSize != 32u && groupSize != 64u && groupSize != 128u))
      throw WeightStoreError("unsupported MLX affine format (" + std::to_string(bits) + "-bit g" +
                             std::to_string(groupSize) + ") for " + path);
    return AffineSpec{&w, scales, biases, bits, groupSize, scales->dtype == "F16"};
  }

  TextMatrix loadTrellis(const std::string &path, uint32_t out, uint32_t in, TrellisCode code) {
    const uint32_t rotIn = std::min<uint32_t>(TRELLIS_ROTATION_MAX, in & -in);
    if (!trellis_words(code) || out % TRELLIS_OUTPUT_BLOCK || in % 64u || !trellis_rotation_block(rotIn))
      throw WeightStoreError("invalid Trellis matrix geometry for " + path);
    const auto &words = require(path + ".tq_words", {out, uint64_t{in} * code / 256u}, "U32");
    const auto &scales = require(path + ".tq_rscale", {out}, "F32");
    const auto &isign = require(path + ".tq_isign", {in / rotIn, rotIn / 32u}, "U32");
    const auto &osign = require(path + ".tq_osign", {out / TRELLIS_OUTPUT_BLOCK, TRELLIS_OUTPUT_BLOCK / 32u}, "U32");
    const uint64_t wordsBytes = words.bytes;
    const uint64_t signsBytes = (uint64_t{in} + out) / 8u;
    const uint64_t scalesBytes = scales.bytes;
    const uint64_t wordsPad = (wordsBytes + 15u) & ~uint64_t{15u};
    const uint64_t signsPad = (signsBytes + 15u) & ~uint64_t{15u};
    count(wordsPad + signsPad + scalesBytes);
    if (!storage_) return {{}, out, in, {}, false, {}, code, rotIn};
    auto buf = storage_->loadBuffer(
        path + ".trellis", wordsPad + signsPad + scalesBytes,
        [&words, &scales, &isign, &osign, out, in, code, wordsBytes, wordsPad, signsPad, scalesBytes,
         &source = source_](std::span<uint8_t> dst, const MetalBuffer &) {
          words.read(0, dst.first(wordsBytes));
          const uint64_t tileRows = out / 16u;
          const uint64_t rowWords = uint64_t{in / 16u} * code;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto *wPtr = reinterpret_cast<uint32_t *>(dst.data());
          if (workers <= 1u || tileRows < 16u) {
            unpackTrellisWords(wPtr, in, tileRows, code);
          } else {
            std::vector<std::thread> threads;
            const uint64_t chunk = (tileRows + workers - 1u) / workers;
            for (uint32_t w = 0; w < workers; ++w) {
              const uint64_t r0 = w * chunk, r1 = std::min(tileRows, r0 + chunk);
              if (r0 < r1)
                threads.emplace_back([=] { unpackTrellisWords(wPtr + r0 * rowWords, in, r1 - r0, code); });
            }
            for (auto &th : threads) th.join();
          }
          uint8_t *signsDst = dst.data() + wordsPad;
          isign.read(0, {signsDst, in / 8u});
          osign.read(0, {signsDst + in / 8u, out / 8u});
          uint8_t *scalesDst = dst.data() + wordsPad + signsPad;
          scales.read(0, {scalesDst, scalesBytes});
          const auto *sc = reinterpret_cast<const float *>(scalesDst);
          for (uint32_t r = 0; r < out; ++r)
            if (!std::isfinite(sc[r]) || sc[r] == 0.0f) throw WeightStoreError("invalid oQh row scale");
          source.checkUnchanged();
        });
    return {backend_->view(buf, 0, wordsBytes),       out, in, backend_->view(buf, wordsPad + signsPad, scalesBytes),
            false,                                    backend_->view(buf, wordsPad, signsBytes),
            static_cast<uint32_t>(code),              rotIn};
  }

  std::vector<TextMatrix> loadTrellisSlices(const std::string &path, uint32_t totalOut, uint32_t in, TrellisCode code,
                                            std::initializer_list<std::pair<uint32_t, uint32_t>> slices) {
    const uint32_t rotIn = std::min<uint32_t>(TRELLIS_ROTATION_MAX, in & -in);
    if (!trellis_words(code) || totalOut % TRELLIS_OUTPUT_BLOCK || in % 64u || !trellis_rotation_block(rotIn))
      throw WeightStoreError("invalid Trellis sliced geometry for " + path);
    const auto &words = require(path + ".tq_words", {totalOut, uint64_t{in} * code / 256u}, "U32");
    const auto &scales = require(path + ".tq_rscale", {totalOut}, "F32");
    const auto &isign = require(path + ".tq_isign", {in / rotIn, rotIn / 32u}, "U32");
    const auto &osign =
        require(path + ".tq_osign", {totalOut / TRELLIS_OUTPUT_BLOCK, TRELLIS_OUTPUT_BLOCK / 32u}, "U32");
    const uint64_t wordsBytes = words.bytes, scalesBytes = scales.bytes;
    const uint64_t wordsPad = (wordsBytes + 15u) & ~uint64_t{15u};
    const uint64_t scalesPad = (scalesBytes + 15u) & ~uint64_t{15u};
    uint64_t totalSignsPad = 0;
    std::vector<uint64_t> sliceSignOffsets;
    for (const auto &[rowOff, rows] : slices) {
      if (rowOff % TRELLIS_OUTPUT_BLOCK || rows % TRELLIS_OUTPUT_BLOCK || rowOff + rows > totalOut)
        throw WeightStoreError("unaligned Trellis slice for " + path);
      sliceSignOffsets.push_back(totalSignsPad);
      totalSignsPad += (((uint64_t{in} + rows) / 8u) + 15u) & ~uint64_t{15u};
    }
    count(wordsPad + scalesPad + totalSignsPad);
    std::vector<TextMatrix> result;
    if (!storage_) {
      for (const auto &[rowOff, rows] : slices) result.push_back({{}, rows, in, {}, false, {}, code, rotIn});
      return result;
    }
    std::vector<std::pair<uint32_t, uint32_t>> sliceVec(slices);
    auto buf = storage_->loadBuffer(
        path + ".trellis_sliced", wordsPad + scalesPad + totalSignsPad,
        [&words, &scales, &isign, &osign, totalOut, in, code, wordsBytes, wordsPad, scalesBytes, scalesPad,
         sliceVec, sliceSignOffsets, &source = source_](std::span<uint8_t> dst, const MetalBuffer &) {
          words.read(0, dst.first(wordsBytes));
          unpackTrellisWords(reinterpret_cast<uint32_t *>(dst.data()), in, totalOut / 16u, code);
          scales.read(0, dst.subspan(wordsPad, scalesBytes));
          const auto *sc = reinterpret_cast<const float *>(dst.data() + wordsPad);
          for (uint32_t r = 0; r < totalOut; ++r)
            if (!std::isfinite(sc[r]) || sc[r] == 0.0f) throw WeightStoreError("invalid oQh row scale");
          std::vector<uint8_t> inBuf(in / 8u), outBuf(totalOut / 8u);
          isign.read(0, inBuf);
          osign.read(0, outBuf);
          for (size_t i = 0; i < sliceVec.size(); ++i) {
            const auto [rowOff, rows] = sliceVec[i];
            uint8_t *sDst = dst.data() + wordsPad + scalesPad + sliceSignOffsets[i];
            std::memcpy(sDst, inBuf.data(), in / 8u);
            std::memcpy(sDst + in / 8u, outBuf.data() + rowOff / 8u, rows / 8u);
          }
          source.checkUnchanged();
        });
    const uint64_t tileRowBytes = uint64_t{in / 16u} * code * sizeof(uint32_t);
    size_t idx = 0;
    for (const auto &[rowOff, rows] : slices) {
      result.push_back({backend_->view(buf, uint64_t{rowOff / 16u} * tileRowBytes, uint64_t{rows / 16u} * tileRowBytes),
                        rows, in, backend_->view(buf, wordsPad + uint64_t{rowOff} * sizeof(float), uint64_t{rows} * 4u),
                        false, backend_->view(buf, wordsPad + scalesPad + sliceSignOffsets[idx], (uint64_t{in} + rows) / 8u),
                        static_cast<uint32_t>(code), rotIn});
      ++idx;
    }
    return result;
  }

  TextMatrix loadAffineSliceToQ8(const std::string &path, const AffineSpec &spec, uint32_t rowOffset,
                                 uint32_t sliceRows, uint32_t in) {
    const uint64_t codeBytes = uint64_t{sliceRows} * in;
    const uint64_t scaleBytes = uint64_t{sliceRows} * (in / 32u) * 2u;
    count(codeBytes + scaleBytes);
    if (!storage_) return {{}, sliceRows, in};
    const auto &w = *spec.weight;
    const auto &sc = *spec.scales;
    const auto &bi = *spec.biases;
    const uint32_t bits = spec.bits, groupSize = spec.groupSize;
    const bool fp16 = spec.fp16Scale;
    auto combined = storage_->loadBuffer(
        path + ".q8_" + std::to_string(rowOffset), codeBytes + scaleBytes,
        [&w, &sc, &bi, rowOffset, sliceRows, in, bits, groupSize, fp16, codeBytes, &source = source_](
            std::span<uint8_t> dst, const MetalBuffer &) {
          const uint64_t wordsPerRow = uint64_t{in} * bits / 32u;
          const uint64_t groupsPerRow = in / groupSize;
          std::vector<uint32_t> rawW(uint64_t{sliceRows} * wordsPerRow);
          std::vector<uint16_t> rawS(uint64_t{sliceRows} * groupsPerRow);
          std::vector<uint16_t> rawB(uint64_t{sliceRows} * groupsPerRow);
          w.read(uint64_t{rowOffset} * wordsPerRow * 4u,
                 {reinterpret_cast<uint8_t *>(rawW.data()), rawW.size() * 4u});
          sc.read(uint64_t{rowOffset} * groupsPerRow * 2u,
                  {reinterpret_cast<uint8_t *>(rawS.data()), rawS.size() * 2u});
          bi.read(uint64_t{rowOffset} * groupsPerRow * 2u,
                  {reinterpret_cast<uint8_t *>(rawB.data()), rawB.size() * 2u});
          source.checkUnchanged();
          auto *outCodes = reinterpret_cast<int8_t *>(dst.data());
          auto *outScales = reinterpret_cast<uint16_t *>(dst.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          auto run = [&](uint32_t r0, uint32_t r1) {
            std::vector<float> rowVals(in);
            for (uint32_t r = r0; r < r1; ++r) {
              dequantizeMlxAffineRow(rawW.data() + uint64_t{r} * wordsPerRow, rawS.data() + uint64_t{r} * groupsPerRow,
                                     rawB.data() + uint64_t{r} * groupsPerRow, fp16, bits, groupSize, in,
                                     rowVals.data());
              quantizeFloatRowToSplitQ8(rowVals.data(), outCodes + uint64_t{r} * in, outScales + uint64_t{r} * blocks,
                                        in);
            }
          };
          std::vector<std::thread> threads;
          const uint32_t chunk = (sliceRows + workers - 1u) / workers;
          for (uint32_t th = 0; th < workers; ++th) {
            const uint32_t r0 = th * chunk, r1 = std::min(sliceRows, r0 + chunk);
            if (r0 < r1) threads.emplace_back(run, r0, r1);
          }
          for (auto &th : threads) th.join();
        });
    return {backend_->view(combined, 0, codeBytes), sliceRows, in, backend_->view(combined, codeBytes, scaleBytes)};
  }

  TextMatrix loadBf16Slice(const std::string &path, uint32_t totalOut, uint32_t rowOffset, uint32_t sliceRows,
                           uint32_t in, bool allowQ8) {
    const auto &t = require(path + ".weight", {totalOut, in}, "BF16");
    if (allowQ8 && quantizeTrunk_) {
      const uint64_t codeBytes = uint64_t{sliceRows} * in;
      const uint64_t scaleBytes = uint64_t{sliceRows} * (in / 32u) * 2u;
      count(codeBytes + scaleBytes);
      if (!storage_) return {{}, sliceRows, in};
      auto combined = storage_->loadBuffer(
          path + ".q8_" + std::to_string(rowOffset), codeBytes + scaleBytes,
          [&t, rowOffset, sliceRows, in, codeBytes](std::span<uint8_t> dst, const MetalBuffer &) {
            std::vector<uint16_t> raw(uint64_t{sliceRows} * in);
            t.read(uint64_t{rowOffset} * in * 2u, {reinterpret_cast<uint8_t *>(raw.data()), raw.size() * 2u});
            t.file->checkUnchanged();
            auto *codes = reinterpret_cast<int8_t *>(dst.data());
            auto *scales = reinterpret_cast<uint16_t *>(dst.data() + codeBytes);
            const uint32_t blocks = in / 32u;
            for (uint32_t r = 0; r < sliceRows; ++r)
              quantizeBf16RowToSplitQ8(raw.data() + uint64_t{r} * in, codes + uint64_t{r} * in,
                                       scales + uint64_t{r} * blocks, in);
          });
      return {backend_->view(combined, 0, codeBytes), sliceRows, in, backend_->view(combined, codeBytes, scaleBytes)};
    }
    const uint64_t bytes = uint64_t{sliceRows} * in * 2u;
    count(bytes);
    if (!storage_) return {{}, sliceRows, in};
    return {storage_->loadBuffer(path + ".bf16_" + std::to_string(rowOffset), bytes,
                                 [&t, rowOffset, in](std::span<uint8_t> dst, const MetalBuffer &) {
                                   t.read(uint64_t{rowOffset} * in * 2u, dst);
                                   t.file->checkUnchanged();
                                 }),
            sliceRows, in};
  }

  TextMatrix loadFlexMatrix(const std::string &path, uint32_t out, uint32_t in, bool allowQ8 = true) {
    if (const auto code = trellisCodeFor(path)) return loadTrellis(path, out, in, *code);
    if (const auto aff = findAffine(path, out, in)) return loadAffineSliceToQ8(path, *aff, 0u, out, in);
    return loadBf16Slice(path, out, 0u, out, in, allowQ8);
  }

  std::vector<TextMatrix> loadFlexSlices(const std::string &path, uint32_t totalOut, uint32_t in,
                                         std::initializer_list<std::pair<uint32_t, uint32_t>> slices) {
    if (const auto code = trellisCodeFor(path)) return loadTrellisSlices(path, totalOut, in, *code, slices);
    if (const auto aff = findAffine(path, totalOut, in)) {
      std::vector<TextMatrix> result;
      for (const auto &[rowOff, rows] : slices) result.push_back(loadAffineSliceToQ8(path, *aff, rowOff, rows, in));
      return result;
    }
    std::vector<TextMatrix> result;
    for (const auto &[rowOff, rows] : slices) result.push_back(loadBf16Slice(path, totalOut, rowOff, rows, in, true));
    return result;
  }

  ops::DraftHeadMatrix loadDraftHead(const std::string &path, uint32_t out, uint32_t in) {
    const uint64_t codeBytes = uint64_t{out} * (in / 2u);
    const uint64_t scaleBytes = uint64_t{out} * (in / 32u) * 2u;
    count(codeBytes + scaleBytes);
    const auto aff = findAffine(path, out, in);
    const SourceTensor *bf = aff ? nullptr : &require(path + ".weight", {out, in}, "BF16");
    if (!storage_) return {{}, {}, out, in};
    auto combined = storage_->loadBuffer(
        path + ".draft_q4", codeBytes + scaleBytes,
        [aff, bf, out, in, codeBytes, &source = source_](std::span<uint8_t> dst, const MetalBuffer &) {
          auto *codes = dst.data();
          auto *scales = reinterpret_cast<uint16_t *>(dst.data() + codeBytes);
          const uint32_t blocks = in / 32u;
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          if (aff) {
            const uint64_t wordsPerRow = uint64_t{in} * aff->bits / 32u;
            const uint64_t groupsPerRow = in / aff->groupSize;
            std::vector<uint32_t> rawW(uint64_t{out} * wordsPerRow);
            std::vector<uint16_t> rawS(uint64_t{out} * groupsPerRow);
            std::vector<uint16_t> rawB(uint64_t{out} * groupsPerRow);
            aff->weight->read(0, {reinterpret_cast<uint8_t *>(rawW.data()), rawW.size() * 4u});
            aff->scales->read(0, {reinterpret_cast<uint8_t *>(rawS.data()), rawS.size() * 2u});
            aff->biases->read(0, {reinterpret_cast<uint8_t *>(rawB.data()), rawB.size() * 2u});
            source.checkUnchanged();
            auto run = [&](uint32_t r0, uint32_t r1) {
              std::vector<float> rowVals(in);
              for (uint32_t r = r0; r < r1; ++r) {
                dequantizeMlxAffineRow(rawW.data() + uint64_t{r} * wordsPerRow,
                                       rawS.data() + uint64_t{r} * groupsPerRow,
                                       rawB.data() + uint64_t{r} * groupsPerRow, aff->fp16Scale, aff->bits,
                                       aff->groupSize, in, rowVals.data());
                quantizeFloatRowToDraftQ4(rowVals.data(), codes + uint64_t{r} * (in / 2u),
                                          scales + uint64_t{r} * blocks, in);
              }
            };
            std::vector<std::thread> threads;
            const uint32_t chunk = (out + workers - 1u) / workers;
            for (uint32_t w = 0; w < workers; ++w) {
              const uint32_t r0 = w * chunk, r1 = std::min(out, r0 + chunk);
              if (r0 < r1) threads.emplace_back(run, r0, r1);
            }
            for (auto &th : threads) th.join();
          } else {
            std::vector<uint16_t> raw(uint64_t{out} * in);
            bf->read(0, {reinterpret_cast<uint8_t *>(raw.data()), raw.size() * 2u});
            bf->file->checkUnchanged();
            auto run = [&](uint32_t r0, uint32_t r1) {
              std::vector<float> rowVals(in);
              for (uint32_t r = r0; r < r1; ++r) {
                for (uint32_t k = 0; k < in; ++k) rowVals[k] = bf16ToFloat(raw[uint64_t{r} * in + k]);
                quantizeFloatRowToDraftQ4(rowVals.data(), codes + uint64_t{r} * (in / 2u),
                                          scales + uint64_t{r} * blocks, in);
              }
            };
            std::vector<std::thread> threads;
            const uint32_t chunk = (out + workers - 1u) / workers;
            for (uint32_t w = 0; w < workers; ++w) {
              const uint32_t r0 = w * chunk, r1 = std::min(out, r0 + chunk);
              if (r0 < r1) threads.emplace_back(run, r0, r1);
            }
            for (auto &th : threads) th.join();
          }
        });
    return {backend_->view(combined, 0, codeBytes), backend_->view(combined, codeBytes, scaleBytes), out, in};
  }

  ops::TrellisExpertMatrix loadTrellisExperts(const std::string &path, uint32_t out, uint32_t in, TrellisCode code,
                                              std::vector<TrellisExpertSlice> *streamSlices = nullptr) {
    const uint32_t rotIn = std::min<uint32_t>(TRELLIS_ROTATION_MAX, in & -in);
    if (!trellis_words(code) || out % TRELLIS_OUTPUT_BLOCK || in % 64u || !trellis_rotation_block(rotIn))
      throw WeightStoreError("invalid Trellis expert geometry for " + path);
    const auto &words = require(path + ".tq_words", {LATENT_EXPERTS, out, uint64_t{in} * code / 256u}, "U32");
    const auto &scales = require(path + ".tq_rscale", {LATENT_EXPERTS, out}, "F32");
    const auto &isign = source_.require(path + ".tq_isign");
    const bool sharedIsign = isign.dtype == "U32" && isign.shape == std::vector<uint64_t>{in / rotIn, rotIn / 32u};
    const bool perExpertIsign =
        isign.dtype == "U32" && isign.shape == std::vector<uint64_t>{LATENT_EXPERTS, in / rotIn, rotIn / 32u};
    if (!sharedIsign && !perExpertIsign) throw WeightStoreError("unexpected tq_isign shape for " + path);
    const auto &osign =
        require(path + ".tq_osign", {LATENT_EXPERTS, out / TRELLIS_OUTPUT_BLOCK, TRELLIS_OUTPUT_BLOCK / 32u}, "U32");
    const uint64_t wordsBytes = words.bytes;
    const uint64_t perExpSigns = (uint64_t{in} + out) / 8u;
    const uint64_t signsBytes = uint64_t{LATENT_EXPERTS} * perExpSigns;
    const uint64_t scalesBytes = scales.bytes;
    const uint64_t wordsPad = (wordsBytes + 15u) & ~uint64_t{15u};
    const uint64_t signsPad = (signsBytes + 15u) & ~uint64_t{15u};
    count(wordsPad + signsPad + scalesBytes);
    if (streamSlices) {
      const uint64_t perExpWords = wordsBytes / LATENT_EXPERTS;
      streamSlices->clear();
      streamSlices->reserve(LATENT_EXPERTS);
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e)
        streamSlices->push_back({words.file, words.offset + uint64_t{e} * perExpWords, perExpWords,
                                 static_cast<uint32_t>(code)});
    }
    if (!storage_) return {{}, {}, {}, static_cast<uint32_t>(code), rotIn};
    if (streamSlices) {
      auto metaBuf = storage_->loadBuffer(
          path + ".trellis_meta", signsPad + scalesBytes,
          [&scales, &isign, &osign, sharedIsign, out, in, signsPad, scalesBytes, perExpSigns,
           &source = source_](std::span<uint8_t> dst, const MetalBuffer &) {
            const uint64_t inSignBytes = in / 8u, outSignBytes = out / 8u;
            std::vector<uint8_t> inRaw(sharedIsign ? inSignBytes : uint64_t{LATENT_EXPERTS} * inSignBytes);
            std::vector<uint8_t> outRaw(uint64_t{LATENT_EXPERTS} * outSignBytes);
            isign.read(0, inRaw);
            osign.read(0, outRaw);
            if (out == LATENT_HIDDEN && !sharedIsign) {
              for (uint32_t e = 1; e < LATENT_EXPERTS; ++e)
                if (std::memcmp(inRaw.data(), inRaw.data() + uint64_t{e} * inSignBytes, inSignBytes) != 0)
                  throw WeightStoreError("per-expert tq_isign on routed expand projection is unsupported");
            }
            uint8_t *signsDst = dst.data();
            for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
              uint8_t *eDst = signsDst + uint64_t{e} * perExpSigns;
              std::memcpy(eDst, inRaw.data() + (sharedIsign ? 0 : uint64_t{e} * inSignBytes), inSignBytes);
              std::memcpy(eDst + inSignBytes, outRaw.data() + uint64_t{e} * outSignBytes, outSignBytes);
            }
            uint8_t *scalesDst = dst.data() + signsPad;
            scales.read(0, {scalesDst, scalesBytes});
            const auto *sc = reinterpret_cast<const float *>(scalesDst);
            for (uint64_t r = 0; r < uint64_t{LATENT_EXPERTS} * out; ++r)
              if (!std::isfinite(sc[r]) || sc[r] == 0.0f) throw WeightStoreError("invalid oQh expert row scale");
            source.checkUnchanged();
          });
      return {{}, backend_->view(metaBuf, 0, signsBytes), backend_->view(metaBuf, signsPad, scalesBytes),
              static_cast<uint32_t>(code), rotIn};
    }
    auto buf = storage_->loadBuffer(
        path + ".trellis_exp", wordsPad + signsPad + scalesBytes,
        [&words, &scales, &isign, &osign, sharedIsign, out, in, code, wordsBytes, wordsPad, signsPad, scalesBytes,
         perExpSigns, &source = source_](std::span<uint8_t> dst, const MetalBuffer &) {
          words.read(0, dst.first(wordsBytes));
          const uint64_t expTileRows = out / 16u;
          const uint64_t expWords = expTileRows * (in / 16u) * code;
          auto *wPtr = reinterpret_cast<uint32_t *>(dst.data());
          const uint32_t workers = std::min<uint32_t>(8u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
          std::vector<std::thread> threads;
          const uint32_t chunk = (LATENT_EXPERTS + workers - 1u) / workers;
          for (uint32_t w = 0; w < workers; ++w) {
            const uint32_t e0 = w * chunk, e1 = std::min<uint32_t>(LATENT_EXPERTS, e0 + chunk);
            if (e0 < e1)
              threads.emplace_back([=] {
                unpackTrellisWords(wPtr + uint64_t{e0} * expWords, in, uint64_t{e1 - e0} * expTileRows, code);
              });
          }
          for (auto &th : threads) th.join();
          const uint64_t inSignBytes = in / 8u, outSignBytes = out / 8u;
          std::vector<uint8_t> inRaw(sharedIsign ? inSignBytes : uint64_t{LATENT_EXPERTS} * inSignBytes);
          std::vector<uint8_t> outRaw(uint64_t{LATENT_EXPERTS} * outSignBytes);
          isign.read(0, inRaw);
          osign.read(0, outRaw);
          if (out == LATENT_HIDDEN && !sharedIsign) {
            for (uint32_t e = 1; e < LATENT_EXPERTS; ++e)
              if (std::memcmp(inRaw.data(), inRaw.data() + uint64_t{e} * inSignBytes, inSignBytes) != 0)
                throw WeightStoreError("per-expert tq_isign on routed expand projection is unsupported");
          }
          uint8_t *signsDst = dst.data() + wordsPad;
          for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
            uint8_t *eDst = signsDst + uint64_t{e} * perExpSigns;
            std::memcpy(eDst, inRaw.data() + (sharedIsign ? 0 : uint64_t{e} * inSignBytes), inSignBytes);
            std::memcpy(eDst + inSignBytes, outRaw.data() + uint64_t{e} * outSignBytes, outSignBytes);
          }
          uint8_t *scalesDst = dst.data() + wordsPad + signsPad;
          scales.read(0, {scalesDst, scalesBytes});
          const auto *sc = reinterpret_cast<const float *>(scalesDst);
          for (uint64_t r = 0; r < uint64_t{LATENT_EXPERTS} * out; ++r)
            if (!std::isfinite(sc[r]) || sc[r] == 0.0f) throw WeightStoreError("invalid oQh expert row scale");
          source.checkUnchanged();
        });
    return {backend_->view(buf, 0, wordsBytes), backend_->view(buf, wordsPad, signsBytes),
            backend_->view(buf, wordsPad + signsPad, scalesBytes), static_cast<uint32_t>(code), rotIn};
  }

  ops::ExpertMatrix loadMxfp4Experts(const std::string &path, uint32_t out, uint32_t in) {
    const auto &w = require(path + ".weight", {LATENT_EXPERTS, out, in / 8u}, "U32");
    const auto &sc = require(path + ".scales", {LATENT_EXPERTS, out, in / 32u}, "U8");
    const uint64_t codeBytes = w.bytes, scaleBytes = sc.bytes;
    count(codeBytes + scaleBytes);
    if (!storage_) return {};
    auto combined = storage_->loadBuffer(
        path + ".mxfp4", codeBytes + scaleBytes,
        [&w, &sc, codeBytes, scaleBytes, &source = source_](std::span<uint8_t> dst, const MetalBuffer &) {
          w.read(0, dst.first(codeBytes));
          sc.read(0, dst.subspan(codeBytes, scaleBytes));
          source.checkUnchanged();
        });
    return {backend_->view(combined, 0, codeBytes), backend_->view(combined, codeBytes, scaleBytes)};
  }

  ops::WideReader loadReader(const std::string &logitName, const std::string &normName) {
    return {loadF32AsBf16(logitName, {3}), tensorBf16(normName, {WIDE_WIDTH})};
  }

  ops::WideWriter loadWriter(const std::string &prefix) {
    return {loadF32AsBf16(prefix + "write_logit", {3}), loadF32AsBf16(prefix + "retention_logit", {3})};
  }

  Delta loadDelta(const std::string &p) {
    Delta d;
    constexpr uint32_t qkvGateRows = GDP_PACKED_BETA_OFFSET; // 18432
    d.input = loadFlexMatrix(p + "wqkv_gate", qkvGateRows, WIDE_WIDTH);
    // oMLX w_decay_beta packs [w_decay (24), w_beta (72)]; Splash DeltaProduct
    // expects [w_beta (72), w_decay (24)] at GDP_PACKED_BETA_OFFSET.
    constexpr uint32_t betaRows = GDP_HEADS * GDP_STEPS, decayRows = GDP_HEADS, dbRows = betaRows + decayRows;
    const auto &tdb = require(p + "w_decay_beta.weight", {dbRows, WIDE_WIDTH}, "BF16");
    count(tdb.bytes);
    if (storage_) {
      d.decayBeta = {
          storage_->loadBuffer(p + "w_beta_decay.bf16", tdb.bytes,
                               [&tdb](std::span<uint8_t> dst, const MetalBuffer &) {
                                 constexpr uint64_t decayBytes = uint64_t{decayRows} * WIDE_WIDTH * 2u;
                                 constexpr uint64_t betaBytes = uint64_t{betaRows} * WIDE_WIDTH * 2u;
                                 tdb.read(decayBytes, dst.first(betaBytes));
                                 tdb.read(0, dst.subspan(betaBytes, decayBytes));
                                 tdb.file->checkUnchanged();
                               }),
          dbRows, WIDE_WIDTH};
    } else {
      d.decayBeta = {{}, dbRows, WIDE_WIDTH};
    }
    const auto &tconv = source_.require(p + "conv1d.weight");
    const uint64_t totalConv = ops::DeltaProduct::widths[0] + ops::DeltaProduct::widths[1] + ops::DeltaProduct::widths[2];
    const bool conv3d = tconv.shape == std::vector<uint64_t>{totalConv, GDP_TAPS, 1};
    const bool conv2d = tconv.shape == std::vector<uint64_t>{totalConv, GDP_TAPS};
    if (tconv.dtype != "BF16" || (!conv3d && !conv2d))
      throw WeightStoreError("unexpected conv1d shape for " + p + "conv1d.weight");
    count(tconv.bytes);
    if (storage_) {
      auto convBuf = storage_->loadBuffer(p + "conv1d.bf16", tconv.bytes,
                                          [&tconv](std::span<uint8_t> dst, const MetalBuffer &) {
                                            tconv.read(0, dst);
                                            tconv.file->checkUnchanged();
                                          });
      uint64_t off = 0;
      for (uint32_t j = 0; j < 3u; ++j) {
        const uint64_t partBytes = uint64_t{ops::DeltaProduct::widths[j]} * GDP_TAPS * 2u;
        d.weights.convolution[j] = backend_->view(convBuf, off, partBytes);
        off += partBytes;
      }
    }
    d.weights.logA = loadF32AsBf16(p + "A_log", {GDP_HEADS});
    d.weights.bias = loadF32AsBf16(p + "dt_bias", {GDP_HEADS});
    d.weights.norm = tensorBf16(p + "o_norm.weight", {GDP_OUTPUT});
    d.output = loadFlexMatrix(p + "o_proj", WIDE_WIDTH, GDP_OUTPUT);
    return d;
  }

  ops::SparseWeights loadSparse(const std::string &p) {
    constexpr uint32_t query = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
    constexpr uint32_t totalQkv = query + 2u * SPARSE_MQA_WIDTH;
    auto qkv = loadFlexSlices(p + "qkv_proj", totalQkv, WIDE_WIDTH,
                              {{0u, query}, {query, SPARSE_MQA_WIDTH}, {query + SPARSE_MQA_WIDTH, SPARSE_MQA_WIDTH}});
    const std::string ix = p + "indexer.";
    return {std::move(qkv[0]),
            std::move(qkv[1]),
            std::move(qkv[2]),
            loadFlexMatrix(p + "o_proj", WIDE_WIDTH, query),
            loadFlexMatrix(ix + "wq_b", SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH, WIDE_WIDTH),
            loadFlexMatrix(ix + "wk", SPARSE_INDEX_WIDTH, WIDE_WIDTH, false),
            loadFlexMatrix(ix + "weights_proj", SPARSE_INDEX_HEADS, WIDE_WIDTH, false),
            tensorBf16(ix + "q_input_norm.weight", {WIDE_WIDTH}),
            tensorBf16(ix + "q_input_norm.bias", {WIDE_WIDTH}),
            tensorBf16(ix + "k_norm.weight", {SPARSE_INDEX_WIDTH}),
            tensorBf16(ix + "k_norm.bias", {SPARSE_INDEX_WIDTH}),
            {},
            {}};
  }

  std::string resolveSwitchProj(const std::string &p, const char *primary, const char *fallback) const {
    const std::string a = p + "switch_mlp." + primary;
    if (source_.find(a + ".tq_words") || source_.find(a + ".weight")) return a;
    return p + "switch_mlp." + fallback;
  }

  ops::LatentWeights loadLatent(const std::string &p) {
    ops::ExpertMatrix w1{}, w2{};
    ops::TrellisExpertMatrix t1{}, t2{};
    const std::string exp1 = resolveSwitchProj(p, "gate_up_proj", "w1");
    const std::string exp2 = resolveSwitchProj(p, "down_proj", "w2");
    const auto c1 = trellisCodeFor(exp1);
    const auto c2 = trellisCodeFor(exp2);
    const bool bothTrellis = c1.has_value() && c2.has_value();
    uint32_t streamLayer = 0u;
    if (bothTrellis) {
      const uint64_t w1ExpBytes = uint64_t{LATENT_HIDDEN / 16u} * (LATENT_WIDTH / 16u) * *c1 * sizeof(uint32_t);
      const uint64_t w2ExpBytes = uint64_t{LATENT_WIDTH / 16u} * (LATENT_HIDDEN / 16u) * *c2 * sizeof(uint32_t);
      expertWordsBytes_ += ((uint64_t{LATENT_EXPERTS} * w1ExpBytes + 15u) & ~uint64_t{15u}) +
                           ((uint64_t{LATENT_EXPERTS} * w2ExpBytes + 15u) & ~uint64_t{15u});
      maxSlotBytes_ = std::max(maxSlotBytes_, w1ExpBytes + w2ExpBytes);
      ++expertLayers_;
    }
    if (bothTrellis && streamSources_) {
      std::vector<TrellisExpertSlice> w1Slices, w2Slices;
      t1 = loadTrellisExperts(exp1, LATENT_HIDDEN, LATENT_WIDTH, *c1, &w1Slices);
      t2 = loadTrellisExperts(exp2, LATENT_WIDTH, LATENT_HIDDEN, *c2, &w2Slices);
      t1.streamedTileOffset = 0u;
      t2.streamedTileOffset = static_cast<uint32_t>(w1Slices[0].bytes);
      std::vector<LatentExpertSource> layerSources(LATENT_EXPERTS);
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        layerSources[e].trellisW1 = w1Slices[e];
        layerSources[e].trellisW2 = w2Slices[e];
      }
      streamLayer = static_cast<uint32_t>(streamSources_->size());
      streamSources_->push_back(std::move(layerSources));
    } else {
      if (c1) t1 = loadTrellisExperts(exp1, LATENT_HIDDEN, LATENT_WIDTH, *c1);
      else w1 = loadMxfp4Experts(exp1, LATENT_HIDDEN, LATENT_WIDTH);
      if (c2) t2 = loadTrellisExperts(exp2, LATENT_WIDTH, LATENT_HIDDEN, *c2);
      else w2 = loadMxfp4Experts(exp2, LATENT_WIDTH, LATENT_HIDDEN);
    }

    const auto &tbias = require(p + "router_biases", {LATENT_EXPERTS}, "F32");
    count(tbias.bytes);
    MetalBuffer biasBuf;
    if (storage_) {
      biasBuf = storage_->loadBuffer(p + "router_biases", tbias.bytes,
                                     [&tbias](std::span<uint8_t> dst, const MetalBuffer &) {
                                       tbias.read(0, dst);
                                       tbias.file->checkUnchanged();
                                     });
    }
    return {loadFlexMatrix(p + "gate", LATENT_EXPERTS, WIDE_WIDTH, false),
            loadFlexMatrix(p + "routed_expert_down_proj", LATENT_WIDTH, WIDE_WIDTH),
            loadFlexMatrix(p + "routed_expert_up_proj", WIDE_WIDTH, LATENT_WIDTH),
            std::move(biasBuf),
            tensorBf16(p + "routed_expert_norm.weight", {LATENT_WIDTH}),
            std::move(w1),
            std::move(w2),
            {},
            nullptr,
            streamLayer,
            std::move(t1),
            std::move(t2)};
  }

  Layer loadBlock(size_t b) {
    const std::string p = "language_model.model.layers." + std::to_string(b) + ".";
    const auto spec = kGgufBlocks[b];
    Layer layer;
    auto &m = layer.mixer.emplace();
    m.reader = loadReader(p + "attention_wide_residual.read_logit", p + "input_layernorm.weight");
    m.writer = loadWriter(p + "attention_wide_residual.");
    if (spec.sparse) m.attention = loadSparse(p + "self_attn.");
    else m.attention = loadDelta(p + "self_attn.");
    if (spec.dense || spec.moe) {
      auto &ffn = layer.ffn.emplace();
      ffn.reader = loadReader(p + "ffn_wide_residual.read_logit", p + "post_attention_layernorm.weight");
      ffn.writer = loadWriter(p + "ffn_wide_residual.");
      if (spec.dense) {
        ffn.up = loadFlexMatrix(p + "mlp.w1", 12288u, WIDE_WIDTH);
        ffn.down = loadFlexMatrix(p + "mlp.w2", WIDE_WIDTH, 12288u);
      } else {
        ffn.up = loadFlexMatrix(p + "mlp.shared_experts.w1", LATENT_HIDDEN, WIDE_WIDTH);
        ffn.down = loadFlexMatrix(p + "mlp.shared_experts.w2", WIDE_WIDTH, LATENT_HIDDEN);
        ffn.shortcut = Shortcut{loadReader(p + "mlp.shortcut_wide_residual.read_logit", p + "mlp.shortcut_norm.weight"),
                                loadLatent(p + "mlp.")};
      }
    }
    return layer;
  }
};

} // namespace

bool NemoChonk::isResidentRoot(const std::filesystem::path &root) {
  std::error_code error;
  if (std::filesystem::is_regular_file(root / "target/params.json", error)) return true;
  const auto configPath = root / "config.json";
  if (!std::filesystem::is_regular_file(configPath, error)) return false;
  @autoreleasepool {
    NSData *data = [NSData dataWithContentsOfFile:@(configPath.c_str())];
    id parsed = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    if (![parsed isKindOfClass:NSDictionary.class]) return false;
    if ([parsed[@"model_type"] isEqual:@"nemochonk"] || [parsed[@"model_type"] isEqual:@"mistral_large5"]) return true;
    id text = parsed[@"text_config"];
    return [text isKindOfClass:NSDictionary.class] &&
           ([text[@"model_type"] isEqual:@"nemochonk"] || [text[@"model_type"] isEqual:@"mistral_large5"]);
  }
}

bool NemoChonk::trunkIsQ8(const std::filesystem::path &directory) {
  std::error_code error;
  if (std::filesystem::is_regular_file(directory / "params.json", error)) return false;
  if (isOmlxDirectory(directory)) return false;
  try {
    const OpenGguf headers(findTargetGgufs(directory), SourceContents::Headers);
    const GgufTensor *t = headers.file().find("blk.0.ffn_up.weight");
    return t != nullptr && t->type == ggml::kQ8_0;
  } catch (...) {
    return false;
  }
}

void NemoChonk::inspect(const std::filesystem::path &directory, bool vision) {
  checkParameters(directory, vision);
  const SafetensorsCheckpoint source(directory, SourceContents::Headers);
  Loader(source, nullptr).load();
  if (vision) Loader(source, nullptr).vision();
}

void NemoChonk::inspectOmlx(const std::filesystem::path &directory, bool vision) {
  const OmlxConfig cfg = readOmlxConfig(directory, vision);
  const SafetensorsCheckpoint source(directory, SourceContents::Headers);
  OmlxLoader loader(source, cfg, nullptr);
  loader.load();
  if (vision) loader.vision();
}

std::optional<OmlxWeightStats> NemoChonk::omlxWeightStats(const std::filesystem::path &directory, bool externalDraft,
                                                          bool vision) {
  if (!isOmlxDirectory(directory)) return std::nullopt;
  const OmlxConfig cfg = readOmlxConfig(directory, vision);
  const SafetensorsCheckpoint source(directory, SourceContents::Headers);
  OmlxLoader loader(source, cfg, nullptr);
  loader.load(nullptr, externalDraft);
  if (vision) loader.vision();
  return loader.weightStats();
}

std::optional<uint64_t> NemoChonk::omlxWeightBytes(const std::filesystem::path &directory, bool externalDraft,
                                                   bool vision) {
  const auto stats = omlxWeightStats(directory, externalDraft, vision);
  return stats ? std::optional<uint64_t>{stats->totalBytes} : std::nullopt;
}

void NemoChonk::inspectGguf(const std::filesystem::path &targetHeaders, bool vision,
                            std::optional<gguf::WeightModes> *weights) {
  (void)vision;
  const OpenGguf target(findTargetGgufs(targetHeaders), SourceContents::Headers);
  std::unique_ptr<OpenGguf> mtp;
  std::error_code error;
  const auto mtpPath = targetHeaders.parent_path() / "predictor/mtp.gguf";
  if (std::filesystem::is_regular_file(mtpPath, error))
    mtp = std::make_unique<OpenGguf>(std::vector<std::filesystem::path>{mtpPath}, SourceContents::Headers);
  GgufLoader loader(target.file(), mtp ? &mtp->file() : nullptr, nullptr);
  loader.load();
  if (weights) *weights = loader.weightModes();
}

void NemoChonk::inspectVisionGguf(const std::filesystem::path &visionDirectory, SourceContents contents) {
  const auto path = visionDirectory / "mmproj.gguf";
  const OpenGguf vision(std::vector<std::filesystem::path>{path}, contents);
  GgufLoader::loadVision(vision.file(), nullptr);
  if (contents == SourceContents::Files) vision.checkUnchanged();
}

void NemoChonk::inspectDraft(const std::filesystem::path &configPath) {
  static_cast<void>(readDraftConfig(configPath));
}

uint64_t NemoChonk::minimumExpertMemoryBytes() noexcept { return LatentExpertStore::minimumBytes(expertLayers); }

uint64_t NemoChonk::minimumExpertMemoryBytes(uint32_t layers, uint64_t slotStride) noexcept {
  return LatentExpertStore::minimumBytes(layers, slotStride);
}

uint64_t NemoChonk::totalExpertMemoryBytes() noexcept { return LatentExpertStore::totalBytes(expertLayers); }

uint64_t NemoChonk::nonExpertBytes(uint32_t context, uint32_t lanes, bool quantizeTrunk, bool externalDraft,
                                   bool vision, kv::Format kvFormat) {
  if (!lanes || lanes > maximumLanes)
    throw std::invalid_argument("invalid NemoChonk lane count");
  const uint64_t base = (quantizeTrunk ? (6656ULL << 20) : (11904ULL << 20)) + (vision ? (1408ULL << 20) : 0ULL);
  const uint64_t scoresBytes = uint64_t{64} * context * 4;
  // HybridText falls back to a standalone scores_ allocation when scores_ cannot
  // fit past the sparse attention views inside expertHidden_ (~150 MiB at 4096 rows).
  const uint64_t longContextScratch = scoresBytes > (150ULL << 20) ? scoresBytes : 0ULL;
  const uint64_t extraLanes = uint64_t{lanes - 1} * (224ULL << 20);
  const uint64_t draftExtra = externalDraft ? ((1280ULL << 20) + uint64_t{lanes} * (64ULL << 20)) : 0;
  return base + longContextScratch + extraLanes + draftExtra +
         uint64_t{poolPageCount(context, lanes)} * pageBytes(kvFormat);
}

uint64_t NemoChonk::requiredBytes(uint32_t context, uint32_t lanes, bool quantizeTrunk, uint64_t expertMemoryBytes,
                                  bool externalDraft, bool vision, kv::Format kvFormat) {
  if (!lanes || lanes > maximumLanes)
    throw std::invalid_argument("invalid NemoChonk lane count");
  if (expertMemoryBytes > 0)
    return nonExpertBytes(context, lanes, quantizeTrunk, externalDraft, vision, kvFormat) +
           std::min(expertMemoryBytes, totalExpertMemoryBytes());
  const uint64_t base = (quantizeTrunk ? (58ULL << 30) : (62ULL << 30)) + (vision ? (1408ULL << 20) : 0ULL);
  const uint64_t extraLanes = uint64_t{lanes - 1} * (224ULL << 20);
  const uint64_t draftExtra = externalDraft ? ((1280ULL << 20) + uint64_t{lanes} * (64ULL << 20)) : 0;
  return base + extraLanes + draftExtra + uint64_t{poolPageCount(context, lanes)} * pageBytes(kvFormat);
}

struct NemoChonk::Impl final {
  MetalBackend &backend;
  std::shared_ptr<SafetensorsCheckpoint> source;
  std::shared_ptr<OpenGguf> ggufTarget;
  std::shared_ptr<OpenGguf> ggufMtp;
  std::shared_ptr<OpenGguf> ggufVision;
  WeightImages storage;
  std::shared_ptr<LatentExpertStore> expertStore;
  std::unique_ptr<LatentExpertStorePool> expertPool;
  std::vector<ElasticPool *> elasticPools;
  std::unique_ptr<NemoWeightMemory> weightMem;
  uint32_t context, capacity, numLanes, poolPages;
  kv::Format kvFormat = kv::Format::Int8;
  bool hasPredictor = true;
  bool hasExternalDraft = false;
  static constexpr uint32_t rowBytes = WIDE_WIDTH * 2;
  static constexpr uint32_t tapCols = static_cast<uint32_t>(draftTapLayers.size()) * WIDE_WIDTH;
  static constexpr uint32_t tapRowBytes = tapCols * 2;
  Weights weights;
  ops::HybridText text;
  static constexpr uint32_t verifyRows = 1 + maxExternalProposals;

  struct ImageRow {
    uint32_t offset, count;
    MetalBuffer embeddings;
  };
  struct Lane {
    uint32_t used = 0, pending = 0;
    bool predict = false;
    uint32_t batchRowOffset = 0, batchRows = 0;
    uint32_t verifyOffset = 0, verifyCount = 0;
    uint32_t predSlot = 0;
    uint32_t draftOutputs = vocabulary;
    uint32_t lastStartPos = 0;
    bool usedGpuArgmax = false, hasLogits = false, hasFiltered = false, hasDraftFiltered = false;
    bool pendingDraftCommit = false, needsDraftRebuild = false;
    uint32_t pendingContextStart = 0, pendingContextRows = 0;
    std::vector<ops::DeltaProductState> states;
    std::vector<ImageRow> images;
    MetalBuffer pages;
    MetalBuffer logits;
    std::unique_ptr<DFlashDraftRing> draftRing;
    std::unique_ptr<DFlashContextWindow> draftWindow;
    MetalBuffer pendingContextHidden;
  };

  std::unique_ptr<ops::Pixtral> encoder;
  std::vector<Lane> lanes;
  std::vector<ops::SparseHistory> history;
  MetalBuffer prevReadouts, batchReadout, targetIds, anchorIds, draftIds, draftHidden;
  MetalBuffer draftRowParams, packVerifyMeta, packCacheMeta, gatherIndices;
  MetalBuffer mtpCacheTokens, mtpCacheHidden;
  MetalBuffer batchGreedyIds, verifyRowMasks, batchLogits, batchDraftLogits;
  MetalBuffer filterRowParams, filterSummaries, filterTgSums, filterCandidates;
  MetalBuffer draftFilterRowParams, draftFilterSummaries, draftFilterTgSums, draftFilterCandidates;

  // External DFlash2 draft state (populated only when draftDirectory is given).
  uint32_t dflashMaskToken = 0;
  bool dflashBlockReadoutTaps = false;
  DFlashDraftLayout dflashLayout{};
  DFlashDraftWeights dflashWeights;
  ops::Projection dflashHead;
  std::unique_ptr<ops::ExecutionPlans> dflashPlans;
  std::unique_ptr<DFlashDraft> dflash;
  std::shared_ptr<StateAllocationTracker> dflashStateTracker;
  DFlashDecodeBuffers dflashDecode{};
  DFlashPrefillBuffers dflashPrefill{};
  ops::DraftSelectorBuffers dflashSelector{};
  MetalBuffer dflashInvFreq, dflashInputTokens, dflashDraftPositions, dflashContextPositions;
  MetalBuffer dflashLengths, dflashPendingBuf, capturedHiddenBuf;
  std::array<uint32_t, 4> interiorTapPackedIndices{};

  Impl(MetalBackend &device, const std::filesystem::path &directory, uint32_t window, uint32_t rows,
       uint32_t imagePatches, uint32_t laneCount, bool quantizeTrunk, NemoExpertStreaming expertStreaming,
       std::optional<std::filesystem::path> draftDirectory, kv::Format kvFmt)
      : backend(device), storage(device, {}), context(window), capacity(rows), numLanes(laneCount),
        poolPages(poolPageCount(window, laneCount)), kvFormat(kvFmt), hasExternalDraft(draftDirectory.has_value()),
        text(backend, rows, window) {
    if (!numLanes || numLanes > maximumLanes)
      throw std::invalid_argument("invalid NemoChonk lane count");
    if (kvFormat != kv::Format::Int8 && kvFormat != kv::Format::BFloat16 && kvFormat != kv::Format::Q4)
      throw std::invalid_argument("NemoChonk supports --kv-format int8, bf16, or q4_gs32_zpf16");
    if (hasExternalDraft) {
      const NemoDraftConfig cfg = readDraftConfig(*draftDirectory / "config.json");
      dflashLayout = cfg.layout;
      dflashMaskToken = cfg.maskToken;
      dflashBlockReadoutTaps = cfg.blockReadoutTaps;
    }
    std::error_code fsErr;
    const bool isSafetensors = std::filesystem::is_regular_file(directory / "params.json", fsErr);
    const bool isOmlx = !isSafetensors && isOmlxDirectory(directory);
    if (isOmlx) {
      const OmlxConfig cfg = readOmlxConfig(directory, imagePatches != 0);
      source = std::make_shared<SafetensorsCheckpoint>(directory);
      OmlxLoader(*source, cfg, nullptr).load(&hasPredictor, hasExternalDraft);
      if (imagePatches) {
        OmlxLoader(*source, cfg, nullptr).vision();
        encoder = std::make_unique<ops::Pixtral>(backend, OmlxLoader(*source, cfg, &storage).vision(), imagePatches);
      }
      if (expertStreaming.memoryBytes > 0) {
        std::vector<std::vector<LatentExpertSource>> streamSources;
        streamSources.reserve(expertLayers);
        weights = OmlxLoader(*source, cfg, &storage, &backend, quantizeTrunk, &streamSources)
                      .load(&hasPredictor, hasExternalDraft);
        if (!streamSources.empty()) {
          uint32_t targetMoELayers = 0;
          for (const auto &l : weights.layers)
            if (l.ffn && l.ffn->shortcut && l.ffn->shortcut->weights.expandTrellis.active() &&
                !l.ffn->shortcut->weights.expandTrellis.tiles)
              ++targetMoELayers;
          LatentExpertStoreOptions opts;
          opts.memoryBytes = expertStreaming.memoryBytes;
          opts.floorBytes = expertStreaming.floorBytes;
          opts.elasticChunkBytes = 512ULL << 20;
          opts.prefillLayers = targetMoELayers;
          opts.checkSources = [src = source] { src->checkUnchanged(); };
          expertStore = std::make_shared<LatentExpertStore>(backend, std::move(streamSources), source, std::move(opts));
          for (auto &l : weights.layers)
            if (l.ffn && l.ffn->shortcut && l.ffn->shortcut->weights.expandTrellis.active() &&
                !l.ffn->shortcut->weights.expandTrellis.tiles)
              l.ffn->shortcut->weights.stream = expertStore.get();
          if (hasPredictor && !hasExternalDraft && weights.predictor.routed.expandTrellis.active() &&
              !weights.predictor.routed.expandTrellis.tiles)
            weights.predictor.routed.stream = expertStore.get();
          expertPool = std::make_unique<LatentExpertStorePool>(*expertStore);
          elasticPools.push_back(expertPool.get());
        }
      } else {
        weights = OmlxLoader(*source, cfg, &storage, &backend, quantizeTrunk).load(&hasPredictor, hasExternalDraft);
      }
      if (hasExternalDraft) hasPredictor = false;
    } else if (isSafetensors) {
      source = std::make_shared<SafetensorsCheckpoint>(directory);
      checkParameters(directory, imagePatches != 0);
      Loader(*source, nullptr).load(hasExternalDraft);
      if (imagePatches) {
        Loader(*source, nullptr).vision();
        encoder = std::make_unique<ops::Pixtral>(backend, Loader(*source, &storage).vision(), imagePatches);
      }
      if (expertStreaming.memoryBytes > 0) {
        std::vector<std::vector<LatentExpertSource>> streamSources;
        streamSources.reserve(expertLayers);
        weights = Loader(*source, &storage, &backend, quantizeTrunk, &streamSources).load(hasExternalDraft);
        uint32_t targetMoELayers = 0;
        for (const auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) ++targetMoELayers;
        LatentExpertStoreOptions opts;
        opts.memoryBytes = expertStreaming.memoryBytes;
        opts.floorBytes = expertStreaming.floorBytes;
        opts.elasticChunkBytes = 512ULL << 20;
        opts.prefillLayers = targetMoELayers;
        opts.checkSources = [src = source] { src->checkUnchanged(); };
        expertStore = std::make_shared<LatentExpertStore>(backend, std::move(streamSources), source, std::move(opts));
        for (auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) l.ffn->shortcut->weights.stream = expertStore.get();
        if (!hasExternalDraft) weights.predictor.routed.stream = expertStore.get();
        expertPool = std::make_unique<LatentExpertStorePool>(*expertStore);
        elasticPools.push_back(expertPool.get());
      } else {
        weights = Loader(*source, &storage, &backend, quantizeTrunk).load(hasExternalDraft);
      }
      if (hasExternalDraft) hasPredictor = false;
    } else {
      ggufTarget = std::make_shared<OpenGguf>(findTargetGgufs(directory));
      const auto mtpPath = directory.parent_path() / "predictor/mtp.gguf";
      if (!hasExternalDraft && std::filesystem::is_regular_file(mtpPath, fsErr))
        ggufMtp = std::make_shared<OpenGguf>(std::vector<std::filesystem::path>{mtpPath});
      const GgufFile *mtpFile = ggufMtp ? &ggufMtp->file() : nullptr;
      GgufLoader(ggufTarget->file(), mtpFile, nullptr).load(&hasPredictor, hasExternalDraft);
      if (imagePatches) {
        const auto mmprojPath = directory.parent_path() / "vision/mmproj.gguf";
        ggufVision = std::make_shared<OpenGguf>(std::vector<std::filesystem::path>{mmprojPath});
        GgufLoader::loadVision(ggufVision->file(), nullptr);
        encoder = std::make_unique<ops::Pixtral>(backend, GgufLoader::loadVision(ggufVision->file(), &storage),
                                                 imagePatches);
      }
      if (expertStreaming.memoryBytes > 0) {
        std::vector<std::vector<LatentExpertSource>> streamSources;
        streamSources.reserve(expertLayers);
        weights = GgufLoader(ggufTarget->file(), mtpFile, &storage, &backend, quantizeTrunk, &streamSources)
                      .load(&hasPredictor, hasExternalDraft);
        uint32_t targetMoELayers = 0;
        for (const auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) ++targetMoELayers;
        struct GgufOwner final {
          std::shared_ptr<OpenGguf> target;
          std::shared_ptr<OpenGguf> mtp;
        };
        auto owner = std::make_shared<GgufOwner>(GgufOwner{ggufTarget, ggufMtp});
        LatentExpertStoreOptions opts;
        opts.memoryBytes = expertStreaming.memoryBytes;
        opts.floorBytes = expertStreaming.floorBytes;
        opts.elasticChunkBytes = 512ULL << 20;
        opts.prefillLayers = targetMoELayers;
        opts.checkSources = [owner] {
          owner->target->checkUnchanged();
          if (owner->mtp) owner->mtp->checkUnchanged();
        };
        expertStore = std::make_shared<LatentExpertStore>(backend, std::move(streamSources), owner, std::move(opts));
        for (auto &l : weights.layers)
          if (l.ffn && l.ffn->shortcut) l.ffn->shortcut->weights.stream = expertStore.get();
        if (hasPredictor) weights.predictor.routed.stream = expertStore.get();
        expertPool = std::make_unique<LatentExpertStorePool>(*expertStore);
        elasticPools.push_back(expertPool.get());
      } else {
        weights =
            GgufLoader(ggufTarget->file(), mtpFile, &storage, &backend, quantizeTrunk).load(&hasPredictor, hasExternalDraft);
      }
    }

    uint32_t dflashHeadStorageRows = numLanes * verifyRows;
    if (hasExternalDraft) {
      // Map the 4 interior tap layers into weights.layers for both Safetensors
      // (44 packed layers) and GGUF (40 blocks). Legacy 72-layer taps read
      // [5, 21, 39, 57]; block_readout taps (40-block numbering, e.g.
      // [0, 10, 19, 29, 39]) read the normalized mixer input entering the
      // following block (b + 1), with slot 4 always coming from batchReadout.
      uint32_t packed = 0;
      uint32_t blockIdx = 0;
      std::array<uint32_t, 4> found{};
      uint32_t count = 0;
      for (uint32_t orig = 0; orig < kLayers.size(); ++orig) {
        if (kLayers[orig] == 'E' || (!isSafetensors && kLayers[orig] == '-')) continue;
        const bool isMixer = kLayers[orig] == 'M' || kLayers[orig] == '*';
        for (uint32_t slot = 0; slot < 4; ++slot) {
          if (dflashBlockReadoutTaps) {
            if (isMixer && blockIdx == dflashLayout.targetLayers[slot] + 1) {
              found[slot] = packed;
              ++count;
            }
          } else if (orig == draftTapLayers[slot]) {
            found[slot] = packed;
            ++count;
          }
        }
        if (isMixer) ++blockIdx;
        ++packed;
      }
      if (count != 4) throw std::logic_error("failed to resolve NemoChonk draft tap layers");
      interiorTapPackedIndices = found;

      DraftCheckpointLoader draftLoader(backend, storage, *draftDirectory, dflashLayout);
      dflashWeights = loadDFlashDraftWeights(backend, draftLoader, dflashLayout);

      struct HeadPlan final {
        std::shared_ptr<SafetensorsCheckpoint> stOwner;
        std::shared_ptr<OpenGguf> ggufOwner;
        SourceTensor synthTensor;
        gguf::Image image;
      };
      auto headPlan = std::make_shared<HeadPlan>();
      gguf::ImageBuilder headBuilder("output-draft.bin", 0, 1);
      std::function<void()> checkHeadSource;
      if (isOmlx) {
        headPlan->stOwner = source;
        const SourceTensor *sc = source->find("language_model.lm_head.scales");
        const SourceTensor *bi = source->find("language_model.lm_head.biases");
        const SourceTensor &t = source->require("language_model.lm_head.weight");
        if (sc && bi && t.dtype == "U32" && t.shape == std::vector<uint64_t>{vocabulary, WIDE_WIDTH / 4u} &&
            sc->shape == std::vector<uint64_t>{vocabulary, WIDE_WIDTH / 64u}) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF8G64];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF8G64, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back(
              {"output", fmt.ggml_type, 0, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, t.file,
               {.codes = &t, .scales = sc, .biases = bi, .scalesFloat16 = sc->dtype == "F16"}});
          headBuilder.repack(std::move(repack));
        } else if (t.dtype == "BF16" && t.shape == std::vector<uint64_t>{vocabulary, WIDE_WIDTH}) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF4G64];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF4G64, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back(
              {"output", fmt.ggml_type, 0, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, t.file, {.bfloat16 = &t}});
          headBuilder.repack(std::move(repack));
        } else {
          throw WeightStoreError("unsupported oMLX language_model.lm_head format for DFlash2 draft head");
        }
        checkHeadSource = [src = source] { src->checkUnchanged(); };
      } else if (isSafetensors) {
        headPlan->stOwner = source;
        const SourceTensor &t = source->require("output.weight");
        if (t.dtype != "BF16" || t.shape != std::vector<uint64_t>{vocabulary, WIDE_WIDTH})
          throw WeightStoreError("unexpected output.weight shape or dtype for DFlash2 head");
        const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF4G64];
        gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF4G64, vocabulary, WIDE_WIDTH, "output");
        repack.sources.push_back(
            {"output", fmt.ggml_type, 0, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, t.file, {.bfloat16 = &t}});
        headBuilder.repack(std::move(repack));
        checkHeadSource = [src = source] { src->checkUnchanged(); };
      } else {
        headPlan->ggufOwner = ggufTarget;
        const GgufFile &gf = ggufTarget->file();
        const GgufTensor &t = gf.require("output.weight");
        if (!ggufShapeMatches(t.dims, {WIDE_WIDTH, vocabulary}))
          throw WeightStoreError("unexpected GGUF output.weight shape for DFlash2 head");
        const WeightSource &src = gf.source(t.file);
        if (t.type == ggml::kBF16) {
          headPlan->synthTensor = {&src, "BF16", {vocabulary, WIDE_WIDTH}, t.offset, t.bytes};
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_AF4G64];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_AF4G64, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back({"output", fmt.ggml_type, 0, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, &src,
                                    {.bfloat16 = &headPlan->synthTensor}});
          headBuilder.repack(std::move(repack));
        } else if (t.type == ggml::kQ8_0) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_Q80];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_Q80, vocabulary, WIDE_WIDTH, "output");
          repack.sources.push_back(
              {"output", ggml::kQ8_0, t.offset, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, &src});
          headBuilder.repack(std::move(repack));
        } else if (t.type == ggml::kF16) {
          const QuantFormat &fmt = kQuantFormats[GGUF_FMT_Q80];
          gguf::Repack repack = headBuilder.planes(GGUF_FMT_Q80, vocabulary, WIDE_WIDTH, "output");
          gguf::TensorRows tr{"output", ggml::kQ8_0, t.offset, vocabulary, ggufRowBytes(fmt, WIDE_WIDTH), {}, &src};
          tr.float16Type = ggml::kF16;
          tr.float16RowBytes = uint64_t{WIDE_WIDTH} * 2u;
          repack.sources.push_back(std::move(tr));
          headBuilder.repack(std::move(repack));
        } else {
          throw WeightStoreError("unsupported GGUF output.weight type for DFlash2 draft head: " +
                                 ggmlTypeName(t.type));
        }
        checkHeadSource = [owner = ggufTarget] { owner->checkUnchanged(); };
      }
      headPlan->image = headBuilder.finish();
      WeightFile headFile = loadImage(backend, storage, "draft/", {headPlan, &headPlan->image},
                                      std::move(checkHeadSource));
      dflashHead = readBlockProjection(headFile, vocabulary, WIDE_WIDTH, "output-draft");
      headFile.finish();
      dflashHead.destination = ops::FloatOutput::Float32;

      dflashPlans = std::make_unique<ops::ExecutionPlans>(backend.capabilities(), ops::Int8Activations::Off);
      dflash = std::make_unique<DFlashDraft>(dflashWeights, backend, *dflashPlans, dflashHead, ops::DraftVocabulary{},
                                             ops::LogitFinishValues{0.0f, vocabulary}, ops::StopTokens{});
      dflashStateTracker = std::make_shared<StateAllocationTracker>();

      const auto &dl = dflashLayout;
      const ops::ProjectionShape headShape = dflashHead.shape();
      const std::array<ops::ProjectionShape, 6> decodeShapes = {
          af4g64Shape(dl.dynamicSize, dl.hiddenSize),   af4g64Shape(dl.qkvSize, dl.hiddenSize),
          af4g64Shape(dl.hiddenSize, dl.attentionSize), af4g64Shape(dl.intermediateSize, dl.hiddenSize),
          af4g64Shape(dl.hiddenSize, dl.intermediateSize), af4g64Shape(dl.selectorRank, dl.hiddenSize)};
      const std::array<ops::ProjectionShape, 2> contextShapes = {
          af4g64Shape(dl.hiddenSize, dl.targetHiddenSize()), af4g64Shape(dl.contextKvSize(), dl.hiddenSize)};

      ops::LinearScratchSize decScratch{};
      const uint32_t qRows = dl.queryRows;
      uint32_t dflashDecodeStorageRows = numLanes * qRows;
      dflashHeadStorageRows = numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS;
      for (uint32_t l = 1; l <= numLanes; ++l) {
        const uint32_t layerRows = l * qRows;
        const uint32_t headRows = l * SPLASH_DRAFT_PROPOSAL_TOKENS;
        dflashHeadStorageRows =
            std::max(dflashHeadStorageRows, dflashPlans->decodeLinear().headStorageRows(headRows, headShape));
        dflashDecodeStorageRows = std::max(dflashDecodeStorageRows, dflashHeadStorageRows);
        for (size_t s = 0; s < decodeShapes.size(); ++s) {
          const uint32_t r = (s + 1 == decodeShapes.size()) ? headRows : layerRows;
          dflashDecodeStorageRows =
              std::max(dflashDecodeStorageRows, dflashPlans->draftLinear().storageRows(r, decodeShapes[s]));
        }
      }
      decScratch.include(dflashPlans->decodeLinear().scratchSize(headShape, numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS));
      for (size_t s = 0; s < decodeShapes.size(); ++s) {
        const uint32_t maxR =
            (s + 1 == decodeShapes.size()) ? (numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS) : (numLanes * qRows);
        decScratch.include(dflashPlans->draftLinear().scratchSize(decodeShapes[s], maxR));
      }

      ops::LinearScratchSize preScratch{};
      constexpr uint32_t kPrefillBudget = ExecutionLimits::prefillTokenBudget;
      uint32_t prefillStorageRows = kPrefillBudget;
      for (const auto &sh : contextShapes) {
        preScratch.include(dflashPlans->draftLinear().scratchSize(sh, kPrefillBudget));
        prefillStorageRows = std::max(prefillStorageRows, dflashPlans->draftLinear().storageRows(kPrefillBudget, sh));
      }
      uint32_t pendingStorageRows = std::max<uint32_t>(numLanes * verifyRows, 64u);
      for (uint32_t r = 1; r <= numLanes * verifyRows; ++r)
        for (const auto &sh : contextShapes)
          pendingStorageRows = std::max(pendingStorageRows, dflashPlans->draftLinear().storageRows(r, sh));

      ops::DraftAttentionWorkspace maxAttnWs{};
      for (uint32_t l = 1; l <= numLanes; ++l) {
        const auto ws = dflashPlans->draftAttention(dl.attentionShape(), l).workspace();
        maxAttnWs.convolutionBytes = std::max(maxAttnWs.convolutionBytes, ws.convolutionBytes);
        maxAttnWs.qkvBytes = std::max(maxAttnWs.qkvBytes, ws.qkvBytes);
        maxAttnWs.groupedQueriesBytes = std::max(maxAttnWs.groupedQueriesBytes, ws.groupedQueriesBytes);
        maxAttnWs.queryKeysBytes = std::max(maxAttnWs.queryKeysBytes, ws.queryKeysBytes);
        maxAttnWs.queryValuesBytes = std::max(maxAttnWs.queryValuesBytes, ws.queryValuesBytes);
      }
      const uint64_t ds = dflashDecodeStorageRows;
      dflashDecode.linearScratch = allocateLinearScratch(backend, decScratch, "dflash dec");
      dflashDecode.hidden[0] = shared(backend, ds * dl.hiddenSize * 2u, "dflash h0");
      dflashDecode.hidden[1] = shared(backend, ds * dl.hiddenSize * 2u, "dflash h1");
      dflashDecode.normalized = shared(backend, ds * dl.hiddenSize * 2u, "dflash norm");
      dflashDecode.dynamic = shared(backend, ds * dl.dynamicSize * 2u, "dflash dyn");
      dflashDecode.convolved =
          shared(backend, std::max(maxAttnWs.convolutionBytes, ds * dl.hiddenSize * 2u), "dflash conv");
      dflashDecode.proposalQkv =
          shared(backend, std::max(maxAttnWs.qkvBytes, ds * dl.qkvSize * 2u), "dflash qkv");
      dflashDecode.attention =
          shared(backend, std::max(maxAttnWs.groupedQueriesBytes, ds * dl.attentionSize * 2u), "dflash attn");
      dflashDecode.projected = shared(backend, ds * dl.hiddenSize * 2u, "dflash proj");
      dflashDecode.residual = shared(backend, ds * dl.hiddenSize * 2u, "dflash res");
      dflashDecode.intermediate = shared(backend, ds * dl.intermediateSize * 2u, "dflash inter");
      dflashDecode.finalHidden = shared(backend, ds * dl.hiddenSize * 2u, "dflash finalH");
      dflashDecode.selectorHidden = shared(backend, ds * dl.selectorRank * 2u, "dflash selH");
      dflashDecode.queryKeys = shared(backend, maxAttnWs.queryKeysBytes, "dflash qK");
      dflashDecode.queryValues = shared(backend, maxAttnWs.queryValuesBytes, "dflash qV");
      const uint64_t decRopeBytes = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * SPLASH_DRAFT_ROPE_PAIRS * 4u;
      dflashDecode.ropeCos = shared(backend, decRopeBytes, "dflash dec cos");
      dflashDecode.ropeSin = shared(backend, decRopeBytes, "dflash dec sin");
      const uint64_t gateBytes = std::max(
          dflashPlans->draftLinear().gateUpWorkspace(af4g64Shape(dl.intermediateSize, dl.hiddenSize), numLanes * qRows),
          ds * dl.intermediateSize * 2u);
      dflashDecode.gateScratch = shared(backend, gateBytes, "dflash gate");
      dflashDecode.rings.resize(dl.layers);

      const uint64_t ps = prefillStorageRows;
      dflashPrefill.linearScratch = allocateLinearScratch(backend, preScratch, "dflash pre");
      dflashPrefill.projected = shared(backend, ps * dl.hiddenSize * 2u, "dflash pre proj");
      dflashPrefill.hidden = shared(backend, ps * dl.hiddenSize * 2u, "dflash pre hidden");
      dflashPrefill.contextKv = shared(backend, ps * dl.contextKvSize() * 2u, "dflash pre kv");
      const uint64_t preRopeBytes = uint64_t{kPrefillBudget} * SPLASH_DRAFT_ROPE_PAIRS * 4u;
      dflashPrefill.ropeCos = shared(backend, preRopeBytes, "dflash pre cos");
      dflashPrefill.ropeSin = shared(backend, preRopeBytes, "dflash pre sin");

      // Extra 128-row padding guarantees tail views always satisfy Linear::storageRows().
      capturedHiddenBuf = shared(backend, uint64_t{rows + 128u} * tapRowBytes, "dflash captured hidden");
      dflashPendingBuf = shared(backend, uint64_t{pendingStorageRows} * tapRowBytes, "dflash pending hidden");
      dflashInvFreq = shared(backend, uint64_t{SPLASH_DRAFT_ROPE_PAIRS} * 4u, "dflash inv freq");
      auto *invPtr = static_cast<float *>(dflashInvFreq.contents());
      for (uint32_t dim = 0; dim < SPLASH_DRAFT_ROPE_PAIRS; ++dim)
        invPtr[dim] = std::pow(dl.rotaryTheta, -static_cast<float>(dim) / SPLASH_DRAFT_ROPE_PAIRS);
      dflashInputTokens = shared(backend, uint64_t{numLanes} * qRows * 4u, "dflash input tokens");
      dflashDraftPositions =
          shared(backend, uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS * 4u, "dflash draft positions");
      dflashContextPositions = shared(backend, uint64_t{kPrefillBudget} * 4u, "dflash context positions");
      dflashLengths = shared(backend, sizeof(DraftAttentionBatchParams), "dflash attn lengths");

      const ops::DraftSelectorWorkspace sw = ops::DraftSelector::workspace(numLanes * SPLASH_DRAFT_PROPOSAL_TOKENS);
      const uint64_t treeRows = uint64_t{numLanes} * SPLASH_TARGET_VERIFY_ROWS;
      dflashSelector.partialIds = shared(backend, sw.partialIdsBytes, "dflash sel pIds");
      dflashSelector.partialValues = shared(backend, sw.partialValuesBytes, "dflash sel pVals");
      dflashSelector.candidates = shared(backend, sw.candidatesBytes, "dflash sel cands");
      dflashSelector.unary = shared(backend, sw.unaryBytes, "dflash sel unary");
      dflashSelector.selectorHidden = dflashDecode.selectorHidden;
      dflashSelector.chainTokens =
          shared(backend, uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * 4u, "dflash sel chain tok");
      dflashSelector.chainRates = shared(
          backend, uint64_t{numLanes} * SPLASH_TREE_CHAIN_TOKENS * SPLASH_TREE_AGREEMENTS * 4u, "dflash sel chain rate");
      dflashSelector.treeTokens = shared(backend, treeRows * 4u, "dflash sel tree tok");
      dflashSelector.trees = shared(backend, treeRows * sizeof(SplashTreeRow), "dflash sel trees");
      dflashSelector.treeScores = shared(backend, treeRows * 8u, "dflash sel tree scores");
      dflashSelector.treeSizes = shared(backend, uint64_t{numLanes} * 4u, "dflash sel tree sizes");
      dflashSelector.treeDraws = shared(backend, treeRows * SPLASH_TREE_CHILDREN, "dflash sel tree draws");
      dflashSelector.treeNext = shared(backend, treeRows * SPLASH_DRAFT_CANDIDATES * 4u, "dflash sel tree next");
      dflashSelector.treeCaps = shared(backend, treeRows * 4u, "dflash sel tree caps");
    }

    weightMem = std::make_unique<NemoWeightMemory>(storage, expertStore);
    const uint32_t paddedRows = ops::DenseLinear::paddedRows(rows);
    prevReadouts = shared(backend, uint64_t{numLanes} * rowBytes, "previous target readouts");
    batchReadout = shared(backend, uint64_t{paddedRows} * rowBytes, "batch target readouts");
    targetIds = shared(backend, uint64_t{rows} * 4, "batch token IDs");
    anchorIds = shared(backend, uint64_t{numLanes} * 4, "anchor token IDs");
    draftIds = shared(backend, uint64_t{1 + predictionDepth} * numLanes * 4, "draft token IDs");
    // A mixed batch gathers every verification row, up to eight per lane.
    const uint32_t maxVerifyTotal = numLanes * verifyRows;
    draftHidden = shared(backend, uint64_t{ops::DenseLinear::paddedRows(maxVerifyTotal)} * rowBytes,
                         "draft hidden rows");
    draftRowParams =
        shared(backend, uint64_t{predictionDepth} * numLanes * sizeof(TextDraftRowParams), "draft row params");
    packVerifyMeta = shared(backend, uint64_t{numLanes} * 16, "pack verify meta");
    packCacheMeta = shared(backend, uint64_t{numLanes} * 16, "pack cache meta");
    gatherIndices = shared(backend, uint64_t{maxVerifyTotal} * 4, "gather row indices");
    if (hasPredictor) mtpCacheTokens = shared(backend, uint64_t{rows} * 4, "mtp cache tokens");
    // Predictor cache fill follows the final routed layer.
    mtpCacheHidden = text.shortcut;
    batchGreedyIds = shared(backend, uint64_t{maxVerifyTotal} * 4, "greedy verify IDs");
    verifyRowMasks = shared(backend, uint64_t{maxVerifyTotal} * 4, "verify row masks");
    const uint32_t logitsRows = std::max(maxVerifyTotal, dflashHeadStorageRows);
    batchLogits = shared(backend, uint64_t{logitsRows} * vocabulary * 4, "batch output logits");
    if (hasExternalDraft) {
      dflashDecode.logits = batchLogits;
      dflashSelector.logits = batchLogits;
    }
    if (hasPredictor) {
      batchDraftLogits = shared(backend, uint64_t{predictionDepth} * numLanes * vocabulary * 4, "batch draft logits");
      const uint32_t maxDraftTotal = predictionDepth * numLanes;
      draftFilterRowParams = shared(backend, uint64_t{maxDraftTotal} * sizeof(TextLogitsFilterRow), "draft filter rows");
      draftFilterSummaries =
          shared(backend, uint64_t{maxDraftTotal} * sizeof(TextLogitsSummary), "draft filter summaries");
      draftFilterTgSums = shared(backend, uint64_t{maxDraftTotal} * TEXT_FILTER_GROUPS * 4, "draft filter sums");
      draftFilterCandidates = shared(backend, uint64_t{maxDraftTotal} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate),
                                     "draft filter cands");
    }
    filterRowParams = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsFilterRow), "verify filter rows");
    filterSummaries = shared(backend, uint64_t{maxVerifyTotal} * sizeof(TextLogitsSummary), "verify filter summaries");
    filterTgSums = shared(backend, uint64_t{maxVerifyTotal} * TEXT_FILTER_GROUPS * 4, "verify filter sums");
    filterCandidates =
        shared(backend, uint64_t{maxVerifyTotal} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate), "verify filter cands");

    const uint32_t perLanePages = pageCount(context);
    lanes.resize(numLanes);
    for (uint32_t l = 0; l < numLanes; ++l) {
      auto &lane = lanes[l];
      lane.pages = shared(backend, uint64_t{perLanePages} * 4, "lane page table");
      for (uint32_t i = 0; i < perLanePages; ++i) static_cast<uint32_t *>(lane.pages.contents())[i] = i;
      lane.logits = shared(backend, uint64_t{vocabulary} * 4, "lane logits");
      if (hasExternalDraft) {
        lane.draftRing = std::make_unique<DFlashDraftRing>(backend, dflashStateTracker, dflashLayout.stateLayout(),
                                                           "dflash ring " + std::to_string(l));
        lane.draftWindow = std::make_unique<DFlashContextWindow>(backend, dflashStateTracker, dflashLayout.stateLayout(),
                                                                 "dflash window " + std::to_string(l));
        lane.pendingContextHidden = shared(backend, uint64_t{verifyRows} * tapRowBytes, "dflash pending lane");
      }
      for (const auto &layer : weights.layers) {
        if (!layer.mixer) continue;
        if (std::holds_alternative<Delta>(layer.mixer->attention)) {
          auto &s = lane.states.emplace_back();
          for (uint32_t j = 0; j < 3; ++j)
            s.history[j] = shared(backend, verifyRows * (GDP_TAPS - 1) * ops::DeltaProduct::widths[j] * 2, "delta carry");
          s.memory = shared(backend, verifyRows * ops::DeltaProduct::stateBytes, "delta memory");
        }
      }
      resetLane(l);
    }

    const uint64_t positions = uint64_t{poolPages} * kv::kPageTokens;
    // Keep KV history outside WeightImages so cached prefix pages survive
    // idle weight release and restore intact alongside KvCache / StateCache.
    auto cache = [&](const char *name, uint64_t size) {
      return shared(backend, size, name);
    };
    const size_t targetSparse = static_cast<size_t>(std::ranges::count(kLayers, '*'));
    auto makeHistory = [&](const char *tag) -> ops::SparseHistory {
      const std::string p(tag);
      if (kvFormat == kv::Format::BFloat16) {
        return {cache((p + " keys").c_str(), positions * SPARSE_MQA_WIDTH * 2u),
                {},
                cache((p + " values").c_str(), positions * SPARSE_MQA_WIDTH * 2u),
                {},
                cache((p + " index").c_str(), positions * SPARSE_INDEX_WIDTH),
                cache((p + " index scales").c_str(), positions),
                ops::SparseKvKind::Bf16};
      }
      if (kvFormat == kv::Format::Q4) {
        return {cache((p + " keys").c_str(), positions * (SPARSE_MQA_WIDTH / 2u)),
                cache((p + " key scales").c_str(), positions * (SPARSE_MQA_WIDTH / 32u) * 4u),
                cache((p + " values").c_str(), positions * (SPARSE_MQA_WIDTH / 2u)),
                cache((p + " value scales").c_str(), positions * (SPARSE_MQA_WIDTH / 32u) * 4u),
                cache((p + " index").c_str(), positions * SPARSE_INDEX_WIDTH),
                cache((p + " index scales").c_str(), positions),
                ops::SparseKvKind::Q4};
      }
      return {cache((p + " keys").c_str(), positions * SPARSE_MQA_WIDTH),
              cache((p + " key scales").c_str(), positions * (SPARSE_MQA_WIDTH / 128u)),
              cache((p + " values").c_str(), positions * SPARSE_MQA_WIDTH),
              cache((p + " value scales").c_str(), positions * (SPARSE_MQA_WIDTH / 128u)),
              cache((p + " index").c_str(), positions * SPARSE_INDEX_WIDTH),
              cache((p + " index scales").c_str(), positions),
              ops::SparseKvKind::Fp8};
    };
    for (size_t i = 0; i < targetSparse; ++i) history.push_back(makeHistory("sparse"));
    if (hasPredictor) history.push_back(makeHistory("predictor"));
  }

  Lane &laneAt(uint32_t index) {
    if (index >= numLanes) throw std::out_of_range("invalid NemoChonk lane");
    return lanes[index];
  }

  const Lane &laneAt(uint32_t index) const {
    if (index >= numLanes) throw std::out_of_range("invalid NemoChonk lane");
    return lanes[index];
  }

  void resetLane(uint32_t index) {
    auto &lane = laneAt(index);
    for (auto &s : lane.states) {
      for (const auto &h : s.history) std::memset(h.contents(), 0, h.sizeBytes());
      std::memset(s.memory.contents(), 0, s.memory.sizeBytes());
      s.slot = 0;
    }
    lane.used = lane.pending = 0;
    lane.batchRowOffset = lane.batchRows = lane.verifyOffset = lane.verifyCount = lane.predSlot = 0;
    lane.lastStartPos = lane.pendingContextStart = lane.pendingContextRows = 0;
    lane.usedGpuArgmax = lane.hasLogits = lane.hasFiltered = lane.hasDraftFiltered = false;
    lane.pendingDraftCommit = lane.needsDraftRebuild = false;
  }

  void encodePendingDraftContext(CommandGraph &graph, std::span<const uint32_t> laneIds) {
    if (!hasExternalDraft) return;
    for (const uint32_t laneIdx : laneIds) {
      auto &L = lanes[laneIdx];
      if (!L.needsDraftRebuild) continue;
      const uint32_t rows = std::min(L.used, ExecutionLimits::draftContextTokens);
      if (rows > 0) {
        const uint32_t startPos = L.used - rows;
        ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, rows,
                                       startPos, ExecutionLimits::prefillTokenBudget);
        dflash->addContextRebuild(graph, dflashPrefill, L.draftWindow->buffer(), L.draftRing->layers(), rows, startPos);
      }
      L.needsDraftRebuild = false;
    }
    uint32_t totalPending = 0;
    std::vector<DFlashPrefillSpan> spans;
    spans.reserve(laneIds.size());
    auto *dstHidden = static_cast<uint8_t *>(dflashPendingBuf.contents());
    auto *posPtr = static_cast<uint32_t *>(dflashContextPositions.contents());
    for (const uint32_t laneIdx : laneIds) {
      auto &L = lanes[laneIdx];
      if (!L.pendingContextRows) continue;
      const uint32_t count = L.pendingContextRows;
      std::memcpy(dstHidden + uint64_t{totalPending} * tapRowBytes, L.pendingContextHidden.contents(),
                  uint64_t{count} * tapRowBytes);
      for (uint32_t r = 0; r < count; ++r) posPtr[totalPending + r] = L.pendingContextStart + r;
      spans.push_back({totalPending, count, L.pendingContextStart, L.draftRing->layers(), L.draftWindow->buffer()});
      totalPending += count;
      L.pendingContextRows = 0;
    }
    if (totalPending > 0) {
      ops::RoPE::addTables(graph, {}, dflashContextPositions, {}, dflashInvFreq, {}, {}, dflashPrefill.ropeCos,
                           dflashPrefill.ropeSin, {.target_rows = 0, .draft_rows = totalPending, .target_scale = 1.0f},
                           ExecutionLimits::prefillTokenBudget);
      DFlashPrefillBuffers preBufs = dflashPrefill;
      preBufs.capturedTargetHidden = dflashPendingBuf;
      dflash->addContextPrefill(graph, preBufs, totalPending, spans, {});
    }
  }

  void flushPendingDraftContext(uint32_t laneIdx) {
    if (!hasExternalDraft) return;
    const auto &L = lanes[laneIdx];
    if (!L.pendingContextRows) return;
    CommandGraph graph(64);
    encodePendingDraftContext(graph, {&laneIdx, 1});
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }

  ops::DeltaProductBuffers sliceDelta(uint32_t rowOffset, uint32_t rows) const {
    ops::DeltaProductBuffers b;
    b.packed = backend.view(text.delta.packed, uint64_t{rowOffset} * GDP_PACKED_WIDTH * 2,
                            uint64_t{rows} * GDP_PACKED_WIDTH * 2);
    for (uint32_t j = 0; j < 3; ++j)
      b.convolved[j] = backend.view(text.delta.convolved[j], uint64_t{rowOffset} * ops::DeltaProduct::widths[j] * 4,
                                    uint64_t{rows} * ops::DeltaProduct::widths[j] * 4);
    b.recurrent = backend.view(text.delta.recurrent, uint64_t{rowOffset} * GDP_OUTPUT * 4, uint64_t{rows} * GDP_OUTPUT * 4);
    b.output = backend.view(text.delta.output, uint64_t{rowOffset} * GDP_OUTPUT * 2, uint64_t{rows} * GDP_OUTPUT * 2);
    return b;
  }

  metal::CommandTicket forwardBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                    Phase phase) {
    if (batch.empty() || batch.size() > numLanes) throw std::invalid_argument("invalid NemoChonk batch size");
    uint32_t totalRows = 0;
    uint32_t seenMask = 0;
    for (const auto &item : batch) {
      if (item.lane >= numLanes || (seenMask & (1u << item.lane)))
        throw std::invalid_argument("invalid or duplicate NemoChonk lane");
      seenMask |= 1u << item.lane;
      const auto &L = lanes[item.lane];
      // Even if all control tokens are masked, at least one text row must be eligible.
      for (uint32_t extent : {item.options.lateDraftRows, item.options.draftRows})
        if (extent && (extent <= firstTextToken || extent > vocabulary))
          throw std::invalid_argument("invalid draft vocabulary size");
      const uint32_t maxPropLimit = hasExternalDraft ? SPLASH_DRAFT_PROPOSAL_TOKENS : predictionDepth;
      const bool canPropose = hasExternalDraft || (hasPredictor && L.predict);
      if (L.pending || item.proposals > maxPropLimit || item.externalProposals > maxExternalProposals ||
          (item.proposals && item.externalProposals) ||
          (item.proposals && (!canPropose || !L.used || !item.last || item.tokens.size() != 1)) ||
          (item.externalProposals && (!L.used || !item.last || item.tokens.size() != 1 + item.externalProposals)))
        throw std::invalid_argument("invalid prediction command");
      if (item.tokens.size() > capacity - totalRows || item.proposals > capacity - totalRows - item.tokens.size())
        throw std::invalid_argument("NemoChonk batch exceeds workspace capacity");
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      const size_t neededPages = (L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens;
      if (item.tokens.empty() || rows > context - L.used || item.pages.size() < neededPages ||
          std::ranges::any_of(item.tokens, [](uint32_t token) { return token >= vocabulary; }))
        throw std::invalid_argument("invalid NemoChonk command");
      auto usedPages = item.pages.first(neededPages);
      if (std::ranges::any_of(usedPages, [&](uint32_t p) { return p >= poolPages; }))
        throw std::invalid_argument("invalid NemoChonk cache page");
      totalRows += rows;
    }

    // Reject the whole batch before writing IDs or leaving any lane pending.
    auto *targetIdPtr = static_cast<uint32_t *>(targetIds.contents());
    totalRows = 0;
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      const uint32_t rows = static_cast<uint32_t>(item.tokens.size()) + item.proposals;
      const auto usedPages = item.pages.first((L.used + rows + kv::kPageTokens - 1) / kv::kPageTokens);
      std::memcpy(L.pages.contents(), usedPages.data(), usedPages.size_bytes());
      std::memcpy(targetIdPtr + totalRows, item.tokens.data(), item.tokens.size_bytes());
      L.batchRowOffset = totalRows;
      L.batchRows = rows;
      L.lastStartPos = L.used;
      L.pendingDraftCommit = hasExternalDraft && phase == Phase::Decode;
      const uint32_t pendingProps = item.proposals ? item.proposals : item.externalProposals;
      L.pending = pendingProps;
      L.verifyCount = item.last ? (pendingProps + 1) : 0;
      L.verifyOffset = 0;
      L.usedGpuArgmax = false;
      L.hasLogits = false;
      L.hasFiltered = false;
      L.hasDraftFiltered = false;
      L.predSlot = 0;
      L.draftOutputs = batch.size() == 1 && item.options.draftRows ? item.options.draftRows : vocabulary;
      totalRows += rows;
    }

    CommandGraph graph(1024);

    if (hasExternalDraft) {
      std::array<uint32_t, maximumLanes> batchLanes{};
      for (size_t b = 0; b < batch.size(); ++b) batchLanes[b] = batch[b].lane;
      encodePendingDraftContext(graph, {batchLanes.data(), batch.size()});
    }

    // 1. Batched draft phase across all lanes requesting proposals.
    std::vector<size_t> predOrder;
    predOrder.reserve(batch.size());
    for (size_t b = 0; b < batch.size(); ++b)
      if (batch[b].proposals > 0) predOrder.push_back(b);
    uint32_t draftFilterMaxProp = 0;
    std::array<uint32_t, predictionDepth> draftStepActiveP{};
    std::array<bool, predictionDepth> draftStepSampled{};
    if (!predOrder.empty() && hasExternalDraft) {
      const uint32_t P = static_cast<uint32_t>(predOrder.size());
      const uint32_t qRows = dflashLayout.queryRows;
      auto *inTokPtr = static_cast<uint32_t *>(dflashInputTokens.contents());
      auto *posPtr = static_cast<uint32_t *>(dflashDraftPositions.contents());
      auto *verifyMetaPtr = static_cast<uint32_t *>(packVerifyMeta.contents());
      std::array<uint32_t, maximumLanes> cacheLengths{};
      std::array<ops::DraftTreeLane, maximumLanes> trees{};
      for (uint32_t p = 0; p < P; ++p) {
        const auto &item = batch[predOrder[p]];
        auto &L = lanes[item.lane];
        L.predSlot = p;
        const uint32_t anchor = item.tokens[0];
        inTokPtr[p * qRows] = anchor;
        for (uint32_t r = 1; r < qRows; ++r)
          inTokPtr[p * qRows + r] = dflashMaskToken;
        for (uint32_t r = 0; r < qRows; ++r)
          posPtr[p * SPLASH_TARGET_VERIFY_ROWS + r] = L.used + r;
        for (uint32_t r = qRows; r < SPLASH_TARGET_VERIFY_ROWS; ++r)
          posPtr[p * SPLASH_TARGET_VERIFY_ROWS + r] = L.used;
        cacheLengths[p] = L.used;
        trees[p] = {.anchor = anchor,
                    .depth = item.proposals,
                    .chain = 0,
                    .children = 1,
                    .calibration = {},
                    .temperature = item.options.invTemperature > 0.0f ? (1.0f / item.options.invTemperature) : 0.0f,
                    .noise = item.options.seed};
        verifyMetaPtr[p * 4 + 0] = L.batchRowOffset;
        verifyMetaPtr[p * 4 + 1] = item.proposals;
        verifyMetaPtr[p * 4 + 2] = SPLASH_TARGET_VERIFY_ROWS;
        verifyMetaPtr[p * 4 + 3] = 0u;
      }
      std::vector<MetalBuffer> ringKeys(P), ringValues(P);
      for (uint32_t layer = 0; layer < dflashLayout.layers; ++layer) {
        for (uint32_t p = 0; p < P; ++p) {
          const auto &L = lanes[batch[predOrder[p]].lane];
          ringKeys[p] = L.draftRing->layers()[layer].keys;
          ringValues[p] = L.draftRing->layers()[layer].values;
        }
        dflashDecode.rings[layer] = ops::laneTable({ringKeys, ringValues});
      }
      ops::RoPE::addTables(graph, {}, dflashDraftPositions, {}, dflashInvFreq, {}, {}, dflashDecode.ropeCos,
                           dflashDecode.ropeSin,
                           {.target_rows = 0, .draft_rows = P * SPLASH_TARGET_VERIFY_ROWS, .target_scale = 1.0f},
                           numLanes * SPLASH_TARGET_VERIFY_ROWS);
      if (weights.embedding.isQ8()) {
        text.embedRowsQ8(graph, dflashInputTokens, weights.embedding, dflashDecode.hidden[0], P * qRows);
      } else {
        ops::Embedding::add(graph, dflashInputTokens,
                            ops::EmbeddingWeights(vocabulary, WIDE_WIDTH, {weights.embedding.values, GGUF_FMT_BF16}),
                            dflashDecode.hidden[0], P * qRows);
      }
      dflash->addMaskRows(graph, dflashDecode.hidden[0], P);
      ops::DraftAttention::writeLengths(dflashLengths, {cacheLengths.data(), P},
                                        dflashPlans->draftAttention(dflashLayout.attentionShape(), P));
      dflash->addLayers(graph, dflashDecode, P, dflashLengths);
      std::array<std::span<const uint32_t>, maximumLanes> emptyTokens{};
      const DFlashDraftStep dStep =
          dflash->step({cacheLengths.data(), P}, {emptyTokens.data(), P}, {trees.data(), P});
      dflash->addHead(graph, dflashDecode, dStep);
      dflash->addSelection(graph, dflashSelector, dStep);
      text.packDFlashVerifyIds(graph, dflashSelector.treeTokens, dflashSelector.treeSizes, packVerifyMeta, targetIds, P);
    } else if (!predOrder.empty()) {
      std::ranges::stable_sort(predOrder, [&](size_t a, size_t c) { return batch[a].proposals > batch[c].proposals; });
      const uint32_t P = static_cast<uint32_t>(predOrder.size());
      const uint32_t maxProp = batch[predOrder.front()].proposals;
      draftFilterMaxProp = maxProp;
      auto *draftIdPtr = static_cast<uint32_t *>(draftIds.contents());
      auto *anchorPtr = static_cast<uint32_t *>(anchorIds.contents());
      auto *verifyMetaPtr = static_cast<uint32_t *>(packVerifyMeta.contents());
      auto *prevBase = static_cast<const uint8_t *>(prevReadouts.contents());
      auto *draftHidBase = static_cast<uint8_t *>(draftHidden.contents());
      for (uint32_t p = 0; p < P; ++p) {
        const auto &item = batch[predOrder[p]];
        auto &L = lanes[item.lane];
        L.predSlot = p;
        draftIdPtr[p] = item.tokens[0];
        anchorPtr[p] = item.tokens[0];
        verifyMetaPtr[p * 4 + 0] = L.batchRowOffset;
        verifyMetaPtr[p * 4 + 1] = item.proposals;
        verifyMetaPtr[p * 4 + 2] = p;
        verifyMetaPtr[p * 4 + 3] = P;
        std::memcpy(draftHidBase + uint64_t{p} * rowBytes, prevBase + uint64_t{item.lane} * rowBytes, rowBytes);
      }
      auto *rowParamBase = static_cast<TextDraftRowParams *>(draftRowParams.contents());
      std::vector<ops::AttentionLane> predLanes;
      predLanes.reserve(P);
      for (uint32_t j = 0; j < maxProp; ++j) {
        predLanes.clear();
        bool anySampled = false;
        for (uint32_t p = 0; p < P; ++p) {
          const auto &item = batch[predOrder[p]];
          if (j >= item.proposals) break;
          const auto &L = lanes[item.lane];
          predLanes.push_back({p, 1u, L.used - 1 + j, L.pages});
          const uint32_t draftMask = item.options.allowMask ? item.options.allowMask : TEXT_ALLOW_ALL;
          const uint64_t seed = item.options.seed + uint64_t{j} * 0x9e3779b97f4a7c15ULL;
          const bool sampled = item.options.invTemperature > 0.0f;
          anySampled = anySampled || sampled;
          rowParamBase[j * numLanes + p] = TextDraftRowParams{draftMask,
                                                              item.options.invTemperature,
                                                              static_cast<uint32_t>(seed & 0xffffffffULL),
                                                              static_cast<uint32_t>(seed >> 32),
                                                              sampled ? 1u : 0u,
                                                              {0u, 0u, 0u}};
        }
        const uint32_t activeP = static_cast<uint32_t>(predLanes.size());
        draftStepActiveP[j] = activeP;
        draftStepSampled[j] = anySampled;
        auto inIds = backend.view(draftIds, uint64_t{j} * P * 4, uint64_t{activeP} * 4);
        auto outIds = backend.view(draftIds, uint64_t{j + 1} * P * 4, uint64_t{activeP} * 4);
        text.predict(graph, weights.predictor, history.back(), inIds, weights.embedding,
                     j ? text.prediction : draftHidden, predLanes, false);
        MetalBuffer dLogits = anySampled
                                  ? backend.view(batchDraftLogits, uint64_t{j} * numLanes * vocabulary * 4,
                                                 uint64_t{activeP} * vocabulary * 4)
                                  : MetalBuffer{};
        if (activeP == 1) {
          const auto &rp = rowParamBase[j * numLanes];
          const uint64_t seed = uint64_t{rp.seed_lo} | (uint64_t{rp.seed_hi} << 32);
          const auto &item = batch[predOrder.front()];
          auto head = weights.draftOutput;
          head.outputs = lanes[item.lane].draftOutputs;
          if (j && !anySampled && item.options.lateDraftRows)
            head.outputs = std::min(head.outputs, item.options.lateDraftRows);
          text.propose(graph, head, outIds, rp.allow_mask, rp.inv_temperature, seed, dLogits);
        } else {
          auto rpView = backend.view(draftRowParams, uint64_t{j} * numLanes * sizeof(TextDraftRowParams),
                                     uint64_t{activeP} * sizeof(TextDraftRowParams));
          text.proposeBatch(graph, weights.draftOutput, outIds, rpView, activeP, dLogits);
        }
      }
      text.packVerifyIds(graph, anchorIds, draftIds, packVerifyMeta, targetIds, P);
    }
    // 2. Batched target forward pass across all lanes' rows.
    text.embed(graph, targetIds, weights.embedding, totalRows);
    std::vector<ops::AttentionLane> targetLanes;
    targetLanes.reserve(batch.size());
    for (const auto &item : batch) {
      const auto &L = lanes[item.lane];
      for (const auto &image : L.images) {
        const auto begin = std::max(L.used, image.offset);
        const auto end = std::min(L.used + L.batchRows, image.offset + image.count);
        if (begin >= end) continue;
        auto part = backend.view(image.embeddings, uint64_t{begin - image.offset} * rowBytes,
                                 uint64_t{end - begin} * rowBytes);
        ops::Pixtral::inject(graph, part, text.streams, L.batchRowOffset + (begin - L.used), end - begin);
      }
      targetLanes.push_back({L.batchRowOffset, L.batchRows, L.used, L.pages});
    }

    size_t stateIndex = 0, historyIndex = 0;
    const ops::WideWriter *pendingWriter = nullptr;
    auto emitRead = [&](const ops::WideReader &r, const MetalBuffer &out) {
      if (pendingWriter) {
        text.writeRead(graph, *pendingWriter, r, out, totalRows);
        pendingWriter = nullptr;
      } else {
        text.read(graph, r, out, totalRows);
      }
    };
    auto emitReadPair = [&](const ops::WideReader &ra, const MetalBuffer &outA, const ops::WideReader &rb,
                            const MetalBuffer &outB) {
      if (pendingWriter) {
        text.writeReadPair(graph, *pendingWriter, ra, outA, rb, outB, totalRows);
        pendingWriter = nullptr;
      } else {
        text.readPair(graph, ra, outA, rb, outB, totalRows);
      }
    };
    const bool isPrefillStep = phase == Phase::Prefill;
    auto runMixer = [&](const Mixer &m) {
      if (const auto *d = std::get_if<Delta>(&m.attention)) {
        if (d->decayBeta.values) {
          text.projectStrided(graph, d->input, text.input, text.delta.packed, totalRows, GDP_PACKED_WIDTH, 0u);
          text.projectStrided(graph, d->decayBeta, text.input, text.delta.packed, totalRows, GDP_PACKED_WIDTH,
                              GDP_PACKED_BETA_OFFSET);
        } else {
          text.project(graph, d->input, text.input, text.delta.packed, totalRows);
        }
        const bool canBatchDelta =
            batch.size() > 1 &&
            std::ranges::all_of(batch, [&](const LaneSubmit &it) { return lanes[it.lane].batchRows <= 8; });
        if (canBatchDelta) {
          std::array<ops::DeltaBatchLane, 8> deltaLanes{};
          for (size_t i = 0; i < batch.size(); ++i) {
            auto &L = lanes[batch[i].lane];
            deltaLanes[i] = {&L.states.at(stateIndex), L.batchRowOffset, L.batchRows, L.pending != 0};
          }
          ops::DeltaProduct::addBatch(graph, d->weights, {deltaLanes.data(), batch.size()},
                                      sliceDelta(0, totalRows), totalRows);
        } else {
          for (const auto &item : batch) {
            auto &L = lanes[item.lane];
            const auto laneDelta = sliceDelta(L.batchRowOffset, L.batchRows);
            ops::DeltaProduct::add(graph, d->weights, L.states.at(stateIndex), laneDelta, L.batchRows, L.pending != 0);
          }
        }
        ++stateIndex;
        text.project(graph, d->output, text.delta.output, text.update, totalRows);
      } else {
        text.attention(graph, std::get<ops::SparseWeights>(m.attention), history.at(historyIndex++), targetLanes,
                       ops::SparsePass::Target);
      }
      pendingWriter = &m.writer;
    };
    for (size_t layerIdx = 0; layerIdx < weights.layers.size(); ++layerIdx) {
      const auto &layer = weights.layers[layerIdx];
      bool inputReady = false;
      if (layer.ffn && layer.ffn->shortcut) {
        if (layer.mixer) {
          emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.mixer->reader, text.input);
          inputReady = true;
        } else {
          emitReadPair(layer.ffn->shortcut->reader, text.shortcut, layer.ffn->reader, text.input);
          inputReady = true;
        }
      }
      if (hasExternalDraft) {
        for (uint32_t slot = 0; slot < 4; ++slot) {
          if (layerIdx == interiorTapPackedIndices[slot]) {
            if (!inputReady) {
              emitRead(layer.mixer ? layer.mixer->reader : layer.ffn->reader, text.input);
              inputReady = true;
            }
            ops::RowCopy::add(graph, text.input, {0u, WIDE_WIDTH, 0u}, capturedHiddenBuf,
                              {0u, tapCols, slot * WIDE_WIDTH}, totalRows, WIDE_WIDTH);
            break;
          }
        }
      }
      if (layer.ffn && layer.ffn->shortcut && layer.ffn->shortcut->weights.stream) {
        const auto &ffn = *layer.ffn;
        const auto &rw = ffn.shortcut->weights;
        // Shortcut MoE reads the pre-mixer residual, so routing runs first and
        // SSD expert loads overlap with this layer's mixer and shared FFN.
        text.routedPrepare(graph, rw, totalRows);
        rw.stream->addLoad(graph, rw.streamLayer, totalRows, isPrefillStep, text.routesBuffer(), text.tileDescsBuffer(),
                           [&] {
                             if (layer.mixer) {
                               const auto &m = *layer.mixer;
                               if (!inputReady) emitRead(m.reader, text.input);
                               inputReady = false;
                               runMixer(m);
                             }
                             if (!inputReady) emitRead(ffn.reader, text.input);
                             text.dense(graph, ffn.up, ffn.down, totalRows);
                           });
        text.routedExecute(graph, rw, totalRows);
        pendingWriter = &ffn.writer;
        continue;
      }
      if (layer.mixer) {
        const auto &m = *layer.mixer;
        if (!inputReady) emitRead(m.reader, text.input);
        inputReady = false;
        runMixer(m);
      }
      if (layer.ffn) {
        const auto &ffn = *layer.ffn;
        if (!inputReady) emitRead(ffn.reader, text.input);
        text.dense(graph, ffn.up, ffn.down, totalRows);
        if (ffn.shortcut) text.routed(graph, ffn.shortcut->weights, totalRows, isPrefillStep);
        pendingWriter = &ffn.writer;
      }
    }

    // 3. Target readout + batched LM head projection / argmax / GPU filter.
    bool anyReadout = false;
    uint32_t totalVerifyRows = 0;
    uint32_t lastLanesCount = 0;
    bool allLastGpuArgmax = true;
    bool anyGpuArgmax = false;
    bool anyGpuFilter = false;
    bool sameAllowMask = true;
    uint32_t commonAllowMask = 0;
    bool contiguousFromZero = true;
    for (const auto &item : batch) {
      auto &L = lanes[item.lane];
      if (item.last || L.predict) anyReadout = true;
      if (!item.last) {
        contiguousFromZero = false;
        continue;
      }
      ++lastLanesCount;
      L.verifyOffset = totalVerifyRows;
      totalVerifyRows += L.verifyCount;
      if (L.verifyCount != L.batchRows) contiguousFromZero = false;
      const bool laneGpuArgmax = item.options.allowMask != 0 && item.options.invTemperature == 0.0f;
      if (laneGpuArgmax) {
        anyGpuArgmax = true;
        if (!commonAllowMask) commonAllowMask = item.options.allowMask;
        else if (commonAllowMask != item.options.allowMask) sameAllowMask = false;
      } else {
        allLastGpuArgmax = false;
        if (item.options.gpuFilterLogits && item.options.invTemperature > 0.0f) anyGpuFilter = true;
      }
    }
    if (hasExternalDraft) anyReadout = true;
    if (anyReadout) {
      emitRead(weights.readout, batchReadout);
      if (hasExternalDraft) {
        ops::RowCopy::add(graph, batchReadout, {0u, WIDE_WIDTH, 0u}, capturedHiddenBuf,
                          {0u, tapCols, 4u * WIDE_WIDTH}, totalRows, WIDE_WIDTH);
      }
    } else if (pendingWriter) {
      text.write(graph, *pendingWriter, totalRows);
    }
    if (totalVerifyRows > 0) {
      MetalBuffer headIn;
      if (contiguousFromZero) {
        headIn = batchReadout;
      } else if (lastLanesCount == 1 && totalVerifyRows == 1) {
        for (const auto &item : batch) {
          if (!item.last) continue;
          const auto &L = lanes[item.lane];
          headIn = backend.view(batchReadout, uint64_t{L.batchRowOffset + L.batchRows - 1} * rowBytes, rowBytes);
          break;
        }
      } else {
        auto *idxPtr = static_cast<uint32_t *>(gatherIndices.contents());
        uint32_t outRow = 0;
        for (const auto &item : batch) {
          if (!item.last) continue;
          const auto &L = lanes[item.lane];
          const uint32_t firstRow = (item.proposals || item.externalProposals) ? L.batchRowOffset : (L.batchRowOffset + L.batchRows - 1);
          for (uint32_t r = 0; r < L.verifyCount; ++r) idxPtr[outRow++] = firstRow + r;
        }
        text.gatherRows(graph, batchReadout, gatherIndices, draftHidden, totalVerifyRows);
        headIn = draftHidden;
      }

      if (allLastGpuArgmax && totalVerifyRows <= 8) {
        if (sameAllowMask) {
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, commonAllowMask);
        } else {
          std::array<uint32_t, 8> masks{};
          for (const auto &item : batch) {
            if (!item.last) continue;
            const auto &L = lanes[item.lane];
            for (uint32_t r = 0; r < L.verifyCount; ++r) masks[L.verifyOffset + r] = item.options.allowMask;
          }
          text.projectArgmax(graph, weights.output, headIn, batchGreedyIds, totalVerifyRows, 0u, masks);
        }
        for (const auto &item : batch)
          if (item.last) lanes[item.lane].usedGpuArgmax = true;
      } else {
        text.project(graph, weights.output, headIn, batchLogits, totalVerifyRows, true);
        auto *maskPtr = static_cast<uint32_t *>(verifyRowMasks.contents());
        auto *fPtr = static_cast<TextLogitsFilterRow *>(filterRowParams.contents());
        for (const auto &item : batch) {
          if (!item.last) continue;
          auto &L = lanes[item.lane];
          L.hasLogits = true;
          const bool laneGpuArgmax = item.options.allowMask != 0 && item.options.invTemperature == 0.0f;
          const bool laneGpuFilter = !laneGpuArgmax && item.options.gpuFilterLogits && item.options.invTemperature > 0.0f;
          if (laneGpuArgmax) L.usedGpuArgmax = true;
          if (laneGpuFilter) L.hasFiltered = true;
          const uint32_t mask = item.options.allowMask ? item.options.allowMask : TEXT_ALLOW_ALL;
          for (uint32_t r = 0; r < L.verifyCount; ++r) {
            maskPtr[L.verifyOffset + r] = mask;
            fPtr[L.verifyOffset + r] =
                laneGpuFilter ? TextLogitsFilterRow{mask, item.options.invTemperature, item.options.filterCutoffOffset, 1u}
                              : TextLogitsFilterRow{TEXT_ALLOW_ALL, 0.0f, 0.0f, 0u};
          }
        }
        if (anyGpuArgmax)
          text.logitsArgmax(graph, batchLogits, verifyRowMasks, batchGreedyIds, totalVerifyRows, vocabulary);
        if (anyGpuFilter)
          text.filterLogits(graph, batchLogits, filterRowParams, filterSummaries, filterTgSums, filterCandidates,
                            totalVerifyRows, vocabulary);
      }
    }
    if (draftFilterMaxProp > 0) {
      auto *dfPtr = static_cast<TextLogitsFilterRow *>(draftFilterRowParams.contents());
      const auto *rpBase = static_cast<const TextDraftRowParams *>(draftRowParams.contents());
      for (uint32_t j = 0; j < draftFilterMaxProp; ++j) {
        if (!draftStepSampled[j]) continue;
        const uint32_t activeP = draftStepActiveP[j];
        for (uint32_t p = 0; p < activeP; ++p) {
          const auto &rp = rpBase[j * numLanes + p];
          const bool sampled = rp.write_logits != 0u && rp.inv_temperature > 0.0f;
          dfPtr[j * numLanes + p] =
              sampled ? TextLogitsFilterRow{rp.allow_mask, rp.inv_temperature, -18.5f / rp.inv_temperature, 0u}
                      : TextLogitsFilterRow{TEXT_ALLOW_ALL, 0.0f, 0.0f, 0u};
          if (sampled) lanes[batch[predOrder[p]].lane].hasDraftFiltered = true;
        }
        const uint64_t rowOff = uint64_t{j} * numLanes;
        auto dLogits = backend.view(batchDraftLogits, rowOff * vocabulary * 4, uint64_t{activeP} * vocabulary * 4);
        auto dRows = backend.view(draftFilterRowParams, rowOff * sizeof(TextLogitsFilterRow),
                                  uint64_t{activeP} * sizeof(TextLogitsFilterRow));
        auto dSums = backend.view(draftFilterSummaries, rowOff * sizeof(TextLogitsSummary),
                                  uint64_t{activeP} * sizeof(TextLogitsSummary));
        auto dTg = backend.view(draftFilterTgSums, rowOff * TEXT_FILTER_GROUPS * 4,
                                uint64_t{activeP} * TEXT_FILTER_GROUPS * 4);
        auto dCands = backend.view(draftFilterCandidates, rowOff * TEXT_MAX_CANDIDATES * sizeof(TextCandidate),
                                   uint64_t{activeP} * TEXT_MAX_CANDIDATES * sizeof(TextCandidate));
        // The row stride can only shrink for one sequence. Never normalize
        // sampled proposals over the stale tail of a previous step.
        const auto outputs = lanes[batch[predOrder.front()].lane].draftOutputs;
        text.filterLogits(graph, dLogits, dRows, dSums, dTg, dCands, activeP, outputs);
      }
    }

    // 4. Draft context update: DFlash2 prefill context or built-in MTP KV rebuild.
    if (hasExternalDraft) {
      if (phase == Phase::Prefill) {
        for (const auto &item : batch) {
          const auto &L = lanes[item.lane];
          const uint32_t need = std::min(L.batchRows, ExecutionLimits::draftContextTokens);
          if (!need) continue;
          const uint32_t skip = L.batchRows - need;
          const uint32_t srcRow = L.batchRowOffset + skip;
          const uint32_t startPos = L.used + skip;
          const uint64_t srcOffset = uint64_t{srcRow} * tapRowBytes;
          ops::RoPE::addDraftRangeTables(graph, dflashInvFreq, dflashPrefill.ropeCos, dflashPrefill.ropeSin, need,
                                         startPos, ExecutionLimits::prefillTokenBudget);
          DFlashPrefillBuffers preBufs = dflashPrefill;
          preBufs.capturedTargetHidden =
              backend.view(capturedHiddenBuf, srcOffset, capturedHiddenBuf.sizeBytes() - srcOffset);
          const DFlashPrefillSpan span{0u, need, startPos, L.draftRing->layers(), L.draftWindow->buffer()};
          dflash->addContextPrefill(graph, preBufs, need, {&span, 1}, {});
        }
      }
    } else {
      std::vector<ops::AttentionLane> cacheLanes;
      cacheLanes.reserve(batch.size());
      auto *cacheMetaPtr = static_cast<uint32_t *>(packCacheMeta.contents());
      uint32_t cacheDstOff = 0;
      uint32_t maxCacheCount = 0;
      for (const auto &item : batch) {
        const auto &L = lanes[item.lane];
        const uint32_t skip = L.used ? 0u : 1u;
        if (!L.predict || L.batchRows <= skip) continue;
        const uint32_t count = L.batchRows - skip;
        const uint32_t idx = static_cast<uint32_t>(cacheLanes.size());
        cacheMetaPtr[idx * 4 + 0] = cacheDstOff;
        cacheMetaPtr[idx * 4 + 1] = L.batchRowOffset;
        cacheMetaPtr[idx * 4 + 2] = count;
        cacheMetaPtr[idx * 4 + 3] = (skip << 31) | item.lane;
        cacheLanes.push_back({cacheDstOff, count, L.used + skip - 1, L.pages});
        cacheDstOff += count;
        maxCacheCount = std::max(maxCacheCount, count);
      }
      if (!cacheLanes.empty()) {
        text.packMtpCacheRows(graph, targetIds, batchReadout, prevReadouts, packCacheMeta, mtpCacheTokens,
                              mtpCacheHidden, maxCacheCount, static_cast<uint32_t>(cacheLanes.size()));
        text.predict(graph, weights.predictor, history.back(), mtpCacheTokens, weights.embedding, mtpCacheHidden,
                     cacheLanes, true);
      }
    }

    auto ticket = backend.submitCommandAsync(graph.command(), std::move(completion));
    for (const auto &item : batch) lanes[item.lane].used += lanes[item.lane].batchRows;
    return ticket;
  }
};

NemoChonk::NemoChonk(MetalBackend &backend, const std::filesystem::path &directory, uint32_t context, uint32_t chunk,
                     uint32_t imagePatches, uint32_t lanes, bool quantizeTrunk, NemoExpertStreaming expertStreaming,
                     std::optional<std::filesystem::path> draftDirectory, kv::Format kvFormat)
    : impl_(std::make_unique<Impl>(backend, directory, context, chunk, imagePatches, lanes, quantizeTrunk,
                                   expertStreaming, std::move(draftDirectory), kvFormat)) {}

NemoChonk::~NemoChonk() = default;
WeightMemory &NemoChonk::weightMemory() noexcept { return *impl_->weightMem; }
kv::Format NemoChonk::kvFormat() const noexcept { return impl_->kvFormat; }
std::span<ElasticPool *const> NemoChonk::pools() noexcept { return impl_->elasticPools; }
std::optional<ExpertStoreStats> NemoChonk::expertStoreStats() const {
  if (!impl_->expertStore) return std::nullopt;
  return impl_->expertStore->stats();
}
bool NemoChonk::streamsExperts() const noexcept { return impl_->expertStore != nullptr; }
bool NemoChonk::hasPredictor() const noexcept { return impl_->hasPredictor; }
bool NemoChonk::hasExternalDraft() const noexcept { return impl_->hasExternalDraft; }
uint32_t NemoChonk::maxProposals() const noexcept {
  return impl_->hasExternalDraft ? SPLASH_DRAFT_PROPOSAL_TOKENS : (impl_->hasPredictor ? predictionDepth : 0u);
}
metal::AllocationResult NemoChonk::growExpertChunk(const metal::AllocationAdmission &admit) {
  if (!impl_->expertStore) return {};
  return impl_->expertStore->growTowardCap(admit);
}
uint64_t NemoChonk::visionArenaBytes() const noexcept { return impl_->encoder ? impl_->encoder->arenaBytes() : 0; }
uint32_t NemoChonk::lanes() const noexcept { return impl_->numLanes; }
uint32_t NemoChonk::context() const noexcept { return impl_->context; }
uint32_t NemoChonk::poolPages() const noexcept { return impl_->poolPages; }

void NemoChonk::reset(bool predict, uint32_t lane) {
  dropImages(lane);
  impl_->resetLane(lane);
  impl_->laneAt(lane).predict = predict && impl_->hasPredictor;
}

void NemoChonk::dropImages(uint32_t lane) { impl_->laneAt(lane).images.clear(); }

void NemoChonk::prepareImages(const ModelRequest &request, uint32_t laneIndex) {
  auto &model = *impl_;
  auto &lane = model.laneAt(laneIndex);
  auto &backend = model.backend;
  auto pixels = request.imagePixels;
  for (const auto &image : request.images) {
    const auto bytes = image.pixelBytes(imagePatchPixels);
    const auto width = image.gridWidth / 2, height = image.gridHeight / 2;
    if (image.rowSeparators != imageRowSeparators || image.end() > request.prompt.size())
      throw std::invalid_argument("invalid Pixtral image span");
    if (image.end() <= request.restoredTokens) {
      if (!image.pixelsOmitted) {
        if (pixels.size() < bytes) throw std::invalid_argument("invalid Pixtral image span");
        pixels = pixels.subspan(bytes);
      }
      continue;
    }
    if (!model.encoder || image.pixelsOmitted || pixels.size() < bytes)
      throw std::invalid_argument("invalid Pixtral image span");
    const auto input = shared(backend, bytes, "Pixtral image");
    std::memcpy(input.contents(), pixels.data(), bytes);
    pixels = pixels.subspan(bytes);
    const auto output = shared(backend, image.tokens * Impl::rowBytes, "image embeddings");
    CommandGraph graph;
    model.encoder->encode(graph, image.grid(), input, output);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    // Each grid row has its own separator. Those positions keep the text
    // embedding even when the row straddles two prefill commands.
    for (uint32_t y = 0; y < height; ++y) {
      const auto start = image.offset + y * (width + 1);
      const auto row = request.prompt.subspan(start, width);
      if (!std::ranges::all_of(row, [](uint32_t id) { return id == 10; }) ||
          request.prompt[start + width] != (y + 1 == height ? 13u : 12u))
        throw std::invalid_argument("invalid Pixtral image markers");
      lane.images.push_back({start, width, backend.view(output, y * width * Impl::rowBytes, width * Impl::rowBytes)});
    }
  }
}

uint32_t NemoChonk::length(uint32_t lane) const noexcept { return impl_->lanes.at(lane).used; }

std::span<const float> NemoChonk::append(std::span<const uint32_t> tokens) {
  auto &lane = impl_->laneAt(0);
  if (tokens.empty() || tokens.size() > impl_->context - lane.used)
    throw std::invalid_argument("NemoChonk input outside the context window");
  if (std::any_of(tokens.begin(), tokens.end(), [](auto id) { return id >= vocabulary; }))
    throw std::invalid_argument("NemoChonk token outside the vocabulary");
  const uint32_t perLanePages = pageCount(impl_->context);
  std::vector<uint32_t> identityPages(perLanePages);
  for (uint32_t i = 0; i < perLanePages; ++i) identityPages[i] = i;
  while (!tokens.empty()) {
    const auto part = tokens.first(std::min<size_t>(impl_->capacity, tokens.size()));
    tokens = tokens.subspan(part.size());
    const LaneSubmit item{0u, part, tokens.empty(), identityPages, 0u, {}};
    static_cast<void>(impl_->forwardBatch({&item, 1}, {}, Phase::Prefill).wait());
    finishStep(0);
  }
  return logits(0);
}

metal::CommandTicket NemoChonk::submitBatch(std::span<const LaneSubmit> batch, metal::CommandCompletion completion,
                                             Phase phase) {
  return impl_->forwardBatch(batch, std::move(completion), phase);
}

std::span<const float> NemoChonk::logits(uint32_t lane) const {
  return {static_cast<const float *>(impl_->laneAt(lane).logits.contents()), vocabulary};
}

uint32_t NemoChonk::proposal(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("prediction index");
  return static_cast<const uint32_t *>(impl_->targetIds.contents())[L.batchRowOffset + index + 1];
}

uint32_t NemoChonk::dflashProposalCount(uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (!impl_->hasExternalDraft || !L.pending) return 0;
  const uint32_t size = static_cast<const uint32_t *>(impl_->dflashSelector.treeSizes.contents())[L.predSlot];
  return size > 1 ? std::min<uint32_t>(L.pending, size - 1) : 0u;
}

NemoDFlashProposalDist NemoChonk::dflashProposalDist(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (!impl_->hasExternalDraft || index >= L.pending) throw std::out_of_range("dflash proposal index");
  const uint32_t token = static_cast<const uint32_t *>(impl_->dflashSelector.treeTokens.contents())
      [uint64_t{L.predSlot} * SPLASH_TARGET_VERIFY_ROWS + index + 1];
  const auto *cands = static_cast<const uint32_t *>(impl_->dflashSelector.candidates.contents()) +
                      (uint64_t{L.predSlot} * SPLASH_DRAFT_PROPOSAL_TOKENS + index) * SPLASH_DRAFT_CANDIDATES;
  const auto *probs = static_cast<const float *>(impl_->dflashSelector.treeNext.contents()) +
                      (uint64_t{L.predSlot} * SPLASH_TARGET_VERIFY_ROWS + index) * SPLASH_DRAFT_CANDIDATES;
  return {token, {cands, SPLASH_DRAFT_CANDIDATES}, {probs, SPLASH_DRAFT_CANDIDATES}};
}

uint32_t NemoChonk::verifiedArgmax(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.usedGpuArgmax) throw std::out_of_range("verification argmax index");
  return static_cast<const uint32_t *>(impl_->batchGreedyIds.contents())[L.verifyOffset + index];
}

std::span<const float> NemoChonk::verifiedLogits(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.hasLogits) throw std::out_of_range("verification index");
  return {static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset + index} * vocabulary,
          vocabulary};
}

std::span<const float> NemoChonk::draftLogits(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending) throw std::out_of_range("draft logits index");
  return {static_cast<const float *>(impl_->batchDraftLogits.contents()) +
              (uint64_t{index} * impl_->numLanes + L.predSlot) * vocabulary,
          L.draftOutputs};
}

std::optional<NemoFilteredLogits> NemoChonk::verifiedFiltered(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index > L.pending || !L.hasFiltered) return std::nullopt;
  const uint32_t row = L.verifyOffset + index;
  const auto &s = static_cast<const TextLogitsSummary *>(impl_->filterSummaries.contents())[row];
  const auto *tg = static_cast<const float *>(impl_->filterTgSums.contents()) + uint64_t{row} * TEXT_FILTER_GROUPS;
  double sum = 0.0;
  for (uint32_t g = 0; g < TEXT_FILTER_GROUPS; ++g) sum += tg[g];
  const auto *cands =
      static_cast<const TextCandidate *>(impl_->filterCandidates.contents()) + uint64_t{row} * TEXT_MAX_CANDIDATES;
  return NemoFilteredLogits{s.max_val, s.nonfinite != 0, s.overflow != 0, sum,
                            {cands, std::min<uint32_t>(s.count, TEXT_MAX_CANDIDATES)}};
}

std::optional<NemoFilteredLogits> NemoChonk::draftFiltered(uint32_t index, uint32_t laneIndex) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (index >= L.pending || !L.hasDraftFiltered) return std::nullopt;
  const uint32_t row = index * impl_->numLanes + L.predSlot;
  const auto &s = static_cast<const TextLogitsSummary *>(impl_->draftFilterSummaries.contents())[row];
  const auto *tg =
      static_cast<const float *>(impl_->draftFilterTgSums.contents()) + uint64_t{row} * TEXT_FILTER_GROUPS;
  double sum = 0.0;
  for (uint32_t g = 0; g < TEXT_FILTER_GROUPS; ++g) sum += tg[g];
  return NemoFilteredLogits{s.max_val, s.nonfinite != 0, s.overflow != 0, sum, {}};
}

void NemoChonk::commit(uint32_t acceptedProposals, uint32_t laneIndex, bool copyLogits) {
  auto &L = impl_->laneAt(laneIndex);
  if (!L.pending || acceptedProposals > L.pending) throw std::invalid_argument("invalid verified prefix");
  for (auto &state : L.states) ops::DeltaProduct::commit(state, acceptedProposals + 1);
  L.used -= L.pending - acceptedProposals;
  const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                           uint64_t{L.batchRowOffset + acceptedProposals} * Impl::rowBytes;
  auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  if (impl_->hasExternalDraft && L.pendingDraftCommit) {
    const uint32_t count = acceptedProposals + 1;
    const auto *srcTap = static_cast<const uint8_t *>(impl_->capturedHiddenBuf.contents()) +
                         uint64_t{L.batchRowOffset} * Impl::tapRowBytes;
    std::memcpy(L.pendingContextHidden.contents(), srcTap, uint64_t{count} * Impl::tapRowBytes);
    L.pendingContextStart = L.lastStartPos;
    L.pendingContextRows = count;
    L.pendingDraftCommit = false;
  }
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset + acceptedProposals} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
  L.pending = 0;
}

void NemoChonk::finishStep(uint32_t laneIndex, bool copyLogits) {
  auto &L = impl_->laneAt(laneIndex);
  if (!L.batchRows) return;
  const auto *srcReadout = static_cast<const uint8_t *>(impl_->batchReadout.contents()) +
                           uint64_t{L.batchRowOffset + L.batchRows - 1} * Impl::rowBytes;
  auto *dstReadout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + uint64_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dstReadout, srcReadout, Impl::rowBytes);
  if (impl_->hasExternalDraft && L.pendingDraftCommit) {
    const uint32_t count = std::min(L.batchRows, Impl::verifyRows);
    const uint32_t srcRow = L.batchRowOffset + (L.batchRows - count);
    const auto *srcTap =
        static_cast<const uint8_t *>(impl_->capturedHiddenBuf.contents()) + uint64_t{srcRow} * Impl::tapRowBytes;
    std::memcpy(L.pendingContextHidden.contents(), srcTap, uint64_t{count} * Impl::tapRowBytes);
    L.pendingContextStart = L.lastStartPos + (L.batchRows - count);
    L.pendingContextRows = count;
    L.pendingDraftCommit = false;
  }
  if (copyLogits && L.hasLogits) {
    const auto *srcLogits =
        static_cast<const float *>(impl_->batchLogits.contents()) + uint64_t{L.verifyOffset} * vocabulary;
    std::memcpy(L.logits.contents(), srcLogits, uint64_t{vocabulary} * 4);
  }
}

uint64_t NemoChonk::pageBytes(kv::Format kvFormat) {
  const uint64_t targetLayers = static_cast<uint64_t>(std::ranges::count(kLayers, '*'));
  uint64_t kvPerToken = 0;
  switch (kvFormat) {
  case kv::Format::BFloat16:
    kvPerToken = 2u * SPARSE_MQA_WIDTH * 2u;
    break;
  case kv::Format::Int8:
    kvPerToken = 2u * (SPARSE_MQA_WIDTH + SPARSE_MQA_WIDTH / 128u);
    break;
  case kv::Format::Q4:
    kvPerToken = 2u * (SPARSE_MQA_WIDTH / 2u + (SPARSE_MQA_WIDTH / 32u) * 4u);
    break;
  default:
    throw std::invalid_argument("unsupported NemoChonk KV format");
  }
  const uint64_t perToken = kvPerToken + SPARSE_INDEX_WIDTH + 1u;
  return kv::kPageTokens * (targetLayers + 1u) * perToken;
}

uint64_t NemoChonk::stateSnapshotBytes(bool externalDraft) {
  const uint64_t deltaLayers = static_cast<uint64_t>(std::ranges::count(kLayers, 'M'));
  uint64_t perLayer = ops::DeltaProduct::stateBytes;
  for (uint32_t j = 0; j < 3; ++j) perLayer += uint64_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
  const uint64_t base = deltaLayers * perLayer + Impl::rowBytes;
  return externalDraft ? (base + ops::DraftAttention::contextWindowBytes(WIDE_WIDTH)) : base;
}

uint64_t NemoChonk::snapshotBytes() const noexcept { return stateSnapshotBytes(impl_->hasExternalDraft); }

void NemoChonk::captureState(uint32_t laneIndex, std::span<uint8_t> dst) const {
  const auto &L = impl_->laneAt(laneIndex);
  if (L.pending) throw std::logic_error("cannot capture uncommitted NemoChonk state");
  if (dst.size() != snapshotBytes()) throw std::invalid_argument("invalid NemoChonk state snapshot size");
  if (impl_->hasExternalDraft && L.pendingContextRows) impl_->flushPendingDraftContext(laneIndex);
  size_t off = 0;
  for (const auto &s : L.states) {
    for (uint32_t j = 0; j < 3; ++j) {
      const size_t bytes = size_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
      const auto *src = static_cast<const uint8_t *>(s.history[j].contents()) + size_t{s.slot} * bytes;
      std::memcpy(dst.data() + off, src, bytes);
      off += bytes;
    }
    const size_t memBytes = ops::DeltaProduct::stateBytes;
    const auto *src = static_cast<const uint8_t *>(s.memory.contents()) + size_t{s.slot} * memBytes;
    std::memcpy(dst.data() + off, src, memBytes);
    off += memBytes;
  }
  const auto *readout = static_cast<const uint8_t *>(impl_->prevReadouts.contents()) + size_t{laneIndex} * Impl::rowBytes;
  std::memcpy(dst.data() + off, readout, Impl::rowBytes);
  off += Impl::rowBytes;
  if (impl_->hasExternalDraft) {
    const auto &win = L.draftWindow->buffer();
    std::memcpy(dst.data() + off, win.contents(), win.sizeBytes());
  }
}

void NemoChonk::restoreState(uint32_t laneIndex, uint32_t boundary, std::span<const uint8_t> src, bool predict) {
  auto &L = impl_->laneAt(laneIndex);
  if (boundary > impl_->context || src.size() != snapshotBytes())
    throw std::invalid_argument("invalid NemoChonk state restore");
  size_t off = 0;
  for (auto &s : L.states) {
    for (uint32_t j = 0; j < 3; ++j) {
      const size_t bytes = size_t{GDP_TAPS - 1} * ops::DeltaProduct::widths[j] * 2;
      std::memcpy(s.history[j].contents(), src.data() + off, bytes);
      off += bytes;
    }
    const size_t memBytes = ops::DeltaProduct::stateBytes;
    std::memcpy(s.memory.contents(), src.data() + off, memBytes);
    off += memBytes;
    s.slot = 0;
  }
  auto *readout = static_cast<uint8_t *>(impl_->prevReadouts.contents()) + size_t{laneIndex} * Impl::rowBytes;
  std::memcpy(readout, src.data() + off, Impl::rowBytes);
  off += Impl::rowBytes;
  if (impl_->hasExternalDraft) {
    auto &win = L.draftWindow->buffer();
    std::memcpy(win.contents(), src.data() + off, win.sizeBytes());
    L.pendingContextRows = 0;
    L.pendingDraftCommit = false;
    L.needsDraftRebuild = boundary > 0;
  }
  L.used = boundary;
  L.pending = 0;
  L.predict = predict && impl_->hasPredictor;
  L.batchRowOffset = L.batchRows = L.verifyOffset = L.verifyCount = L.predSlot = 0;
  L.usedGpuArgmax = L.hasLogits = L.hasFiltered = L.hasDraftFiltered = false;
}

void NemoChonk::copyPage(uint32_t from, uint32_t to) {
  if (std::max(from, to) >= impl_->poolPages) throw std::out_of_range("NemoChonk cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      auto *base = static_cast<uint8_t *>(buffer.contents());
      const size_t bytes = buffer.sizeBytes() / impl_->poolPages;
      std::memmove(base + to * bytes, base + from * bytes, bytes);
    }
}

void NemoChonk::clearPage(uint32_t page) {
  if (page >= impl_->poolPages) throw std::out_of_range("NemoChonk cache page");
  for (auto &layer : impl_->history)
    for (const auto &buffer :
         {layer.keys, layer.keyScales, layer.values, layer.valueScales, layer.index, layer.indexScales}) {
      if (!buffer) continue;
      const size_t bytes = buffer.sizeBytes() / impl_->poolPages;
      std::memset(static_cast<uint8_t *>(buffer.contents()) + page * bytes, 0, bytes);
    }
}

} // namespace splash::model
