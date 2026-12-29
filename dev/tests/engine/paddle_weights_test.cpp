#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/PaddleWeights.hpp"

#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <string>
#include <string_view>

namespace {
using namespace splash::model;
using splash::test::rejects;

// Header only, with distinct source offsets even for tensors that share a shape.
std::string header() {
  std::string json = R"({"__metadata__":{"format":"pt"})";
  uint64_t offset = 0;
  const auto add = [&](const std::string &name, std::initializer_list<uint32_t> shape) {
    json += ",\"" + name + R"(":{"dtype":"BF16","shape":[)";
    uint64_t bytes = 2;
    for (uint32_t dimension : shape) {
      json += std::to_string(dimension) + ",";
      bytes *= dimension;
    }
    json.back() = ']';
    json += R"(,"data_offsets":[)" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
    offset += bytes;
  };
  const auto affine = [&](const std::string &name, uint32_t rows, uint32_t columns = 0) {
    if (columns) add(name + ".weight", {rows, columns});
    else add(name + ".weight", {rows});
    add(name + ".bias", {rows});
  };
  add("model.embed_tokens.weight", {103424, 1024});
  add("model.norm.weight", {1024});
  add("lm_head.weight", {103424, 1024});
  for (int i = 0; i < 18; ++i) {
    const std::string prefix = "model.layers." + std::to_string(i) + ".";
    add(prefix + "input_layernorm.weight", {1024});
    add(prefix + "post_attention_layernorm.weight", {1024});
    add(prefix + "mlp.down_proj.weight", {1024, 3072});
    for (auto part : {"gate", "up"}) add(prefix + "mlp." + part + "_proj.weight", {3072, 1024});
    add(prefix + "self_attn.o_proj.weight", {1024, 2048});
    add(prefix + "self_attn.q_proj.weight", {2048, 1024});
    for (auto part : {"k", "v"}) add(prefix + "self_attn." + part + "_proj.weight", {256, 1024});
  }
  const std::string vision = "visual.vision_model.";
  add(vision + "embeddings.patch_embedding.weight", {1152, 3, 14, 14});
  add(vision + "embeddings.patch_embedding.bias", {1152});
  add(vision + "embeddings.position_embedding.weight", {729, 1152});
  add(vision + "embeddings.packing_position_embedding.weight", {32768, 1152});
  for (int i = 0; i < 27; ++i) {
    const auto prefix = vision + "encoder.layers." + std::to_string(i) + ".";
    for (auto part : {"q", "k", "v", "out"}) affine(prefix + "self_attn." + part + "_proj", 1152, 1152);
    affine(prefix + "layer_norm1", 1152);
    affine(prefix + "layer_norm2", 1152);
    affine(prefix + "mlp.fc1", 4304, 1152);
    affine(prefix + "mlp.fc2", 1152, 4304);
  }
  affine(vision + "post_layernorm", 1152);
  add(vision + "head.probe", {1, 1, 1152});
  add(vision + "head.attention.in_proj_weight", {3456, 1152});
  add(vision + "head.attention.in_proj_bias", {3456});
  affine(vision + "head.attention.out_proj", 1152, 1152);
  affine(vision + "head.layernorm", 1152);
  affine(vision + "head.mlp.fc1", 4304, 1152);
  affine(vision + "head.mlp.fc2", 1152, 4304);
  affine("mlp_AR.pre_norm", 1152);
  affine("mlp_AR.linear_1", 4608, 4608);
  affine("mlp_AR.linear_2", 1024, 4608);
  return json + "}";
}

void check(const std::filesystem::path &target) {
  const auto write = [&](const std::string &json) {
    const uint64_t length = json.size();
    const std::string prefix(reinterpret_cast<const char *>(&length), sizeof(length));
    splash::test::writeFile(target / "model.safetensors", prefix + json);
  };
  const std::string valid = header();
  write(valid);
  PaddleWeights::inspect(target, SourceContents::Headers);
  rejects([&] { PaddleWeights::inspect(target, SourceContents::Files); }, "safetensors data range is invalid",
          "PaddleOCR-VL accepted a header-only shard at load time");
  const auto bad = [&](std::string_view field, std::string_view from, std::string_view to, std::string_view error) {
    auto json = valid;
    json.replace(json.find(from, json.find(field)), from.size(), to);
    write(json);
    rejects([&] { PaddleWeights::inspect(target, SourceContents::Headers); }, error,
            "malformed PaddleOCR-VL tensor accepted: " + std::string(field));
  };
  // The byte ranges still fit: checking just the element count would silently load the wrong layouts.
  bad("lm_head.weight", "BF16", "F16", "must be BF16: lm_head.weight");
  bad("model.layers.17.self_attn.k_proj", "[256,1024]", "[1024,256]", "shape mismatch: model.layers.17.self_attn.k_proj");
  bad("embeddings.patch_embedding.weight", "[1152,3,14,14]", "[1152,14,14,3]", "shape mismatch: visual.vision_model.embeddings");
  bad("layers.26.mlp.fc2.weight", "[1152,4304]", "[4304,1152]", "shape mismatch: visual.vision_model.encoder.layers.26");
  bad("mlp_AR.linear_2.weight", "[1024,4608]", "[4608,1024]", "shape mismatch: mlp_AR.linear_2.weight");
  bad("model.layers.1.self_attn.v_proj", "v_proj", "z_proj", "missing source tensor: model.layers.1.self_attn.v_proj");
  bad("head.probe", "head.probe", "alien.weight", "unexpected PaddleOCR-VL tensor: visual.vision_model.alien.weight");
  bad("model.embed_tokens.weight", "[103424,1024]", "[103424,true]", "safetensors metadata requires an integer");
}
} // namespace

int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-paddle-weights");
    check(directory.path());
    std::cout << "PaddleOCR-VL: header inspection, tensor shapes and malformed metadata PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
