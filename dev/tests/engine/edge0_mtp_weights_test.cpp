#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/Edge0MtpWeights.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

namespace {
using namespace splash::model;
using splash::test::rejects;
using splash::test::require;
using splash::test::writeFile;

// The native manifest, with sparse files in place of the two large weight arrays. Planning must check the
// manifest and the complete row selection without loading the dense weights or any of the experts.
constexpr std::string_view kManifest = R"(fc_embedding.weight q8_0 2560 2560 0 6963200
fc_hidden.weight q8_0 2560 2560 6963200 6963200
hyper_connection_mixer.hc_norm.weight f32 1 10240 13926400 40960
hyper_connection_mixer.input_mix_weight_down.weight bf16 320 10240 13967360 6553600
hyper_connection_mixer.input_mix_weight_up.weight bf16 10240 320 20520960 6553600
attn_hyper_connection.block_inject_weight.weight bf16 4 10240 27074560 81920
attn_hyper_connection.hc_norm.weight f32 1 10240 27156480 40960
attn_hyper_connection.input_mix_weight_down.weight bf16 320 10240 27197440 6553600
attn_hyper_connection.input_mix_weight_up.weight bf16 10240 320 33751040 6553600
mlp.gate.weight bf16 512 2560 40304640 2621440
mlp.shared_expert.down_proj.weight q8_0 2560 640 42926080 1740800
mlp.shared_expert.gate_proj.weight q8_0 640 2560 44666880 1740800
mlp.shared_expert.up_proj.weight q8_0 640 2560 46407680 1740800
mlp.shared_expert_gate.weight bf16 1 2560 48148480 5120
mlp_hyper_connection.block_inject_weight.weight bf16 4 10240 48153600 81920
mlp_hyper_connection.hc_norm.weight f32 1 10240 48235520 40960
mlp_hyper_connection.input_mix_weight_down.weight bf16 320 10240 48276480 6553600
mlp_hyper_connection.input_mix_weight_up.weight bf16 10240 320 54830080 6553600
self_attn.indexer.index_qk_proj.weight q8_0 640 2560 61383680 1740800
self_attn.indexer.k_layernorm.weight f32 1 128 63124480 512
self_attn.indexer.q_layernorm.weight f32 1 128 63124992 512
self_attn.k_norm.weight f32 1 256 63125504 1024
self_attn.k_proj.weight q8_0 512 2560 63126528 1392640
self_attn.o_proj.weight q8_0 2560 6144 64519168 16711680
self_attn.q_norm.weight f32 1 256 81230848 1024
self_attn.q_proj.weight q8_0 12288 2560 81231872 33423360
self_attn.v_proj.weight q8_0 512 2560 114655232 1392640
pre_fc_norm_embedding.weight f32 1 2560 116047872 10240
pre_fc_norm_hidden.weight f32 1 10240 116058112 40960
)";

void check(const std::filesystem::path &directory) {
  const auto manifest = directory / "dense.txt", dense = directory / "dense.bin", experts = directory / "experts.bin";
  const auto vocab = directory / "draft_vocab.bin";
  constexpr uint64_t denseBytes = 116099072, expertBytes = 707788800;
  writeFile(dense, "");
  writeFile(experts, "");
  std::filesystem::resize_file(dense, denseBytes);
  std::filesystem::resize_file(experts, expertBytes);
  writeFile(manifest, kManifest);
  const auto selection = [&](uint32_t last) {
    const std::array<uint32_t, 4> ids{248319, 0, 100, last};
    writeFile(vocab, {reinterpret_cast<const uint8_t *>(ids.data()), sizeof(ids)});
  };
  selection(1);
  require(edge0MtpWeightBytes(directory) == alignWeightOffset(denseBytes) + alignWeightOffset(expertBytes) +
                                               2 * kWeightFileAlignment,
          "the MTP plan did not reserve the dense, expert, vocabulary and header sections");
  const auto invalid = [&](std::string_view what, const char *why) {
    rejects([&] { static_cast<void>(edge0MtpWeightBytes(directory)); }, what, why);
  };
  const auto damaged = [&](std::string_view from, std::string_view to, const char *why) {
    std::string text(kManifest);
    text.replace(text.find(from), from.size(), to);
    writeFile(manifest, text);
    invalid("dense.txt", why);
  };
  damaged("fc_hidden.weight", "fc_embedding.weight", "duplicate MTP projection accepted");
  damaged("q8_0 12288 2560", "q8_0 2560 12288", "transposed MTP query accepted");
  damaged("bf16 512", "f32 512", "wrong MTP router type accepted");
  damaged("6963200 6963200", "0 6963200", "overlapping MTP matrices accepted");
  damaged("63124992 512", "63124992 1024", "wrong MTP norm length accepted");
  damaged("63124992 512", "63124992 512 extra", "trailing MTP row data accepted");
  damaged("pre_fc_norm_hidden.weight f32 1 10240 116058112 40960\n", "", "missing MTP norm accepted");
  writeFile(manifest, kManifest);
  std::filesystem::resize_file(dense, denseBytes - 1);
  invalid("dense.bin", "truncated MTP dense data accepted");
  std::filesystem::resize_file(dense, denseBytes);
  std::filesystem::resize_file(experts, expertBytes + 1);
  invalid("experts.bin", "trailing MTP expert data accepted");
  std::filesystem::resize_file(experts, expertBytes);
  selection(100);
  invalid("duplicate", "duplicate MTP row accepted");
  selection(248320);
  invalid("out-of-range", "MTP row past the target head accepted");
  selection(UINT32_MAX);
  invalid("out-of-range", "negative MTP row accepted");
  std::filesystem::resize_file(vocab, 7);
  invalid("draft_vocab.bin size", "partial MTP id accepted");
  std::filesystem::resize_file(vocab, 0);
  invalid("draft_vocab.bin size", "empty MTP selection accepted");
}
} // namespace

int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-edge0-mtp");
    check(directory.path());
    std::cout << "edge0-mtp-weights: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
