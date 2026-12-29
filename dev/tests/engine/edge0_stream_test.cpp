#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/Edge0.hpp"
#include "model/ModelSizing.hpp"
#include "model/Qwen4Exp.hpp"

#include <filesystem>
#include <iostream>
#include <sstream>

namespace {
using namespace splash::model;
using splash::test::rejects;
using splash::test::require;
using splash::test::writeFile;

void check(uint32_t width, bool fp4) {
  const splash::test::TemporaryDirectory temporary("splash-edge0-stream");
  const auto &dir = temporary.path();
  const uint32_t record = splash::ops::edge0ExpertBytes(width, fp4);
  const uint64_t layer = uint64_t{record} * EDGE0_EXPERTS;
  const auto sparse = [&](const char *name, uint64_t bytes) {
    writeFile(dir / name, "");
    std::filesystem::resize_file(dir / name, bytes);
  };
  std::ostringstream manifest;
  manifest << "# strata native experts v6: latent A-only" << (fp4 ? "" : ", Q3_K gu + shared colscale")
           << " (expert_embd " << width << ", expert_ff 640)\n";
  const std::vector<float> scales(width, 1.0f);
  if (!fp4) std::filesystem::create_directory(dir / "scales");
  for (uint32_t i = 0; i < 48; ++i) {
    manifest << i << (fp4 ? " 40 40 " : " 11 20 ") << i * layer << ' ' << record << '\n';
    if (!fp4) writeFile(dir / "scales" / ("l" + std::to_string(i) + ".f32"),
                        {reinterpret_cast<const uint8_t *>(scales.data()), width * sizeof(float)});
  }
  writeFile(dir / "native_experts.txt", manifest.str());
  sparse("labels.bin", 48 * EDGE0_EXPERTS * 4);
  sparse("experts.bin", 48 * layer);
  sparse("latent_dense_q8.bin", 96ull * splash::ops::edge0ProjectionBytes(width));
  Qwen4ExpLayout target;
  target.edge0Latent = width;
  const auto shape = target.moeBlockShape();
  StreamableWeights stream, resident;
  sizeEdge0Weights(stream, dir, shape, fp4, true);
  sizeEdge0Weights(resident, dir, shape, fp4, false);
  require(stream.loadedBytes + stream.expertBytes == resident.loadedBytes &&
              stream.expertBytes == 48 * alignWeightOffset(layer) &&
              stream.expertMinimumBytes >= layer && stream.expertMinimumBytes < stream.expertBytes &&
              stream.expertWholeStoreBytes >= stream.expertBytes,
          "the streamed budget lost projection bytes or double-counted routed experts");
  const auto blocks = edge0ExpertBlocks(dir, width, fp4);
  const auto &last = blocks.blocks.at(47).edge0;
  require(last.offset + EDGE0_EXPERTS * uint64_t{last.bytes} == last.file->bytes(),
          "last streamed layer does not end at EOF");
  std::vector<uint8_t> data(record);
  checkEdge0Expert(width, fp4, data);
  if (fp4) {
    data[record - 14] = 0x80;
    data[record - 13] = 0x7f;
  } else {
    data[record - 18 + 1] = 0x7c; // The scale precedes the last IQ4_NL block's 16 code bytes.
  }
  rejects([&] { checkEdge0Expert(width, fp4, data); }, "non-finite", "bad scale in a streamed slot was accepted");
  std::filesystem::resize_file(dir / "experts.bin", layer * 48 - 1);
  rejects([&] { blocks.checks.front()(); }, "written", "source changed behind a live slot table");
  rejects([&] { (void)edge0ExpertBlocks(dir, width, fp4); }, "experts.bin", "truncated streamed pack accepted");
}
} // namespace

int main() {
  try {
    for (uint32_t width : {1280u, 1792u})
      for (bool fp4 : {false, true}) check(width, fp4);
    std::cout << "edge0-stream: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
