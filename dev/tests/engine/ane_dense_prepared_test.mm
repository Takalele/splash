#include "GgufFormatReference.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "ane/ProgramInstrumentation.hpp"
#include "ops/AneFfn.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <span>
#include <vector>

namespace {
using namespace splash;
using namespace splash::ops;
using test::require;
using Buffer = metal::MetalBuffer;
constexpr uint32_t kHidden = 1024, kIntermediate = 1536, kLayers = 4, kRows = AneFfn::kMaximumRows;

Projection matrix(metal::MetalBackend &backend, std::mt19937 &rng, uint32_t n, uint32_t k, bool trellis) {
  const auto words = [&](size_t count) {
    Buffer result = test::sharedBuffer(backend, count * sizeof(uint32_t));
    std::generate_n(static_cast<uint32_t *>(result.contents()), count, [&] { return rng(); });
    return result;
  };
  if (trellis) {
    const auto tiles = words(n * k / 256 * trellis_words(TrellisT3p5));
    const auto signs = words((n + k) / 32);
    const auto scales = test::sharedBuffer(backend, n * sizeof(float));
    std::generate_n(static_cast<float *>(scales.contents()), n, [&] { return (1 + rng() % 8) * 0x1p-12f; });
    return {n, k, BlockWeights{{QuantizedSegment::trellis(TrellisT3p5, k & -k, TRELLIS_OUTPUT_BLOCK, n, k,
                                                           tiles, signs, scales)}}};
  }
  using namespace gguf_reference;
  const auto upload = [&](const auto &data) {
    const auto bytes = std::span(data).size_bytes();
    Buffer result = test::sharedBuffer(backend, bytes);
    std::memcpy(result.contents(), data.data(), bytes);
    return result;
  };
  const auto native = makeNative(Q80, n, k, rng, [&] { return f2h((1 + rng() % 8) * 0x1p-15f); });
  const auto packed = repack(Q80, native, n, k, nullptr);
  return {n, k, BlockWeights{{QuantizedSegment::planes(Q80, n, k, upload(packed.w0), {}, upload(packed.meta))}}};
}

void check(metal::MetalBackend &backend) {
  const Linear linear(backend.capabilities(), Int8Activations::On, StepKind::Prefill);
  std::mt19937 rng(20261229);
  std::array<std::array<Projection, 3>, kLayers> weights;
  std::array<SwiGluProjections, kLayers> layers;
  LinearScratchSize size;
  for (uint32_t i = 0; i < kLayers; ++i) {
    auto &[gate, up, down] = weights[i];
    gate = matrix(backend, rng, kIntermediate, kHidden, i % 2 == 0);
    up = matrix(backend, rng, kIntermediate, kHidden, i % 2 == 0);
    down = matrix(backend, rng, kHidden, kIntermediate, i % 2 == 0);
    layers[i] = {&gate, &up, &down};
    for (const auto &projection : weights[i]) size.include(linear.scratchSize(projection.shape(), kRows));
  }
  const auto buffer = [&](uint64_t bytes) { return bytes ? test::sharedBuffer(backend, bytes) : Buffer{}; };
  const PrefillFfnBuffers ffn{buffer(kRows * kHidden * 2), buffer(kRows * kIntermediate * 2),
                              buffer(kRows * kIntermediate * 2),
                              {.input = buffer(size.input), .sums = buffer(size.sums), .rotated = buffer(size.rotated)}};
  const std::array<Buffer, 2> hidden{buffer(kRows * kHidden * 4), buffer(kRows * kHidden * 2)};
  const auto norm = test::makeNormWeights(backend, kHidden, true, [](uint32_t i) { return 1.0f + (i % 5) * 0.125f; },
                                          SPLASH_RMS_EPSILON_E8);
  AneFfn split(backend, linear, layers, {1, 2}, {512, 1024}, {}, std::nullopt, AneFfn::End::PostNorm);
  const auto run = [&](uint32_t rows) {
    require(split.begin(split.steps(rows)), "dense split retired early");
    std::memset(hidden[0].contents(), 0, hidden[0].sizeBytes());
    metal::CommandGraph graph;
    const uint32_t first = split.firstStepRows(rows), lanes = rows == first ? 1 : 2;
    for (uint32_t layer = 0; layer < kLayers; ++layer)
      for (uint32_t step = 0; step < lanes; ++step) {
        const uint32_t offset = step * first * kHidden;
        auto input = ffn;
        input.normalized = ffn.normalized.from(offset * 2);
        const auto stream = hidden[0].from(offset * 4);
        const PostNorm post{norm, hidden[1].from(offset * 2)};
        split.join(graph, step);
        split.add(graph, layer, input, stream, stream, step ? rows - first : first, &post);
      }
    for (uint32_t step = 0; step < lanes; ++step) split.join(graph, step);
    return split.finish(split.commit(graph, {}).wait());
  };
  constexpr auto id = "dense-prepared-test";
  split.prepareLayers(id, 1, {});
  const auto trial = split.verify(layers, ffn, hidden, 1);
  require(trial.splitMilliseconds > 0 && trial.gpuMilliseconds > 0 && !split.served().commands,
          "prepared prefix did not time a full chunk independently of served commands");
  test::rejects([&] { split.prepareLayers(id, kLayers, [] { return true; }); }, "interrupted",
                "interrupted extension was accepted");
  split.prepareLayers(id, kLayers, {});
  const auto timed = split.verify(layers, ffn, hidden, 1);
  std::cout << "Dense ANE: relative RMS " << timed.error << ", full chunk ms/layer " << timed.splitMilliseconds
            << " vs GPU " << timed.gpuMilliseconds << '\n';
  // Both widths, unequal step lengths in padded surfaces, and more layers than the resident window.
  for (uint32_t rows : {701u, 1025u}) {
    require(run(rows), "prepared dense execution failed");
    const auto *output = static_cast<const float *>(hidden[0].contents());
    std::vector<float> prepared(output, output + rows * kHidden);
    split.dropPrepared();
    require(run(rows), "dynamic dense execution failed after dropping prepared programs");
    double squared = 0, reference = 0;
    for (size_t i = 0; i < prepared.size(); ++i) {
      const double delta = prepared[i] - output[i];
      squared += delta * delta;
      reference += double(output[i]) * output[i];
    }
    require(std::sqrt(squared / reference) < 0.03, "prepared post norm differs from dynamic dense execution");
    split.prepareLayers(id, kLayers, {});
  }
  split.setRows({0, AneFfn::kMaximumRows});
  require(!split.splits(AneFfn::kMaximumRows - 1) && split.splits(AneFfn::kMaximumRows) &&
              split.firstStepRows(AneFfn::kMaximumRows) == AneFfn::kMaximumRows / 2,
          "the calibrated full-chunk split was selected for a short prompt");
  require(run(kRows) && split.release(), "prepared dense split did not release its programs");
  split.restore();
#ifdef SPLASH_ANE_INSTRUMENTATION
  ane::ProgramInstrumentation::arm({.failingLoad = true});
  require(!run(kRows) && split.retired(), "a refused dense load allowed the GPU to use incomplete outputs");
#else
  require(run(kRows), "prepared dense split did not restore its programs");
#endif
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: ane-dense-prepared METALLIB");
    metal::MetalBackend backend(argv[1]);
    check(backend);
    std::cout << "ane-dense-prepared: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
