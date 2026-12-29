#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "ops/Edge0MtpMoE.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace splash;
using test::require;
using Row = std::vector<double>;

constexpr uint32_t hidden = 2560, ff = 640, experts = 512, top = 10;
constexpr uint32_t matrixBlocks = hidden * ff / 64, blob = 3 * matrixBlocks * 18;

// Generate two nonzero blocks per row, one moving and one fixed at the tail. Project the
// original values in fp64 while packing them, independently of the Metal row/plane types.
double q2Row(uint8_t *expert, uint32_t firstBlock, const Row &x, std::mt19937 &rng) {
  const uint32_t last = x.size() / 64 - 1;
  double sum = 0;
  for (uint32_t block : {uint32_t(rng() % last), last}) {
    const uint32_t index = firstBlock + block;
    const _Float16 scale = (rng() & 1 ? 1 : -1) * (1 + int(rng() % 3)) / 32.0f;
    std::memcpy(expert + 3 * matrixBlocks * 16 + index * 2, &scale, sizeof(scale));
    for (uint32_t j = 0; j < 64; ++j) {
      const int code = rng() % 4;
      expert[index * 16 + j / 4] |= code << (2 * (j % 4));
      sum += x[block * 64 + j] * double(scale) * (code - 1);
    }
  }
  return sum;
}

double q8Row(uint8_t *matrix, uint32_t row, const Row &x, std::mt19937 &rng) {
  const uint32_t blocks = x.size() / 32;
  double sum = 0;
  for (uint32_t block : {uint32_t(rng() % (blocks - 1)), blocks - 1}) {
    uint8_t *dst = matrix + (row * blocks + block) * 34;
    const _Float16 scale = (1 + int(rng() % 3)) / 2048.0f;
    std::memcpy(dst, &scale, sizeof(scale));
    for (uint32_t j = 0; j < 32; ++j) {
      const int code = int(rng() % 255) - 127;
      dst[2 + j] = uint8_t(code);
      sum += x[block * 32 + j] * double(scale) * code;
    }
  }
  return sum;
}

Row routed(uint8_t *dst, const Row &x, std::mt19937 &rng) {
  std::memset(dst, 0, blob);
  Row h(ff), y(hidden);
  for (uint32_t r = 0; r < ff; ++r) {
    const double g = q2Row(dst, (2 * r) * (hidden / 64), x, rng);
    const double u = q2Row(dst, (2 * r + 1) * (hidden / 64), x, rng);
    h[r] = g / (1 + std::exp(-g)) * u;
  }
  for (uint32_t r = 0; r < hidden; ++r) y[r] = q2Row(dst, 2 * matrixBlocks + r * (ff / 64), h, rng);
  return y;
}

Row shared(ops::Edge0MtpMoEWeights &w, const Row &x, std::mt19937 &rng) {
  auto clear = [](metal::MetalBuffer &b) {
    return static_cast<uint8_t *>(std::memset(b.contents(), 0, b.sizeBytes()));
  };
  uint8_t *gate = clear(w.gate), *up = clear(w.up), *down = clear(w.down);
  Row h(ff), y(hidden);
  for (uint32_t r = 0; r < ff; ++r) {
    const double g = q8Row(gate, r, x, rng);
    const double u = q8Row(up, r, x, rng);
    h[r] = g / (1 + std::exp(-g)) * u;
  }
  for (uint32_t r = 0; r < hidden; ++r) y[r] = q8Row(down, r, h, rng);
  return y;
}

double dot(const uint16_t *w, const Row &x) {
  double value = 0;
  for (uint32_t j = 0; j < hidden; ++j) value += test::bf16ToFloat(w[j]) * x[j];
  return value;
}

void check(metal::MetalBackend &backend) {
  const auto buffer = [&](size_t bytes) { return test::sharedBuffer(backend, bytes); };
  constexpr size_t q8Bytes = hidden * ff / 32 * 34;
  ops::Edge0MtpMoEWeights w{buffer(experts * blob), buffer(experts * hidden * 2), buffer(hidden * 2),
                            buffer(q8Bytes), buffer(q8Bytes), buffer(q8Bytes)};
  auto input = buffer(hidden * 2), output = buffer(hidden * 2), scratch = buffer(ops::kEdge0MtpMoEScratchBytes);
  test::requireExtent(backend, scratch, scratch.sizeBytes(), sizeof(float), "Edge0 MTP MoE scratch",
                      [&](metal::CommandGraph &graph, const metal::MetalBuffer &view) {
                        ops::addEdge0MtpMoE(graph, w, input, view, output);
                      });
  std::mt19937 rng(35885);
  Row x(hidden);
  for (double &v : x) v = (int(rng() % 129) - 64) / 64.0;
  x.front() = x.back() = 1;
  for (uint32_t j = 0; j < hidden; ++j) static_cast<uint16_t *>(input.contents())[j] = test::floatToBf16(x[j]);

  // Include expert 511 and several winners in the same lane. The final two candidates tie at
  // the top-10 boundary, in different lanes, with the smaller expert id in the higher lane.
  constexpr uint32_t candidates[] = {511, 64, 0, 79, 32, 480, 119, 191, 383, 320, 31};
  std::array<Row, experts> contributions;
  for (uint32_t id : candidates)
    contributions[id] = routed(static_cast<uint8_t *>(w.experts.contents()) + id * blob, x, rng);
  const Row sh = shared(w, x, rng);
  auto *router = static_cast<uint16_t *>(w.router.contents());
  auto *gate = static_cast<uint16_t *>(w.sharedGate.contents());
  for (uint32_t j = 0; j < hidden; ++j) gate[j] = test::floatToBf16((int(rng() % 7) - 3) / 128.0f);
  for (uint32_t id = 0; id < experts; ++id) {
    auto *row = router + id * hidden;
    // Even the largest possible distractor is below the cutoff at 1.
    for (uint32_t j = 0; j < hidden; ++j) row[j] = test::floatToBf16((int(rng() % 3) - 1) / 4096.0f);
  }
  // Ordinary logits leave appreciable mass outside the winners; the offset case overflows a
  // naive exp(logit). Change the order and shared gate as well, reusing the same scratch.
  for (bool offset : {false, true}) {
    for (uint32_t i = 0; i <= top; ++i) {
      auto *row = router + candidates[i] * hidden;
      std::fill_n(row, hidden, uint16_t{0});
      row[0] = test::floatToBf16(offset ? 100.0f : 1.0f);
      if (i < top - 1) {
        row[1 + 301 * i] = test::floatToBf16(0.0625f);
        row[hidden - 1] = test::floatToBf16((offset ? i + 1 : top - i) / 8.0f);
      }
    }
    gate[hidden - 1] = test::floatToBf16(offset ? -1.5f : 1.0f);
    Row logits(experts);
    std::array<uint32_t, experts> ids;
    std::iota(ids.begin(), ids.end(), 0u);
    for (uint32_t id : ids) logits[id] = dot(router + id * hidden, x);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
    const double max = logits[ids.front()];
    double denom = 0;
    for (uint32_t i = 0; i < top; ++i) denom += std::exp(logits[ids[i]] - max);
    Row expected(hidden);
    for (uint32_t i = 0; i < top; ++i) {
      const uint32_t id = ids[i];
      const double weight = std::exp(logits[id] - max) / denom;
      for (uint32_t j = 0; j < hidden; ++j) expected[j] += weight * contributions[id][j];
    }
    const double sharedWeight = 1.0 / (1 + std::exp(-dot(gate, x)));
    for (uint32_t j = 0; j < hidden; ++j) expected[j] += sharedWeight * sh[j];

    metal::CommandGraph graph;
    ops::addEdge0MtpMoE(graph, w, input, scratch, output);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *actual = static_cast<const uint16_t *>(output.contents());
    for (uint32_t j = 0; j < hidden; ++j) {
      const double got = test::bf16ToFloat(actual[j]);
      if (!(std::abs(got - expected[j]) <= 0.51 * test::ulpBf16(expected[j]) + 3e-6))
        throw std::runtime_error("MTP MoE column " + std::to_string(j) + ": got " + std::to_string(got) +
                                 ", expected " + std::to_string(expected[j]));
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: edge0-mtp-moe METALLIB");
    metal::MetalBackend backend(argv[1]);
    check(backend);
    std::cout << "edge0-mtp-moe: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
