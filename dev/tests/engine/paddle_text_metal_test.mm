// PaddleOCR-VL text positions, token-major KV and causal GQA against a scalar reference: paddle-text METALLIB.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/abi/PaddleText.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {
using splash::test::bf16ToFloat;
using splash::test::floatToBf16;
using splash::test::require;
using splash::test::sharedBuffer;

constexpr uint32_t kRows = 98, kPadded = 128, kD = 128, kQ = 16 * kD, kK = 2 * kD, kPacked = kQ + 2 * kK;
float rounded(float x) { return bf16ToFloat(floatToBf16(x)); }

void parity(splash::metal::MetalBackend &backend) {
  const auto inputs = sharedBuffer(backend, kRows * 4 * sizeof(uint32_t));
  const auto table = sharedBuffer(backend, 1024 * 2);
  const auto hidden = sharedBuffer(backend, kRows * 1024 * 2);
  const auto rotations = sharedBuffer(backend, kRows * kD * 2);
  const auto packed = sharedBuffer(backend, kPadded * kPacked * 2);
  const auto cache = sharedBuffer(backend, kPadded * 2 * kK * 2);
  const auto output = sharedBuffer(backend, kRows * kQ * 2);
  auto *positions = static_cast<uint32_t *>(inputs.contents());
  auto *qkv = static_cast<uint16_t *>(packed.contents());
  auto *kv = static_cast<uint16_t *>(cache.contents());
  const auto *out = static_cast<const uint16_t *>(output.contents());
  PaddleTextFrequencies freq;
  for (uint32_t i = 0; i < 64; ++i) freq.inverse[i] = 1.0F / std::pow(500000.0F, float(i) / 64);
  std::mt19937 rng(173);
  std::vector<uint16_t> before(kRows * kPacked);
  for (auto &value : before) value = floatToBf16(float(int(rng() % 257) - 128) / 128);
  std::copy(before.begin(), before.end(), qkv);
  // Padding and unseen rows can belong to an earlier sequence; neither their scores nor values may contribute.
  std::fill_n(kv, kPadded * 2 * kK, uint16_t{0x7FC0}); // BF16 quiet NaN
  for (uint32_t t = 0; t < kRows; ++t) {
    positions[4 * t] = 0;
    positions[4 * t + 1] = 1 + t / 16;
    positions[4 * t + 2] = 2048 + 7 * (t / 4);
    positions[4 * t + 3] = 99000 + 100 * (t % 4);
  }
  splash::metal::CommandGraph graph;
  graph.add("paddle_text_embed", {inputs, table, hidden, rotations}, freq, {kRows, 1, 1});
  uint32_t first = 0;
  for (const uint32_t count : {1U, 62U, 34U, 1U}) {
    const auto block = packed.from(first * kPacked * 2);
    graph.add("paddle_text_rope", {block, rotations.from(first * kD * 2), cache}, first, {18, count, 1}, {64, 1, 1});
    graph.add("paddle_text_attention", {block, cache, output.from(first * kQ * 2)}, PaddleTextAttention{first, count},
              {count, count == 1 ? 16u : 2u, 1});
    first += count;
  }
  (void)backend.submitCommandAsync(graph.command()).wait();

  for (uint32_t t = 0; t < kRows; ++t) {
    const auto *source = before.data() + t * kPacked;
    const auto *row = kv + t * 2 * kK;
    require(std::equal(source + kQ + kK, source + kPacked, row + kK), "values were rotated or misplaced");
    for (uint32_t h = 0; h < 18; ++h) {
      const auto *rotated = h < 16 ? qkv + t * kPacked + h * kD : row + (h - 16) * kD;
      for (uint32_t i = 0; i < 64; ++i) {
        const uint32_t axis = i < 16 ? 1 : i < 40 ? 2 : 3;
        const float angle = float(positions[t * 4 + axis]) * freq.inverse[i];
        const float c = rounded(std::cos(angle)), s = rounded(std::sin(angle));
        const float x = bf16ToFloat(source[h * kD + i]), y = bf16ToFloat(source[h * kD + i + 64]);
        const float a = rounded(rounded(x * c) - rounded(y * s)), b = rounded(rounded(y * c) + rounded(x * s));
        require(std::abs(bf16ToFloat(rotated[i]) - a) <= 0.009F &&
                    std::abs(bf16ToFloat(rotated[i + 64]) - b) <= 0.009F,
                "wrong NeoX pair or multimodal position");
      }
    }
    for (uint32_t h = 0; h < 16; ++h) {
      // Isolate attention error from the last bit of the trigonometric functions.
      const auto *query = qkv + t * kPacked + h * kD;
      std::array<double, kD> sum{};
      double denominator = 0;
      for (uint32_t j = 0; j <= t; ++j) {
        const auto *key = kv + j * 2 * kK + (h / 8) * kD;
        double score = 0;
        for (uint32_t i = 0; i < kD; ++i) score += double(bf16ToFloat(query[i])) * bf16ToFloat(key[i]);
        const double weight = std::exp(score / std::sqrt(double(kD)));
        denominator += weight;
        for (uint32_t i = 0; i < kD; ++i) sum[i] += weight * bf16ToFloat(key[kK + i]);
      }
      for (uint32_t i = 0; i < kD; ++i) {
        const float actual = bf16ToFloat(out[t * kQ + h * kD + i]);
        // Both the unnormalized weights in the prefill tile and the output round to BF16; |v| <= 1.
        require(std::abs(actual - sum[i] / denominator) < 0.008, "incorrect causal GQA output");
      }
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    try {
      require(argc == 2, "usage: paddle-text METALLIB");
      splash::metal::MetalBackend backend(argv[1]);
      parity(backend);
      std::cout << "paddle_text_metal_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "paddle_text_metal_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
