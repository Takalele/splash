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

void checkAttention(const uint16_t *queries, const uint16_t *kv, uint32_t position, const uint16_t *output) {
  for (uint32_t h = 0; h < 16; ++h) {
    const auto *query = queries + h * kD;
    std::array<double, kD> sum{};
    double denominator = 0;
    for (uint32_t j = 0; j <= position; ++j) {
      const auto *key = kv + j * 2 * kK + (h / 8) * kD;
      double score = 0;
      for (uint32_t i = 0; i < kD; ++i) score += double(bf16ToFloat(query[i])) * bf16ToFloat(key[i]);
      const double weight = std::exp(score / std::sqrt(double(kD)));
      denominator += weight;
      for (uint32_t i = 0; i < kD; ++i) sum[i] += weight * bf16ToFloat(key[kK + i]);
    }
    for (uint32_t i = 0; i < kD; ++i) {
      const float actual = bf16ToFloat(output[h * kD + i]);
      require(std::abs(actual - sum[i] / denominator) < 0.008, "incorrect causal GQA output");
    }
  }
}

void parity(splash::metal::MetalBackend &backend) {
  const auto inputs = sharedBuffer(backend, kRows * 4 * sizeof(uint32_t));
  const auto table = sharedBuffer(backend, 1024 * 2);
  const auto hidden = sharedBuffer(backend, kRows * 1024 * 2);
  const auto rotations = sharedBuffer(backend, kRows * kD * 2);
  const auto packed = sharedBuffer(backend, kPadded * kPacked * 2);
  const auto cache = sharedBuffer(backend, 2 * kPadded * 2 * kK * 2);
  const auto output = sharedBuffer(backend, kRows * kQ * 2);
  auto *positions = static_cast<uint32_t *>(inputs.contents());
  auto *qkv = static_cast<uint16_t *>(packed.contents());
  auto *kv = static_cast<uint16_t *>(cache.contents()) + kPadded * 2 * kK;
  const auto *out = static_cast<const uint16_t *>(output.contents());
  PaddleTextFrequencies freq;
  for (uint32_t i = 0; i < 64; ++i) freq.inverse[i] = 1.0F / std::pow(500000.0F, float(i) / 64);
  std::mt19937 rng(173);
  std::vector<uint16_t> before(kRows * kPacked);
  for (auto &value : before) value = floatToBf16(float(int(rng() % 257) - 128) / 128);
  std::copy(before.begin(), before.end(), qkv);
  // Padding and unseen rows can belong to an earlier sequence; neither their scores nor values may contribute.
  std::fill_n(static_cast<uint16_t *>(cache.contents()), 2 * kPadded * 2 * kK, uint16_t{0x7FC0}); // BF16 quiet NaN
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
    const PaddleTextAttention layout{count, {{kPadded, first}}};
    graph.add("paddle_text_rope", {block, rotations.from(first * kD * 2), cache}, layout, {18, count, 1}, {64, 1, 1});
    graph.add("paddle_text_attention", {block, cache, output.from(first * kQ * 2)}, layout,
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
    // Isolate attention error from the last bit of the trigonometric functions.
    checkAttention(qkv + t * kPacked, kv, t, out + t * kQ);
  }
}

void mixedLanes(splash::metal::MetalBackend &backend) {
  constexpr uint32_t lanes = 8, context = 5, stride = 2 * kK;
  const auto rotations = sharedBuffer(backend, lanes * kD * 2);
  const auto packed = sharedBuffer(backend, lanes * kPacked * 2);
  const auto cache = sharedBuffer(backend, lanes * context * stride * 2);
  const auto output = sharedBuffer(backend, lanes * kQ * 2);
  auto *cs = static_cast<uint16_t *>(rotations.contents());
  auto *qkv = static_cast<uint16_t *>(packed.contents());
  auto *kv = static_cast<uint16_t *>(cache.contents());
  const auto *out = static_cast<const uint16_t *>(output.contents());
  for (uint32_t i = 0; i < lanes * kD; ++i) cs[i] = floatToBf16(i % 2 ? 0.0F : 1.0F);
  std::mt19937 rng(213);
  const auto sample = [&] { return floatToBf16(float(int(rng() % 257) - 128) / 128); };
  std::vector<uint16_t> expected(lanes * context * stride);
  std::generate(expected.begin(), expected.end(), sample);
  std::copy(expected.begin(), expected.end(), kv);
  // Reuse lane 7 at position zero after filling its last slot. Its old suffix must no longer contribute.
  for (uint32_t count : {8u, 3u}) {
    PaddleTextAttention layout{1, {}};
    std::generate_n(qkv, count * kPacked, sample);
    for (uint32_t r = 0; r < count; ++r) {
      const uint32_t lane = (7 + 3 * r) % lanes, position = count == lanes ? (4 + r) % context : r;
      layout.cache[r] = {lane * context, position};
      std::copy_n(qkv + r * kPacked + kQ, stride, expected.data() + (lane * context + position) * stride);
    }
    splash::metal::CommandGraph graph;
    graph.add("paddle_text_rope", {packed, rotations, cache}, layout, {18, count, 1}, {64, 1, 1});
    graph.add("paddle_text_attention", {packed, cache, output}, layout, {count, 16, 1});
    (void)backend.submitCommandAsync(graph.command()).wait();
    require(std::equal(expected.begin(), expected.end(), kv), "batched decode wrote the wrong KV slots");
    for (uint32_t r = 0; r < count; ++r) {
      const auto [base, position] = layout.cache[r];
      checkAttention(qkv + r * kPacked, kv + base * stride, position, out + r * kQ);
    }
  }
}

void projections(splash::metal::MetalBackend &backend) {
  constexpr uint32_t rows = 8, width = 1024, outputs = 64;
  const auto inputs = sharedBuffer(backend, rows * width * 2);
  const auto weights = sharedBuffer(backend, outputs * width * 2);
  auto *x = static_cast<uint16_t *>(inputs.contents());
  auto *w = static_cast<uint16_t *>(weights.contents());
  std::mt19937 rng(67);
  const auto sample = [&] { return floatToBf16(float(int(rng() % 2049) - 1024) / 1024); };
  std::generate_n(x, rows * width, sample);
  std::generate_n(w, outputs * width, sample);
  const auto gate = sharedBuffer(backend, rows * outputs * 2), logits = sharedBuffer(backend, rows * outputs * 4);
  auto *g = static_cast<uint16_t *>(gate.contents());
  auto *y = static_cast<float *>(logits.contents());
  std::array<uint16_t, rows * outputs> singleGate;
  std::array<float, rows * outputs> singleLogits;
  for (uint32_t count = 1; count <= rows; ++count) {
    // Missing row writes must not reuse correct results from the preceding pass.
    std::fill_n(g, rows * outputs, uint16_t{0x7FC0});
    std::fill_n(y, rows * outputs, INFINITY);
    splash::metal::CommandGraph graph;
    // The first pass computes each row alone, the remaining passes take progressively wider batches.
    for (uint32_t first = 0; first < (count == 1 ? rows : 1); ++first) {
      const auto input = inputs.from(first * width * 2), output = gate.from(first * outputs * 2);
      const PaddleTextProjection p{width, outputs, count};
      graph.add("paddle_text_vector", {input, weights, output}, p, {outputs / 8, 1, 1});
      graph.add("paddle_text_up", {input, weights, output}, p, {outputs / 8, 1, 1});
      graph.add("paddle_text_logits", {input, weights, logits.from(first * outputs * 4)}, p, {outputs / 8, 1, 1});
    }
    (void)backend.submitCommandAsync(graph.command()).wait();
    if (count != 1) {
      require(std::equal(g, g + count * outputs, singleGate.begin()), "batching changed the gated projection");
      require(std::equal(y, y + count * outputs, singleLogits.begin()), "batching changed the FP32 logits");
      continue;
    }
    std::copy_n(g, singleGate.size(), singleGate.begin());
    std::copy_n(y, singleLogits.size(), singleLogits.begin());
    for (uint32_t i = 0; i < rows * outputs; ++i) {
      double dot = 0;
      for (uint32_t k = 0; k < width; ++k)
        dot += double(bf16ToFloat(x[(i / outputs) * width + k])) * bf16ToFloat(w[(i % outputs) * width + k]);
      require(std::abs(y[i] - dot) < 0.0001, "incorrect FP32 logit");
      const float a = rounded(y[i]), gated = a * y[i] / (1.0F + std::exp(-a));
      require(std::abs(bf16ToFloat(g[i]) - gated) <= splash::test::ulpBf16(gated), "incorrect gated projection");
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
      mixedLanes(backend);
      projections(backend);
      std::cout << "paddle_text_metal_test: PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "paddle_text_metal_test: FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
