#include "Bfloat16.hpp"
#include "TestBuffers.hpp"
#include "ane/Constants.hpp"
#include "ane/Handoff.hpp"
#include "ops/AneEdge0.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace splash;
using test::require;
using Buffer = metal::MetalBuffer;
constexpr uint32_t kRows = ops::AneEdge0::kRows, kChunk = EDGE0_CHUNK_ROWS, kHidden = EDGE0_HIDDEN;
constexpr uint32_t kFirst = 7, kGroups = EDGE0_GROUPS, kRoutes = EDGE0_ROUTES;
constexpr uint16_t kPoison = 0x7fc0;

// Keep the signed Q8_0 scales distinct within rows. Include all-zero weight rows and zero activations.
void matrix(const Buffer &buffer, uint32_t width, std::mt19937 &rng) {
  auto *data = static_cast<uint8_t *>(buffer.contents());
  for (uint32_t i = 0; i < buffer.sizeBytes() / 34; ++i, data += 34) {
    float scale = (1 + rng() % 16) * (1 + i / (width / 32) % 4) * 0x1p-18f;
    if (i < width / 32) scale = 0;
    *reinterpret_cast<_Float16 *>(data) = _Float16((rng() & 1) ? scale : -scale);
    for (uint32_t j = 0; j < 32; ++j) data[j + 2] = uint8_t(rng());
  }
}

struct Error {
  double squared = 0, reference = 0;
  void add(double got, double expected) {
    squared += (got - expected) * (got - expected);
    reference += expected * expected;
  }
  double relative() const { return std::sqrt(squared / reference); }
};

void check(metal::MetalBackend &backend, uint32_t latent, bool nvfp4) {
  using namespace std::chrono_literals;
  const auto buffer = [&](uint64_t bytes) { return test::sharedBuffer(backend, bytes); };
  const auto before = backend.memoryStats().allocatedBytes;
  ops::AneEdge0 projector(backend, latent, {120s, {}});
  require(projector.allocatedBytes() == backend.memoryStats().allocatedBytes - before, "ANE Edge0 accounting mismatch");
  require(projector.allocatedBytes() <= ops::AneEdge0::plannedBytes(latent), "ANE Edge0 allocation exceeds plan");
  ane::Handoff handoff(backend, 2s);
  std::mt19937 rng(20261229);
  std::normal_distribution<float> gaussian;
  const uint32_t bytes = ops::edge0ProjectionBytes(latent);
  ops::Edge0Weights w{buffer(bytes), buffer(bytes), buffer(EDGE0_EXPERTS * 4), {}, {}, latent, nvfp4};
  matrix(w.d, kHidden, rng);
  matrix(w.u, latent, rng);
  if (!nvfp4) {
    w.inverse = buffer(latent * sizeof(float));
    for (float &v : std::span(static_cast<float *>(w.inverse.contents()), latent)) v = 0.25f + (rng() % 32) * 0.125f;
  }
  auto input = buffer((kFirst + kRows) * kHidden * sizeof(uint16_t));
  auto *values = static_cast<uint16_t *>(input.contents());
  for (auto &v : std::span(values, input.sizeBytes() / 2)) v = roundBfloat16(gaussian(rng));
  std::fill_n(values + kFirst * kHidden, kHidden, 0);
  const uint32_t elements = (kFirst + kRows) * kRoutes * kHidden;
  auto u = buffer(elements * 2), expectedU = buffer(elements * 2);
  for (const auto &out : {u, expectedU}) std::fill_n(static_cast<uint16_t *>(out.contents()), elements, kPoison);
  const uint32_t dBytes = kGroups * latent * sizeof(float) * kChunk;
  auto d = buffer(kRows / kChunk * dBytes), expectedD = buffer(d.sizeBytes());
  std::array<Buffer, kRows / kChunk> chunks, down;
  metal::CommandGraph graph;
  for (uint32_t c = 0; c < chunks.size(); ++c) {
    chunks[c] = buffer(sizeof(Edge0Chunk));
    auto &chunk = *static_cast<Edge0Chunk *>(chunks[c].contents());
    chunk = {};
    for (uint32_t g = 0; g < kGroups; ++g)
      for (uint32_t t = 0; t < kChunk; ++t) {
        if ((g + t + c) % 5 == 0) continue;
        uint32_t rank = (t + 3 * g) % EDGE0_TOP_K;
        chunk.groups[g][chunk.counts[g]++] = {t, 1u << rank};
      }
    down[c] = buffer(ops::edge0GroupedBytes(kChunk, latent));
    for (float &v : std::span(static_cast<float *>(down[c].contents()), down[c].sizeBytes() / 4)) v = gaussian(rng);
    const Edge0Params p{.first_row = kFirst + c * kChunk, .latent = latent, .nvfp4 = nvfp4};
    constexpr uint32_t columns = EDGE0_SIMDGROUPS * 32 / 4;
    constexpr metal::DispatchSize threads{EDGE0_SIMDGROUPS * 32, 1, 1};
    graph.add("edge0_d_4", {input, w.d, chunks[c], nvfp4 ? w.labels : w.inverse, expectedD.from(c * dBytes)}, p,
              {latent / columns, kChunk / EDGE0_TILE_ROWS, kGroups}, threads);
    graph.add("edge0_u_4", {down[c], w.u, chunks[c], expectedU}, p,
              {kHidden / columns, kChunk / EDGE0_TILE_ROWS, kGroups}, threads);
  }
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  const auto run = [&](ane::Program &program, const ane::Program::Binding &dBinding,
                       const ane::Program::Binding &uBinding, const Buffer &scales) {
    metal::CommandGraph jobs;
    const auto evaluate = [&](const ane::Program::Binding &binding) {
      const auto ready = handoff.next(), done = handoff.next();
      jobs.signal(handoff.event(), ready);
      jobs.wait(handoff.event(), done);
      handoff.queue(ready, done, [&](const auto &event, uint64_t wait, uint64_t signal, auto report) {
        program.enqueue(binding, event, wait, signal, std::move(report));
      });
    };
    projector.packD(jobs, w, input, kFirst, bool(scales));
    evaluate(dBinding);
    for (uint32_t c = 0; c < chunks.size(); ++c) {
      projector.scatterD(jobs, w, d.from(c * dBytes), c, scales);
      projector.packU(jobs, chunks[c], down[c], c);
    }
    if (!scales) projector.packUWeights(jobs, w);
    evaluate(uBinding);
    projector.scatterU(jobs, u, kFirst, scales);
    static_cast<void>(backend.submitCommandAsync(jobs.command()).wait());
    require(handoff.finish().has_value() && projector.finite(), "ANE Edge0 evaluation failed");
    Error dError, uError;
    const auto *actualD = static_cast<float *>(d.contents()), *referenceD = static_cast<float *>(expectedD.contents());
    for (uint32_t t = 0; t < kRows; ++t)
      for (uint32_t g = 0; g < kGroups; ++g) {
        // The grouped Metal reference computes only routed D rows; both ANE variants compute every row.
        if (!scales && (g + t % kChunk + t / kChunk) % 5 == 0) continue;
        for (uint32_t j = 0; j < latent; ++j) {
          uint32_t i = (t * kGroups + g) * latent + j;
          dError.add(actualD[i], referenceD[i]);
        }
      }
    auto *got = static_cast<uint16_t *>(u.contents()), *expected = static_cast<uint16_t *>(expectedU.contents());
    for (uint32_t i = 0; i < elements; ++i) {
      if (expected[i] == kPoison) {
        if (got[i] != kPoison) throw std::runtime_error("ANE Edge0 wrote a masked or shared route");
      } else uError.add(widenBfloat16(got[i]), widenBfloat16(expected[i]));
    }
    std::cout << "ANE Edge0 " << latent << (scales ? " prepared vs dynamic" : " dynamic vs Metal")
              << " relative RMS D=" << dError.relative() << " U=" << uError.relative() << '\n';
    if (scales)
      require(dError.relative() < 0.01 && uError.relative() < 0.01, "prepared ANE Edge0 differs from dynamic");
    else
      require(dError.relative() < 0.03 && uError.relative() < 0.03, "ANE Edge0 differs from grouped Q8 Metal");
  };
  run(projector.program(), projector.binding(false), projector.binding(true), {});
  std::swap(d, expectedD);
  std::swap(u, expectedU);
  std::fill_n(static_cast<uint16_t *>(u.contents()), elements, kPoison);
  std::fill_n(static_cast<float *>(d.contents()), d.sizeBytes() / 4, std::numeric_limits<float>::quiet_NaN());
  std::vector<float> scales;
  std::string mil = "program(1.3)\n{\n";
  ane::Constants constants;
  constants.reserve(2 * kGroups * kHidden * latent + 3 * ane::kConstantOffset);
  projector.appendPrepared(mil, constants, backend, w, scales);
  ane::Program prepared(mil + "}\n", constants.bytes(), {120s, {}});
  auto sidecar = buffer(scales.size() * sizeof(float));
  std::ranges::copy(scales, static_cast<float *>(sidecar.contents()));
  // Another layer can overwrite both the dynamic weight surface and its scales before the prepared jobs.
  std::fill_n(static_cast<uint8_t *>(w.u.contents()), bytes, 0);
  metal::CommandGraph overwrite;
  projector.packUWeights(overwrite, w);
  static_cast<void>(backend.submitCommandAsync(overwrite.command()).wait());
  w.d = w.u = {};
  run(prepared, projector.bindPrepared(prepared, false), projector.bindPrepared(prepared, true), sidecar);

  metal::CommandGraph invalid;
  auto &chunk = *static_cast<Edge0Chunk *>(chunks[0].contents());
  const auto row = chunk.groups[0][0];
  static_cast<float *>(down[0].contents())[(row.token * EDGE0_TOP_K + std::countr_zero(row.mask)) * latent] =
      std::numeric_limits<float>::infinity();
  projector.packU(invalid, chunks[0], down[0], 0);
  static_cast<void>(backend.submitCommandAsync(invalid.command()).wait());
  require(!projector.finite() && projector.finite(), "ANE Edge0 did not report and clear a non-finite pooled input");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: ane-edge0 METALLIB");
    metal::MetalBackend backend(argv[1]);
    check(backend, 1280, false);
    check(backend, 1792, true);
    std::cout << "ane-edge0: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
