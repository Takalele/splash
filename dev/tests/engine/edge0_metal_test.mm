#include "GgufFormatReference.hpp"
#include "MoeStep.hpp"
#include "TestBuffers.hpp"
#include "ops/Edge0.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

using namespace splash;
using test::require;
namespace ref = gguf_reference;
using Row = std::vector<double>;

// Two nonzero native blocks per row: one that walks across the matrix and one at the end. This
// tests the full strides and reductions while keeping the independent fp64 reference small.
struct Matrix {
  uint32_t width, block;
  std::vector<float> values;

  uint32_t column(uint32_t row, uint32_t part) const {
    return part ? width - block : row % (width / block - 1) * block;
  }

  Row apply(const Row &x) const {
    Row y(values.size() / (2 * block));
    for (uint32_t r = 0; r < y.size(); ++r)
      for (uint32_t part = 0; part < 2; ++part) {
        const uint32_t start = column(r, part);
        for (uint32_t c = 0; c < block; ++c) y[r] += x[start + c] * values[(2 * r + part) * block + c];
      }
    return y;
  }
};

Matrix matrix(uint8_t *&dst, ref::Fmt format, uint32_t rows, uint32_t width, std::mt19937 &rng) {
  const bool nv = format == ref::NVFP464;
  const uint32_t block = kQuantFormats[format].block_elements;
  const uint32_t bytes = nv ? ref::kBlockNvfp4Bytes : kQuantFormats[format].block_bytes;
  const uint32_t stride = width / block * bytes;
  Matrix m{width, block, {}};
  std::vector<uint8_t> data;
  if (nv) {
    data = ref::blockNvfp4Rows(ref::makeFloatNative(format, rows, 2 * block, rng, [] { return 1.0f; }), format);
    for (size_t i = 0; i < data.size(); i += 5 * bytes) {
      data[i] = 0x7f;
      data[i + 1] = 5; // a subnormal UE4M3 scale
    }
    m.values = ref::blockNvfp4Values(data);
  } else {
    const float d = format == ref::Q3K ? 0x1p-10f : 0x1p-9f;
    data = ref::makeNative(format, rows, 2 * block, rng, [&] { return ref::f2h((rng() & 1) ? d : -d); });
    m.values.resize(2 * rows * block);
    uint8_t lo[64], hi[8];
    for (uint32_t i = 0; i < 2 * rows; ++i)
      for (uint32_t j = 0; j < block; j += 32)
        ref::groupPack(format, data.data() + i * bytes, j / 32, m.values.data() + i * block + j, lo, hi);
  }
  std::memset(dst, 0, rows * stride);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t part = 0; part < 2; ++part)
      std::memcpy(dst + r * stride + m.column(r, part) / block * bytes, data.data() + (2 * r + part) * bytes, bytes);
  dst += rows * stride;
  return m;
}

struct Expert {
  Matrix gate, up, down;
  std::array<float, 4> scales{1, 1, 1, 0};

  Row apply(const Row &x) const {
    Row g = gate.apply(x), u = up.apply(x);
    for (uint32_t j = 0; j < g.size(); ++j) {
      double v = g[j] * scales[0];
      g[j] = v / (1 + std::exp(-v)) * u[j] * scales[1];
    }
    Row y = down.apply(g);
    for (double &v : y) v *= scales[2];
    return y;
  }
};

// Use the original packed buffer as staging. The host reads the GPU's tiles and gives each distinct
// expert a permuted slot, while the first D projection runs on the GPU.
struct PackedStream final : ops::MoeExpertStream {
  const ops::BlockMoeWeights &block;
  metal::MetalBuffer staging, jobs, sources, grid;
  MoeExpertLoadParams load{};

  PackedStream(metal::MetalBackend &backend, const ops::BlockMoeWeights &block, const metal::MetalBuffer &staging,
               uint32_t bytes)
      : block(block), staging(staging), jobs(test::sharedBuffer(backend, block.slots * sizeof(uint32_t))),
        sources(test::sharedBuffer(backend, block.slots * 3 * sizeof(uint64_t))),
        grid(test::sharedBuffer(backend, 3 * sizeof(uint32_t))) {
    load.source_planes = 1;
    load.raw_bytes = bytes;
  }

  bool whole() const override { return block.slots >= EDGE0_EXPERTS; }

  void addLoad(metal::CommandGraph &graph, std::span<const ops::MoeLoadPart> parts, uint32_t,
               std::span<const std::function<void()>> beside) const override {
    const auto &s = parts.front().buffers->scratch;
    graph.host([this, &s] {
      auto *table = static_cast<uint32_t *>(block.loadSlotTable.contents());
      std::fill_n(table, EDGE0_EXPERTS, MOE_SLOT_ABSENT);
      auto *slots = static_cast<uint32_t *>(jobs.contents());
      auto *offsets = static_cast<uint64_t *>(sources.contents());
      const auto *tiles = static_cast<const MoeTileDescriptor *>(s.tileDescriptors.contents());
      uint32_t count = static_cast<const MoeTileCount *>(s.tileCount.contents())->tiles, n = 0;
      require(count <= s.tileDescriptors.sizeBytes() / sizeof(*tiles), "invalid Edge0 tile count");
      for (uint32_t t = 0; t < count; ++t) {
        uint32_t id = tiles[t].expert;
        if (id >= EDGE0_EXPERTS || table[id] != MOE_SLOT_ABSENT) continue;
        require(n < block.slots, "Edge0 loaded a padded route");
        slots[n] = table[id] = (3 * n + 1) % block.slots;
        offsets[3 * n++] = uint64_t{id} * load.raw_bytes;
      }
      require(n == block.slots, "Edge0 did not load every selected expert");
      const uint32_t groups[] = {ops::MoE::expertLoadGroups(load), n, 1};
      std::memcpy(grid.contents(), groups, sizeof(groups));
    }, {}, metal::HostStepGpu::Idle, {}, beside.front(), {block.loadSlotTable, jobs, sources, grid});
    ops::MoE::addExpertLoad(graph, staging, block.chunks, jobs, sources, load, block.slots, {grid, 0});
  }
};

void checkStream(metal::MetalBackend &backend, ops::MoeBuffers &b, ops::BlockMoeWeights &block,
                 const ops::MoePlan &plan, uint32_t bytes, std::span<const uint32_t> ids) {
  const uint32_t rows = plan.rows();
  const auto buffer = [&](size_t n) { return test::sharedBuffer(backend, n); };
  // Positive first coordinates select the populated experts; a padded row selects only absent ones.
  uint32_t live = rows;
  if (rows < 8) {
    b.lanes = rows > 2 ? 2 : 1;
    b.laneRows = buffer(b.lanes * sizeof(SplashLaneRows));
    auto *lanes = static_cast<SplashLaneRows *>(b.laneRows.contents());
    lanes[0] = {0, b.lanes == 1 ? rows : 1};
    if (b.lanes == 2) {
      --live;
      lanes[1] = {1, live - 1};
    }
  }
  for (uint32_t t = 0; t < rows; ++t)
    static_cast<uint16_t *>(b.input.contents())[t * EDGE0_HIDDEN] = test::floatToBf16(t < live ? 1.f : -1.f);
  auto router = buffer(EDGE0_EXPERTS * EDGE0_HIDDEN * sizeof(float));
  std::memset(router.contents(), 0, router.sizeBytes());
  for (uint32_t id : ids) static_cast<float *>(router.contents())[id * EDGE0_HIDDEN] = 1.f;
  block.router = ops::QuantizedSegment::floats(EDGE0_EXPERTS, EDGE0_HIDDEN, router);
  auto scalar = buffer(EDGE0_HIDDEN * sizeof(float));
  std::memset(scalar.contents(), 0, scalar.sizeBytes());
  block.sharedScalarGate = ops::QuantizedSegment::floats(1, EDGE0_HIDDEN, scalar);
  const auto run = [&] {
    b.output = buffer(rows * EDGE0_HIDDEN * sizeof(uint16_t));
    metal::CommandGraph graph;
    test::addMoeStep(graph, b, block, plan);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    return b.output;
  };
  const auto expected = run();
  const auto staging = block.edge0->experts;
  auto packed = std::make_shared<ops::Edge0Weights>(*block.edge0);
  packed->experts = {};
  block.edge0 = std::move(packed);
  block.slots = EDGE0_TOP_K;
  block.chunks = ops::ExpertChunks::raw({buffer(3 * bytes), buffer(4 * bytes), buffer(3 * bytes)}, 3, 4,
                                        block.slots, bytes);
  block.slotTable = buffer(EDGE0_EXPERTS * sizeof(uint32_t));
  block.loadSlotTable = buffer(EDGE0_EXPERTS * sizeof(uint32_t));
  std::fill_n(static_cast<uint32_t *>(block.slotTable.contents()), EDGE0_EXPERTS, MOE_SLOT_ABSENT);
  const PackedStream stream(backend, block, staging, bytes);
  block.stream = &stream;
  std::memset(b.scratch.expertOutput.contents(), 0xff, b.scratch.expertOutput.sizeBytes());
  auto actual = run();
  require(std::memcmp(expected.contents(), actual.contents(), expected.sizeBytes()) == 0,
          "permuted streamed Edge0 output differs from direct records");
  const auto *order = static_cast<const uint32_t *>(b.scratch.routeRows.contents());
  for (uint32_t r = live * EDGE0_ROUTES; r < rows * EDGE0_ROUTES; ++r)
    require(order[r] == ~0u, "Edge0 included a verified step's padded route");
  // A store retaining all of this step's experts needs no load; its slots are still not expert ids.
  block.stream = nullptr;
  std::swap(block.slotTable, block.loadSlotTable);
  actual = run();
  require(std::memcmp(expected.contents(), actual.contents(), expected.sizeBytes()) == 0,
          "retained Edge0 slots differ from direct records");
}

void check(metal::MetalBackend &backend, uint32_t latent, bool nv, uint32_t rows, bool skipShared = false) {
  constexpr uint32_t hidden = 2560, ff = 640, experts = 512, groups = 8, top = 10, routes = 11;
  constexpr uint32_t ids[top] = {511, 305, 8, 92, 0, 17, 44, 153, 222, 403};
  std::mt19937 rng(35591);
  const auto buffer = [&](size_t bytes) { return test::sharedBuffer(backend, bytes); };
  const uint32_t projection = groups * hidden * latent / 32 * 34;
  const uint32_t blob = nv ? 3 * ff * latent / 64 * 36 + 16 : 2 * ff * (latent / 256 * 110) + latent * (ff / 32 * 18);
  ops::Edge0Weights w{buffer(projection), buffer(projection), buffer(experts * sizeof(uint32_t)), buffer(experts * blob),
                      nv ? metal::MetalBuffer{} : buffer(latent * sizeof(float)), latent, nv};
  auto *dbytes = static_cast<uint8_t *>(w.d.contents()), *ubytes = static_cast<uint8_t *>(w.u.contents());
  auto *labels = static_cast<uint32_t *>(w.labels.contents());
  auto *inverse = nv ? nullptr : static_cast<float *>(w.inverse.contents());
  if (!nv)
    for (uint32_t i = 0; i < latent; ++i) inverse[i] = 0.5f + float(i % 17) / 16;
  Matrix d[groups], u[groups];
  for (uint32_t g = 0; g < groups; ++g) {
    d[g] = matrix(dbytes, ref::Q80, latent, hidden, rng);
    u[g] = matrix(ubytes, ref::Q80, hidden, latent, rng);
  }
  Expert expert[top];
  for (uint32_t i = 0; i < top; ++i) {
    labels[ids[i]] = (3 * (i % (rows == 1 ? 5 : groups)) + 7) % groups;
    uint8_t *dst = static_cast<uint8_t *>(w.experts.contents()) + ids[i] * blob;
    Expert &a = expert[i];
    a.gate = matrix(dst, nv ? ref::NVFP464 : ref::Q3K, ff, latent, rng);
    a.up = matrix(dst, nv ? ref::NVFP464 : ref::Q3K, ff, latent, rng);
    a.down = matrix(dst, nv ? ref::NVFP464 : ref::IQ4NL, latent, ff, rng);
    if (nv) {
      a.scales = {0.001f + 0.0001f * i, 0.00175f, 0.00125f, 0};
      std::memcpy(dst, a.scales.data(), sizeof(a.scales));
    }
  }

  const auto plan = ops::MoE::plan({.hiddenSize = hidden, .experts = experts, .expertsPerToken = top,
                                    .expertIntermediateSize = ff, .router = ops::MoeRouter::Softmax,
                                    .sharedSlices = 1, .sharedGate = true, .edge0Latent = latent}, rows, {});
  ops::MoeBuffers b{};
  b.skipShared = skipShared;
  b.lanes = rows >= 8 ? 1 : 0; // the original per-route path for verification, or a short prompt
  if (b.lanes) {
    b.laneRows = buffer(sizeof(SplashLaneRows));
    *static_cast<SplashLaneRows *>(b.laneRows.contents()) = {0, rows};
  }
  auto &s = b.scratch;
  b.input = buffer(rows * hidden * 2);
  for (const auto &field : ops::kMoeScratchFields)
    if (uint64_t bytes = plan.workspace().*field.bytes) s.*field.buffer = buffer(bytes);
  auto *input = static_cast<uint16_t *>(b.input.contents());
  auto *selected = static_cast<uint32_t *>(s.selectedExperts.contents());
  auto *weights = static_cast<float *>(s.routingWeights.contents());
  auto *order = static_cast<uint32_t *>(s.routeRows.contents());
  auto *output = static_cast<uint16_t *>(s.expertOutput.contents());
  constexpr uint16_t untouched = 0x7fc0;
  std::fill_n(output, rows * routes * hidden, untouched);
  std::fill_n(order, rows * routes, 0xdeadbeefu);
  std::array<Row, 3> samples;
  for (Row &sample : samples) {
    sample.resize(hidden);
    for (double &v : sample) v = (int(rng() % 193) - 96) / 128.0;
  }
  for (uint32_t t = 0; t < rows; ++t) {
    for (uint32_t j = 0; j < hidden; ++j) input[t * hidden + j] = test::floatToBf16(samples[t % samples.size()][j]);
    for (uint32_t k = 0; k < routes; ++k) {
      selected[t * routes + k] = k == top ? experts : ids[(k + t) % top];
      weights[t * routes + k] = (k + 1) / 55.0f;
    }
  }
  ops::BlockMoeWeights block;
  block.edge0 = std::make_shared<ops::Edge0Weights>(w);
  const auto plane = [&](ops::QuantizedSegment &segment, uint32_t n, uint32_t k) {
    std::vector<uint8_t> native(n * k / 32 * 34);
    uint8_t *dst = native.data();
    Matrix m = matrix(dst, ref::Q80, n, k, rng);
    const auto packed = ref::repack(ref::Q80, native, n, k, nullptr);
    const auto upload = [&](const std::vector<uint8_t> &data) {
      auto storage = buffer(data.size());
      std::memcpy(storage.contents(), data.data(), data.size());
      return storage;
    };
    segment = ops::QuantizedSegment::planes(ref::Q80, n, k, upload(packed.w0), {}, upload(packed.meta));
    return m;
  };
  const Matrix gate = plane(block.gate.shared, ff, hidden), up = plane(block.up.shared, ff, hidden),
               down = plane(block.down.shared, hidden, ff);
  metal::CommandGraph graph;
  ops::MoE::addExpertOutputs(graph, b, block, plan);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  for (uint32_t r = 0; r < rows * routes; ++r) {
    require(order[r] == (skipShared && r % routes == top ? ~0u : r), "Edge0 routed an ANE-owned shared slice twice");
    require(weights[r] == (r % routes + 1) / 55.0f, "Edge0 changed a routing weight");
    if (r % routes != top) continue;
    if (skipShared) {
      require(std::all_of(output + r * hidden, output + (r + 1) * hidden, [](uint16_t v) { return v == untouched; }),
              "GPU computed the ANE-owned shared expert");
      continue;
    }
    const auto bf = [](double x) { return test::bf16ToFloat(test::floatToBf16(float(x))); };
    const Row &x = samples[(r / routes) % samples.size()];
    Row g = gate.apply(x), u = up.apply(x);
    for (uint32_t j = 0; j < ff; ++j) g[j] = bf(bf(g[j]) / (1.0 + std::exp(-double(bf(g[j])))) * bf(u[j]));
    const Row expected = down.apply(g);
    for (uint32_t j = 0; j < hidden; ++j)
      require(std::abs(test::bf16ToFloat(output[r * hidden + j]) - expected[j]) <= test::ulpBf16(expected[j]) + 3e-5,
              "Edge0 shared expert disagrees with native Q8_0 rows");
  }
  for (uint32_t sample = 0; sample < rows && sample < samples.size(); ++sample) {
    for (uint32_t i = 0; i < top; ++i) {
      uint32_t group = labels[ids[i]];
      Row projected = d[group].apply(samples[sample]);
      if (!nv)
        for (uint32_t j = 0; j < latent; ++j) projected[j] *= inverse[j];
      Row expected = u[group].apply(expert[i].apply(projected));
      for (uint32_t t = sample; t < rows; t += samples.size()) {
        uint32_t route = t * routes + (i + top - t % top) % top;
        for (uint32_t j = 0; j < hidden; ++j) {
          double got = test::bf16ToFloat(output[route * hidden + j]);
          double limit = 0.51 * test::ulpBf16(expected[j]) + 3e-5;
          if (!(std::abs(got - expected[j]) <= limit))
            throw std::runtime_error(std::string(nv ? "NVFP4" : "Q3_K") + " latent " + std::to_string(latent) +
                                     " route " + std::to_string(route) + " column " + std::to_string(j) + ": got " +
                                     std::to_string(got) + ", expected " + std::to_string(expected[j]));
        }
      }
    }
  }
  if (rows < 8) return checkStream(backend, b, block, plan, blob, ids);

  // Compare identical random routes through the original GPU chain and the pooled prefill, including the
  // actual combine. Exercise an empty token, repeated expert IDs, a single busy group and sparse tails.
  std::vector<float> originalWeights(rows * routes);
  const bool dense = rows == ops::kEdge0ChunkRows;
  for (uint32_t t = 0; t < rows; ++t) {
    for (uint32_t k = 0; k < top; ++k) {
      uint32_t r = t * routes + k;
      if (!dense) selected[r] = ids[t == 1 ? 0 : (t == 2 ? k % 2 : rng() % top)];
      bool zero = !dense && (!t || (t > 2 && rng() % 5 == 0));
      if (zero) selected[r] = ~0u;
      originalWeights[r] = zero ? 0.0f : float(1 + rng() % 255) / 1280;
    }
    originalWeights[t * routes + top] = float(1 + rng() % 127) / 128;
  }
  std::copy(originalWeights.begin(), originalWeights.end(), weights);
  const auto run = [&] {
    std::fill_n(output, rows * routes * hidden, untouched);
    std::fill_n(order, rows * routes, 0xdeadbeefu);
    metal::CommandGraph g;
    ops::MoE::addExpertOutputs(g, b, block, plan);
    ops::MoE::addCombine(g, b, block, plan);
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
  };
  b.output = buffer(rows * hidden * 2);
  if (!skipShared) b.residual = b.input;
  run();
  const auto baseline = b.output;
  const auto *old = static_cast<const uint16_t *>(baseline.contents());
  // Allow the two final bf16 roundings and one rounding per U product on each path. The shared and
  // residual terms are unchanged. The small absolute margin covers fp32 reduction reassociation.
  std::vector<double> error(rows * hidden);
  for (uint32_t i = 0; i < rows * hidden; ++i) {
    error[i] = 6e-5 + 0.51 * test::ulpBf16(test::bf16ToFloat(old[i]));
    for (uint32_t k = 0; k < top; ++k) {
      const uint32_t r = i / hidden * routes + k;
      if (weights[r])
        error[i] += 0.51 * weights[r] * test::ulpBf16(test::bf16ToFloat(output[r * hidden + i % hidden]));
    }
  }
  b.lanes = 0;
  b.output = buffer(rows * hidden * 2);
  run();
  const auto *pooled = static_cast<const uint16_t *>(b.output.contents());
  require(std::equal(originalWeights.begin(), originalWeights.end(), weights), "Edge0 overwrote the router weights");
  for (uint32_t t = 0; t < rows; ++t) {
    uint32_t first = t * routes;
    uint32_t active = skipShared ? 0u : (1u << top);
    for (uint32_t k = 0; k < top; ++k)
      if (weights[first + k]) active |= 1u << labels[selected[first + k]];
    for (uint32_t k = 0; k < routes; ++k) {
      uint32_t r = first + k;
      require(order[r] == ((active >> k) & 1 ? r : ~0u), "Edge0 included the wrong U groups or shared route");
      if (order[r] == ~0u)
        require(std::all_of(output + r * hidden, output + (r + 1) * hidden, [](uint16_t v) { return v == untouched; }),
                "Edge0 wrote a skipped group or ANE-owned shared expert");
    }
    for (uint32_t j = 0; j < hidden; ++j) {
      uint32_t i = t * hidden + j;
      double expected = test::bf16ToFloat(old[i]), got = test::bf16ToFloat(pooled[i]);
      double limit = error[i] + 0.51 * test::ulpBf16(got);
      for (uint32_t g = 0; g < groups; ++g)
        if (active & (1u << g)) limit += 0.51 * test::ulpBf16(test::bf16ToFloat(output[(first + g) * hidden + j]));
      if (!(std::abs(got - expected) <= limit))
        throw std::runtime_error(std::string(nv ? "NVFP4" : "Q3_K") + " pooled latent " + std::to_string(latent) +
                                 " token " + std::to_string(t) + " column " + std::to_string(j) + ": got " +
                                 std::to_string(got) + ", original " + std::to_string(expected));
    }
  }
  checkStream(backend, b, block, plan, blob, ids);
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: edge0-metal METALLIB");
    metal::MetalBackend backend(argv[1]);
    check(backend, 1280, false, ops::kEdge0ChunkRows + 1, true);
    check(backend, 1280, true, ops::kEdge0ChunkRows - 1);
    check(backend, 1792, false, ops::kEdge0ChunkRows);
    check(backend, 1792, true, ops::kEdge0ChunkRows + 3, true);
    check(backend, 1280, false, 8);
    check(backend, 1280, false, 4);
    check(backend, 1280, true, 1);
    check(backend, 1792, false, 5);
    check(backend, 1792, true, 3, true);
    std::cout << "edge0-metal: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
