#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "ops/Edge0.hpp"
#include "ops/MoE.hpp"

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

  ops::MoeBuffers b{};
  b.skipShared = skipShared;
  auto &s = b.scratch;
  b.input = buffer(rows * hidden * 2);
  s.selectedExperts = buffer(rows * routes * 4);
  s.routingWeights = buffer(rows * routes * 4);
  s.routeRows = buffer(rows * routes * 4);
  s.groupedInput = buffer(ops::edge0GroupedBytes(rows, latent));
  s.expertIntermediate = buffer(ops::edge0IntermediateBytes(rows));
  s.expertOutput = buffer(rows * routes * hidden * 2);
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
  const auto plan = ops::MoE::plan({.hiddenSize = hidden, .experts = experts, .expertsPerToken = top,
                                    .expertIntermediateSize = ff, .router = ops::MoeRouter::Softmax,
                                    .sharedSlices = 1, .sharedGate = true, .edge0Latent = latent}, rows, {});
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
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: edge0-metal METALLIB");
    metal::MetalBackend backend(argv[1]);
    check(backend, 1280, false, ops::kEdge0ChunkRows + 1, true);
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
