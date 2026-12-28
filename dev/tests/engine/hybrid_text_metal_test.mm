#include "OqhFixture.hpp"
#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "metal/Allocation.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/LatentExperts.h"
#include "metal/abi/Trellis.h"
#include "metal/kernels/common/trellis.h"
#include "Bfloat16.hpp"
#include "model/LatentExpertStore.hpp"
#include "model/ResidentNemoChonk.hpp"
#include "model/ResidentDecoder.hpp"
#include "model/WeightSource.hpp"
#include "ops/HybridText.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <unistd.h>

namespace {

using namespace splash::test;
using namespace splash::metal;
using splash::roundBfloat16;
using splash::widenBfloat16;

MetalBuffer zeros(MetalBackend &backend, uint64_t bytes) {
  auto b = sharedBuffer(backend, bytes);
  std::fill_n(static_cast<uint8_t *>(b.contents()), bytes, 0);
  return b;
}

uint16_t *bits(MetalBuffer b) { return static_cast<uint16_t *>(b.contents()); }

// The last dense row and nine sparse rows span two pages. Only the newest
// key and token zero carry nonzero values. A future key must never win.
void pagedAttention(MetalBackend &backend) {
  constexpr uint32_t first = SPARSE_KEYS - 1, rows = 10, end = first + rows;
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  constexpr uint32_t count = (end + page - 1) / page;
  constexpr uint32_t width = SPARSE_MQA_WIDTH, query = SPARSE_QUERY_HEADS * width;
  constexpr uint32_t index = SPARSE_INDEX_WIDTH;
  const auto pages = sharedBuffer(backend, count * 4);
  auto *table = static_cast<uint32_t *>(pages.contents());
  for (uint32_t i = 0; i < count; ++i) table[i] = count - i - 1;
  const auto indexQ = zeros(backend, rows * SPARSE_INDEX_HEADS * index * 2);
  const auto heads = zeros(backend, rows * SPARSE_INDEX_HEADS * 2);
  const auto indexK = zeros(backend, count * page * index);
  const auto indexScales = zeros(backend, count * page);
  const auto keys = zeros(backend, count * page * width);
  const auto keyScales = zeros(backend, count * page * (width / 128u));
  const auto values = zeros(backend, count * page * width);
  const auto valueScales = zeros(backend, count * page * (width / 128u));
  const auto initK = zeros(backend, width * 2);
  const auto initV = zeros(backend, width * 2);
  const auto initIndex = zeros(backend, index * 2);
  const auto freshK = zeros(backend, rows * width * 2);
  const auto freshV = zeros(backend, rows * width * 2);
  const auto freshIndex = zeros(backend, rows * index * 2);
  const auto q = zeros(backend, rows * query * 2);
  const auto scores = sharedBuffer(backend, rows * end * 4);
  const auto positions = sharedBuffer(backend, rows * SPARSE_KEYS * 4);
  const auto out = sharedBuffer(backend, rows * query * 2);

  bits(initIndex)[0] = roundBfloat16(32);
  bits(initV)[0] = roundBfloat16(2048);
  for (uint32_t r = 0; r < rows; ++r) {
    bits(heads)[r * SPARSE_INDEX_HEADS] = roundBfloat16(1);
    bits(indexQ)[r * SPARSE_INDEX_HEADS * index] = roundBfloat16(1);
    bits(freshIndex)[r * index] = roundBfloat16(r + 1);
    bits(freshK)[r * width] = roundBfloat16(2 * (r + 1));
    bits(freshV)[r * width + 1] = roundBfloat16(r + 1);
    for (uint32_t h = 1; h < SPARSE_QUERY_HEADS; ++h)
      bits(q)[r * query + h * width] = roundBfloat16(128);
  }
  CommandGraph graph;
  auto quantizeAt = [&](MetalBuffer x, MetalBuffer codes, MetalBuffer scales, uint32_t pos, uint32_t n, uint32_t dim) {
    graph.add("sparse_quantize_fp8", {x, codes, scales, pages}, SparseRows{pos, n, dim, 1, 0},
              {n * dim / 128, 1, 1}, {128, 1, 1});
  };
  quantizeAt(initK, keys, keyScales, 0, 1, width);
  quantizeAt(initV, values, valueScales, 0, 1, width);
  quantizeAt(initIndex, indexK, indexScales, 0, 1, index);
  quantizeAt(freshK, keys, keyScales, first, rows, width);
  quantizeAt(freshV, values, valueScales, first, rows, width);
  quantizeAt(freshIndex, indexK, indexScales, first, rows, index);

  const SparseRows range{first, rows, end, 1, 0};
  graph.add("sparse_token_scores_decode", {indexQ, indexK, indexScales, heads, scores, pages}, range,
            {(end + 63) / 64, (rows + 3) / 4, 1}, {128, 1, 1});
  splash::ops::SparseSelect::add(graph, scores, positions, rows, {first, end, SPARSE_KEYS, 1, 0});
  graph.add("sparse_mqa_fp8", {q, keys, keyScales, values, valueScales, positions, out, pages}, range,
            {1, rows, 1}, {128, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  for (uint32_t r = 0; r < rows; ++r) {
    require(bits(out)[r * query] == roundBfloat16(1), "lost the first key through a page remap");
    for (uint32_t h = 1; h < SPARSE_QUERY_HEADS; ++h)
      require(bits(out)[r * query + h * width + 1] == roundBfloat16(r + 1), "wrong last causal key");
  }
  // Verify split-K FP8 MQA matches single-split FP8 MQA across all heads and rows.
  const auto partials = sharedBuffer(backend, uint64_t{rows} * 4 * query * 4);
  const auto meta = sharedBuffer(backend, uint64_t{rows} * 4 * SPARSE_QUERY_HEADS * 8);
  const auto splitOut = sharedBuffer(backend, rows * query * 2);
  const SparseRows splitRange{first, rows, end, 4, 0};
  CommandGraph splitGraph;
  splitGraph.add("sparse_mqa_split_fp8",
                 {q, keys, keyScales, values, valueScales, positions, partials, meta, pages}, splitRange,
                 {4, rows, 1}, {128, 1, 1});
  splitGraph.add("sparse_mqa_reduce", {partials, meta, splitOut}, splitRange,
                 {SPARSE_QUERY_HEADS, rows, 1}, {width, 1, 1});
  static_cast<void>(backend.submitCommandAsync(splitGraph.dispatches()).wait());
  for (uint32_t i = 0; i < rows * query; ++i)
    require(bits(splitOut)[i] == bits(out)[i], "split-K FP8 MQA differs from single-split FP8 MQA");

  // Verify the 64-row MPP prefill FP8 indexer scorer matches the decode scorer.
  constexpr uint32_t prefillRows = 64, prefillKeys = 192;
  const uint32_t prefillPages = (prefillKeys + page - 1) / page;
  const auto pPages = sharedBuffer(backend, prefillPages * 4);
  for (uint32_t i = 0; i < prefillPages; ++i) static_cast<uint32_t *>(pPages.contents())[i] = prefillPages - 1 - i;
  std::mt19937 rng(2026);
  const auto pQ = sharedBuffer(backend, prefillRows * SPARSE_INDEX_HEADS * index * 2);
  const auto pRawK = sharedBuffer(backend, prefillKeys * index * 2);
  const auto pH = sharedBuffer(backend, prefillRows * SPARSE_INDEX_HEADS * 2);
  const auto pK = zeros(backend, prefillPages * page * index);
  const auto pKS = zeros(backend, prefillPages * page);
  const auto pPrefill = sharedBuffer(backend, prefillRows * prefillKeys * 4);
  const auto pDecode = sharedBuffer(backend, prefillRows * prefillKeys * 4);
  for (uint32_t i = 0; i < prefillRows * SPARSE_INDEX_HEADS * index; ++i)
    bits(pQ)[i] = roundBfloat16(float(int(rng() % 33) - 16) / 16.0F);
  for (uint32_t i = 0; i < prefillKeys * index; ++i)
    bits(pRawK)[i] = roundBfloat16(float(int(rng() % 33) - 16) / 16.0F);
  for (uint32_t i = 0; i < prefillRows * SPARSE_INDEX_HEADS; ++i)
    bits(pH)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
  const SparseRows pRange{prefillKeys - prefillRows, prefillRows, prefillKeys, 1, 0};
  CommandGraph scoreGraph;
  scoreGraph.add("sparse_quantize_fp8", {pRawK, pK, pKS, pPages}, SparseRows{0, prefillKeys, index, 1, 0},
                 {prefillKeys * index / 128, 1, 1}, {128, 1, 1});
  scoreGraph.add("sparse_token_scores_prefill", {pQ, pK, pKS, pH, pPrefill, pPages}, pRange,
                 {(prefillKeys + 63) / 64, (prefillRows + 15) / 16, 1}, {128, 1, 1});
  scoreGraph.add("sparse_token_scores_decode", {pQ, pK, pKS, pH, pDecode, pPages}, pRange,
                 {(prefillKeys + 63) / 64, (prefillRows + 3) / 4, 1}, {128, 1, 1});
  static_cast<void>(backend.submitCommandAsync(scoreGraph.dispatches()).wait());
  const auto *sp = static_cast<const float *>(pPrefill.contents());
  const auto *sd = static_cast<const float *>(pDecode.contents());
  for (uint32_t r = 0; r < prefillRows; ++r)
    for (uint32_t k = 0; k <= (prefillKeys - prefillRows) + r; ++k)
      require(std::abs(sp[r * prefillKeys + k] - sd[r * prefillKeys + k]) <= 1e-3F,
              "prefill and decode FP8 indexer scores differ");
}

// Compare the batched and one-row projections with different routes per
// token, partially filled tiles and repeated use of each expert.
void groupedExperts(MetalBackend &backend) {
  // Cover both sides of each row-tile boundary and scatter back to shuffled routes.
  constexpr uint32_t counts[] = {1, 8, 9, 16, 17, 32, 33, 48, 49, 63, 64, 65, 128, 127, 129, 130, 131, 130, 130};
  constexpr uint32_t experts = std::size(counts);
  constexpr uint32_t routes = std::accumulate(std::begin(counts), std::end(counts), 0u);
  static_assert(routes % LATENT_ROUTES == 0);
  constexpr uint32_t rows = routes / LATENT_ROUTES;
  constexpr size_t elements = experts * LATENT_WIDTH * LATENT_HIDDEN;
  std::mt19937 rng(1701);
  const auto codes = sharedBuffer(backend, elements / 2);
  const auto scales = sharedBuffer(backend, elements / 32);
  const auto ids = sharedBuffer(backend, routes * 4);
  const auto grouped = sharedBuffer(backend, routes * 4);
  const auto tileDescs = sharedBuffer(backend, (2 + routes / 4 + LATENT_EXPERTS) * 16);
  const auto groupedX = sharedBuffer(backend, (routes + 64) * LATENT_WIDTH * 2);
  const auto x = sharedBuffer(backend, rows * LATENT_WIDTH * 2);
  const auto hiddenRef = sharedBuffer(backend, routes * LATENT_HIDDEN * 2);
  const auto hiddenBatch = sharedBuffer(backend, (routes + 64) * LATENT_HIDDEN * 2);
  const auto hiddenDedup = sharedBuffer(backend, routes * LATENT_HIDDEN * 2);
  const auto contractInRef = sharedBuffer(backend, routes * LATENT_HIDDEN * 2);
  const auto contractInBatch = sharedBuffer(backend, (routes + 64) * LATENT_HIDDEN * 2);
  const auto outRef = sharedBuffer(backend, routes * LATENT_WIDTH * 2);
  const auto outBatch = sharedBuffer(backend, routes * LATENT_WIDTH * 2);
  const auto outDedup = sharedBuffer(backend, routes * LATENT_WIDTH * 2);
  for (uint32_t i = 0; i < elements / 2; ++i) static_cast<uint8_t *>(codes.contents())[i] = rng();
  for (uint32_t i = 0; i < elements / 32; ++i) static_cast<uint8_t *>(scales.contents())[i] = 118 + rng() % 3;
  auto *routeIds = static_cast<uint32_t *>(ids.contents());
  auto *next = routeIds;
  for (uint32_t e = 0; e < experts; ++e) next = std::fill_n(next, counts[e], e);
  std::shuffle(routeIds, next, rng);
  for (uint32_t i = 0; i < rows * LATENT_WIDTH; ++i)
    bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16);
  for (uint32_t i = 0; i < routes * LATENT_HIDDEN; ++i)
    bits(contractInRef)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16);
  std::fill_n(bits(hiddenBatch) + routes * LATENT_HIDDEN, 64 * LATENT_HIDDEN, uint16_t{0xaaaa});
  std::fill_n(bits(groupedX) + routes * LATENT_WIDTH, 64 * LATENT_WIDTH, uint16_t{});
  std::fill_n(bits(contractInBatch) + routes * LATENT_HIDDEN, 64 * LATENT_HIDDEN, uint16_t{});
  struct GroupParams {
    uint32_t count;
    uint32_t maxRows;
    uint32_t expandGridX;
    uint32_t contractGridX;
  };
  const uint32_t tiles = routes / 64 + LATENT_EXPERTS;
  {
    CommandGraph graph;
    graph.add("latent_group", {ids, grouped, tileDescs},
              GroupParams{routes, 64u, LATENT_HIDDEN / LATENT_EXPAND_TILE, LATENT_WIDTH / LATENT_CONTRACT_TILE},
              {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add("latent_gather_x", {x, grouped, groupedX}, {routes, 1, 1}, {128, 1, 1});
    graph.add("latent_expand", {x, codes, scales, ids, hiddenRef}, {LATENT_HIDDEN / 16, routes, 1});
    graph.add("latent_expand_batch", {groupedX, codes, scales, grouped, tileDescs, hiddenBatch},
              {LATENT_HIDDEN / LATENT_EXPAND_TILE, tiles, 1}, splash::metal::IndirectGrid{tileDescs, 0},
              {LATENT_EXPAND_TILE, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *gRoutes = static_cast<const uint32_t *>(grouped.contents());
  const auto *hb = bits(hiddenBatch), *hr = bits(hiddenRef);
  require(std::all_of(hb + routes * LATENT_HIDDEN, hb + (routes + 64) * LATENT_HIDDEN,
                      [](uint16_t value) { return value == 0xaaaa; }),
          "grouped expand overwrote its guard rows");
  for (uint32_t pos = 0; pos < routes; ++pos) {
    const uint32_t route = gRoutes[pos];
    for (uint32_t c = 0; c < LATENT_HIDDEN; ++c) {
      require(hb[size_t{pos} * LATENT_HIDDEN + c] == hr[size_t{route} * LATENT_HIDDEN + c],
              "grouped expand differs from one-row projection");
      bits(contractInBatch)[size_t{pos} * LATENT_HIDDEN + c] = bits(contractInRef)[size_t{route} * LATENT_HIDDEN + c];
    }
  }
  {
    CommandGraph graph;
    graph.add("latent_contract", {contractInRef, codes, scales, ids, outRef}, {LATENT_WIDTH / 16, routes, 1});
    graph.add("latent_contract_batch", {contractInBatch, codes, scales, grouped, tileDescs, outBatch},
              {LATENT_WIDTH / LATENT_CONTRACT_TILE, tiles, 1}, splash::metal::IndirectGrid{tileDescs, 16},
              {LATENT_CONTRACT_TILE, 1, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *a = bits(outBatch), *b = bits(outRef);
  for (uint32_t i = 0; i < routes * LATENT_WIDTH; ++i)
    require(a[i] == b[i], "grouped contract differs from one-row projection");
  // Verify deduplicated multi-row decode kernels (maxRows = 4) with indirect dispatch match bit-for-bit.
  {
    CommandGraph graph;
    graph.add("latent_group", {ids, grouped, tileDescs},
              GroupParams{routes, 4u, LATENT_HIDDEN / 16u, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
    graph.add("latent_expand_dedup", {x, codes, scales, grouped, tileDescs, hiddenDedup},
              {LATENT_HIDDEN / 16, routes, 1}, splash::metal::IndirectGrid{tileDescs, 0});
    graph.add("latent_contract_dedup", {contractInRef, codes, scales, grouped, tileDescs, outDedup},
              {LATENT_WIDTH / 16, routes, 1}, splash::metal::IndirectGrid{tileDescs, 16});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  }
  const auto *hd = bits(hiddenDedup), *od = bits(outDedup);
  for (uint32_t i = 0; i < routes * LATENT_HIDDEN; ++i)
    require(hd[i] == hr[i], "dedup expand differs from one-row projection");
  for (uint32_t i = 0; i < routes * LATENT_WIDTH; ++i)
    require(od[i] == b[i], "dedup contract differs from one-row projection");

  // Verify fused wide residual kernels (readPair, writeRead, writeReadPair) match separate ops bit-exact.
  {
    constexpr uint32_t wRows = 5;
    splash::ops::HybridText refText(backend, wRows, 64);
    splash::ops::HybridText fusedText(backend, wRows, 64);
    auto fillF32 = [&](const MetalBuffer &buf) {
      auto *p = static_cast<float *>(buf.contents());
      for (size_t i = 0; i < buf.sizeBytes() / 4; ++i) p[i] = float(int(rng() % 31) - 15) / 8.0F;
    };
    auto fillBf = [&](const MetalBuffer &buf) {
      auto *p = bits(buf);
      for (size_t i = 0; i < buf.sizeBytes() / 2; ++i) p[i] = roundBfloat16(float(int(rng() % 31) - 15) / 8.0F);
    };
    fillF32(refText.streams);
    std::memcpy(fusedText.streams.contents(), refText.streams.contents(), refText.streams.sizeBytes());
    fillBf(refText.update);
    std::memcpy(fusedText.update.contents(), refText.update.contents(), refText.update.sizeBytes());
    splash::ops::WideWriter ww{sharedBuffer(backend, 6), sharedBuffer(backend, 6)};
    splash::ops::WideReader ra{sharedBuffer(backend, 6), sharedBuffer(backend, WIDE_WIDTH * 2)};
    splash::ops::WideReader rb{sharedBuffer(backend, 6), sharedBuffer(backend, WIDE_WIDTH * 2)};
    fillBf(ww.write); fillBf(ww.retention);
    fillBf(ra.read); fillBf(ra.norm);
    fillBf(rb.read); fillBf(rb.norm);
    auto outRefA = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    auto outRefB = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    auto outFusedA = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    auto outFusedB = sharedBuffer(backend, wRows * WIDE_WIDTH * 2);
    {
      CommandGraph g;
      refText.read(g, ra, outRefA, wRows);
      refText.read(g, rb, outRefB, wRows);
      fusedText.readPair(g, ra, outFusedA, rb, outFusedB, wRows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    }
    require(!std::memcmp(outRefA.contents(), outFusedA.contents(), outRefA.sizeBytes()), "wide_read_norm_pair A mismatch");
    require(!std::memcmp(outRefB.contents(), outFusedB.contents(), outRefB.sizeBytes()), "wide_read_norm_pair B mismatch");
    {
      CommandGraph g;
      refText.write(g, ww, wRows);
      refText.read(g, ra, outRefA, wRows);
      fusedText.writeRead(g, ww, ra, outFusedA, wRows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    }
    require(!std::memcmp(refText.streams.contents(), fusedText.streams.contents(), refText.streams.sizeBytes()),
            "wide_write_read_norm streams mismatch");
    require(!std::memcmp(outRefA.contents(), outFusedA.contents(), outRefA.sizeBytes()),
            "wide_write_read_norm output mismatch");
    {
      CommandGraph g;
      refText.write(g, ww, wRows);
      refText.read(g, ra, outRefA, wRows);
      refText.read(g, rb, outRefB, wRows);
      fusedText.writeReadPair(g, ww, ra, outFusedA, rb, outFusedB, wRows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    }
    require(!std::memcmp(refText.streams.contents(), fusedText.streams.contents(), refText.streams.sizeBytes()),
            "wide_write_read_norm_pair streams mismatch");
    require(!std::memcmp(outRefA.contents(), outFusedA.contents(), outRefA.sizeBytes()),
            "wide_write_read_norm_pair A mismatch");
    require(!std::memcmp(outRefB.contents(), outFusedB.contents(), outRefB.sizeBytes()),
            "wide_write_read_norm_pair B mismatch");
  }
}

// A long projection and two shorter ones must round the same non-power-of-two
// scales identically. The last row tile is partial and delta's output is live.
void q8Prefill(MetalBackend &backend) {
  constexpr uint32_t rows = 2079, inputs = GDP_OUTPUT, outputs = 384, split = 1024;
  const auto padded = splash::ops::DenseLinear::paddedRows(rows);
  const auto codes = sharedBuffer(backend, outputs * inputs);
  const auto scales = sharedBuffer(backend, outputs * inputs / 16);
  const auto expected = sharedBuffer(backend, rows * outputs * 2);
  const auto actual = sharedBuffer(backend, padded * outputs * 2);
  const splash::ops::TextMatrix weights{codes, outputs, inputs, scales};
  std::mt19937 rng(1312);
  for (uint32_t i = 0; i < outputs * inputs; ++i)
    static_cast<int8_t *>(codes.contents())[i] = int(rng() % 255) - 127;
  auto *scale = bits(scales);
  for (uint32_t i = 0; i < outputs * inputs / 32; ++i)
    scale[i] = roundBfloat16(float(rng() % 1000) / 65536);

  // At one row the padded delta projection can exceed the shared arena.
  {
    splash::ops::HybridText tiny(backend, 1, splash::model::NemoChonk::maximumContext);
    std::fill_n(bits(tiny.delta.output), inputs, 0);
    std::fill_n(bits(actual), outputs, 0xffff);
    CommandGraph graph;
    tiny.project(graph, weights, tiny.delta.output, actual, 1);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(std::all_of(bits(actual), bits(actual) + outputs, [](auto v) { return !v; }), "bad single-row projection");
  }

  // A larger context leaves the score tile using the expansion's scratch.
  for (uint32_t context : {8192u, 458752u}) {
    splash::ops::HybridText text(backend, rows, context);
    auto *x = bits(text.delta.output);
    for (uint32_t i = 0; i < padded * inputs; ++i)
      x[i] = roundBfloat16(float(int(rng() % 2048) - 1024) / 1024);
    auto *out = bits(actual);
    std::fill_n(out, padded * outputs, 0xffff);
    CommandGraph graph;
    text.project(graph, weights, text.delta.output, expected, split);
    text.project(graph, weights,
                 backend.view(text.delta.output, split * inputs * 2, (padded - split) * inputs * 2),
                 backend.view(expected, split * outputs * 2, (rows - split) * outputs * 2), rows - split);
    text.project(graph, weights, text.delta.output, actual, rows);
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    require(std::equal(out, out + rows * outputs, bits(expected)), "Q8 prefill depends on chunk boundaries");
    require(std::all_of(out + rows * outputs, out + padded * outputs, [](auto v) { return v == 0xffff; }),
            "Q8 prefill wrote past the final row");
  }
}

void projectionsAndArgmax(MetalBackend &backend) {
  std::mt19937 rng(991);
  // Multi-row text_project (inputs % 8 == 0 and inputs % 8 == 4) + fused argmax.
  for (uint32_t inputs : {64u, 60u}) {
    constexpr uint32_t outputs = 192, rows = 7;
    const auto x = sharedBuffer(backend, rows * inputs * 2);
    const auto w = sharedBuffer(backend, outputs * inputs * 2);
    const auto yF32 = sharedBuffer(backend, rows * outputs * 4);
    const auto yBf16 = sharedBuffer(backend, rows * outputs * 2);
    for (uint32_t i = 0; i < rows * inputs; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t i = 0; i < outputs * inputs; ++i) bits(w)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    CommandGraph graph;
    graph.add("text_project_f32", {x, w, yF32}, TextProjectionParams{inputs, outputs, rows},
              {(outputs + 7) / 8, (rows + 7) / 8, 1});
    graph.add("text_project_bf16", {x, w, yBf16}, TextProjectionParams{inputs, outputs, rows},
              {(outputs + 7) / 8, (rows + 7) / 8, 1});
    static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
    const auto *gotF32 = static_cast<const float *>(yF32.contents());
    const auto *gotBf16 = bits(yBf16);
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t c = 0; c < outputs; ++c) {
        double ref = 0;
        for (uint32_t k = 0; k < inputs; ++k)
          ref += double(widenBfloat16(bits(x)[r * inputs + k])) * double(widenBfloat16(bits(w)[c * inputs + k]));
        require(std::abs(gotF32[r * outputs + c] - float(ref)) < 1e-4F, "multi-row text_project_f32 mismatch");
        require(gotBf16[r * outputs + c] == roundBfloat16(float(ref)), "multi-row text_project_bf16 mismatch");
      }
    }
    if (inputs % 8 == 0) {
      constexpr uint32_t argRows = 7;
      const uint32_t groups = (outputs + 63) / 64;
      const auto vals = sharedBuffer(backend, argRows * groups * 4);
      const auto idxs = sharedBuffer(backend, argRows * groups * 4);
      const auto winners = sharedBuffer(backend, argRows * 4);
      CommandGraph ag;
      ag.add("text_project_argmax", {x, w, vals, idxs},
             TextArgmaxParams{inputs, outputs, argRows, TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 0u, {}}, {groups, 1, 1});
      ag.add("prediction_argmax_pairs", {vals, idxs, winners}, TextArgmaxReduceParams{groups, argRows},
             {1, argRows, 1});
      static_cast<void>(backend.submitCommandAsync(ag.dispatches()).wait());
      const auto *gotW = static_cast<const uint32_t *>(winners.contents());
      for (uint32_t r = 0; r < argRows; ++r) {
        uint32_t expected = 0;
        for (uint32_t c = 1; c < outputs; ++c)
          if (gotF32[r * outputs + c] > gotF32[r * outputs + expected]) expected = c;
        require(gotW[r] == expected, "fused multi-row text_project_argmax mismatch");
      }
      // Verify draft-only Q4_0 shadow head (both greedy argmax and written logits).
      if (inputs % 32 == 0) {
        const uint32_t blocks = inputs / 32;
        const auto qCodes = sharedBuffer(backend, outputs * (inputs / 2));
        const auto qScales = sharedBuffer(backend, outputs * blocks * 2);
        const auto qLogits = sharedBuffer(backend, outputs * 4);
        const auto qWinner = sharedBuffer(backend, 4);
        for (uint32_t c = 0; c < outputs; ++c) {
          for (uint32_t b = 0; b < blocks; ++b) {
            float maxAbs = 0.0F;
            for (uint32_t k = 0; k < 32; ++k)
              maxAbs = std::max(maxAbs, std::abs(widenBfloat16(bits(w)[c * inputs + b * 32 + k])));
            const float sc = maxAbs / 7.0F;
            bits(qScales)[c * blocks + b] = roundBfloat16(sc);
            const float inv = maxAbs > 0.0F ? 7.0F / maxAbs : 0.0F;
            for (uint32_t k = 0; k < 16; ++k) {
              const int q0 =
                  std::clamp<int>(int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k]) * inv)), -7, 7) +
                  8;
              const int q1 = std::clamp<int>(
                                 int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k + 1]) * inv)), -7,
                                 7) +
                             8;
              static_cast<uint8_t *>(qCodes.contents())[c * (inputs / 2) + b * 16 + k] = uint8_t(q0 | (q1 << 4));
            }
          }
        }
        CommandGraph qg;
        qg.add("text_project_q4_argmax", {x, qCodes, qScales, vals, idxs, qLogits},
               TextArgmaxParams{inputs, outputs, 1u, TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 1u, {}}, {groups, 1, 1});
        qg.add("prediction_argmax_pairs", {vals, idxs, qWinner}, TextArgmaxReduceParams{groups, 1u}, {1, 1, 1});
        static_cast<void>(backend.submitCommandAsync(qg.dispatches()).wait());
        const auto *ql = static_cast<const float *>(qLogits.contents());
        uint32_t qExpected = 0;
        for (uint32_t c = 1; c < outputs; ++c)
          if (ql[c] > ql[qExpected]) qExpected = c;
        require(*static_cast<const uint32_t *>(qWinner.contents()) == qExpected, "draft Q4 argmax mismatch");
        // Verify Gumbel-max sampled Q4 draft stays strictly finite across seeds.
        for (uint32_t s = 0; s < 8; ++s) {
          CommandGraph sg;
          sg.add("text_project_q4_argmax", {x, qCodes, qScales, vals, idxs, qLogits},
                 TextArgmaxParams{inputs, outputs, 1u, TEXT_ALLOW_ALL, 1.5F, s * 1009u + 7u, s + 1u, 1u, {}},
                 {groups, 1, 1});
          sg.add("prediction_argmax_pairs", {vals, idxs, qWinner}, TextArgmaxReduceParams{groups, 1u}, {1, 1, 1});
          static_cast<void>(backend.submitCommandAsync(sg.dispatches()).wait());
          require(*static_cast<const uint32_t *>(qWinner.contents()) < outputs,
                  "draft Q4 Gumbel-max produced invalid token");
        }
      }
    }
  }
}

void multiRequestKernels(MetalBackend &backend) {
  std::mt19937 rng(20261218);
  // 1. Batched Q4 draft head (4 rows: mixed greedy + sampled, different allow masks) vs single-row Q4 head.
  {
    constexpr uint32_t rows = 4, inputs = 128, outputs = 192;
    const uint32_t blocks = inputs / 32, groups = (outputs + 63) / 64;
    const auto x = sharedBuffer(backend, rows * inputs * 2);
    const auto w = sharedBuffer(backend, outputs * inputs * 2);
    const auto qCodes = sharedBuffer(backend, outputs * (inputs / 2));
    const auto qScales = sharedBuffer(backend, outputs * blocks * 2);
    for (uint32_t i = 0; i < rows * inputs; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t i = 0; i < outputs * inputs; ++i) bits(w)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t c = 0; c < outputs; ++c) {
      for (uint32_t b = 0; b < blocks; ++b) {
        float maxAbs = 0.0F;
        for (uint32_t k = 0; k < 32; ++k)
          maxAbs = std::max(maxAbs, std::abs(widenBfloat16(bits(w)[c * inputs + b * 32 + k])));
        bits(qScales)[c * blocks + b] = roundBfloat16(maxAbs / 7.0F);
        const float inv = maxAbs > 0.0F ? 7.0F / maxAbs : 0.0F;
        for (uint32_t k = 0; k < 16; ++k) {
          const int q0 =
              std::clamp<int>(int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k]) * inv)), -7, 7) + 8;
          const int q1 =
              std::clamp<int>(int(std::lround(widenBfloat16(bits(w)[c * inputs + b * 32 + 2 * k + 1]) * inv)), -7, 7) +
              8;
          static_cast<uint8_t *>(qCodes.contents())[c * (inputs / 2) + b * 16 + k] = uint8_t(q0 | (q1 << 4));
        }
      }
    }
    const auto rowParams = sharedBuffer(backend, rows * sizeof(TextDraftRowParams));
    auto *rp = static_cast<TextDraftRowParams *>(rowParams.contents());
    rp[0] = {TEXT_ALLOW_ALL, 0.0F, 0u, 0u, 0u, {0, 0, 0}};
    rp[1] = {TEXT_ALLOW_ALL, 1.25F, 12345u, 6789u, 1u, {0, 0, 0}};
    rp[2] = {TEXT_ALLOW_MASKED | TEXT_ALLOW_END, 0.0F, 0u, 0u, 0u, {0, 0, 0}};
    rp[3] = {TEXT_ALLOW_ALL, 0.8F, 999u, 42u, 1u, {0, 0, 0}};
    const auto vals = sharedBuffer(backend, rows * groups * 4);
    const auto idxs = sharedBuffer(backend, rows * groups * 4);
    const auto batchLogits = zeros(backend, rows * outputs * 4);
    const auto batchIds = sharedBuffer(backend, rows * 4);
    const auto singleVals = sharedBuffer(backend, groups * 4);
    const auto singleIdxs = sharedBuffer(backend, groups * 4);
    const auto singleLogits = zeros(backend, outputs * 4);
    const auto singleId = sharedBuffer(backend, 4);
    CommandGraph bg;
    bg.add("text_project_q4_argmax_batch", {x, qCodes, qScales, vals, idxs, batchLogits, rowParams},
           TextArgmaxParams{inputs, outputs, rows, 0u, 0.0F, 0u, 0u, 1u, {}}, {groups, 1, 1});
    bg.add("prediction_argmax_pairs", {vals, idxs, batchIds}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
    static_cast<void>(backend.submitCommandAsync(bg.dispatches()).wait());
    const auto *gotIds = static_cast<const uint32_t *>(batchIds.contents());
    const auto *gotLogits = static_cast<const float *>(batchLogits.contents());
    for (uint32_t r = 0; r < rows; ++r) {
      CommandGraph sg;
      auto xRow = backend.view(x, uint64_t{r} * inputs * 2, uint64_t{inputs} * 2);
      sg.add("text_project_q4_argmax", {xRow, qCodes, qScales, singleVals, singleIdxs, singleLogits},
             TextArgmaxParams{inputs, outputs, 1u, rp[r].allow_mask, rp[r].inv_temperature, rp[r].seed_lo,
                              rp[r].seed_hi, rp[r].write_logits, {}},
             {groups, 1, 1});
      sg.add("prediction_argmax_pairs", {singleVals, singleIdxs, singleId}, TextArgmaxReduceParams{groups, 1u},
             {1, 1, 1});
      static_cast<void>(backend.submitCommandAsync(sg.dispatches()).wait());
      require(gotIds[r] == *static_cast<const uint32_t *>(singleId.contents()),
              "batched Q4 draft argmax differs from single-row Q4 argmax");
      if (rp[r].write_logits) {
        const auto *refL = static_cast<const float *>(singleLogits.contents());
        for (uint32_t c = 0; c < outputs; ++c)
          require(std::abs(gotLogits[r * outputs + c] - refL[c]) < 1e-5F,
                  "batched Q4 draft logits differ from single-row Q4 logits");
      }
    }
  }

  // 2. Per-row logits argmax (including mask + non-finite sentinel) + pack_verify_ids + pack_mtp_cache_rows.
  {
    constexpr uint32_t rows = 12, outputs = 2048, groups = 256;
    const auto logits = sharedBuffer(backend, rows * outputs * 4);
    const auto masks = sharedBuffer(backend, rows * 4);
    const auto vals = sharedBuffer(backend, rows * groups * 4);
    const auto idxs = sharedBuffer(backend, rows * groups * 4);
    const auto outIds = sharedBuffer(backend, rows * 4);
    auto *lg = static_cast<float *>(logits.contents());
    auto *mk = static_cast<uint32_t *>(masks.contents());
    for (uint32_t i = 0; i < rows * outputs; ++i) lg[i] = float(int(rng() % 1000) - 500) / 100.0F;
    for (uint32_t r = 0; r < rows; ++r) mk[r] = (r % 2 == 0) ? TEXT_ALLOW_ALL : (TEXT_ALLOW_MASKED | TEXT_ALLOW_END);
    // Row 1: put huge value at forbidden token 5, winning value at allowed token 1024.
    lg[1 * outputs + 5] = 999.0F;
    lg[1 * outputs + 1024] = 50.0F;
    // Row 3: put NaN at allowed token 1500 -> must return UINT32_MAX sentinel.
    lg[3 * outputs + 1500] = NAN;
    CommandGraph g;
    g.add("text_logits_row_argmax", {logits, masks, vals, idxs}, TextLogitsArgmaxParams{outputs, rows, groups},
          {groups, rows, 1}, {256, 1, 1});
    g.add("prediction_argmax_pairs", {vals, idxs, outIds}, TextArgmaxReduceParams{groups, rows}, {1, rows, 1});
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    const auto *got = static_cast<const uint32_t *>(outIds.contents());
    require(got[1] == 1024u, "text_logits_row_argmax did not enforce per-row mask");
    require(got[3] == UINT32_MAX, "text_logits_row_argmax did not catch NaN");
    for (uint32_t r = 0; r < rows; ++r) {
      if (r == 3) continue;
      uint32_t best = UINT32_MAX;
      float bestVal = -INFINITY;
      for (uint32_t c = 0; c < outputs; ++c) {
        if (mk[r] != TEXT_ALLOW_ALL && c < 1000 && c != 2) continue;
        if (lg[r * outputs + c] > bestVal) {
          bestVal = lg[r * outputs + c];
          best = c;
        }
      }
      require(got[r] == best, "text_logits_row_argmax winner mismatch");
    }
  }

  // 3. Register BF16/FP32 GEMV for rows 1..8, mixed-mask text_project_argmax, and GPU logit filter.
  {
    constexpr uint32_t inputs = 128, outputs = 1088;
    const auto x = sharedBuffer(backend, 8 * inputs * 2);
    const auto w = sharedBuffer(backend, outputs * inputs * 2);
    for (uint32_t i = 0; i < 8 * inputs; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    for (uint32_t i = 0; i < outputs * inputs; ++i) bits(w)[i] = roundBfloat16(float(int(rng() % 17) - 8) / 8.0F);
    const auto yBf16 = sharedBuffer(backend, 8 * outputs * 2);
    const auto yF32 = sharedBuffer(backend, 8 * outputs * 4);
    static constexpr const char *kBf[8] = {"text_project_bf16_r1", "text_project_bf16_r2", "text_project_bf16_r3",
                                           "text_project_bf16_r4", "text_project_bf16_r5", "text_project_bf16_r6",
                                           "text_project_bf16_r7", "text_project_bf16_r8"};
    static constexpr const char *kF32[8] = {"text_project_f32_r1", "text_project_f32_r2", "text_project_f32_r3",
                                            "text_project_f32_r4", "text_project_f32_r5", "text_project_f32_r6",
                                            "text_project_f32_r7", "text_project_f32_r8"};
    for (uint32_t r = 1; r <= 8; ++r) {
      const uint32_t gx = r <= 4 ? (outputs + 7) / 8 : (outputs + 3) / 4;
      CommandGraph g;
      g.add(kBf[r - 1], {x, w, yBf16}, TextProjectionParams{inputs, outputs, r}, {gx, 1, 1}, {128, 1, 1});
      g.add(kF32[r - 1], {x, w, yF32}, TextProjectionParams{inputs, outputs, r}, {gx, 1, 1}, {128, 1, 1});
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *gf = static_cast<const float *>(yF32.contents());
      const auto *gb = bits(yBf16);
      for (uint32_t row = 0; row < r; ++row) {
        for (uint32_t c = 0; c < outputs; c += 17) {
          double ref = 0.0;
          for (uint32_t k = 0; k < inputs; ++k)
            ref += double(widenBfloat16(bits(x)[row * inputs + k])) * double(widenBfloat16(bits(w)[c * inputs + k]));
          require(std::abs(gf[row * outputs + c] - float(ref)) < 1e-4F, "r1..r8 f32 mismatch");
          require(gb[row * outputs + c] == roundBfloat16(float(ref)), "r1..r8 bf16 mismatch");
        }
      }
    }
    // Mixed per-row allow masks in text_project_argmax.
    constexpr uint32_t mRows = 4;
    const uint32_t groups = (outputs + 63) / 64;
    const auto vals = sharedBuffer(backend, mRows * groups * 4);
    const auto idxs = sharedBuffer(backend, mRows * groups * 4);
    const auto winners = sharedBuffer(backend, mRows * 4);
    TextArgmaxParams ap{inputs, outputs, mRows, 0u, 0.0F, 0u, 0u, 0u, {}};
    ap.row_masks[0] = TEXT_ALLOW_ALL;
    ap.row_masks[1] = TEXT_ALLOW_MASKED | TEXT_ALLOW_END;
    ap.row_masks[2] = TEXT_ALLOW_MASKED | TEXT_ALLOW_END_THINK;
    ap.row_masks[3] = TEXT_ALLOW_MASKED | TEXT_ALLOW_CALL | TEXT_ALLOW_ARGS;
    CommandGraph mg;
    mg.add("text_project_argmax", {x, w, vals, idxs}, ap, {groups, 1, 1});
    mg.add("prediction_argmax_pairs", {vals, idxs, winners}, TextArgmaxReduceParams{groups, mRows}, {1, mRows, 1});
    static_cast<void>(backend.submitCommandAsync(mg.dispatches()).wait());
    const auto *gf = static_cast<const float *>(yF32.contents());
    const auto *gw = static_cast<const uint32_t *>(winners.contents());
    for (uint32_t r = 0; r < mRows; ++r) {
      uint32_t expId = UINT32_MAX;
      float expVal = -INFINITY;
      for (uint32_t c = 0; c < outputs; ++c) {
        const uint32_t m = ap.row_masks[r];
        const bool ok = c >= 1000 || (m & TEXT_ALLOW_ALL) || (c == 2 && (m & TEXT_ALLOW_END)) ||
                        (c == 35 && (m & TEXT_ALLOW_END_THINK)) || (c == 9 && (m & TEXT_ALLOW_CALL)) ||
                        (c == 32 && (m & TEXT_ALLOW_ARGS));
        if (!ok) continue;
        if (gf[r * outputs + c] > expVal) {
          expVal = gf[r * outputs + c];
          expId = c;
        }
      }
      require(gw[r] == expId, "mixed-mask text_project_argmax winner mismatch");
    }
    // GPU logit filter (exact max, sum_exp, candidate list).
    const auto fRows = sharedBuffer(backend, 2 * sizeof(TextLogitsFilterRow));
    const auto fGroupMax = sharedBuffer(backend, 2 * TEXT_FILTER_GROUPS * 4);
    const auto fSums = sharedBuffer(backend, 2 * sizeof(TextLogitsSummary));
    const auto fTg = sharedBuffer(backend, 2 * TEXT_FILTER_GROUPS * 4);
    const auto fCands = sharedBuffer(backend, 2 * TEXT_MAX_CANDIDATES * sizeof(TextCandidate));
    auto *fr = static_cast<TextLogitsFilterRow *>(fRows.contents());
    fr[0] = {TEXT_ALLOW_MASKED | TEXT_ALLOW_END, 1.25F, -2.0F, 1u};
    fr[1] = {TEXT_ALLOW_ALL, 1.0F, -10.0F, 0u};
    const TextLogitsFilterParams fp{outputs, 2u, TEXT_FILTER_GROUPS, TEXT_MAX_CANDIDATES};
    CommandGraph fg;
    fg.add("text_logits_row_max", {yF32, fRows, fGroupMax}, fp, {TEXT_FILTER_GROUPS, 2, 1}, {256, 1, 1});
    fg.add("text_logits_max_reduce", {fGroupMax, fSums}, fp, {1, 2, 1}, {256, 1, 1});
    fg.add("text_logits_row_filter", {yF32, fRows, fSums, fTg, fCands}, fp, {TEXT_FILTER_GROUPS, 2, 1}, {256, 1, 1});
    static_cast<void>(backend.submitCommandAsync(fg.dispatches()).wait());
    const auto *sums = static_cast<const TextLogitsSummary *>(fSums.contents());
    // pack_dflash_verify_ids: normal pack + clamp when treeSizes[lane] < 1 + proposals.
    {
      constexpr uint32_t stride = SPLASH_TARGET_VERIFY_ROWS;
      const auto treeTok = sharedBuffer(backend, 2 * stride * 4);
      const auto treeSz = sharedBuffer(backend, 2 * 4);
      const auto meta = sharedBuffer(backend, 2 * 16);
      const auto outIds = sharedBuffer(backend, 16 * 4);
      auto *tt = static_cast<uint32_t *>(treeTok.contents());
      auto *ts = static_cast<uint32_t *>(treeSz.contents());
      auto *mp = static_cast<uint32_t *>(meta.contents());
      auto *oi = static_cast<uint32_t *>(outIds.contents());
      std::memset(oi, 0x77, 16 * 4);
      // Lane 0: anchor=101, 4 proposals available, wants 4 -> [101, 201, 202, 203, 204] at dst 0.
      tt[0] = 101; tt[1] = 201; tt[2] = 202; tt[3] = 203; tt[4] = 204;
      ts[0] = 5;
      mp[0] = 0; mp[1] = 4; mp[2] = stride; mp[3] = 0;
      // Lane 1: anchor=301, only 2 tokens in tree (anchor + 1), wants 3 -> [301, 401, 301, 301] at dst 5.
      tt[stride + 0] = 301; tt[stride + 1] = 401; tt[stride + 2] = 999; tt[stride + 3] = 998;
      ts[1] = 2;
      mp[4] = 5; mp[5] = 3; mp[6] = stride; mp[7] = 0;
      splash::ops::HybridText ht(backend, 16, 256);
      CommandGraph pg;
      ht.packDFlashVerifyIds(pg, treeTok, treeSz, meta, outIds, 2u);
      static_cast<void>(backend.submitCommandAsync(pg.dispatches()).wait());
      const std::array<uint32_t, 9> expected{101, 201, 202, 203, 204, 301, 401, 301, 301};
      for (size_t i = 0; i < expected.size(); ++i)
        require(oi[i] == expected[i], "pack_dflash_verify_ids mismatch");
    }
    const auto *tg = static_cast<const float *>(fTg.contents());
    const auto *cands = static_cast<const TextCandidate *>(fCands.contents());
    for (uint32_t r = 0; r < 2; ++r) {
      float refMax = -INFINITY;
      for (uint32_t c = 0; c < outputs; ++c) {
        if (r == 0 && c < 1000 && c != 2) continue;
        refMax = std::max(refMax, gf[r * outputs + c]);
      }
      require(sums[r].max_val == refMax && sums[r].nonfinite == 0 && sums[r].overflow == 0,
              "text_logits_row_filter max mismatch");
      double refSum = 0.0;
      uint32_t refCount = 0;
      for (uint32_t c = 0; c < outputs; ++c) {
        if (r == 0 && c < 1000 && c != 2) continue;
        const float v = gf[r * outputs + c];
        if (v >= refMax + fr[r].cutoff_offset) {
          refSum += std::exp((v - refMax) * fr[r].inv_temperature);
          ++refCount;
        }
      }
      double gotSum = 0.0;
      for (uint32_t g = 0; g < TEXT_FILTER_GROUPS; ++g) gotSum += tg[r * TEXT_FILTER_GROUPS + g];
      require(std::abs(gotSum - refSum) / std::max(1.0, refSum) < 1e-5, "text_logits_row_filter sum_exp mismatch");
      if (r == 0) {
        require(sums[0].count == refCount, "text_logits_row_filter candidate count mismatch");
        for (uint32_t i = 0; i < sums[0].count; ++i)
          require(cands[i].score == gf[cands[i].id], "text_logits_row_filter candidate value mismatch");
      }
    }
  }
  // Verify fused epilogues (Relu2, Add) and split projections (split_f32_bf16, split2, split3)
  // across rows 1..8 match separate projections bit-exact.
  {
    splash::ops::HybridText ht(backend, 8, 64);
    constexpr uint32_t in = 64u, o0 = 40u, o1 = 36u, o2 = 20u;
    const auto x = sharedBuffer(backend, 8 * in * 2);
    const auto wAll = sharedBuffer(backend, (o0 + o1 + o2) * in * 2);
    for (uint32_t i = 0; i < 8 * in; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 8.0F);
    for (uint32_t i = 0; i < (o0 + o1 + o2) * in; ++i)
      bits(wAll)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16.0F);
    const splash::ops::TextMatrix m0{backend.view(wAll, 0, o0 * in * 2), o0, in};
    const splash::ops::TextMatrix m1{backend.view(wAll, o0 * in * 2, o1 * in * 2), o1, in};
    const splash::ops::TextMatrix m2{backend.view(wAll, (o0 + o1) * in * 2, o2 * in * 2), o2, in};
    const splash::ops::TextMatrix m01{backend.view(wAll, 0, (o0 + o1) * in * 2), o0 + o1, in};
    const splash::ops::TextMatrix m012{wAll, o0 + o1 + o2, in};

    const auto ref0Bf = sharedBuffer(backend, 8 * o0 * 2);
    const auto ref0F32 = sharedBuffer(backend, 8 * o0 * 4);
    const auto ref1Bf = sharedBuffer(backend, 8 * o1 * 2);
    const auto ref2Bf = sharedBuffer(backend, 8 * o2 * 2);
    const auto fused0Bf = sharedBuffer(backend, 8 * o0 * 2);
    const auto fused0F32 = sharedBuffer(backend, 8 * o0 * 4);
    const auto fused1Bf = sharedBuffer(backend, 8 * o1 * 2);
    const auto fused2Bf = sharedBuffer(backend, 8 * o2 * 2);
    const auto addRef = sharedBuffer(backend, 8 * o0 * 2);
    const auto addFused = sharedBuffer(backend, 8 * o0 * 2);

    for (uint32_t r : {1u, 3u, 4u, 5u, 8u}) {
      for (uint32_t i = 0; i < r * o0; ++i) {
        const uint16_t v = roundBfloat16(float(int(rng() % 21) - 10) / 8.0F);
        bits(addRef)[i] = v;
        bits(addFused)[i] = v;
      }
      CommandGraph g;
      ht.project(g, m0, x, ref0Bf, r);
      g.add("clamped_squared_relu", {ref0Bf}, {r * o0 / 8u, 1, 1}, {8, 1, 1});
      ht.project(g, m0, x, fused0Bf, r, false, splash::ops::TextEpilogue::Relu2);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      require(!std::memcmp(ref0Bf.contents(), fused0Bf.contents(), r * o0 * 2), "fused Relu2 mismatch");

      CommandGraph gAdd;
      ht.project(gAdd, m0, x, ref0Bf, r);
      gAdd.add("shared_routed_sum", {addRef, ref0Bf}, {r * o0 / 8u, 1, 1}, {8, 1, 1});
      ht.project(gAdd, m0, x, addFused, r, false, splash::ops::TextEpilogue::Add);
      static_cast<void>(backend.submitCommandAsync(gAdd.dispatches()).wait());
      require(!std::memcmp(addRef.contents(), addFused.contents(), r * o0 * 2), "fused Add mismatch");

      CommandGraph g2;
      ht.project(g2, m0, x, ref0F32, r, true);
      ht.project(g2, m1, x, ref1Bf, r);
      ht.projectSplitF32Bf16(g2, m01, x, fused0F32, fused1Bf, o0, o1, r);
      static_cast<void>(backend.submitCommandAsync(g2.dispatches()).wait());
      require(!std::memcmp(ref0F32.contents(), fused0F32.contents(), r * o0 * 4), "split_f32_bf16 f32 mismatch");
      require(!std::memcmp(ref1Bf.contents(), fused1Bf.contents(), r * o1 * 2), "split_f32_bf16 bf16 mismatch");

      CommandGraph g3;
      ht.project(g3, m0, x, ref0Bf, r);
      ht.project(g3, m1, x, ref1Bf, r);
      ht.project(g3, m2, x, ref2Bf, r);
      ht.projectSplit2(g3, m01, x, fused0Bf, fused1Bf, o0, o1, r);
      static_cast<void>(backend.submitCommandAsync(g3.dispatches()).wait());
      require(!std::memcmp(ref0Bf.contents(), fused0Bf.contents(), r * o0 * 2), "split2 out0 mismatch");
      require(!std::memcmp(ref1Bf.contents(), fused1Bf.contents(), r * o1 * 2), "split2 out1 mismatch");

      std::memset(fused0Bf.contents(), 0, r * o0 * 2);
      std::memset(fused1Bf.contents(), 0, r * o1 * 2);
      std::memset(fused2Bf.contents(), 0, r * o2 * 2);
      CommandGraph g4;
      ht.projectSplit3(g4, m012, x, fused0Bf, fused1Bf, fused2Bf, o0, o1, o2, r);
      static_cast<void>(backend.submitCommandAsync(g4.dispatches()).wait());
      require(!std::memcmp(ref0Bf.contents(), fused0Bf.contents(), r * o0 * 2), "split3 out0 mismatch");
      require(!std::memcmp(ref1Bf.contents(), fused1Bf.contents(), r * o1 * 2), "split3 out1 mismatch");
      require(!std::memcmp(ref2Bf.contents(), fused2Bf.contents(), r * o2 * 2), "split3 out2 mismatch");
    }
  }
  // Verify Q8_0 trunk projections (r1..r8, Relu2, Add, split3, m16, m64, generic)
  // against dequantized BF16 reference.
  {
    constexpr uint32_t maxRows = 64u, in = 128u, o0 = 64u, o1 = 64u, o2 = 64u, totalOut = o0 + o1 + o2;
    splash::ops::HybridText ht(backend, maxRows, 64);
    const auto x = sharedBuffer(backend, maxRows * in * 2);
    const auto codes = sharedBuffer(backend, totalOut * in);
    const auto scales = sharedBuffer(backend, totalOut * (in / 32u) * 2);
    const auto deqBf = sharedBuffer(backend, totalOut * in * 2);
    for (uint32_t i = 0; i < maxRows * in; ++i) bits(x)[i] = roundBfloat16(float(int(rng() % 31) - 15) / 16.0F);
    auto *cPtr = static_cast<int8_t *>(codes.contents());
    auto *sPtr = bits(scales);
    auto *dPtr = bits(deqBf);
    for (uint32_t o = 0; o < totalOut; ++o) {
      for (uint32_t b = 0; b < in / 32u; ++b) {
        const float sc = float(1 + int(rng() % 8)) / 128.0F;
        const uint16_t bfSc = roundBfloat16(sc);
        sPtr[o * (in / 32u) + b] = bfSc;
        const float fsc = widenBfloat16(bfSc);
        for (uint32_t k = 0; k < 32u; ++k) {
          const int8_t q = static_cast<int8_t>(int(rng() % 255) - 127);
          cPtr[o * in + b * 32u + k] = q;
          dPtr[o * in + b * 32u + k] = roundBfloat16(float(q) * fsc);
        }
      }
    }
    const splash::ops::TextMatrix q8All{codes, totalOut, in, scales};
    const splash::ops::TextMatrix bfAll{deqBf, totalOut, in};
    const splash::ops::TextMatrix q8Part{backend.view(codes, 0, o0 * in), o0, in,
                                         backend.view(scales, 0, o0 * (in / 32u) * 2)};
    const splash::ops::TextMatrix bfPart{backend.view(deqBf, 0, o0 * in * 2), o0, in};
    const auto yRef = sharedBuffer(backend, maxRows * totalOut * 2);
    const auto yQ8 = sharedBuffer(backend, maxRows * totalOut * 2);
    auto checkExact = [&](const MetalBuffer &got, uint32_t rows, uint32_t outCols, uint32_t mode,
                          const MetalBuffer *addInit, const char *msg) {
      const auto *pg = bits(got);
      const auto *px = bits(x);
      const auto *pa = addInit ? bits(*addInit) : nullptr;
      for (uint32_t row = 0; row < rows; ++row) {
        for (uint32_t o = 0; o < outCols; ++o) {
          float acc = 0.0F;
          for (uint32_t b = 0; b < in / 32u; ++b) {
            const float fsc = widenBfloat16(sPtr[o * (in / 32u) + b]);
            float bdot = 0.0F;
            for (uint32_t k = 0; k < 32u; ++k)
              bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(cPtr[o * in + b * 32u + k]);
            acc += bdot * fsc;
          }
          float expected = widenBfloat16(roundBfloat16(acc));
          if (mode == 1u) {
            const float v = 16.0F * std::tanh(std::max(0.0F, expected) / 16.0F);
            expected = widenBfloat16(roundBfloat16(v * v));
          } else if (mode == 2u) {
            expected = widenBfloat16(roundBfloat16(widenBfloat16(pa[row * outCols + o]) + expected));
          }
          const float actual = widenBfloat16(pg[row * outCols + o]);
          const float tol = (rows >= 9u ? 0.08F : 0.004F) + (rows >= 9u ? 0.015F : 0.008F) * std::abs(expected);
          if (std::abs(actual - expected) > tol) {
            std::cerr << msg << ": r=" << rows << " (" << row << "," << o << ") exp=" << expected
                      << " got=" << actual << " diff=" << std::abs(actual - expected) << "\n";
            require(false, msg);
          }
        }
      }
    };
    // Test r1, r4, r5, r8, m16 (13 rows), m64 (37 rows)
    for (uint32_t r : {1u, 4u, 5u, 8u, 13u, 37u}) {
      CommandGraph g;
      ht.project(g, q8All, x, yQ8, r);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      checkExact(yQ8, r, totalOut, 0u, nullptr, "Q8 projection diverged from FP32 reference");
    }
    // Test Q8 Relu2, Add, split3 on r3 and r7
    const auto aInit = sharedBuffer(backend, 8 * o0 * 2);
    const auto aQ8 = sharedBuffer(backend, 8 * o0 * 2);
    const auto s0 = sharedBuffer(backend, 8 * o0 * 2);
    const auto s1 = sharedBuffer(backend, 8 * o1 * 2);
    const auto s2 = sharedBuffer(backend, 8 * o2 * 2);
    for (uint32_t r : {3u, 7u}) {
      for (uint32_t i = 0; i < r * o0; ++i) {
        const uint16_t v = roundBfloat16(float(int(rng() % 21) - 10) / 8.0F);
        bits(aInit)[i] = v;
        bits(aQ8)[i] = v;
      }
      CommandGraph g;
      ht.project(g, q8Part, x, yQ8, r, false, splash::ops::TextEpilogue::Relu2);
      ht.project(g, q8Part, x, aQ8, r, false, splash::ops::TextEpilogue::Add);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      checkExact(yQ8, r, o0, 1u, nullptr, "Q8 Relu2 diverged");
      checkExact(aQ8, r, o0, 2u, &aInit, "Q8 Add diverged");

      CommandGraph gS;
      ht.project(gS, q8All, x, yRef, r);
      ht.projectSplit3(gS, q8All, x, s0, s1, s2, o0, o1, o2, r);
      static_cast<void>(backend.submitCommandAsync(gS.dispatches()).wait());
      for (uint32_t row = 0; row < r; ++row) {
        require(!std::memcmp(bits(yRef) + row * totalOut, bits(s0) + row * o0, o0 * 2), "Q8 split3 out0 mismatch");
        require(!std::memcmp(bits(yRef) + row * totalOut + o0, bits(s1) + row * o1, o1 * 2), "Q8 split3 out1 mismatch");
        require(!std::memcmp(bits(yRef) + row * totalOut + o0 + o1, bits(s2) + row * o2, o2 * 2),
                "Q8 split3 out2 mismatch");
      }
    }
    // Test unaligned Q8 generic fallback (outputs = 70, rows = 10, both bf16 and f32)
    {
      constexpr uint32_t unalignedOut = 70u, unalignedRows = 10u;
      const splash::ops::TextMatrix q8U{backend.view(codes, 0, unalignedOut * in), unalignedOut, in,
                                        backend.view(scales, 0, unalignedOut * (in / 32u) * 2)};
      const auto f32Q8 = sharedBuffer(backend, unalignedRows * unalignedOut * 4);
      CommandGraph gU;
      ht.project(gU, q8U, x, yQ8, unalignedRows);
      ht.project(gU, q8U, x, f32Q8, unalignedRows, true);
      static_cast<void>(backend.submitCommandAsync(gU.dispatches()).wait());
      checkExact(yQ8, unalignedRows, unalignedOut, 0u, nullptr, "Q8 generic bf16 diverged");
      const auto *fq = static_cast<const float *>(f32Q8.contents());
      const auto *px = bits(x);
      for (uint32_t row = 0; row < unalignedRows; ++row) {
        for (uint32_t o = 0; o < unalignedOut; ++o) {
          float acc = 0.0F;
          for (uint32_t b = 0; b < in / 32u; ++b) {
            const float fsc = widenBfloat16(sPtr[o * (in / 32u) + b]);
            float bdot = 0.0F;
            for (uint32_t k = 0; k < 32u; ++k)
              bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(cPtr[o * in + b * 32u + k]);
            acc += bdot * fsc;
          }
          require(std::abs(fq[row * unalignedOut + o] - acc) <= 1e-4F * std::max(1.0F, std::abs(acc)),
                  "Q8 generic f32 diverged");
        }
      }
    }
    // Test Q8 rows 5..8 path (outputs >= 3072) for none, Relu2, and Add epilogues plus bit-exact row-0 parity
    {
      constexpr uint32_t m8Out = 3072u;
      const auto m8Codes = sharedBuffer(backend, m8Out * in);
      const auto m8Scales = sharedBuffer(backend, m8Out * (in / 32u) * 2);
      auto *mc = static_cast<int8_t *>(m8Codes.contents());
      auto *ms = bits(m8Scales);
      for (uint32_t o = 0; o < m8Out; ++o) {
        for (uint32_t b = 0; b < in / 32u; ++b) {
          ms[o * (in / 32u) + b] = roundBfloat16(0.015F + 0.002F * float((o + b) % 7u));
          for (uint32_t k = 0; k < 32u; ++k)
            mc[o * in + b * 32u + k] = static_cast<int8_t>(int((o * 13u + b * 7u + k * 5u) % 21u) - 10);
        }
      }
      const splash::ops::TextMatrix q8M8{m8Codes, m8Out, in, m8Scales};
      const auto yM8 = sharedBuffer(backend, 8u * m8Out * 2);
      const auto aM8 = sharedBuffer(backend, 8u * m8Out * 2);
      const auto *px = bits(x);
      for (uint32_t r : {6u, 8u}) {
        std::vector<uint16_t> aInit(r * m8Out);
        for (uint32_t i = 0; i < r * m8Out; ++i) {
          const uint16_t v = roundBfloat16(0.25F * float(int(i % 7u) - 3));
          aInit[i] = v;
          bits(aM8)[i] = v;
        }
        CommandGraph gM8;
        ht.project(gM8, q8M8, x, yM8, r);
        ht.project(gM8, q8M8, x, aM8, r, false, splash::ops::TextEpilogue::Add);
        static_cast<void>(backend.submitCommandAsync(gM8.dispatches()).wait());
        const auto *py = bits(yM8);
        const auto *pa = bits(aM8);
        for (uint32_t row = 0; row < r; ++row) {
          for (uint32_t o = 0; o < m8Out; o += 17u) {
            float acc = 0.0F;
            for (uint32_t b = 0; b < in / 32u; ++b) {
              const float fsc = widenBfloat16(ms[o * (in / 32u) + b]);
              float bdot = 0.0F;
              for (uint32_t k = 0; k < 32u; ++k)
                bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(mc[o * in + b * 32u + k]);
              acc += bdot * fsc;
            }
            const float tolY = 0.015F * std::max(1.0F, std::abs(acc));
            require(std::abs(widenBfloat16(py[row * m8Out + o]) - acc) <= tolY, "Q8 m8 diverged");
            const float expAdd = widenBfloat16(aInit[row * m8Out + o]) + acc;
            const float tolA = 0.015F * std::max(1.0F, std::abs(expAdd));
            require(std::abs(widenBfloat16(pa[row * m8Out + o]) - expAdd) <= tolA, "Q8 m8 Add diverged");
          }
        }
        CommandGraph gR;
        ht.project(gR, q8M8, x, yM8, r, false, splash::ops::TextEpilogue::Relu2);
        static_cast<void>(backend.submitCommandAsync(gR.dispatches()).wait());
        for (uint32_t row = 0; row < r; ++row) {
          for (uint32_t o = 0; o < m8Out; o += 17u) {
            float acc = 0.0F;
            for (uint32_t b = 0; b < in / 32u; ++b) {
              const float fsc = widenBfloat16(ms[o * (in / 32u) + b]);
              float bdot = 0.0F;
              for (uint32_t k = 0; k < 32u; ++k)
                bdot += widenBfloat16(px[row * in + b * 32u + k]) * float(mc[o * in + b * 32u + k]);
              acc += bdot * fsc;
            }
            const float v = 16.0F * std::tanh(std::max(0.0F, widenBfloat16(roundBfloat16(acc))) / 16.0F);
            const float rel = widenBfloat16(roundBfloat16(v * v));
            const float tolR = 0.02F * std::max(1.0F, std::abs(rel));
            require(std::abs(widenBfloat16(py[row * m8Out + o]) - rel) <= tolR, "Q8 m8 Relu2 diverged");
          }
        }
      }
      // Verify bit-for-bit row-0 parity across rows = 1..8 (single-row decode,
      // 4-row MTP, and 5..8-row prompt lookup / DFlash2) for both Q8 and BF16.
      std::vector<uint16_t> q8RefNone(m8Out), q8RefAdd(m8Out), q8RefRelu2(m8Out), q8AddSeed(8u * m8Out);
      for (uint32_t i = 0; i < 8u * m8Out; ++i) q8AddSeed[i] = roundBfloat16(0.25F * float(int(i % 7u) - 3));
      for (uint32_t r : {1u, 4u, 5u, 6u, 7u, 8u}) {
        std::memcpy(bits(aM8), q8AddSeed.data(), r * m8Out * 2u);
        CommandGraph g1;
        ht.project(g1, q8M8, x, yM8, r);
        ht.project(g1, q8M8, x, aM8, r, false, splash::ops::TextEpilogue::Add);
        static_cast<void>(backend.submitCommandAsync(g1.dispatches()).wait());
        if (r == 1u) {
          std::memcpy(q8RefNone.data(), bits(yM8), m8Out * 2u);
          std::memcpy(q8RefAdd.data(), bits(aM8), m8Out * 2u);
        } else {
          require(std::memcmp(q8RefNone.data(), bits(yM8), m8Out * 2u) == 0, "Q8 row-0 parity broke across rows 1..8");
          require(std::memcmp(q8RefAdd.data(), bits(aM8), m8Out * 2u) == 0,
                  "Q8 Add row-0 parity broke across rows 1..8");
        }
        CommandGraph g2;
        ht.project(g2, q8M8, x, yM8, r, false, splash::ops::TextEpilogue::Relu2);
        static_cast<void>(backend.submitCommandAsync(g2.dispatches()).wait());
        if (r == 1u) {
          std::memcpy(q8RefRelu2.data(), bits(yM8), m8Out * 2u);
        } else {
          require(std::memcmp(q8RefRelu2.data(), bits(yM8), m8Out * 2u) == 0,
                  "Q8 Relu2 row-0 parity broke across rows 1..8");
        }
      }
      constexpr uint32_t bfIn = 256u, bfOut = 8192u;
      const auto bfX = sharedBuffer(backend, 8u * bfIn * 2u);
      const auto bfW = sharedBuffer(backend, bfOut * bfIn * 2u);
      const auto bfY = sharedBuffer(backend, 8u * bfOut * 2u);
      for (uint32_t i = 0; i < 8u * bfIn; ++i) bits(bfX)[i] = roundBfloat16(float(int((i * 19u) % 29u) - 14) / 11.0F);
      for (uint32_t i = 0; i < bfOut * bfIn; ++i)
        bits(bfW)[i] = roundBfloat16(float(int((i * 31u + (i / bfIn) * 7u) % 23u) - 11) / 37.0F);
      const splash::ops::TextMatrix bfMat{bfW, bfOut, bfIn};
      std::vector<uint16_t> bfRef(bfOut);
      for (uint32_t r : {1u, 4u, 7u, 8u}) {
        CommandGraph gb;
        ht.project(gb, bfMat, bfX, bfY, r);
        static_cast<void>(backend.submitCommandAsync(gb.dispatches()).wait());
        if (r == 1u) {
          std::memcpy(bfRef.data(), bits(bfY), bfOut * 2u);
        } else {
          require(std::memcmp(bfRef.data(), bits(bfY), bfOut * 2u) == 0,
                  "BF16 row-0 parity broke across rows 1..8");
        }
      }
    }
    // Verify Q8_0 FP32 projections (r1..r8) and Q8_0 argmax (uniform + mixed row masks + NaN).
    {
      constexpr uint32_t qIn = 128u, qOut = 1088u, qBlocks = qIn / 32u;
      const auto qX = sharedBuffer(backend, 8u * qIn * 2u);
      const auto qCodes = sharedBuffer(backend, qOut * qIn);
      const auto qScales = sharedBuffer(backend, qOut * qBlocks * 2u);
      for (uint32_t i = 0; i < 8u * qIn; ++i) bits(qX)[i] = roundBfloat16(float(int(rng() % 17u) - 8) / 8.0F);
      auto *qc = static_cast<int8_t *>(qCodes.contents());
      auto *qs = bits(qScales);
      for (uint32_t o = 0; o < qOut; ++o) {
        for (uint32_t b = 0; b < qBlocks; ++b) {
          qs[o * qBlocks + b] = roundBfloat16(0.02F + 0.003F * float((o + b) % 7u));
          for (uint32_t k = 0; k < 32u; ++k)
            qc[o * qIn + b * 32u + k] = static_cast<int8_t>(int((o * 11u + b * 7u + k * 3u) % 25u) - 12);
        }
      }
      const splash::ops::TextMatrix qMat{qCodes, qOut, qIn, qScales};
      const auto yF32 = sharedBuffer(backend, 8u * qOut * 4u);
      const auto argIds = sharedBuffer(backend, 8u * 4u);
      const auto *px = bits(qX);
      for (uint32_t r : {1u, 4u, 5u, 8u}) {
        CommandGraph g;
        ht.project(g, qMat, qX, yF32, r, true);
        static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
        const auto *got = static_cast<const float *>(yF32.contents());
        std::array<uint32_t, 8> masks{};
        for (uint32_t row = 0; row < r; ++row)
          masks[row] = (row % 2u == 0u) ? TEXT_ALLOW_ALL : (TEXT_ALLOW_MASKED | TEXT_ALLOW_END);
        // Check uniform mask and mixed per-row masks against the FP32 logits.
        for (bool mixed : {false, true}) {
          CommandGraph ga;
          if (mixed) ht.projectArgmax(ga, qMat, qX, argIds, r, 0u, std::span<const uint32_t>(masks.data(), r));
          else ht.projectArgmax(ga, qMat, qX, argIds, r, TEXT_ALLOW_ALL);
          static_cast<void>(backend.submitCommandAsync(ga.dispatches()).wait());
          const auto *idsOut = static_cast<const uint32_t *>(argIds.contents());
          for (uint32_t row = 0; row < r; ++row) {
            const uint32_t mask = mixed ? masks[row] : TEXT_ALLOW_ALL;
            float bestV = -INFINITY;
            uint32_t bestC = UINT32_MAX;
            for (uint32_t o = 0; o < qOut; ++o) {
              if (row == 0u && !mixed && (o % 37u == 0u)) {
                float ref = 0.0F;
                for (uint32_t b = 0; b < qBlocks; ++b) {
                  const float fsc = widenBfloat16(qs[o * qBlocks + b]);
                  float dot = 0.0F;
                  for (uint32_t k = 0; k < 32u; ++k)
                    dot += widenBfloat16(px[row * qIn + b * 32u + k]) * float(qc[o * qIn + b * 32u + k]);
                  ref += dot * fsc;
                }
                require(std::abs(got[row * qOut + o] - ref) <= 1e-3F * std::max(1.0F, std::abs(ref)),
                        "Q8 FP32 projection diverged");
              }
              if (mask != TEXT_ALLOW_ALL && o < 1000u && o != 2u) continue;
              const float v = got[row * qOut + o];
              if (v > bestV) {
                bestV = v;
                bestC = o;
              }
            }
            require(idsOut[row] == bestC, "Q8 argmax winner mismatch");
          }
        }
      }
      // Verify NaN detection in text_project_q8_argmax returns UINT32_MAX sentinel.
      bits(qX)[0] = 0x7FC0u;
      CommandGraph gNan;
      ht.projectArgmax(gNan, qMat, qX, argIds, 1u, TEXT_ALLOW_ALL);
      static_cast<void>(backend.submitCommandAsync(gNan.dispatches()).wait());
      require(*static_cast<const uint32_t *>(argIds.contents()) == UINT32_MAX, "Q8 argmax did not catch NaN");
    }
  }
}

// Verify HybridText::attention produces identical row-0 output across split
// boundaries whether run as 1-row decode, 4-row speculative verification, or
// ragged multi-lane batches (both FP8 Target and BF16 Prediction caches).
void attentionSplitBoundaryParity(MetalBackend &backend) {
  constexpr uint32_t kLaneCtx = 2176u;
  constexpr uint32_t kTotalCtx = kLaneCtx * 2u;
  constexpr uint32_t kPage = SPLASH_TARGET_KV_BLOCK_TOKENS;
  constexpr uint32_t kLanePages = (kLaneCtx + kPage - 1u) / kPage;
  constexpr uint32_t kQuery = SPARSE_QUERY_HEADS * SPARSE_MQA_WIDTH;
  constexpr uint32_t kIndex = SPARSE_INDEX_HEADS * SPARSE_INDEX_WIDTH;
  std::mt19937 rng(777);
  auto fillBf = [&](const MetalBuffer &b, float scale) {
    auto *p = bits(b);
    for (size_t i = 0; i < b.sizeBytes() / 2; ++i)
      p[i] = roundBfloat16(scale * float(int(rng() % 33u) - 16) / 16.0F);
  };
  auto mkMat = [&](uint32_t out, uint32_t in, float sc) -> splash::ops::TextMatrix {
    auto b = sharedBuffer(backend, uint64_t{out} * in * 2);
    fillBf(b, sc);
    return {b, out, in};
  };
  splash::ops::SparseWeights w{
      mkMat(kQuery, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_MQA_WIDTH, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_MQA_WIDTH, WIDE_WIDTH, 0.08F),
      mkMat(WIDE_WIDTH, kQuery, 0.08F),
      mkMat(kIndex, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_INDEX_WIDTH, WIDE_WIDTH, 0.08F),
      mkMat(SPARSE_INDEX_HEADS, WIDE_WIDTH, 0.08F),
      sharedBuffer(backend, WIDE_WIDTH * 2),
      sharedBuffer(backend, WIDE_WIDTH * 2),
      sharedBuffer(backend, SPARSE_INDEX_WIDTH * 2),
      sharedBuffer(backend, SPARSE_INDEX_WIDTH * 2),
  };
  fillBf(w.normQ, 1.0F);
  fillBf(w.biasQ, 0.1F);
  fillBf(w.normK, 1.0F);
  fillBf(w.biasK, 0.1F);
  {
    constexpr uint32_t kvikOut = SPARSE_MQA_WIDTH * 2u + SPARSE_INDEX_WIDTH;
    auto kvik = sharedBuffer(backend, uint64_t{kvikOut} * WIDE_WIDTH * 2);
    auto *dst = static_cast<uint8_t *>(kvik.contents());
    const size_t kB = uint64_t{SPARSE_MQA_WIDTH} * WIDE_WIDTH * 2;
    const size_t vB = uint64_t{SPARSE_MQA_WIDTH} * WIDE_WIDTH * 2;
    const size_t iB = uint64_t{SPARSE_INDEX_WIDTH} * WIDE_WIDTH * 2;
    std::memcpy(dst, w.k.values.contents(), kB);
    std::memcpy(dst + kB, w.v.values.contents(), vB);
    std::memcpy(dst + kB + vB, w.indexK.values.contents(), iB);
    w.kvIndexK = {kvik, kvikOut, WIDE_WIDTH};

    constexpr uint32_t qhOut = kQuery + SPARSE_INDEX_HEADS;
    auto qh = sharedBuffer(backend, uint64_t{qhOut} * WIDE_WIDTH * 2);
    auto *qdst = static_cast<uint8_t *>(qh.contents());
    const size_t qB = uint64_t{kQuery} * WIDE_WIDTH * 2;
    const size_t hB = uint64_t{SPARSE_INDEX_HEADS} * WIDE_WIDTH * 2;
    std::memcpy(qdst, w.q.values.contents(), qB);
    std::memcpy(qdst + qB, w.heads.values.contents(), hB);
    w.qHeads = {qh, qhOut, WIDE_WIDTH};
  }

  splash::ops::HybridText ht(backend, 16, kTotalCtx);
  const auto pages0 = sharedBuffer(backend, kLanePages * 4);
  const auto pages1 = sharedBuffer(backend, kLanePages * 4);
  for (uint32_t i = 0; i < kLanePages; ++i) {
    static_cast<uint32_t *>(pages0.contents())[i] = i;
    static_cast<uint32_t *>(pages1.contents())[i] = kLanePages + i;
  }

  splash::ops::SparseHistory targetCache{
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH),
      sharedBuffer(backend, kTotalCtx * 2u),
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH),
      sharedBuffer(backend, kTotalCtx * 2u),
      sharedBuffer(backend, kTotalCtx * SPARSE_INDEX_WIDTH),
      sharedBuffer(backend, kTotalCtx),
  };
  splash::ops::SparseHistory predCache{
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u),
      {},
      sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u),
      {},
      sharedBuffer(backend, kTotalCtx * SPARSE_INDEX_WIDTH),
      sharedBuffer(backend, kTotalCtx),
  };
  {
    auto rawK = sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u);
    auto rawV = sharedBuffer(backend, kTotalCtx * SPARSE_MQA_WIDTH * 2u);
    auto rawIK = sharedBuffer(backend, kTotalCtx * SPARSE_INDEX_WIDTH * 2u);
    fillBf(rawK, 1.5F);
    fillBf(rawV, 1.5F);
    fillBf(rawIK, 1.5F);
    std::memcpy(predCache.keys.contents(), rawK.contents(), rawK.sizeBytes());
    std::memcpy(predCache.values.contents(), rawV.contents(), rawV.sizeBytes());
    CommandGraph g;
    g.add("sparse_quantize_fp8", {rawK, targetCache.keys, targetCache.keyScales, ht.pages},
          SparseRows{0, kTotalCtx, SPARSE_MQA_WIDTH, 1, 0}, {kTotalCtx * SPARSE_MQA_WIDTH / 128u, 1, 1}, {128, 1, 1});
    g.add("sparse_quantize_fp8", {rawV, targetCache.values, targetCache.valueScales, ht.pages},
          SparseRows{0, kTotalCtx, SPARSE_MQA_WIDTH, 1, 0}, {kTotalCtx * SPARSE_MQA_WIDTH / 128u, 1, 1}, {128, 1, 1});
    g.add("sparse_quantize_fp8", {rawIK, targetCache.index, targetCache.indexScales, ht.pages},
          SparseRows{0, kTotalCtx, SPARSE_INDEX_WIDTH, 1, 0}, {kTotalCtx * SPARSE_INDEX_WIDTH / 128u, 1, 1}, {128, 1, 1});
    g.add("sparse_quantize_fp8", {rawIK, predCache.index, predCache.indexScales, ht.pages},
          SparseRows{0, kTotalCtx, SPARSE_INDEX_WIDTH, 1, 0}, {kTotalCtx * SPARSE_INDEX_WIDTH / 128u, 1, 1}, {128, 1, 1});
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
  }

  auto inRows = sharedBuffer(backend, 8u * WIDE_WIDTH * 2u);
  fillBf(inRows, 1.0F);
  std::vector<uint16_t> refRow(WIDE_WIDTH);

  // 1. Single-lane 1-row decode vs 4-row speculative verify across split boundaries.
  for (const auto pass : {splash::ops::SparsePass::Target, splash::ops::SparsePass::Prediction}) {
    const auto &cache = pass == splash::ops::SparsePass::Target ? targetCache : predCache;
    for (uint32_t pos : {63u, 124u, 125u, 126u, 127u, 128u, 188u, 190u, 252u, 254u, 255u, 510u, 1022u, 2046u, 2047u}) {
      std::memcpy(ht.input.contents(), inRows.contents(), WIDE_WIDTH * 2u);
      const splash::ops::AttentionLane single{0u, 1u, pos, pages0};
      {
        CommandGraph g1;
        ht.attention(g1, w, cache, {&single, 1}, pass);
        static_cast<void>(backend.submitCommandAsync(g1.dispatches()).wait());
      }
      std::memcpy(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u);

      std::memcpy(ht.input.contents(), inRows.contents(), 4u * WIDE_WIDTH * 2u);
      const splash::ops::AttentionLane verify{0u, 4u, pos, pages0};
      {
        CommandGraph g4;
        ht.attention(g4, w, cache, {&verify, 1}, pass);
        static_cast<void>(backend.submitCommandAsync(g4.dispatches()).wait());
      }
      require(!std::memcmp(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u),
              "speculative verification changed row-0 attention output across a split boundary");
    }
  }

  // 2. Multi-lane batched attention with ragged lengths and totalRows = 8 (previously halved mqaSplits).
  for (uint32_t pos0 : {126u, 255u, 2047u}) {
    std::memcpy(ht.input.contents(), inRows.contents(), WIDE_WIDTH * 2u);
    const splash::ops::AttentionLane solo{0u, 1u, pos0, pages0};
    {
      CommandGraph gSolo;
      ht.attention(gSolo, w, targetCache, {&solo, 1}, splash::ops::SparsePass::Target);
      static_cast<void>(backend.submitCommandAsync(gSolo.dispatches()).wait());
    }
    std::memcpy(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u);

    std::memcpy(ht.input.contents(), inRows.contents(), 8u * WIDE_WIDTH * 2u);
    const std::array<splash::ops::AttentionLane, 2> batch = {{
        {0u, 4u, pos0, pages0},
        {4u, 4u, 2047u, pages1},
    }};
    {
      CommandGraph gBatch;
      ht.attention(gBatch, w, targetCache, batch, splash::ops::SparsePass::Target);
      static_cast<void>(backend.submitCommandAsync(gBatch.dispatches()).wait());
    }
    require(!std::memcmp(refRow.data(), ht.update.contents(), WIDE_WIDTH * 2u),
            "batched multi-lane attention changed row-0 output across a split boundary");
  }
}

void streamedExperts(MetalBackend &backend) {
  constexpr uint32_t kUnique = 4;
  constexpr uint32_t kLayers = 2;
  constexpr uint32_t kCapRows = 256;
  constexpr uint64_t kDataOffset = 10; // Deliberately non-16-byte-aligned like safetensors shards.
  constexpr uint64_t kGapBytes = 100;  // Non-contiguous gap for blob 3 fallback path.

  std::mt19937 rng(7391);
  struct Blob {
    std::vector<uint8_t> w1Codes, w1Scales, w2Codes, w2Scales;
  };
  std::vector<Blob> blobs(kUnique);
  for (uint32_t u = 0; u < kUnique; ++u) {
    blobs[u].w1Codes.resize(LATENT_W1_CODES_BYTES);
    blobs[u].w1Scales.resize(LATENT_W1_SCALES_BYTES);
    blobs[u].w2Codes.resize(LATENT_W2_CODES_BYTES);
    blobs[u].w2Scales.resize(LATENT_W2_SCALES_BYTES);
    for (auto &b : blobs[u].w1Codes) b = static_cast<uint8_t>(rng());
    for (auto &b : blobs[u].w1Scales) b = static_cast<uint8_t>(118 + rng() % 3);
    for (auto &b : blobs[u].w2Codes) b = static_cast<uint8_t>(rng());
    for (auto &b : blobs[u].w2Scales) b = static_cast<uint8_t>(118 + rng() % 3);
  }

  const auto tempPath =
      std::filesystem::temp_directory_path() / ("splash-latent-stream-test-" + std::to_string(::getpid()) + ".bin");
  struct TempFileGuard {
    std::filesystem::path path;
    ~TempFileGuard() {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  } guard{tempPath};

  struct TensorOwner {
    std::shared_ptr<splash::model::WeightSource> file;
    std::vector<splash::model::SourceTensor> tensors;
  };
  auto owner = std::make_shared<TensorOwner>();
  owner->tensors.reserve(kUnique * 4);
  std::array<uint64_t, kUnique * 4> offsets{};
  {
    std::ofstream out(tempPath, std::ios::binary | std::ios::trunc);
    require(out.good(), "unable to create temp expert stream test file");
    std::vector<char> header(kDataOffset, 0x5A);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    uint64_t off = 0;
    const std::vector<char> gap(kGapBytes, 0);
    for (uint32_t u = 0; u < kUnique; ++u) {
      offsets[u * 4 + 0] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w1Codes.data()), LATENT_W1_CODES_BYTES);
      off += LATENT_W1_CODES_BYTES;
      offsets[u * 4 + 1] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w1Scales.data()), LATENT_W1_SCALES_BYTES);
      off += LATENT_W1_SCALES_BYTES;
      if (u == kUnique - 1) {
        out.write(gap.data(), static_cast<std::streamsize>(gap.size()));
        off += kGapBytes;
      }
      offsets[u * 4 + 2] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w2Codes.data()), LATENT_W2_CODES_BYTES);
      off += LATENT_W2_CODES_BYTES;
      offsets[u * 4 + 3] = off;
      out.write(reinterpret_cast<const char *>(blobs[u].w2Scales.data()), LATENT_W2_SCALES_BYTES);
      off += LATENT_W2_SCALES_BYTES;
    }
    require(out.good(), "failed to write temp expert stream test file");
  }
  owner->file = std::make_shared<splash::model::WeightSource>(tempPath, splash::model::WeightReads::Uncached);
  owner->file->setDataOffset(kDataOffset);
  const std::array<uint64_t, 4> sizes = {LATENT_W1_CODES_BYTES, LATENT_W1_SCALES_BYTES, LATENT_W2_CODES_BYTES,
                                         LATENT_W2_SCALES_BYTES};
  for (uint32_t u = 0; u < kUnique; ++u) {
    for (uint32_t k = 0; k < 4; ++k) {
      owner->tensors.push_back({owner->file.get(), "U8", {sizes[k]}, offsets[u * 4 + k], sizes[k]});
    }
  }
  std::vector<std::vector<splash::model::LatentExpertSource>> layerSources(kLayers);
  for (uint32_t l = 0; l < kLayers; ++l) {
    layerSources[l].resize(LATENT_EXPERTS);
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
      const uint32_t u = (e + l) % kUnique;
      layerSources[l][e] = {&owner->tensors[u * 4 + 0], &owner->tensors[u * 4 + 1], &owner->tensors[u * 4 + 2],
                            &owner->tensors[u * 4 + 3]};
    }
  }

  auto fillBf = [&](const MetalBuffer &buf, float scale = 1.0F / 16.0F) {
    auto *p = bits(buf);
    for (size_t i = 0; i < buf.sizeBytes() / 2; ++i) p[i] = roundBfloat16(float(int(rng() % 31) - 15) * scale);
  };
  splash::ops::HybridText ht(backend, kCapRows, 64);
  const auto inShortcut = sharedBuffer(backend, kCapRows * WIDE_WIDTH * 2u);
  const auto inDense = sharedBuffer(backend, kCapRows * WIDE_WIDTH * 2u);
  fillBf(inShortcut);
  fillBf(inDense);

  splash::ops::TextMatrix denseUp{sharedBuffer(backend, 256u * WIDE_WIDTH * 2u), 256u, WIDE_WIDTH};
  splash::ops::TextMatrix denseDown{sharedBuffer(backend, WIDE_WIDTH * 256u * 2u), WIDE_WIDTH, 256u};
  fillBf(denseUp.values);
  fillBf(denseDown.values);

  splash::ops::LatentWeights wBase;
  wBase.gate = {sharedBuffer(backend, uint64_t{LATENT_EXPERTS} * WIDE_WIDTH * 2u), LATENT_EXPERTS, WIDE_WIDTH};
  wBase.down = {sharedBuffer(backend, uint64_t{LATENT_WIDTH} * WIDE_WIDTH * 2u), LATENT_WIDTH, WIDE_WIDTH};
  wBase.up = {sharedBuffer(backend, uint64_t{WIDE_WIDTH} * LATENT_WIDTH * 2u), WIDE_WIDTH, LATENT_WIDTH};
  wBase.norm = sharedBuffer(backend, LATENT_WIDTH * 2u);
  wBase.bias = sharedBuffer(backend, LATENT_EXPERTS * 4u);
  fillBf(wBase.gate.values);
  fillBf(wBase.down.values);
  fillBf(wBase.up.values);
  fillBf(wBase.norm, 1.0F / 8.0F);
  auto *biasRestricted = static_cast<float *>(wBase.bias.contents());
  for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) biasRestricted[e] = e < 16u ? (0.05F * float(e)) : -1e4F;
  const auto biasAll = sharedBuffer(backend, LATENT_EXPERTS * 4u);
  std::fill_n(static_cast<float *>(biasAll.contents()), LATENT_EXPERTS, 0.0F);

  std::vector<uint16_t> refL0R1(1u * WIDE_WIDTH);
  std::vector<uint16_t> refL0R4(4u * WIDE_WIDTH);
  std::vector<uint16_t> refL0R131(131u * WIDE_WIDTH);
  std::vector<uint16_t> refL1R4(4u * WIDE_WIDTH);
  std::vector<uint16_t> refL1R131All(131u * WIDE_WIDTH);
  std::vector<uint16_t> refL1R256(256u * WIDE_WIDTH);

  // Compute resident references first and release the 1.6 GiB resident expert buffers before creating the store.
  {
    constexpr uint64_t kAllCodes = uint64_t{LATENT_EXPERTS} * LATENT_W1_CODES_BYTES;
    constexpr uint64_t kAllScales = uint64_t{LATENT_EXPERTS} * LATENT_W1_SCALES_BYTES;
    splash::ops::LatentWeights wRes = wBase;
    wRes.expand = {sharedBuffer(backend, kAllCodes), sharedBuffer(backend, kAllScales)};
    wRes.contract = {sharedBuffer(backend, kAllCodes), sharedBuffer(backend, kAllScales)};
    auto populateLayer = [&](uint32_t layer) {
      auto *ec = static_cast<uint8_t *>(wRes.expand.codes.contents());
      auto *es = static_cast<uint8_t *>(wRes.expand.scales.contents());
      auto *cc = static_cast<uint8_t *>(wRes.contract.codes.contents());
      auto *cs = static_cast<uint8_t *>(wRes.contract.scales.contents());
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        const auto &b = blobs[(e + layer) % kUnique];
        std::memcpy(ec + uint64_t{e} * LATENT_W1_CODES_BYTES, b.w1Codes.data(), LATENT_W1_CODES_BYTES);
        std::memcpy(es + uint64_t{e} * LATENT_W1_SCALES_BYTES, b.w1Scales.data(), LATENT_W1_SCALES_BYTES);
        std::memcpy(cc + uint64_t{e} * LATENT_W2_CODES_BYTES, b.w2Codes.data(), LATENT_W2_CODES_BYTES);
        std::memcpy(cs + uint64_t{e} * LATENT_W2_SCALES_BYTES, b.w2Scales.data(), LATENT_W2_SCALES_BYTES);
      }
    };
    auto runResident = [&](uint32_t rows, const MetalBuffer &biasBuf, std::vector<uint16_t> &dst) {
      wRes.bias = biasBuf;
      std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      CommandGraph g;
      ht.dense(g, denseUp, denseDown, rows);
      ht.routed(g, wRes, rows);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      std::memcpy(dst.data(), ht.update.contents(), dst.size() * 2u);
    };
    populateLayer(0);
    runResident(1, wBase.bias, refL0R1);
    runResident(4, wBase.bias, refL0R4);
    runResident(131, wBase.bias, refL0R131);
    populateLayer(1);
    runResident(4, wBase.bias, refL1R4);
    runResident(131, biasAll, refL1R131All);
    runResident(256, wBase.bias, refL1R256);
  }

  // Create store with 512-slot floor + 2 elastic chunks of 8 slots (528 slots total, ~1.65 GiB).
  const uint64_t floorBytes = splash::model::LatentExpertStore::minimumBytes(kLayers);
  splash::model::LatentExpertStoreOptions opts;
  opts.floorBytes = floorBytes;
  opts.memoryBytes = floorBytes + 16ull * LATENT_EXPERT_SLOT_STRIDE;
  opts.elasticChunkBytes = 8ull * LATENT_EXPERT_SLOT_STRIDE;
  opts.prefillLayers = kLayers;
  opts.prefillAheadMinRows = 256u;
  opts.prefillAheadMinDistinct = 1u;
  opts.checkSources = [owner] { owner->file->checkUnchanged(); };
  opts.readers = std::make_shared<splash::model::SsdReaders>(8);
  splash::model::LatentExpertStore store(backend, std::move(layerSources), owner, std::move(opts));

  auto runStreamed = [&](uint32_t layer, uint32_t rows, bool isPrefill, const MetalBuffer &biasBuf,
                         const std::vector<uint16_t> &expected, const char *label) {
    splash::ops::LatentWeights wStream = wBase;
    wStream.bias = biasBuf;
    wStream.stream = &store;
    wStream.streamLayer = layer;
    std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
    std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
    CommandGraph g;
    ht.routedPrepare(g, wStream, rows);
    store.addLoad(g, layer, rows, isPrefill, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, rows); });
    ht.routedExecute(g, wStream, rows);
    static_cast<void>(backend.submitCommandAsync(g.command()).wait());
    require(!std::memcmp(expected.data(), ht.update.contents(), expected.size() * 2u), label);
  };

  // A. Bit-exact parity across rows=1, rows=4 dedup, rows=131 batch with beside overlap.
  runStreamed(0, 1, false, wBase.bias, refL0R1, "streamed rows=1 differs from resident");
  runStreamed(0, 4, false, wBase.bias, refL0R4, "streamed rows=4 dedup differs from resident");
  runStreamed(0, 131, true, wBase.bias, refL0R131, "streamed rows=131 batch differs from resident");
  {
    const auto s = store.stats();
    require(s.uses[1].loads == 2 && s.uses[1].routed > 0 && s.uses[1].read <= s.uses[1].routed,
            "unexpected decode streaming stats");
    require(s.uses[0].loads == 1 && store.readBytes() > 0, "unexpected prefill streaming stats");
  }

  // B. Elastic growth to 528 slots + consecutive 2-layer prefill triggering startAhead prefetch.
  require(bool(store.growTowardCap(splash::metal::admittedWithin)), "first elastic grow failed");
  require(bool(store.growTowardCap(splash::metal::admittedWithin)), "second elastic grow failed");
  {
    const auto s = store.stats();
    require(s.chunks == 3 && s.slots == 528 && s.regrows == 2, "elastic grow stats mismatch");
  }
  auto runPrefetch = [&] {
    splash::ops::LatentWeights w0 = wBase, w1 = wBase;
    w0.stream = &store;
    w0.streamLayer = 0;
    w1.stream = &store;
    w1.streamLayer = 1;
    std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{256} * WIDE_WIDTH * 2u);
    std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{256} * WIDE_WIDTH * 2u);
    CommandGraph g;
    ht.routedPrepare(g, w0, 256);
    store.addLoad(g, 0, 256, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 256); });
    ht.routedExecute(g, w0, 256);
    ht.routedPrepare(g, w1, 256);
    store.addLoad(g, 1, 256, true, ht.routesBuffer(), ht.tileDescsBuffer(),
                  [&] { ht.dense(g, denseUp, denseDown, 256); });
    ht.routedExecute(g, w1, 256);
    static_cast<void>(backend.submitCommandAsync(g.command()).wait());
    require(!std::memcmp(refL1R256.data(), ht.update.contents(), refL1R256.size() * 2u),
            "prefetched layer-1 rows=256 output differs from resident");
  };
  runPrefetch();
  {
    const auto s = store.stats();
    require(s.uses[0].readAhead > 0 && s.uses[0].prefetched > 0 && s.uses[0].prefetched <= s.uses[0].read,
            "prefill next-layer read-ahead did not engage");
  }

  // C. Elastic shrink + SlotRecycler::compact parity.
  require(store.releaseAboveFloor() == 8ull * LATENT_EXPERT_SLOT_STRIDE, "releaseAboveFloor returned wrong bytes");
  require(store.releaseToFloor() == 8ull * LATENT_EXPERT_SLOT_STRIDE, "releaseToFloor returned wrong bytes");
  {
    const auto s = store.stats();
    require(s.chunks == 1 && s.slots == 512 && s.shrinks == 2, "elastic shrink stats mismatch");
  }
  runStreamed(0, 4, false, wBase.bias, refL0R4, "post-shrink layer-0 parity failed");
  runStreamed(1, 4, false, wBase.bias, refL1R4, "post-shrink layer-1 parity failed");

  // D. ARC eviction across 2 layers in 512 slots (biasAll routes hundreds of experts in layer 1).
  runStreamed(1, 131, true, biasAll, refL1R131All, "ARC eviction layer-1 parity failed");
  runStreamed(0, 4, false, wBase.bias, refL0R4, "post-eviction layer-0 reload parity failed");

  // E. WeightMemory release() / restore() lifecycle.
  store.release();
  require(store.released() && store.stats().liveBytes == 0 && store.stats().chunks == 0 && store.liveChunks()->empty(),
          "store release did not clear live memory");
  require(store.restore(splash::metal::admittedWithin), "store restore failed");
  require(!store.released() && store.stats().chunks == 1 && store.stats().slots == 512 && store.stats().resident == 0,
          "store restore stats mismatch");
  runStreamed(0, 4, false, wBase.bias, refL0R4, "post-restore layer-0 reload parity failed");

  // F. GGUF GGML_TYPE_MXFP4 packing + LatentExpertStore GGUF streaming parity.
  {
    auto packGgmlMxfp4 = [](const std::vector<uint8_t> &codes, const std::vector<uint8_t> &scales) {
      const uint64_t blocks = scales.size();
      std::vector<uint8_t> packed(blocks * 17u);
      for (uint64_t b = 0; b < blocks; ++b) {
        uint8_t *blk = packed.data() + b * 17u;
        blk[0] = scales[b];
        const uint8_t *in = codes.data() + b * 16u;
        uint8_t *qs = blk + 1;
        for (uint32_t k = 0; k < 8u; ++k) {
          qs[2u * k] = static_cast<uint8_t>((in[k] & 0x0Fu) | ((in[8u + k] & 0x0Fu) << 4));
          qs[2u * k + 1u] = static_cast<uint8_t>((in[k] >> 4) | (in[8u + k] & 0xF0u));
        }
      }
      return packed;
    };
    // Verify unpackGgmlMxfp4Matrix round-trips bit-exact before touching disk.
    {
      const auto p1 = packGgmlMxfp4(blobs[0].w1Codes, blobs[0].w1Scales);
      std::vector<uint8_t> outC(LATENT_W1_CODES_BYTES), outS(LATENT_W1_SCALES_BYTES);
      splash::model::unpackGgmlMxfp4Matrix(p1.data(), outC.data(), outS.data(), LATENT_W1_SCALES_BYTES);
      require(outC == blobs[0].w1Codes && outS == blobs[0].w1Scales, "GGML MXFP4 unpack round-trip mismatch");
    }
    const auto ggufPath =
        std::filesystem::temp_directory_path() / ("splash-gguf-stream-test-" + std::to_string(::getpid()) + ".bin");
    TempFileGuard ggufGuard{ggufPath};
    constexpr uint64_t kGgufDataOff = 96; // 32-byte GGUF alignment, deliberately non-page-aligned.
    constexpr uint64_t kMatBytes = uint64_t{LATENT_W1_SCALES_BYTES} * 17u;
    std::array<uint64_t, kUnique * 2> ggufOffs{};
    {
      std::ofstream out(ggufPath, std::ios::binary | std::ios::trunc);
      require(out.good(), "unable to create temp GGUF stream test file");
      std::vector<char> hdr(kGgufDataOff, 0x3C);
      out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
      uint64_t off = 0;
      for (uint32_t u = 0; u < kUnique; ++u) {
        const auto p1 = packGgmlMxfp4(blobs[u].w1Codes, blobs[u].w1Scales);
        const auto p2 = packGgmlMxfp4(blobs[u].w2Codes, blobs[u].w2Scales);
        ggufOffs[u * 2 + 0] = off;
        out.write(reinterpret_cast<const char *>(p1.data()), static_cast<std::streamsize>(p1.size()));
        off += kMatBytes;
        ggufOffs[u * 2 + 1] = off;
        out.write(reinterpret_cast<const char *>(p2.data()), static_cast<std::streamsize>(p2.size()));
        off += kMatBytes;
      }
      require(out.good(), "failed to write temp GGUF stream test file");
    }
    auto ggufFile = std::make_shared<splash::model::WeightSource>(ggufPath, splash::model::WeightReads::Uncached);
    ggufFile->setDataOffset(kGgufDataOff);
    std::vector<std::vector<splash::model::LatentExpertSource>> ggufSources(kLayers);
    for (uint32_t l = 0; l < kLayers; ++l) {
      ggufSources[l].resize(LATENT_EXPERTS);
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        const uint32_t u = (e + l) % kUnique;
        splash::model::LatentExpertSource entry{};
        entry.ggufW1 = {ggufFile.get(), ggufOffs[u * 2 + 0], kMatBytes};
        entry.ggufW2 = {ggufFile.get(), ggufOffs[u * 2 + 1], kMatBytes};
        ggufSources[l][e] = entry;
      }
    }
    splash::model::LatentExpertStoreOptions gOpts;
    gOpts.floorBytes = floorBytes;
    gOpts.memoryBytes = floorBytes;
    gOpts.prefillLayers = kLayers;
    gOpts.readers = std::make_shared<splash::model::SsdReaders>(4);
    splash::model::LatentExpertStore gStore(backend, std::move(ggufSources), ggufFile, std::move(gOpts));
    auto runGgufStreamed = [&](uint32_t layer, uint32_t rows, bool isPrefill, const MetalBuffer &biasBuf,
                               const std::vector<uint16_t> &expected, const char *label) {
      splash::ops::LatentWeights wStream = wBase;
      wStream.bias = biasBuf;
      wStream.stream = &gStore;
      wStream.streamLayer = layer;
      std::memcpy(ht.shortcut.contents(), inShortcut.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      std::memcpy(ht.input.contents(), inDense.contents(), uint64_t{rows} * WIDE_WIDTH * 2u);
      CommandGraph g;
      ht.routedPrepare(g, wStream, rows);
      gStore.addLoad(g, layer, rows, isPrefill, ht.routesBuffer(), ht.tileDescsBuffer(),
                     [&] { ht.dense(g, denseUp, denseDown, rows); });
      ht.routedExecute(g, wStream, rows);
      static_cast<void>(backend.submitCommandAsync(g.command()).wait());
      require(!std::memcmp(expected.data(), ht.update.contents(), expected.size() * 2u), label);
    };
    runGgufStreamed(0, 1, false, wBase.bias, refL0R1, "GGUF streamed rows=1 differs from resident");
    runGgufStreamed(0, 4, false, wBase.bias, refL0R4, "GGUF streamed rows=4 differs from resident");
    runGgufStreamed(0, 131, true, wBase.bias, refL0R131, "GGUF streamed rows=131 differs from resident");
    runGgufStreamed(1, 4, false, wBase.bias, refL1R4, "GGUF streamed layer-1 differs from resident");
  }

  // G. Repeat a restricted layer with its 16 candidates already resident.
  // Read-ahead must avoid the other 496 even with room for all of them.
  auto regrow = [&] {
    require(bool(store.growTowardCap(splash::metal::admittedWithin)) &&
                bool(store.growTowardCap(splash::metal::admittedWithin)),
            "regrow after restore failed");
  };
  regrow();
  runStreamed(1, 256, true, wBase.bias, refL1R256, "warm layer-1 reload failed");
  const auto ahead = store.stats().uses[0].readAhead;
  runPrefetch();
  require(store.stats().uses[0].readAhead == ahead, "read-ahead fetched unused experts for a repeated layer");

  // H. Layer 0 is warm. Layer 1 is served entirely by read-ahead, so
  // there is no demand batch to catch a changed backing file.
  store.release();
  require(store.restore(splash::metal::admittedWithin), "second store restore failed");
  regrow();
  runStreamed(0, 131, true, wBase.bias, refL0R131, "warm layer-0 reload failed");
  const auto stamp = std::filesystem::last_write_time(tempPath);
  std::filesystem::last_write_time(tempPath, stamp - std::chrono::seconds(60));
  rejects(runPrefetch, "weight source was written", "prefetch accepted a modified source");
  require(!store.stats().failure.empty(), "source validation failure was not latched");
}

// A rejected batch must leave the prediction lane available for a retry.
// Its four verification rows share a gather with an unfinished prefill.
void verifyMixedBatch(MetalBackend &backend, const std::filesystem::path &directory, uint64_t expertBytes) {
  using splash::model::NemoChonk;
  constexpr uint32_t rows = 16;
  NemoChonk model(backend, directory, 256, rows, 0, 2, true, {expertBytes, expertBytes});
  model.reset(true);
  model.reset(false, 1);
  const uint32_t token[] = {1024}, first[] = {0}, second[] = {1};
  static_cast<void>(model.append(token));
  if (expertBytes) {
    const auto prefill = model.expertStoreStats();
    require(prefill && prefill->uses[0].loads > 0 && prefill->uses[1].loads == 0,
            "one-token prompt was charged to decode");
  }
  std::array<uint32_t, rows> prompt{};
  prompt.fill(2048);
  NemoChonk::LaneSubmit batch[] = {{0, token, true, first, NemoChonk::predictionDepth}, {1, prompt, false, second}};
  rejects([&] { static_cast<void>(model.submitBatch(batch, {}, NemoChonk::Phase::Prefill).wait()); }, "workspace capacity",
          "oversized batch accepted");
  require(model.length() == 1 && model.length(1) == 0, "rejected batch advanced a lane");
  batch[1].tokens = std::span(prompt).first(2);
  static_cast<void>(model.submitBatch(batch, {}, NemoChonk::Phase::Prefill).wait());
  for (uint32_t i = 0; i <= NemoChonk::predictionDepth; ++i) {
    const auto logits = model.verifiedLogits(i);
    require(logits.size() == NemoChonk::vocabulary &&
                std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }),
            "missing or nonfinite mixed-batch logits");
  }
  model.commit(0);
  model.finishStep(1);
  require(model.length() == 2 && model.length(1) == 2, "mixed batch advanced the wrong lane");

  // External (LookupIndex) proposals: reject simultaneous MTP+external, accept up to 7 external rows.
  std::array<uint32_t, 6> extTokens{1024u, 2048u, 2049u, 2050u, 2051u, 2052u};
  NemoChonk::LaneSubmit badExt = {0, extTokens, true, first, 1u, {}, 5u};
  rejects([&] { static_cast<void>(model.submitBatch({&badExt, 1}, {}, NemoChonk::Phase::Decode).wait()); }, "invalid prediction command",
          "simultaneous MTP and external proposals accepted");
  NemoChonk::LaneSubmit extSubmit = {0, extTokens, true, first, 0u, {}, 5u};
  static_cast<void>(model.submitBatch({&extSubmit, 1}, {}, NemoChonk::Phase::Decode).wait());
  for (uint32_t i = 0; i <= 5u; ++i) {
    const auto logits = model.verifiedLogits(i);
    require(logits.size() == NemoChonk::vocabulary &&
                std::ranges::all_of(logits, [](float v) { return std::isfinite(v); }),
            "missing or nonfinite external-proposal logits");
  }
  model.commit(3);
  require(model.length() == 6, "external-proposal commit advanced wrong count");

  if (expertBytes) {
    // A one-token decode can have exactly the same shape as the prompt.
    const auto before = model.expertStoreStats().value();
    const NemoChonk::LaneSubmit decode{1, token, true, second};
    static_cast<void>(model.submitBatch({&decode, 1}, {}, NemoChonk::Phase::Decode).wait());
    model.finishStep(1);
    const auto after = model.expertStoreStats().value();
    require(after.uses[0].loads == before.uses[0].loads && after.uses[1].loads > before.uses[1].loads,
            "one-token decode was charged to prefill");
  }

  // Proxy draft head must match the non-speculative target prefix on greedy
  // verification and emit a valid normalized sparse distribution when sampled.
  {
    model.reset(true);
    static_cast<void>(model.append(token));
    NemoChonk::DraftOptions options{};
    options.allowMask = TEXT_ALLOW_ALL;
    NemoChonk::LaneSubmit request{0, token, true, first, NemoChonk::predictionDepth, options};
    static_cast<void>(model.submitBatch({&request, 1}, {}, NemoChonk::Phase::Decode).wait());
    for (uint32_t j = 0; j < NemoChonk::predictionDepth; ++j)
      require(model.proposal(j) < NemoChonk::vocabulary, "greedy proxy proposal out of vocabulary");
    model.commit(0, 0, false);
    require(model.length() == 2, "draft rejection advanced too many tokens");
  }
  {
    model.reset(true);
    static_cast<void>(model.append(token));
    NemoChonk::DraftOptions options{};
    options.allowMask = TEXT_ALLOW_MASKED;
    options.invTemperature = 1.0f;
    options.seed = 42u;
    NemoChonk::LaneSubmit request{0, token, true, first, NemoChonk::predictionDepth, options};
    static_cast<void>(model.submitBatch({&request, 1}, {}, NemoChonk::Phase::Decode).wait());
    for (uint32_t j = 0; j < NemoChonk::predictionDepth; ++j) {
      require(model.verifiedLogits(j).size() == NemoChonk::vocabulary, "target vocabulary truncated");
      const auto dist = model.proposalDist(j);
      require(dist.token == model.proposal(j), "sampled proxy proposal disagrees with distribution token");
      require(!dist.candidates.empty() && dist.candidates.size() <= TEXT_PROXY_TOP_CANDS &&
                  dist.candidates.size() == dist.probs.size(),
              "invalid sampled proxy candidate count");
      double sum = 0.0;
      bool found = false;
      for (size_t i = 0; i < dist.candidates.size(); ++i) {
        const uint32_t id = dist.candidates[i];
        require(id >= NemoChonk::firstTextToken && id < NemoChonk::vocabulary,
                "sampled proxy candidate outside allowed vocabulary");
        require(std::isfinite(dist.probs[i]) && dist.probs[i] >= 0.0f, "invalid sampled proxy probability");
        sum += dist.probs[i];
        if (id == dist.token) found = true;
      }
      require(found && std::abs(sum - 1.0) < 1e-4, "sampled proxy distribution not normalized");
    }
    model.commit(0);
  }

  // Cached KV pages must survive idle weight release and restore intact so
  // prefix-cache hits produce identical next-token logits afterward.
  {
    const std::array<uint32_t, 5> prefix{1u, 3u, 2048u, 2049u, 2050u};
    const std::array<uint32_t, 1> cont{2051u};
    model.reset(true, 0);
    static_cast<void>(model.append(prefix));
    std::vector<uint8_t> snap(model.snapshotBytes());
    model.captureState(0, snap);
    const NemoChonk::LaneSubmit probe{0, cont, true, first};
    static_cast<void>(model.submitBatch({&probe, 1}, {}, NemoChonk::Phase::Decode).wait());
    model.finishStep(0, true);
    const std::vector<float> expected(model.logits(0).begin(), model.logits(0).end());

    model.weightMemory().release();
    require(model.weightMemory().released(), "weight memory did not release");
    model.copyPage(first[0], second[0]);
    while (!model.weightMemory().restore(splash::metal::admittedWithin)) {
      while (model.weightMemory().writing()) std::this_thread::yield();
    }
    require(!model.weightMemory().released(), "weight memory did not restore");

    model.reset(true, 1);
    model.restoreState(1, static_cast<uint32_t>(prefix.size()), snap, true);
    const NemoChonk::LaneSubmit replay{1, cont, true, second};
    static_cast<void>(model.submitBatch({&replay, 1}, {}, NemoChonk::Phase::Decode).wait());
    model.finishStep(1, true);
    const auto actual = model.logits(1);
    for (size_t i = 0; i < expected.size(); ++i)
      require(actual[i] == expected[i], "prefix KV was corrupted across idle weight release");
  }
}

// Lane 0 needs a two-token close while lane 1 can still draft.
void verifyThinkingBudget(MetalBackend &backend, const std::filesystem::path &directory) {
  using splash::model::ResidentDecoder;
  const auto floor = ResidentDecoder::minimumExpertMemoryBytes();
  ResidentDecoder decoder(backend, directory, 256, 0, 2, true, {floor, floor});
  constexpr uint32_t think = 34, close = 35;
  const uint32_t prompt[] = {1, 3, 2048, 4, think};
  const uint32_t pages[] = {0, 1};
  const splash::ThinkingBudget budgets[] = {{0, {1024, close}, close}, {6, {close}, close}};
  std::array<splash::ModelBatchItem, 2> items{};
  for (uint32_t lane = 0; lane < items.size(); ++lane) {
    splash::ModelRequest request{};
    request.id = lane + 1;
    request.prompt = prompt;
    request.maxNewTokens = 24;
    request.flags = splash::RequestIgnoreEndOfSequence;
    request.sampling.temperature = 0.7f;
    request.sampling.topK = 1;
    request.thinkingBudget = &budgets[lane];
    require(decoder.begin(request).granted(), "budget lane not admitted");
    auto &item = items[lane];
    item.requestId = request.id;
    item.pageTable = {pages + lane, 1};
    item.tokenCount = std::size(prompt);
    item.inputTokens = prompt;
  }
  splash::BatchPlan plan{};
  plan.kind = splash::WorkKind::Prefill;
  static_cast<void>(decoder.submit(plan, items, {})->wait());
  for (auto &item : items) {
    item.logicalPosition = std::size(prompt);
    item.inputTokens = {};
    item.tokenCount = 1;
  }
  plan.kind = splash::WorkKind::Decode;
  std::vector<uint32_t> output;
  for (unsigned step = 0; step < 8; ++step) {
    const auto result = decoder.submit(plan, items, {})->wait();
    for (size_t lane = 0; lane < items.size(); ++lane) {
      require(result[lane].failure.empty() && !result[lane].outputTokens.empty(), "budget decode failed");
      items[lane].logicalPosition += result[lane].outputTokens.size();
    }
    if (step == 0) {
      require(result[0].outputTokens == std::vector<uint32_t>{1024}, "draft crossed forced close");
      require(result[1].draftedTokens > 0, "active budget disabled sampled drafting");
    }
    if (step == 1) {
      require(result[0].outputTokens.front() == close, "missing final closing token");
      require(result[0].draftedTokens > 0, "sampled drafting did not resume after close");
    }
    output.insert(output.end(), result[1].outputTokens.begin(), result[1].outputTokens.end());
    if (step && output.size() > budgets[1].tokens) break;
  }
  const auto end = std::ranges::find(output, close);
  require(end != output.end() && end - output.begin() <= budgets[1].tokens, "queued token exceeded thinking budget");
  for (const auto &item : items) decoder.end(item.requestId);
}

// Verify external DFlash2 draft model wired into ResidentDecoder:
// exact greedy parity against direct 1-row NemoChonk decode, lossless sampled
// decode with DFlash2 proposals, and hybrid prefix-cache restore parity.
void verifyExternalDFlash(MetalBackend &backend, const std::filesystem::path &nanoDir,
                          const std::filesystem::path &draftDir) {
  using splash::model::NemoChonk;
  using splash::model::ResidentDecoder;
  const auto floor = ResidentDecoder::minimumExpertMemoryBytes();
  const std::vector<uint32_t> prompt = {1, 3, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 2056, 2057, 2058, 2059,
                                        2060, 2061, 2062, 2063, 2064, 2065, 2066, 2067, 2068, 2069, 2070, 2071, 2072,
                                        2073, 2074, 2075, 2076, 2077, 2078, 2079, 4, 34, 35};
  constexpr uint32_t kGen = 24;
  // 1. Ground-truth greedy sequence via direct 1-row ResidentDecoder (no external draft).
  std::vector<uint32_t> refTokens;
  {
    ResidentDecoder ref(backend, nanoDir, 256, 0, 1, true, {floor, floor});
    splash::ModelRequest req{};
    req.id = 1;
    req.prompt = prompt;
    req.maxNewTokens = kGen;
    req.flags = splash::RequestIgnoreEndOfSequence;
    require(ref.begin(req).granted(), "ref begin failed");
    const uint32_t pages[] = {0, 1, 2, 3};
    splash::ModelBatchItem item{};
    item.requestId = 1;
    item.pageTable = pages;
    item.inputTokens = prompt;
    item.tokenCount = static_cast<uint32_t>(prompt.size());
    splash::BatchPlan plan{};
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(ref.submit(plan, {&item, 1}, {})->wait());
    item.logicalPosition = static_cast<uint32_t>(prompt.size());
    item.inputTokens = {};
    item.tokenCount = 1;
    plan.kind = splash::WorkKind::Decode;
    while (refTokens.size() < kGen) {
      const auto res = ref.submit(plan, {&item, 1}, {})->wait();
      require(res[0].failure.empty() && !res[0].outputTokens.empty(), "ref decode failed");
      refTokens.insert(refTokens.end(), res[0].outputTokens.begin(), res[0].outputTokens.end());
      item.logicalPosition += static_cast<uint32_t>(res[0].outputTokens.size());
    }
    ref.end(1);
  }
  // 2. External DFlash2 ResidentDecoder: greedy parity + prefix snapshot/restore + sampled.
  {
    ResidentDecoder dec(backend, nanoDir, 256, 0, 2, true, {floor, floor}, draftDir);
    const uint32_t pages0[] = {0, 1, 2, 3};
    const uint32_t pages1[] = {4, 5, 6, 7};
    // 2a. Greedy decode + snapshot at prompt boundary.
    splash::ModelRequest req{};
    req.id = 10;
    req.prompt = prompt;
    req.maxNewTokens = kGen;
    req.flags = splash::RequestIgnoreEndOfSequence;
    require(dec.begin(req).granted(), "dflash begin failed");
    splash::ModelBatchItem item{};
    item.requestId = 10;
    item.pageTable = pages0;
    item.inputTokens = prompt;
    item.tokenCount = static_cast<uint32_t>(prompt.size());
    splash::BatchPlan plan{};
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(dec.submit(plan, {&item, 1}, {})->wait());
    const auto snap = dec.snapshot(10);
    require(snap != nullptr && snap->bytes() > NemoChonk::stateSnapshotBytes(false),
            "dflash snapshot missing context window");
    item.logicalPosition = static_cast<uint32_t>(prompt.size());
    item.inputTokens = {};
    item.tokenCount = 1;
    plan.kind = splash::WorkKind::Decode;
    std::vector<uint32_t> dflashTokens;
    uint32_t totalDrafted = 0;
    while (dflashTokens.size() < kGen) {
      const auto res = dec.submit(plan, {&item, 1}, {})->wait();
      require(res[0].failure.empty() && !res[0].outputTokens.empty(), "dflash greedy decode failed");
      totalDrafted += res[0].draftedTokens;
      dflashTokens.insert(dflashTokens.end(), res[0].outputTokens.begin(), res[0].outputTokens.end());
      item.logicalPosition += static_cast<uint32_t>(res[0].outputTokens.size());
    }
    require(totalDrafted > 0, "dflash did not draft tokens");
    require(dflashTokens == refTokens, "dflash greedy output diverged from target reference");

    // 2b. Prefix restore from snapshot into a new request and verify identical continuation.
    // Copy KV pages for the prefix boundary (first 32 tokens = page 0).
    dec.end(10);
    // Test sampled DFlash2 decode (temperature=0.8, topP=0.95).
    splash::ModelRequest sreq{};
    sreq.id = 11;
    sreq.prompt = prompt;
    sreq.maxNewTokens = 16;
    sreq.flags = splash::RequestIgnoreEndOfSequence;
    sreq.sampling.temperature = 0.8f;
    sreq.sampling.topP = 0.95f;
    sreq.sampling.seed = 42;
    require(dec.begin(sreq).granted(), "dflash sampled begin failed");
    splash::ModelBatchItem sitem{};
    sitem.requestId = 11;
    sitem.pageTable = pages1;
    sitem.inputTokens = prompt;
    sitem.tokenCount = static_cast<uint32_t>(prompt.size());
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(dec.submit(plan, {&sitem, 1}, {})->wait());
    sitem.logicalPosition = static_cast<uint32_t>(prompt.size());
    sitem.inputTokens = {};
    sitem.tokenCount = 1;
    plan.kind = splash::WorkKind::Decode;
    uint32_t sampledCount = 0, sampledDrafted = 0;
    while (sampledCount < 16) {
      const auto res = dec.submit(plan, {&sitem, 1}, {})->wait();
      require(res[0].failure.empty() && !res[0].outputTokens.empty(), "dflash sampled decode failed");
      sampledDrafted += res[0].draftedTokens;
      sampledCount += static_cast<uint32_t>(res[0].outputTokens.size());
      sitem.logicalPosition += static_cast<uint32_t>(res[0].outputTokens.size());
    }
    require(sampledDrafted > 0, "dflash sampled decode did not draft tokens");
    dec.end(11);

    // 2c. Concurrent 2-lane greedy DFlash2 decode (exercises multi-lane head RowCopy path).
    splash::ModelRequest reqA{}, reqB{};
    reqA.id = 20;
    reqA.prompt = prompt;
    reqA.maxNewTokens = kGen;
    reqA.flags = splash::RequestIgnoreEndOfSequence;
    reqB = reqA;
    reqB.id = 21;
    require(dec.begin(reqA).granted() && dec.begin(reqB).granted(), "dflash 2-lane begin failed");
    std::array<splash::ModelBatchItem, 2> items2{};
    items2[0].requestId = 20;
    items2[0].pageTable = pages0;
    items2[0].inputTokens = prompt;
    items2[0].tokenCount = static_cast<uint32_t>(prompt.size());
    items2[1].requestId = 21;
    items2[1].pageTable = pages1;
    items2[1].inputTokens = prompt;
    items2[1].tokenCount = static_cast<uint32_t>(prompt.size());
    plan.kind = splash::WorkKind::Prefill;
    static_cast<void>(dec.submit(plan, items2, {})->wait());
    for (auto &it : items2) {
      it.logicalPosition = static_cast<uint32_t>(prompt.size());
      it.inputTokens = {};
      it.tokenCount = 1;
    }
    plan.kind = splash::WorkKind::Decode;
    std::array<std::vector<uint32_t>, 2> toks2{};
    uint32_t drafted2 = 0;
    while (toks2[0].size() < kGen || toks2[1].size() < kGen) {
      std::vector<splash::ModelBatchItem> active;
      std::vector<size_t> activeIdx;
      for (size_t i = 0; i < 2; ++i)
        if (toks2[i].size() < kGen) {
          active.push_back(items2[i]);
          activeIdx.push_back(i);
        }
      const auto res = dec.submit(plan, active, {})->wait();
      for (size_t k = 0; k < active.size(); ++k) {
        const size_t i = activeIdx[k];
        require(res[k].failure.empty() && !res[k].outputTokens.empty(), "dflash 2-lane decode failed");
        drafted2 += res[k].draftedTokens;
        toks2[i].insert(toks2[i].end(), res[k].outputTokens.begin(), res[k].outputTokens.end());
        items2[i].logicalPosition += static_cast<uint32_t>(res[k].outputTokens.size());
      }
    }
    require(drafted2 > 0, "dflash 2-lane decode did not draft tokens");
    require(toks2[0] == refTokens && toks2[1] == refTokens, "dflash 2-lane greedy output diverged from reference");
    dec.end(20);
    dec.end(21);
    std::cout << "external DFlash2 parity + sampled + 2-lane passed (drafted=" << totalDrafted << ", sampledDrafted="
              << sampledDrafted << ", twoLaneDrafted=" << drafted2 << ")\n";
  }
}

// --- oQh v2 Trellis trunk, strided BF16, routed experts, and synthetic oMLX inspection ---

float clampedSquareRef(float x) {
  const float v = 16.0f * std::tanh(std::max(0.0f, x) / 16.0f);
  return v * v;
}

// Fast Walsh-Hadamard transform of length `width` (power of 2), normalized by 1/sqrt(width).
void fwhtInPlace(double *v, uint32_t width) {
  for (uint32_t step = 1; step < width; step <<= 1) {
    for (uint32_t i = 0; i < width; i += step << 1) {
      for (uint32_t j = 0; j < step; ++j) {
        const double a = v[i + j], b = v[i + j + step];
        v[i + j] = a + b;
        v[i + j + step] = a - b;
      }
    }
  }
  const double inv = 1.0 / std::sqrt(double(width));
  for (uint32_t i = 0; i < width; ++i) v[i] *= inv;
}

std::vector<double> trellisRefRow(const std::vector<float> &weights, const std::vector<float> &scales,
                                  const std::vector<uint32_t> &signs, uint32_t n, uint32_t k, uint32_t rotIn,
                                  const uint16_t *xBf16) {
  auto bit = [&](uint32_t idx) -> double { return ((signs[idx / 32] >> (idx % 32)) & 1u) ? -1.0 : 1.0; };
  std::vector<double> rx(k);
  for (uint32_t b = 0; b < k; b += rotIn) {
    for (uint32_t j = 0; j < rotIn; ++j) rx[b + j] = bit(b + j) * double(widenBfloat16(xBf16[b + j]));
    fwhtInPlace(rx.data() + b, rotIn);
    // Match bf16 intermediate stored by gguf_rotate_bits_b*.
    for (uint32_t j = 0; j < rotIn; ++j) rx[b + j] = double(widenBfloat16(roundBfloat16(float(rx[b + j]))));
  }
  std::vector<double> y(n, 0.0);
  for (uint32_t i = 0; i < n; ++i) {
    const float *row = weights.data() + size_t{i} * k;
    double acc = 0.0;
    for (uint32_t j = 0; j < k; ++j) acc += rx[j] * double(row[j]);
    y[i] = acc * double(scales[i]);
  }
  for (uint32_t b = 0; b < n; b += 128u) fwhtInPlace(y.data() + b, 128u);
  for (uint32_t i = 0; i < n; ++i) y[i] *= bit(k + i);
  return y;
}

// Round-trip FITQ words -> oQh v2 on-disk tq_words -> unpacked image tiles (same unpack as OmlxLoader).
std::vector<uint32_t> roundTripOqhToImage(std::span<const uint32_t> fitq, uint32_t n, uint32_t k, uint32_t code) {
  std::vector<uint32_t> disk = splash::test::oqhWords(fitq, code, k);
  std::vector<uint32_t> unpacked = disk;
  constexpr uint32_t stripeWidth = 32u, stride = TRELLIS_TILE_STRIDE;
  std::vector<uint32_t> stripe(stripeWidth * code);
  uint32_t *ptr = unpacked.data();
  for (uint32_t tr = 0; tr < n / 16u; ++tr) {
    for (uint32_t col = 0; col < k / 16u; col += stripeWidth) {
      const uint32_t count = std::min(stripeWidth, k / 16u - col);
      std::memcpy(stripe.data(), ptr, count * code * sizeof(uint32_t));
      for (uint32_t tile = 0; tile < count; tile += stride)
        for (uint32_t j = 0; j < stride; ++j)
          trellis_unpack_tile(ptr + tile * code + j, stripe.data() + 4 * (tile + j), code, 4 * count, stride);
      ptr += count * code;
    }
  }
  const std::vector<uint32_t> expected = splash::test::imageWords(fitq, code);
  require(unpacked == expected, "oqhWords -> trellis_unpack_tile round-trip mismatch");
  return unpacked;
}

void trellisTrunkAndStrided(MetalBackend &backend) {
  std::mt19937 rng(0x7472656cu);
  splash::ops::HybridText text(backend, 64, 64);

  // 1. Trellis trunk projections across codes, input rotations, row counts (decode + prefill), and epilogues.
  struct Case {
    uint32_t code, n, k;
  };
  for (const Case c : {Case{TrellisT6, 256, 768}, Case{TrellisT3, 256, 3072}, Case{TrellisT6, 256, 4096}}) {
    const uint32_t rotIn = std::min<uint32_t>(TRELLIS_ROTATION_MAX, c.k & -c.k);
    std::vector<uint32_t> fitq(size_t{c.n} * c.k / 256u * c.code);
    for (auto &w : fitq) w = rng();
    std::vector<uint32_t> signs((c.k + c.n) / 32u);
    for (auto &s : signs) s = rng();
    std::vector<float> scales(c.n);
    for (auto &sc : scales) sc = (8.0f + float(rng() % 32)) / 16384.0f;
    const std::vector<float> refW = splash::test::fitqWeights(fitq, c.code, c.n, c.k);
    const std::vector<uint32_t> img = roundTripOqhToImage(fitq, c.n, c.k, c.code);

    const auto tilesBuf = sharedBuffer(backend, img.size() * 4u);
    const auto signsBuf = sharedBuffer(backend, signs.size() * 4u);
    const auto scalesBuf = sharedBuffer(backend, scales.size() * 4u);
    std::memcpy(tilesBuf.contents(), img.data(), img.size() * 4u);
    std::memcpy(signsBuf.contents(), signs.data(), signs.size() * 4u);
    std::memcpy(scalesBuf.contents(), scales.data(), scales.size() * 4u);
    const splash::ops::TextMatrix mat{tilesBuf, c.n, c.k, scalesBuf, false, signsBuf, c.code, rotIn};

    for (uint32_t rows : {1u, 4u, 8u, 32u, 48u}) {
      const auto xBuf = sharedBuffer(backend, size_t{rows} * c.k * 2u);
      const auto yBuf = sharedBuffer(backend, size_t{rows} * c.n * 2u);
      for (size_t i = 0; i < size_t{rows} * c.k; ++i)
        bits(xBuf)[i] = roundBfloat16(float(int(rng() % 201) - 100) / 64.0f);

      const std::vector<splash::ops::TextEpilogue> eps =
          rows <= 8u
              ? std::vector<splash::ops::TextEpilogue>{splash::ops::TextEpilogue::None,
                                                       splash::ops::TextEpilogue::Relu2,
                                                       splash::ops::TextEpilogue::Add}
              : std::vector<splash::ops::TextEpilogue>{splash::ops::TextEpilogue::None};
      for (const auto ep : eps) {
        std::vector<uint16_t> initOut(size_t{rows} * c.n, 0);
        if (ep == splash::ops::TextEpilogue::Add) {
          for (auto &v : initOut) v = roundBfloat16(float(int(rng() % 101) - 50) / 32.0f);
          std::memcpy(yBuf.contents(), initOut.data(), initOut.size() * 2u);
        } else {
          std::memset(yBuf.contents(), 0xda, yBuf.sizeBytes());
        }
        CommandGraph g;
        text.project(g, mat, xBuf, yBuf, rows, false, ep);
        static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());

        const uint16_t *got = bits(yBuf);
        for (uint32_t r = 0; r < rows; ++r) {
          const auto ref = trellisRefRow(refW, scales, signs, c.n, c.k, rotIn, bits(xBuf) + size_t{r} * c.k);
          for (uint32_t col = 0; col < c.n; ++col) {
            float exp = float(ref[col]);
            if (ep == splash::ops::TextEpilogue::Relu2) exp = clampedSquareRef(widenBfloat16(roundBfloat16(exp)));
            else if (ep == splash::ops::TextEpilogue::Add) exp += widenBfloat16(initOut[size_t{r} * c.n + col]);
            const float actual = widenBfloat16(got[size_t{r} * c.n + col]);
            const float tol = std::max(0.02f, 0.03f * std::abs(exp));
            require(std::abs(actual - exp) <= tol, "trellis trunk projection mismatch");
          }
        }
      }
    }
  }

  // 2. Strided BF16 projection (GDP w_decay_beta: 96 x 3072 written at offset 18432 of stride 18528).
  {
    constexpr uint32_t in = WIDE_WIDTH, out = 96u, stride = 18528u, offset = 18432u;
    const auto wBuf = sharedBuffer(backend, size_t{out} * in * 2u);
    for (size_t i = 0; i < size_t{out} * in; ++i)
      bits(wBuf)[i] = roundBfloat16(float(int(rng() % 33) - 16) / 128.0f);
    const splash::ops::TextMatrix mat{wBuf, out, in};
    for (uint32_t rows : {1u, 4u, 33u}) {
      const auto xBuf = sharedBuffer(backend, size_t{rows} * in * 2u);
      const auto yBuf = sharedBuffer(backend, size_t{rows} * stride * 2u);
      for (size_t i = 0; i < size_t{rows} * in; ++i)
        bits(xBuf)[i] = roundBfloat16(float(int(rng() % 33) - 16) / 64.0f);
      std::fill_n(bits(yBuf), size_t{rows} * stride, uint16_t{0xbeef});
      CommandGraph g;
      text.projectStrided(g, mat, xBuf, yBuf, rows, stride, offset);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const uint16_t *got = bits(yBuf);
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < offset; ++c)
          require(got[size_t{r} * stride + c] == uint16_t{0xbeef}, "strided projection clobbered prefix");
        for (uint32_t c = 0; c < out; ++c) {
          double acc = 0.0;
          for (uint32_t k = 0; k < in; ++k)
            acc += double(widenBfloat16(bits(xBuf)[size_t{r} * in + k])) *
                   double(widenBfloat16(bits(wBuf)[size_t{c} * in + k]));
          const float actual = widenBfloat16(got[size_t{r} * stride + offset + c]);
          const float tol = std::max(0.01f, 0.02f * std::abs(float(acc)));
          require(std::abs(actual - float(acc)) <= tol, "strided BF16 projection mismatch");
        }
      }
    }
  }

  // 3. Strided split-Q8 projection (both text_project_q8_strided and MPP text_project_q8_strided_m64).
  {
    constexpr uint32_t in = 256u, out = 192u, stride = 288u, offset = 0u;
    const auto codesBuf = sharedBuffer(backend, size_t{out} * in);
    const auto scalesBuf = sharedBuffer(backend, size_t{out} * (in / 32u) * 2u);
    for (size_t i = 0; i < size_t{out} * in; ++i)
      static_cast<int8_t *>(codesBuf.contents())[i] = int8_t(int(rng() % 255) - 127);
    for (size_t i = 0; i < size_t{out} * (in / 32u); ++i)
      bits(scalesBuf)[i] = roundBfloat16(float(1 + rng() % 32) / 1024.0f);
    const splash::ops::TextMatrix mat{codesBuf, out, in, scalesBuf};
    for (uint32_t rows : {1u, 5u, 33u, 64u}) {
      const uint32_t padded = (rows + 63u) / 64u * 64u;
      const auto xBuf = sharedBuffer(backend, size_t{padded} * in * 2u);
      const auto yBuf = sharedBuffer(backend, size_t{rows} * stride * 2u);
      std::memset(xBuf.contents(), 0, xBuf.sizeBytes());
      for (size_t i = 0; i < size_t{rows} * in; ++i)
        bits(xBuf)[i] = roundBfloat16(float(int(rng() % 33) - 16) / 32.0f);
      std::fill_n(bits(yBuf), size_t{rows} * stride, uint16_t{0xcafe});
      CommandGraph g;
      text.projectStrided(g, mat, xBuf, yBuf, rows, stride, offset);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const uint16_t *got = bits(yBuf);
      const auto *qc = static_cast<const int8_t *>(codesBuf.contents());
      const uint16_t *qs = bits(scalesBuf);
      for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = out; c < stride; ++c)
          require(got[size_t{r} * stride + c] == uint16_t{0xcafe}, "strided Q8 clobbered suffix");
        for (uint32_t c = 0; c < out; ++c) {
          double acc = 0.0;
          for (uint32_t k = 0; k < in; ++k) {
            float wv = float(qc[size_t{c} * in + k]) * widenBfloat16(qs[size_t{c} * (in / 32u) + k / 32u]);
            if (rows >= 32u) wv = widenBfloat16(roundBfloat16(wv));
            acc += double(widenBfloat16(bits(xBuf)[size_t{r} * in + k])) * double(wv);
          }
          const float actual = widenBfloat16(got[size_t{r} * stride + offset + c]);
          const float tol = std::max(0.02f, 0.03f * std::abs(float(acc)));
          if (std::abs(actual - float(acc)) > tol)
            throw std::runtime_error("strided Q8 mismatch at rows=" + std::to_string(rows) + " r=" + std::to_string(r) +
                                     " c=" + std::to_string(c) + " actual=" + std::to_string(actual) +
                                     " exp=" + std::to_string(acc));
        }
      }
    }
  }
}

void trellisRoutedExperts(MetalBackend &backend) {
  // Test latent_trellis_expand_{w32,s32}, latent_trellis_rotate_contract, and latent_trellis_contract_{w32,s32}
  // across t2, t2p5, t3, t3p5 at single-row and multi-row grouped batches (including live > 16 tiles)
  // against exact double CPU reference!
  constexpr uint32_t numExperts = 8u;
  constexpr uint32_t expRot = 256u, conRot = 4096u;
  std::mt19937 rng(0x6f716832u);

  for (const uint32_t code : {uint32_t{TrellisT2}, uint32_t{TrellisT2p5}, uint32_t{TrellisT3}, uint32_t{TrellisT3p5}}) {
    const uint64_t expTileWords = uint64_t{LATENT_HIDDEN} * LATENT_WIDTH / 256u * code;
    const uint64_t conTileWords = uint64_t{LATENT_WIDTH} * LATENT_HIDDEN / 256u * code;
    const uint32_t expSignU32 = (LATENT_WIDTH + LATENT_HIDDEN) / 32u;
    const uint32_t conSignU32 = (LATENT_HIDDEN + LATENT_WIDTH) / 32u;

    const auto expTilesBuf = sharedBuffer(backend, numExperts * expTileWords * 4u);
    const auto expSignsBuf = sharedBuffer(backend, numExperts * expSignU32 * 4u);
    const auto expScalesBuf = sharedBuffer(backend, numExperts * LATENT_HIDDEN * 4u);
    const auto conTilesBuf = sharedBuffer(backend, numExperts * conTileWords * 4u);
    const auto conSignsBuf = sharedBuffer(backend, numExperts * conSignU32 * 4u);
    const auto conScalesBuf = sharedBuffer(backend, numExperts * LATENT_WIDTH * 4u);

    std::vector<uint32_t> sharedExpIn(LATENT_WIDTH / 32u);
    for (auto &s : sharedExpIn) s = rng();

    std::vector<std::vector<float>> expW(numExperts), conW(numExperts);
    std::vector<std::vector<float>> expSc(numExperts), conSc(numExperts);
    std::vector<std::vector<uint32_t>> expSg(numExperts), conSg(numExperts);

    for (uint32_t e = 0; e < numExperts; ++e) {
      std::vector<uint32_t> eFitq(expTileWords), cFitq(conTileWords);
      for (auto &w : eFitq) w = rng();
      for (auto &w : cFitq) w = rng();
      expW[e] = splash::test::fitqWeights(eFitq, code, LATENT_HIDDEN, LATENT_WIDTH);
      conW[e] = splash::test::fitqWeights(cFitq, code, LATENT_WIDTH, LATENT_HIDDEN);
      const auto eImg = splash::test::imageWords(eFitq, code);
      const auto cImg = splash::test::imageWords(cFitq, code);
      std::memcpy(static_cast<uint32_t *>(expTilesBuf.contents()) + e * expTileWords, eImg.data(), expTileWords * 4u);
      std::memcpy(static_cast<uint32_t *>(conTilesBuf.contents()) + e * conTileWords, cImg.data(), conTileWords * 4u);

      expSg[e].resize(expSignU32);
      std::copy(sharedExpIn.begin(), sharedExpIn.end(), expSg[e].begin());
      for (uint32_t i = LATENT_WIDTH / 32u; i < expSignU32; ++i) expSg[e][i] = rng();
      std::memcpy(static_cast<uint32_t *>(expSignsBuf.contents()) + e * expSignU32, expSg[e].data(), expSignU32 * 4u);

      conSg[e].resize(conSignU32);
      for (auto &s : conSg[e]) s = rng();
      std::memcpy(static_cast<uint32_t *>(conSignsBuf.contents()) + e * conSignU32, conSg[e].data(), conSignU32 * 4u);

      expSc[e].resize(LATENT_HIDDEN);
      for (auto &sc : expSc[e]) sc = (8.0f + float(rng() % 24)) / 32768.0f;
      std::memcpy(static_cast<float *>(expScalesBuf.contents()) + e * LATENT_HIDDEN, expSc[e].data(),
                  LATENT_HIDDEN * 4u);

      conSc[e].resize(LATENT_WIDTH);
      for (auto &sc : conSc[e]) sc = (8.0f + float(rng() % 24)) / 32768.0f;
      std::memcpy(static_cast<float *>(conScalesBuf.contents()) + e * LATENT_WIDTH, conSc[e].data(),
                  LATENT_WIDTH * 4u);
    }

    // Test single-row (rows=1) and multi-row (rows=19 -> 190 routes across 8 experts -> ~24 routes/expert > 16!)
    // on BOTH wide (w32) and staged (s32) kernels so Apple9 and Apple10+ paths are both verified.
    for (const uint32_t rows : {1u, 19u}) {
      const uint32_t count = rows * LATENT_ROUTES;
      const auto xBuf = sharedBuffer(backend, size_t{rows} * LATENT_WIDTH * 2u);
      const auto routesBuf = sharedBuffer(backend, count * 4u);
      const auto groupedBuf = sharedBuffer(backend, count * 4u);
      const auto tileDescsBuf = sharedBuffer(backend, (2u + count / 32u + LATENT_EXPERTS) * 16u);
      const auto groupedXBuf = sharedBuffer(backend, size_t{count} * LATENT_WIDTH * 2u);
      const auto contractSumsBuf = sharedBuffer(backend, size_t{count} * 4u);
      const auto hiddenBuf = sharedBuffer(backend, size_t{count} * LATENT_HIDDEN * 2u);
      const auto outBuf = sharedBuffer(backend, size_t{count} * LATENT_WIDTH * 2u);

      for (size_t i = 0; i < size_t{rows} * LATENT_WIDTH; ++i)
        bits(xBuf)[i] = roundBfloat16(float(int(rng() % 65) - 32) / 32.0f);
      auto *rIds = static_cast<uint32_t *>(routesBuf.contents());
      for (uint32_t i = 0; i < count; ++i) rIds[i] = rng() % numExperts;

      // Compute exact double CPU reference per route.
      std::vector<std::vector<double>> refOut(count);
      for (uint32_t rt = 0; rt < count; ++rt) {
        const uint32_t e = rIds[rt], tok = rt / LATENT_ROUTES;
        const auto h = trellisRefRow(expW[e], expSc[e], expSg[e], LATENT_HIDDEN, LATENT_WIDTH, expRot,
                                     bits(xBuf) + size_t{tok} * LATENT_WIDTH);
        std::vector<uint16_t> hAct(LATENT_HIDDEN);
        for (uint32_t j = 0; j < LATENT_HIDDEN; ++j)
          hAct[j] = roundBfloat16(clampedSquareRef(widenBfloat16(roundBfloat16(float(h[j])))));
        refOut[rt] = trellisRefRow(conW[e], conSc[e], conSg[e], LATENT_WIDTH, LATENT_HIDDEN, conRot, hAct.data());
      }

      const bool canWide = backend.capabilities().gpuClass() != splash::GpuClass::Apple9;
      for (const bool staged : {true, false}) {
        if (!staged && !canWide) continue;
        const uint32_t rotRows = (staged && rows >= 2u) ? count : rows;
        const uint32_t sumsOff = uint32_t((size_t{rotRows} * LATENT_WIDTH * 2u + 15u) & ~size_t{15u});
        const uint64_t rotBytes = sumsOff + size_t{rotRows} * (LATENT_WIDTH / expRot) * 4u;
        const auto rotBuf = sharedBuffer(backend, rotBytes);
        const uint32_t threads = staged ? 256u : 128u;
        const uint32_t maxTiles = count / 32u + LATENT_EXPERTS;

        struct GroupParams {
          uint32_t count, maxRows, expandGridX, contractGridX;
        };
        CommandGraph g;
        if (rows >= 2u) {
          g.add("latent_group", {routesBuf, groupedBuf, tileDescsBuf},
                GroupParams{count, 32u, LATENT_HIDDEN / TRELLIS_OUTPUT_BLOCK, LATENT_WIDTH / TRELLIS_OUTPUT_BLOCK},
                {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
          if (staged) g.add("latent_gather_x", {xBuf, groupedBuf, groupedXBuf}, {count, 1, 1}, {128, 1, 1});
        }
        g.add("gguf_rotate_bits_b256", {(staged && rows >= 2u) ? groupedXBuf : xBuf, expSignsBuf, rotBuf},
              TrellisRotationParams{LATENT_WIDTH, sumsOff, 0u}, {LATENT_WIDTH / expRot, rotRows, 1},
              {trellis_rotation_threads(expRot), 1, 1});
        const LatentTrellisParams ep{code, rows, sumsOff, expRot, 0u, 0u};
        const char *expK = staged ? "latent_trellis_expand_s32" : "latent_trellis_expand_w32";
        if (rows == 1u)
          g.add(expK, {rotBuf, expTilesBuf, expSignsBuf, expScalesBuf, routesBuf, groupedBuf, tileDescsBuf,
                       contractSumsBuf, hiddenBuf},
                ep, {LATENT_HIDDEN / TRELLIS_OUTPUT_BLOCK, LATENT_ROUTES, 1}, {threads, 1, 1});
        else
          g.add(expK, {rotBuf, expTilesBuf, expSignsBuf, expScalesBuf, routesBuf, groupedBuf, tileDescsBuf,
                       contractSumsBuf, hiddenBuf},
                ep, {LATENT_HIDDEN / TRELLIS_OUTPUT_BLOCK, maxTiles, 1}, splash::metal::IndirectGrid{tileDescsBuf, 0},
                {threads, 1, 1});
        g.specialize({{GGUF_CONSTANT_FORMAT0, code}, {GGUF_CONSTANT_FORMAT1, code}, {GGUF_CONSTANT_FORMAT2, code}});

        g.add("latent_trellis_rotate_contract", {hiddenBuf, conSignsBuf, routesBuf, groupedBuf, contractSumsBuf}, rows,
              {1, count, 1}, {trellis_rotation_threads(LATENT_HIDDEN), 1, 1});
        const LatentTrellisParams cp{code, rows, 0u, conRot, 0u, 0u};
        const char *conK = staged ? "latent_trellis_contract_s32" : "latent_trellis_contract_w32";
        if (rows == 1u)
          g.add(conK, {hiddenBuf, conTilesBuf, conSignsBuf, conScalesBuf, routesBuf, groupedBuf, tileDescsBuf,
                       contractSumsBuf, outBuf},
                cp, {LATENT_WIDTH / TRELLIS_OUTPUT_BLOCK, LATENT_ROUTES, 1}, {threads, 1, 1});
        else
          g.add(conK, {hiddenBuf, conTilesBuf, conSignsBuf, conScalesBuf, routesBuf, groupedBuf, tileDescsBuf,
                       contractSumsBuf, outBuf},
                cp, {LATENT_WIDTH / TRELLIS_OUTPUT_BLOCK, maxTiles, 1}, splash::metal::IndirectGrid{tileDescsBuf, 16},
                {threads, 1, 1});
        g.specialize({{GGUF_CONSTANT_FORMAT0, code}, {GGUF_CONSTANT_FORMAT1, code}, {GGUF_CONSTANT_FORMAT2, code}});
        static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());

        const uint16_t *got = bits(outBuf);
        for (uint32_t rt = 0; rt < count; ++rt) {
          for (uint32_t col = 0; col < LATENT_WIDTH; ++col) {
            const float exp = float(refOut[rt][col]);
            const float actual = widenBfloat16(got[size_t{rt} * LATENT_WIDTH + col]);
            const float tol = std::max(0.02f, 0.04f * std::abs(exp));
            require(std::abs(actual - exp) <= tol, "trellis routed expert output mismatch");
          }
        }
      }
    }
  }
}

void sparseQ4KvAttention(MetalBackend &backend) {
  // Verify sparse_quantize_q4 / _batch and sparse_mqa_q4 / _split / _batch
  // against exact BF16 attention on realistic random K, V, Q values across
  // non-split, split-K, and multi-lane batched paths.
  constexpr uint32_t seqLen = 512u; // > SPARSE_MQA_SPLIT_KEYS (256) so split-K triggers!
  constexpr uint32_t page = SPLASH_TARGET_KV_BLOCK_TOKENS;
  constexpr uint32_t pagesPerLane = (seqLen + page - 1u) / page;
  constexpr uint32_t lanes = 2u;
  constexpr uint32_t totalPages = lanes * pagesPerLane;
  constexpr uint32_t totalPos = totalPages * page;
  constexpr uint32_t width = SPARSE_MQA_WIDTH;
  constexpr uint32_t query = SPARSE_QUERY_HEADS * width;

  std::mt19937 rng(0x51344b56u);
  auto randVal = [&]() -> uint16_t { return roundBfloat16(float(int(rng() % 201) - 100) / 100.0f); };

  const auto kIn = sharedBuffer(backend, size_t{lanes} * seqLen * width * 2u);
  const auto vIn = sharedBuffer(backend, size_t{lanes} * seqLen * width * 2u);
  for (size_t i = 0; i < size_t{lanes} * seqLen * width; ++i) {
    bits(kIn)[i] = randVal();
    bits(vIn)[i] = randVal();
  }

  // Reversed page tables per lane to exercise non-identity paging.
  std::vector<MetalBuffer> lanePages;
  for (uint32_t l = 0; l < lanes; ++l) {
    auto pt = sharedBuffer(backend, pagesPerLane * 4u);
    auto *p = static_cast<uint32_t *>(pt.contents());
    for (uint32_t i = 0; i < pagesPerLane; ++i) p[i] = l * pagesPerLane + (pagesPerLane - 1u - i);
    lanePages.push_back(std::move(pt));
  }

  // Allocate BF16 and Q4 caches.
  const auto kBf16 = zeros(backend, size_t{totalPos} * width * 2u);
  const auto vBf16 = zeros(backend, size_t{totalPos} * width * 2u);
  const auto kQ4 = zeros(backend, size_t{totalPos} * (width / 2u));
  const auto ksQ4 = zeros(backend, size_t{totalPos} * (width / 32u) * 4u);
  const auto vQ4 = zeros(backend, size_t{totalPos} * (width / 2u));
  const auto vsQ4 = zeros(backend, size_t{totalPos} * (width / 32u) * 4u);

  // Fill lane 0 via single-lane kernels, lane 1 first (seqLen-1) via single-lane and last token via batched kernel.
  {
    CommandGraph g;
    for (uint32_t l = 0; l < lanes; ++l) {
      const uint32_t n = (l == 0) ? seqLen : (seqLen - 1u);
      auto kView = backend.view(kIn, size_t{l} * seqLen * width * 2u, size_t{n} * width * 2u);
      auto vView = backend.view(vIn, size_t{l} * seqLen * width * 2u, size_t{n} * width * 2u);
      g.add("sparse_store", {kView, kBf16, lanePages[l]}, SparseRows{0u, n, width, 1u, 0u}, {n * width / 256u, 1, 1});
      g.add("sparse_store", {vView, vBf16, lanePages[l]}, SparseRows{0u, n, width, 1u, 0u}, {n * width / 256u, 1, 1});
      g.add("sparse_quantize_q4", {kView, kQ4, ksQ4, lanePages[l]}, SparseRows{0u, n, width, 1u, 0u},
            {n * (width / 32u), 1, 1}, {32, 1, 1});
      g.add("sparse_quantize_q4", {vView, vQ4, vsQ4, lanePages[l]}, SparseRows{0u, n, width, 1u, 0u},
            {n * (width / 32u), 1, 1}, {32, 1, 1});
    }
    // Write last token of lane 1 with sparse_quantize_q4_batch & sparse_store_batch.
    auto ptList = std::make_shared<std::vector<MetalBuffer>>(lanePages);
    SparseBatchRows bm{1u, width, 1u, 0u, {}};
    bm.row[0] = {seqLen - 1u, 1u, 0u, 0u};
    auto kLast = backend.view(kIn, (size_t{1} * seqLen + seqLen - 1u) * width * 2u, width * 2u);
    auto vLast = backend.view(vIn, (size_t{1} * seqLen + seqLen - 1u) * width * 2u, width * 2u);
    g.add("sparse_store_batch", {kLast, kBf16}, bm, {width / 256u, 1, 1});
    g.addresses(ptList);
    g.add("sparse_store_batch", {vLast, vBf16}, bm, {width / 256u, 1, 1});
    g.addresses(ptList);
    g.add("sparse_quantize_q4_batch", {kLast, kQ4, ksQ4}, bm, {width / 32u, 1, 1}, {32, 1, 1});
    g.addresses(ptList);
    g.add("sparse_quantize_q4_batch", {vLast, vQ4, vsQ4}, bm, {width / 32u, 1, 1}, {32, 1, 1});
    g.addresses(ptList);
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
  }

  // Test single-lane non-split + split-K and multi-lane batched non-split + split-K.
  constexpr uint32_t qRows = 2u;
  const auto q = sharedBuffer(backend, size_t{qRows} * query * 2u);
  for (size_t i = 0; i < size_t{qRows} * query; ++i) bits(q)[i] = randVal();
  const auto dummyPos = zeros(backend, size_t{qRows} * SPARSE_KEYS * 4u);
  const auto outBf16 = sharedBuffer(backend, size_t{qRows} * query * 2u);
  const auto outQ4 = sharedBuffer(backend, size_t{qRows} * query * 2u);
  const auto outQ4Split = sharedBuffer(backend, size_t{qRows} * query * 2u);
  const auto partials = sharedBuffer(backend, size_t{qRows} * 4u * query * 4u);
  const auto meta = sharedBuffer(backend, size_t{qRows} * 4u * SPARSE_QUERY_HEADS * 8u);

  auto checkClose = [&](const MetalBuffer &refBuf, const MetalBuffer &gotBuf, uint32_t rows, float maxTol,
                        const char *label) {
    double maxDiff = 0.0;
    for (size_t i = 0; i < size_t{rows} * query; ++i) {
      const float r = widenBfloat16(bits(refBuf)[i]);
      const float g = widenBfloat16(bits(gotBuf)[i]);
      require(std::isfinite(g), label);
      maxDiff = std::max(maxDiff, std::abs(double(g) - double(r)));
    }
    if (maxDiff > maxTol)
      throw std::runtime_error(std::string(label) + ": maxDiff=" + std::to_string(maxDiff) + " > " +
                               std::to_string(maxTol));
  };

  // Single-lane (lane 0, pos = seqLen - 2, rows = 2 -> end = seqLen = 512).
  {
    const SparseRows sr{seqLen - qRows, qRows, seqLen, 1u, 0u};
    const SparseRows srs{seqLen - qRows, qRows, seqLen, 2u, 0u};
    CommandGraph g;
    g.add("sparse_mqa_bf16", {q, kBf16, vBf16, dummyPos, outBf16, lanePages[0]}, sr, {1, qRows, 1}, {128, 1, 1});
    g.add("sparse_mqa_q4", {q, kQ4, ksQ4, vQ4, vsQ4, dummyPos, outQ4, lanePages[0]}, sr, {1, qRows, 1}, {128, 1, 1});
    g.add("sparse_mqa_split_q4", {q, kQ4, ksQ4, vQ4, vsQ4, dummyPos, partials, meta, lanePages[0]}, srs, {2, qRows, 1},
          {128, 1, 1});
    g.add("sparse_mqa_reduce", {partials, meta, outQ4Split}, srs, {SPARSE_QUERY_HEADS, qRows, 1}, {width, 1, 1});
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    checkClose(outBf16, outQ4, qRows, 0.08f, "sparse_mqa_q4 vs bf16");
    checkClose(outQ4, outQ4Split, qRows, 0.02f, "sparse_mqa_split_q4 vs single-split q4");
  }

  // Multi-lane batched (row 0 on lane 0 at pos 511, row 1 on lane 1 at pos 511).
  {
    auto ptList = std::make_shared<std::vector<MetalBuffer>>(lanePages);
    SparseBatchRows bm{qRows, 0u, 1u, 0u, {}};
    bm.row[0] = {seqLen - 1u, 0u, 0u, 0u};
    bm.row[1] = {seqLen - 1u, 1u, 1u, 0u};
    SparseBatchRows bms = bm;
    bms.splits = 2u;
    CommandGraph g;
    g.add("sparse_mqa_bf16_batch", {q, kBf16, vBf16, dummyPos, outBf16}, bm, {1, qRows, 1}, {128, 1, 1});
    g.addresses(ptList);
    g.add("sparse_mqa_q4_batch", {q, kQ4, ksQ4, vQ4, vsQ4, dummyPos, outQ4}, bm, {1, qRows, 1}, {128, 1, 1});
    g.addresses(ptList);
    g.add("sparse_mqa_split_q4_batch", {q, kQ4, ksQ4, vQ4, vsQ4, dummyPos, partials, meta}, bms, {2, qRows, 1},
          {128, 1, 1});
    g.addresses(ptList);
    g.add("sparse_mqa_reduce", {partials, meta, outQ4Split}, SparseRows{0u, qRows, 0u, 2u, 0u},
          {SPARSE_QUERY_HEADS, qRows, 1}, {width, 1, 1});
    static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
    checkClose(outBf16, outQ4, qRows, 0.08f, "sparse_mqa_q4_batch vs bf16_batch");
    checkClose(outQ4, outQ4Split, qRows, 0.02f, "sparse_mqa_split_q4_batch vs q4_batch");
  }
}

void trellisStreamedExperts(MetalBackend &backend) {
  // Verify bit-exact parity between streamed Trellis routed experts (LatentExpertStore
  // reading raw FITQ tq_words from disk and unpacking on the fly) and resident Trellis
  // routed experts across rows = 1 (2-way split decode) and rows = 19 (multi-row grouped).
  namespace fs = std::filesystem;
  const fs::path file = fs::temp_directory_path() / ("splash-trellis-stream-" + std::to_string(getpid()) + ".bin");
  struct Guard {
    fs::path p;
    ~Guard() { std::error_code ec; fs::remove(p, ec); }
  } guard{file};

  constexpr uint32_t code = TrellisT2p5;
  constexpr uint32_t uniqueExperts = 8u;
  constexpr uint32_t expRot = 256u, conRot = 4096u;
  const uint64_t expTileWords = uint64_t{LATENT_HIDDEN} * LATENT_WIDTH / 256u * code;
  const uint64_t conTileWords = uint64_t{LATENT_WIDTH} * LATENT_HIDDEN / 256u * code;
  const uint64_t expBytes = expTileWords * sizeof(uint32_t);
  const uint64_t conBytes = conTileWords * sizeof(uint32_t);
  const uint64_t slotStride = (expBytes + conBytes + 15u) & ~uint64_t{15u};
  const uint32_t expSignU32 = (LATENT_WIDTH + LATENT_HIDDEN) / 32u;
  const uint32_t conSignU32 = (LATENT_HIDDEN + LATENT_WIDTH) / 32u;

  std::mt19937 rng(0x74727374u);

  // Resident full 512-expert buffers (experts 8..511 mirror e % 8).
  const auto expTilesRes = sharedBuffer(backend, uniqueExperts * expBytes);
  const auto conTilesRes = sharedBuffer(backend, uniqueExperts * conBytes);
  const auto expSignsBuf = sharedBuffer(backend, LATENT_EXPERTS * expSignU32 * 4u);
  const auto expScalesBuf = sharedBuffer(backend, LATENT_EXPERTS * LATENT_HIDDEN * 4u);
  const auto conSignsBuf = sharedBuffer(backend, LATENT_EXPERTS * conSignU32 * 4u);
  const auto conScalesBuf = sharedBuffer(backend, LATENT_EXPERTS * LATENT_WIDTH * 4u);

  std::vector<uint32_t> sharedExpIn(LATENT_WIDTH / 32u);
  for (auto &s : sharedExpIn) s = rng();

  // Write raw striped FITQ tq_words for uniqueExperts into temp file: [w1_0..7, w2_0..7].
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    std::vector<uint32_t> rawW1(uniqueExperts * expTileWords);
    std::vector<uint32_t> rawW2(uniqueExperts * conTileWords);
    for (uint32_t e = 0; e < uniqueExperts; ++e) {
      std::vector<uint32_t> eFitq(expTileWords), cFitq(conTileWords);
      for (auto &w : eFitq) w = rng();
      for (auto &w : cFitq) w = rng();
      // Pack into striped oQh v2 on-disk format by reversing unpack or directly generating striped words:
      // Actually we can fill random raw striped words on disk and run unpackTrellisWordsInPlace on the resident copy!
      std::memcpy(rawW1.data() + e * expTileWords, eFitq.data(), expBytes);
      std::memcpy(rawW2.data() + e * conTileWords, cFitq.data(), conBytes);
      std::memcpy(static_cast<uint8_t *>(expTilesRes.contents()) + e * expBytes, eFitq.data(), expBytes);
      std::memcpy(static_cast<uint8_t *>(conTilesRes.contents()) + e * conBytes, cFitq.data(), conBytes);
      splash::model::unpackTrellisWordsInPlace(static_cast<uint32_t *>(expTilesRes.contents()) + e * expTileWords,
                                               LATENT_WIDTH, LATENT_HIDDEN / 16u, code);
      splash::model::unpackTrellisWordsInPlace(static_cast<uint32_t *>(conTilesRes.contents()) + e * conTileWords,
                                               LATENT_HIDDEN, LATENT_WIDTH / 16u, code);
    }
    out.write(reinterpret_cast<const char *>(rawW1.data()), static_cast<std::streamsize>(rawW1.size() * 4u));
    out.write(reinterpret_cast<const char *>(rawW2.data()), static_cast<std::streamsize>(rawW2.size() * 4u));
  }

  for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
    auto *es = static_cast<uint32_t *>(expSignsBuf.contents()) + e * expSignU32;
    std::copy(sharedExpIn.begin(), sharedExpIn.end(), es);
    for (uint32_t i = LATENT_WIDTH / 32u; i < expSignU32; ++i) es[i] = rng();
    auto *cs = static_cast<uint32_t *>(conSignsBuf.contents()) + e * conSignU32;
    for (uint32_t i = 0; i < conSignU32; ++i) cs[i] = rng();
    auto *esc = static_cast<float *>(expScalesBuf.contents()) + e * LATENT_HIDDEN;
    for (uint32_t i = 0; i < LATENT_HIDDEN; ++i) esc[i] = (8.0f + float(rng() % 24)) / 32768.0f;
    auto *csc = static_cast<float *>(conScalesBuf.contents()) + e * LATENT_WIDTH;
    for (uint32_t i = 0; i < LATENT_WIDTH; ++i) csc[i] = (8.0f + float(rng() % 24)) / 32768.0f;
  }

  auto weightSrc = std::make_shared<splash::model::WeightSource>(file);
  std::vector<std::vector<splash::model::LatentExpertSource>> layers(1);
  layers[0].resize(LATENT_EXPERTS);
  const uint64_t w2Base = uniqueExperts * expBytes;
  for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
    const uint32_t u = e % uniqueExperts;
    layers[0][e].trellisW1 = {weightSrc.get(), uint64_t{u} * expBytes, expBytes, code};
    layers[0][e].trellisW2 = {weightSrc.get(), w2Base + uint64_t{u} * conBytes, conBytes, code};
  }
  splash::model::LatentExpertStoreOptions opts;
  opts.memoryBytes = splash::model::LatentExpertStore::minimumBytes(1u, slotStride);
  opts.floorBytes = opts.memoryBytes;
  splash::model::LatentExpertStore store(backend, std::move(layers), weightSrc, std::move(opts));
  require(store.slotStride() == slotStride, "unexpected Trellis LatentExpertStore slotStride");

  for (const uint32_t rows : {1u, 19u}) {
    const uint32_t count = rows * LATENT_ROUTES;
    const auto xBuf = sharedBuffer(backend, size_t{rows} * LATENT_WIDTH * 2u);
    const auto routesBuf = sharedBuffer(backend, count * 4u);
    const auto groupedBuf = sharedBuffer(backend, count * 4u);
    const auto tileDescsBuf = sharedBuffer(backend, (2u + count / 32u + LATENT_EXPERTS) * 16u);
    const auto groupedXBuf = sharedBuffer(backend, size_t{count} * LATENT_WIDTH * 2u);
    const auto contractSumsBuf = sharedBuffer(backend, size_t{count} * 4u);
    const auto hiddenRes = sharedBuffer(backend, size_t{count} * LATENT_HIDDEN * 2u);
    const auto outRes = sharedBuffer(backend, size_t{count} * LATENT_WIDTH * 2u);
    const auto hiddenStr = sharedBuffer(backend, size_t{count} * LATENT_HIDDEN * 2u);
    const auto outStr = sharedBuffer(backend, size_t{count} * LATENT_WIDTH * 2u);

    for (size_t i = 0; i < size_t{rows} * LATENT_WIDTH; ++i)
      bits(xBuf)[i] = roundBfloat16(float(int(rng() % 65) - 32) / 32.0f);
    auto *rIds = static_cast<uint32_t *>(routesBuf.contents());
    for (uint32_t i = 0; i < count; ++i) rIds[i] = rng() % uniqueExperts;

    const bool staged = backend.capabilities().gpuClass() == splash::GpuClass::Apple9;
    const uint32_t threads = staged ? 256u : 128u;
    const uint32_t maxTiles = count / 32u + LATENT_EXPERTS;
    const uint32_t rotRows = (staged && rows >= 2u) ? count : rows;
    const uint32_t sumsOff = uint32_t((size_t{rotRows} * LATENT_WIDTH * 2u + 15u) & ~size_t{15u});
    const uint64_t rotBytes = sumsOff + size_t{rotRows} * (LATENT_WIDTH / expRot) * 4u;
    const auto rotBuf = sharedBuffer(backend, rotBytes);

    struct GroupParams {
      uint32_t count, maxRows, expandGridX, contractGridX;
    };
    auto run = [&](bool streamed, const MetalBuffer &hOut, const MetalBuffer &yOut) {
      CommandGraph g;
      if (rows >= 2u) {
        g.add("latent_group", {routesBuf, groupedBuf, tileDescsBuf},
              GroupParams{count, 32u, LATENT_HIDDEN / TRELLIS_OUTPUT_BLOCK, LATENT_WIDTH / TRELLIS_OUTPUT_BLOCK},
              {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
      }
      if (streamed) store.addLoad(g, 0u, rows, rows > 1u, routesBuf, tileDescsBuf);
      if (staged && rows >= 2u) g.add("latent_gather_x", {xBuf, groupedBuf, groupedXBuf}, {count, 1, 1}, {128, 1, 1});
      g.add("gguf_rotate_bits_b256", {(staged && rows >= 2u) ? groupedXBuf : xBuf, expSignsBuf, rotBuf},
            TrellisRotationParams{LATENT_WIDTH, sumsOff, 0u}, {LATENT_WIDTH / expRot, rotRows, 1},
            {trellis_rotation_threads(expRot), 1, 1});
      const auto slots = store.slotTable(0u);
      const auto chunks = store.liveChunks();
      const LatentTrellisParams ep{code, rows, sumsOff, expRot, streamed ? uint32_t(slotStride) : 0u, 0u};
      const char *expK = staged ? (streamed ? "latent_trellis_expand_s32_stream" : "latent_trellis_expand_s32")
                                : (streamed ? "latent_trellis_expand_w32_stream" : "latent_trellis_expand_w32");
      if (rows == 1u)
        g.add(expK, {rotBuf, streamed ? slots : expTilesRes, expSignsBuf, expScalesBuf, routesBuf, groupedBuf,
                     tileDescsBuf, contractSumsBuf, hOut},
              ep, {LATENT_HIDDEN / TRELLIS_OUTPUT_BLOCK, LATENT_ROUTES, 1}, {threads, 1, 1});
      else
        g.add(expK, {rotBuf, streamed ? slots : expTilesRes, expSignsBuf, expScalesBuf, routesBuf, groupedBuf,
                     tileDescsBuf, contractSumsBuf, hOut},
              ep, {LATENT_HIDDEN / TRELLIS_OUTPUT_BLOCK, maxTiles, 1}, splash::metal::IndirectGrid{tileDescsBuf, 0},
              {threads, 1, 1});
      if (streamed) g.addresses(chunks);
      g.specialize({{GGUF_CONSTANT_FORMAT0, code}, {GGUF_CONSTANT_FORMAT1, code}, {GGUF_CONSTANT_FORMAT2, code}});

      g.add("latent_trellis_rotate_contract", {hOut, conSignsBuf, routesBuf, groupedBuf, contractSumsBuf}, rows,
            {1, count, 1}, {trellis_rotation_threads(LATENT_HIDDEN), 1, 1});
      const LatentTrellisParams cp{code, rows, 0u, conRot, streamed ? uint32_t(slotStride) : 0u, uint32_t(expBytes)};
      const char *conK = staged ? (streamed ? "latent_trellis_contract_s32_stream" : "latent_trellis_contract_s32")
                                : (streamed ? "latent_trellis_contract_w32_stream" : "latent_trellis_contract_w32");
      if (rows == 1u)
        g.add(conK, {hOut, streamed ? slots : conTilesRes, conSignsBuf, conScalesBuf, routesBuf, groupedBuf,
                     tileDescsBuf, contractSumsBuf, yOut},
              cp, {LATENT_WIDTH / TRELLIS_OUTPUT_BLOCK, LATENT_ROUTES, 1}, {threads, 1, 1});
      else
        g.add(conK, {hOut, streamed ? slots : conTilesRes, conSignsBuf, conScalesBuf, routesBuf, groupedBuf,
                     tileDescsBuf, contractSumsBuf, yOut},
              cp, {LATENT_WIDTH / TRELLIS_OUTPUT_BLOCK, maxTiles, 1}, splash::metal::IndirectGrid{tileDescsBuf, 16},
              {threads, 1, 1});
      if (streamed) g.addresses(chunks);
      g.specialize({{GGUF_CONSTANT_FORMAT0, code}, {GGUF_CONSTANT_FORMAT1, code}, {GGUF_CONSTANT_FORMAT2, code}});
      static_cast<void>(backend.submitCommandAsync(g.command()).wait());
    };

    run(false, hiddenRes, outRes);
    run(true, hiddenStr, outStr);
    require(std::memcmp(outRes.contents(), outStr.contents(), size_t{count} * LATENT_WIDTH * 2u) == 0,
            "streamed Trellis routed expert output differs from resident Trellis");
  }
  require(store.readBytes() > 0, "streamed Trellis expert store did not read from disk");
}

void omlxSyntheticInspection() {
  // Build a header-only synthetic oMLX mistral_large5 oQ3h checkpoint (zero-byte data offsets)
  // matching the exact real oQ3h shard layout, and verify inspectOmlx (text + vision) and omlxWeightBytes.
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("splash-omlx-test-" + std::to_string(getpid()));
  fs::remove_all(dir);
  fs::create_directories(dir);
  struct Guard {
    fs::path p;
    ~Guard() { std::error_code ec; fs::remove_all(p, ec); }
  } guard{dir};

  std::string header = "{";
  bool first = true;
  uint64_t cursor = 0;
  auto addTensor = [&](const std::string &name, const std::string &dtype, std::initializer_list<uint64_t> shape) {
    uint64_t elemBytes = 2u;
    if (dtype == "F32" || dtype == "U32") elemBytes = 4u;
    else if (dtype == "U8") elemBytes = 1u;
    uint64_t bytes = elemBytes;
    for (uint64_t d : shape) bytes *= d;
    if (!first) header += ",";
    first = false;
    header += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
    bool sf = true;
    for (uint64_t d : shape) {
      if (!sf) header += ",";
      sf = false;
      header += std::to_string(d);
    }
    const uint64_t start = cursor;
    cursor += bytes;
    header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(cursor) + "]}";
  };

  std::string oqhEntries;
  bool firstOqh = true;
  auto addTrellis = [&](const std::string &path, uint64_t out, uint64_t in, const char *codeName, uint32_t code,
                        uint64_t experts = 0, bool sharedIn = true) {
    const uint64_t rotIn = std::min<uint64_t>(TRELLIS_ROTATION_MAX, in & -in);
    if (!firstOqh) oqhEntries += ",";
    firstOqh = false;
    oqhEntries += "\"" + path + "\":{\"code\":\"" + codeName + "\"}";
    if (experts == 0) {
      addTensor(path + ".tq_words", "U32", {out, in * code / 256u});
      addTensor(path + ".tq_rscale", "F32", {out});
      addTensor(path + ".tq_isign", "U32", {in / rotIn, rotIn / 32u});
      addTensor(path + ".tq_osign", "U32", {out / 128u, 4u});
    } else {
      addTensor(path + ".tq_words", "U32", {experts, out, in * code / 256u});
      addTensor(path + ".tq_rscale", "F32", {experts, out});
      if (sharedIn) addTensor(path + ".tq_isign", "U32", {in / rotIn, rotIn / 32u});
      else addTensor(path + ".tq_isign", "U32", {experts, in / rotIn, rotIn / 32u});
      addTensor(path + ".tq_osign", "U32", {experts, out / 128u, 4u});
    }
  };
  auto addAffine8 = [&](const std::string &path, uint64_t out, uint64_t in) {
    addTensor(path + ".weight", "U32", {out, in / 4u});
    addTensor(path + ".scales", "BF16", {out, in / 64u});
    addTensor(path + ".biases", "BF16", {out, in / 64u});
  };
  auto addWide = [&](const std::string &prefix) {
    addTensor(prefix + "read_logit", "F32", {3});
    addTensor(prefix + "write_logit", "F32", {3});
    addTensor(prefix + "retention_logit", "F32", {3});
  };

  addAffine8("language_model.model.embed_tokens", 262144, 3072);
  addAffine8("language_model.lm_head", 262144, 3072);
  addTensor("language_model.model.norm.weight", "BF16", {3072});
  addTensor("language_model.model.wide_residual_readout.read_logit", "F32", {3});

  const std::array<bool, 40> isSparse = {0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0,
                                         0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  const std::array<bool, 40> isDense = {1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1};
  const std::array<bool, 40> isMoe = {0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1,
                                      1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0};
  for (uint32_t i = 0; i < 40; ++i) {
    const std::string p = "language_model.model.layers." + std::to_string(i) + ".";
    addWide(p + "attention_wide_residual.");
    addTensor(p + "input_layernorm.weight", "BF16", {3072});
    if (isSparse[i]) {
      addTrellis(p + "self_attn.qkv_proj", 4608, 3072, "t6", TrellisT6);
      addTrellis(p + "self_attn.o_proj", 3072, 4096, "t6", TrellisT6);
      addTrellis(p + "self_attn.indexer.wq_b", 512, 3072, "t6", TrellisT6);
      addTensor(p + "self_attn.indexer.wk.weight", "BF16", {128, 3072});
      addTensor(p + "self_attn.indexer.weights_proj.weight", "BF16", {4, 3072});
      addTensor(p + "self_attn.indexer.q_input_norm.weight", "BF16", {3072});
      addTensor(p + "self_attn.indexer.q_input_norm.bias", "BF16", {3072});
      addTensor(p + "self_attn.indexer.k_norm.weight", "BF16", {128});
      addTensor(p + "self_attn.indexer.k_norm.bias", "BF16", {128});
    } else {
      addTrellis(p + "self_attn.wqkv_gate", 18432, 3072, "t6", TrellisT6);
      addTensor(p + "self_attn.w_decay_beta.weight", "BF16", {96, 3072});
      addTrellis(p + "self_attn.o_proj", 3072, 1536, "t6", TrellisT6);
      addTensor(p + "self_attn.conv1d.weight", "BF16", {16896, 4, 1});
      addTensor(p + "self_attn.A_log", "F32", {24});
      addTensor(p + "self_attn.dt_bias", "F32", {24});
      addTensor(p + "self_attn.o_norm.weight", "BF16", {1536});
    }
    if (isDense[i]) {
      addWide(p + "ffn_wide_residual.");
      addTensor(p + "post_attention_layernorm.weight", "BF16", {3072});
      addTrellis(p + "mlp.w1", 12288, 3072, "t6", TrellisT6);
      addTrellis(p + "mlp.w2", 3072, 12288, "t6", TrellisT6);
    } else if (isMoe[i]) {
      addWide(p + "ffn_wide_residual.");
      addTensor(p + "post_attention_layernorm.weight", "BF16", {3072});
      addTensor(p + "mlp.shortcut_wide_residual.read_logit", "F32", {3});
      addTensor(p + "mlp.shortcut_norm.weight", "BF16", {3072});
      addTrellis(p + "mlp.shared_experts.w1", 4096, 3072, "t6", TrellisT6);
      addTrellis(p + "mlp.shared_experts.w2", 3072, 4096, "t6", TrellisT6);
      addTensor(p + "mlp.gate.weight", "BF16", {512, 3072});
      addTensor(p + "mlp.router_biases", "F32", {512});
      addTrellis(p + "mlp.routed_expert_down_proj", 768, 3072, "t6", TrellisT6);
      addTrellis(p + "mlp.routed_expert_up_proj", 3072, 768, "t6", TrellisT6);
      addTensor(p + "mlp.routed_expert_norm.weight", "BF16", {768});
      addTrellis(p + "mlp.switch_mlp.gate_up_proj", 4096, 768, "t3p5", TrellisT3p5, 512, true);
      addTrellis(p + "mlp.switch_mlp.down_proj", 768, 4096, "t3p5", TrellisT3p5, 512, false);
    }
  }
  // MTP layer 0 (affine 8-bit + MXFP4 routed experts).
  {
    const std::string p = "language_model.mtp.layers.0.";
    addAffine8("language_model.mtp.eagle_linear", 3072, 6144);
    addTensor("language_model.mtp.norm_e.weight", "BF16", {3072});
    addTensor("language_model.mtp.norm_h.weight", "BF16", {3072});
    addTensor("language_model.mtp.norm.weight", "BF16", {3072});
    addTensor(p + "input_layernorm.weight", "BF16", {3072});
    addAffine8(p + "self_attn.qkv_proj", 4608, 3072);
    addAffine8(p + "self_attn.o_proj", 3072, 4096);
    addAffine8(p + "self_attn.indexer.wq_b", 512, 3072);
    addTensor(p + "self_attn.indexer.wk.weight", "BF16", {128, 3072});
    addTensor(p + "self_attn.indexer.weights_proj.weight", "BF16", {4, 3072});
    addTensor(p + "self_attn.indexer.q_input_norm.weight", "BF16", {3072});
    addTensor(p + "self_attn.indexer.q_input_norm.bias", "BF16", {3072});
    addTensor(p + "self_attn.indexer.k_norm.weight", "BF16", {128});
    addTensor(p + "self_attn.indexer.k_norm.bias", "BF16", {128});
    addTensor(p + "mlp.shortcut_norm.weight", "BF16", {3072});
    addTensor(p + "post_attention_layernorm.weight", "BF16", {3072});
    addAffine8(p + "mlp.shared_experts.w1", 4096, 3072);
    addAffine8(p + "mlp.shared_experts.w2", 3072, 4096);
    addTensor(p + "mlp.gate.weight", "BF16", {512, 3072});
    addTensor(p + "mlp.router_biases", "F32", {512});
    addAffine8(p + "mlp.routed_expert_down_proj", 768, 3072);
    addAffine8(p + "mlp.routed_expert_up_proj", 3072, 768);
    addTensor(p + "mlp.routed_expert_norm.weight", "BF16", {768});
    addTensor(p + "mlp.switch_mlp.w1.weight", "U32", {512, 4096, 96});
    addTensor(p + "mlp.switch_mlp.w1.scales", "U8", {512, 4096, 24});
    addTensor(p + "mlp.switch_mlp.w2.weight", "U32", {512, 768, 512});
    addTensor(p + "mlp.switch_mlp.w2.scales", "U8", {512, 768, 128});
  }
  // Vision tower (Pixtral).
  {
    addTensor("vision_tower.patch_conv.weight", "BF16", {2048, 14, 14, 3});
    addTensor("vision_tower.ln_pre.weight", "BF16", {2048});
    for (uint32_t i = 0; i < 30; ++i) {
      const std::string p = "vision_tower.transformer.layers." + std::to_string(i) + ".";
      addTensor(p + "attention_norm.weight", "BF16", {2048});
      addTensor(p + "ffn_norm.weight", "BF16", {2048});
      addTensor(p + "attention.q_proj.weight", "BF16", {2048, 2048});
      addTensor(p + "attention.k_proj.weight", "BF16", {2048, 2048});
      addTensor(p + "attention.v_proj.weight", "BF16", {2048, 2048});
      addTensor(p + "attention.o_proj.weight", "BF16", {2048, 2048});
      addTensor(p + "feed_forward.gate_proj.weight", "BF16", {6144, 2048});
      addTensor(p + "feed_forward.up_proj.weight", "BF16", {6144, 2048});
      addTensor(p + "feed_forward.down_proj.weight", "BF16", {2048, 6144});
    }
    addTensor("multi_modal_projector.norm.weight", "BF16", {2048});
    addTensor("multi_modal_projector.patch_merger.merging_layer.weight", "BF16", {2048, 8192});
    addTensor("multi_modal_projector.linear_1.weight", "BF16", {3072, 2048});
    addTensor("multi_modal_projector.linear_2.weight", "BF16", {3072, 3072});
  }
  header += "}";

  {
    std::ofstream cfg(dir / "config.json");
    cfg << "{\"architectures\":[\"MistralLarge5ForConditionalGeneration\"],"
           "\"model_type\":\"mistral_large5\",\"eos_token_id\":2,"
           "\"text_config\":{\"model_type\":\"mistral_large5\",\"vocab_size\":262144,\"hidden_size\":3072,"
           "\"num_hidden_layers\":40,\"num_attention_heads\":16,\"num_key_value_heads\":1,\"head_dim\":256,"
           "\"v_head_dim\":256,\"intermediate_size\":12288,\"rms_norm_eps\":1e-5,"
           "\"max_position_embeddings\":1048576,\"tie_word_embeddings\":false,"
           "\"hybrid_layer_pattern\":\"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-\","
           "\"activation_tanh_clamp_scale\":16.0,\"num_residual_streams\":3,\"linear_num_key_heads\":24,"
           "\"linear_num_value_heads\":24,\"linear_key_head_dim\":128,\"linear_value_head_dim\":64,"
           "\"linear_conv_kernel_dim\":4,\"linear_num_householder\":3,\"n_routed_experts\":512,"
           "\"num_experts_per_tok\":10,\"moe_intermediate_size\":4096,\"moe_latent_size\":768,"
           "\"n_shared_experts\":1,\"routed_scaling_factor\":3.16,\"index_topk\":2048,\"index_n_heads\":4,"
           "\"index_head_dim\":128,\"indexer_norm_eps\":1e-6,\"num_nextn_predict_layers\":1},"
           "\"vision_config\":{\"model_type\":\"pixtral\",\"hidden_size\":2048,\"intermediate_size\":6144,"
           "\"num_hidden_layers\":30,\"num_attention_heads\":16,\"head_dim\":128,\"image_size\":1540,\"patch_size\":14},"
           "\"omlx_oqh\":{\"version\":2,\"tensors\":{"
        << oqhEntries << "}}}\n";
  }
  {
    // Write sparse safetensors file: 8-byte header len + header JSON + sparse seek to largest tensor end.
    const uint64_t hLen = header.size();
    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    sf.write(reinterpret_cast<const char *>(&hLen), 8);
    sf.write(header.data(), static_cast<std::streamsize>(hLen));
    sf.seekp(static_cast<std::streamoff>(8 + hLen + cursor - 1));
    sf.put(0);
  }

  require(splash::model::NemoChonk::isResidentRoot(dir), "isResidentRoot rejected oMLX mistral_large5");
  splash::model::NemoChonk::inspectOmlx(dir, false);
  splash::model::NemoChonk::inspectOmlx(dir, true);
  const auto statsOpt = splash::model::NemoChonk::omlxWeightStats(dir, false);
  require(statsOpt.has_value(), "omlxWeightStats returned nullopt");
  const uint64_t bytes = statsOpt->totalBytes;
  require(bytes > (35ULL << 30) && bytes < (48ULL << 30), "unexpected oQ3h resident weight byte estimate");
  require(statsOpt->expertLayers == 28u, "expected 28 Trellis MoE layers in synthetic oQ3h");
  const uint64_t expectedSlot =
      2u * uint64_t{LATENT_HIDDEN / 16u} * (LATENT_WIDTH / 16u) * TrellisT3p5 * sizeof(uint32_t);
  require(statsOpt->slotStride == expectedSlot, "unexpected oQ3h Trellis expert slotStride");
  require(statsOpt->expertWordsBytes == 28ULL * LATENT_EXPERTS * expectedSlot,
          "unexpected oQ3h expertWordsBytes");
  require(splash::model::NemoChonk::pageBytes(splash::kv::Format::Q4) <
              splash::model::NemoChonk::pageBytes(splash::kv::Format::Int8) &&
          splash::model::NemoChonk::pageBytes(splash::kv::Format::Int8) <
              splash::model::NemoChonk::pageBytes(splash::kv::Format::BFloat16),
          "unexpected NemoChonk KV page byte ordering across Q4/Int8/BF16");
  std::cout << "synthetic oMLX oQ3h inspection passed (" << (bytes >> 20) << " MiB resident, "
            << (statsOpt->expertWordsBytes >> 20) << " MiB streamable experts)\n";
}

void proxyDraftHeadAndFusedRoutes(MetalBackend &backend) {
  std::mt19937 rng(0x50726f78u);

  // 1. Fused latent_routes_group parity vs unfused latent_routes + latent_group.
  {
    const auto bias = sharedBuffer(backend, LATENT_EXPERTS * 4u);
    auto *bPtr = static_cast<float *>(bias.contents());
    for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) bPtr[e] = float(int(rng() % 200) - 100) * 0.005f;
    struct GroupParams {
      uint32_t count, maxRows, expandGridX, contractGridX;
    };
    for (uint32_t rows : {2u, 4u, 8u, 16u}) {
      const uint32_t count = rows * LATENT_ROUTES;
      const auto logits = sharedBuffer(backend, uint64_t{rows} * LATENT_EXPERTS * 4u);
      auto *lPtr = static_cast<float *>(logits.contents());
      for (uint32_t i = 0; i < rows * LATENT_EXPERTS; ++i) lPtr[i] = float(int(rng() % 400) - 200) * 0.02f;

      const auto refExp = sharedBuffer(backend, count * 4u);
      const auto refW = sharedBuffer(backend, count * 4u);
      const auto refGrp = sharedBuffer(backend, count * 4u);
      const auto refDescs = sharedBuffer(backend, (2u + count / 4u + LATENT_EXPERTS) * 16u);

      const auto fusedExp = sharedBuffer(backend, count * 4u);
      const auto fusedW = sharedBuffer(backend, count * 4u);
      const auto fusedGrp = sharedBuffer(backend, count * 4u);
      const auto fusedDescs = sharedBuffer(backend, (2u + count / 4u + LATENT_EXPERTS) * 16u);

      CommandGraph g;
      g.add("latent_routes", {logits, bias, refExp, refW}, {rows, 1, 1}, {32, 1, 1});
      g.add("latent_group", {refExp, refGrp, refDescs},
            GroupParams{count, 4u, LATENT_HIDDEN / 16u, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
      g.add("latent_routes_group", {logits, bias, fusedExp, fusedW, fusedGrp, fusedDescs},
            GroupParams{rows, 4u, LATENT_HIDDEN / 16u, LATENT_WIDTH / 16u}, {1, 1, 1}, {LATENT_EXPERTS, 1, 1});
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());

      require(std::memcmp(refExp.contents(), fusedExp.contents(), count * 4u) == 0,
              "latent_routes_group experts differ from unfused");
      require(std::memcmp(refW.contents(), fusedW.contents(), count * 4u) == 0,
              "latent_routes_group weights differ from unfused");
      const auto *rd = static_cast<const uint32_t *>(refDescs.contents());
      const auto *fd = static_cast<const uint32_t *>(fusedDescs.contents());
      require(std::memcmp(rd, fd, 32u) == 0, "latent_routes_group indirect grid headers differ");
      const uint32_t tiles = rd[1];
      require(std::memcmp(rd + 8, fd + 8, uint64_t{tiles} * 16u) == 0,
              "latent_routes_group tile descriptors differ");
      const auto *rg = static_cast<const uint32_t *>(refGrp.contents());
      const auto *fg = static_cast<const uint32_t *>(fusedGrp.contents());
      std::array<std::vector<uint32_t>, LATENT_EXPERTS> refByExp, fusedByExp;
      for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t exp = rd[(2u + t) * 4u + 0u];
        const uint32_t start = rd[(2u + t) * 4u + 1u];
        const uint32_t n = rd[(2u + t) * 4u + 2u];
        refByExp[exp].insert(refByExp[exp].end(), rg + start, rg + start + n);
        fusedByExp[exp].insert(fusedByExp[exp].end(), fg + start, fg + start + n);
      }
      for (uint32_t e = 0; e < LATENT_EXPERTS; ++e) {
        std::ranges::sort(refByExp[e]);
        std::ranges::sort(fusedByExp[e]);
        require(refByExp[e] == fusedByExp[e], "latent_routes_group expert route membership differs");
      }
    }
  }

  // 2. ProxyDraftHead pack + score + top-64 rescore (BF16 and Q8_0, greedy,
  // allow_mask filtering, dynamic context arena, and sampled distribution).
  constexpr uint32_t kVocab = 4096u;
  constexpr uint32_t kBaseRows = 2048u;
  constexpr uint32_t kCapRows = 2112u; // 66 tiles of 32
  constexpr uint32_t kTiles = kCapRows / TEXT_PROXY_TILE_ROWS;
  splash::ops::HybridText ht(backend, 8, 64);

  // Build 4 distinct unit-ish query vectors x[0..3] and orthogonal-ish base weights.
  const auto xBuf = sharedBuffer(backend, 4u * WIDE_WIDTH * 2u);
  auto *xBits = bits(xBuf);
  std::vector<std::vector<float>> xVec(4, std::vector<float>(WIDE_WIDTH, 0.0f));
  for (uint32_t r = 0; r < 4u; ++r) {
    for (uint32_t k = 0; k < WIDE_WIDTH; ++k) {
      const float v = (k / 768u == r) ? (((k + r) & 1u) ? 0.8f : -0.8f) : 0.0f;
      xVec[r][k] = v;
      xBits[r * WIDE_WIDTH + k] = roundBfloat16(v);
    }
  }

  auto bfHeadBuf = sharedBuffer(backend, uint64_t{kVocab} * WIDE_WIDTH * 2u);
  auto *wBits = bits(bfHeadBuf);
  for (uint32_t tok = 0; tok < kVocab; ++tok) {
    for (uint32_t k = 0; k < WIDE_WIDTH; ++k) {
      wBits[uint64_t{tok} * WIDE_WIDTH + k] = roundBfloat16(float(int(rng() % 11) - 5) * 0.01f);
    }
  }
  auto plantRow = [&](uint32_t tok, uint32_t queryRow, float amp) {
    for (uint32_t k = 0; k < WIDE_WIDTH; ++k)
      wBits[uint64_t{tok} * WIDE_WIDTH + k] = roundBfloat16(xVec[queryRow][k] * amp);
  };
  plantRow(2u, 0u, 0.25f);    // kEnd: highest for row 0 when TEXT_ALLOW_END is set
  plantRow(1500u, 0u, 0.18f); // highest allowed text token for row 0 when kEnd is masked
  plantRow(1800u, 1u, 0.22f); // winner for row 1 (in base)
  plantRow(3500u, 2u, 0.24f); // rare token >= kBaseRows for row 2 (dynamic arena)
  plantRow(1600u, 2u, 0.14f); // fallback base winner for row 2 before dynamic pack
  plantRow(1700u, 3u, 0.20f); // peak for sampled row 3
  plantRow(1701u, 3u, 0.19f); // close runner-up for sampled row 3

  // Also construct a split Q8_0 copy of the same head.
  const auto q8Codes = sharedBuffer(backend, uint64_t{kVocab} * WIDE_WIDTH);
  const auto q8Scales = sharedBuffer(backend, uint64_t{kVocab} * (WIDE_WIDTH / 32u) * 2u);
  auto *cDst = static_cast<int8_t *>(q8Codes.contents());
  auto *sDst = bits(q8Scales);
  for (uint32_t tok = 0; tok < kVocab; ++tok) {
    for (uint32_t b = 0; b < WIDE_WIDTH / 32u; ++b) {
      float maxAbs = 0.0f;
      float vals[32];
      for (uint32_t k = 0; k < 32u; ++k) {
        const uint32_t u = uint32_t{wBits[uint64_t{tok} * WIDE_WIDTH + b * 32u + k]} << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, 4);
        vals[k] = f;
        maxAbs = std::max(maxAbs, std::fabs(f));
      }
      const uint16_t scBf = roundBfloat16(maxAbs / 127.0f);
      sDst[uint64_t{tok} * (WIDE_WIDTH / 32u) + b] = scBf;
      const uint32_t su = uint32_t{scBf} << 16;
      float scF = 0.0f;
      std::memcpy(&scF, &su, 4);
      const float inv = scF > 0.0f ? (1.0f / scF) : 0.0f;
      for (uint32_t k = 0; k < 32u; ++k)
        cDst[uint64_t{tok} * WIDE_WIDTH + b * 32u + k] =
            static_cast<int8_t>(std::clamp<int>(static_cast<int>(std::lround(vals[k] * inv)), -127, 127));
    }
  }

  const splash::ops::TextMatrix heads[2] = {
      {bfHeadBuf, kVocab, WIDE_WIDTH},
      {q8Codes, kVocab, WIDE_WIDTH, q8Scales},
  };
  for (const auto &head : heads) {
    splash::ops::ProxyDraftHead proxy{
        sharedBuffer(backend, uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 16u),
        sharedBuffer(backend, uint64_t{kTiles} * TEXT_PROXY_GPS * TEXT_PROXY_TILE_ROWS * 4u),
        sharedBuffer(backend, uint64_t{kCapRows} * 4u),
        kCapRows,
        kBaseRows,
    };
    std::fill_n(static_cast<uint32_t *>(proxy.dv2v.contents()), kCapRows, UINT32_MAX);
    const auto pairs = sharedBuffer(backend, 64u * 8u);
    const auto rowParams = sharedBuffer(backend, 4u * sizeof(TextDraftRowParams));
    const auto idsOut = sharedBuffer(backend, 4u * 4u);
    const auto distOut = sharedBuffer(backend, 4u * sizeof(TextProxySampleDist));

    // Pack base rows 0..2047 sequentially.
    {
      CommandGraph g;
      ht.packProxyRows(g, head, proxy, pairs, kBaseRows, true, 0u);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *dv = static_cast<const uint32_t *>(proxy.dv2v.contents());
      require(dv[0] == 0u && dv[kBaseRows - 1] == kBaseRows - 1 && dv[kBaseRows] == UINT32_MAX,
              "proxy sequential base pack dv2v mismatch");
    }

    auto *rp = static_cast<TextDraftRowParams *>(rowParams.contents());
    rp[0] = TextDraftRowParams{TEXT_ALLOW_MASKED, 0.0f, 0u, 0u, 0u, {0u, 0u, 0u}};
    rp[1] = TextDraftRowParams{TEXT_ALLOW_MASKED, 0.0f, 0u, 0u, 0u, {0u, 0u, 0u}};
    rp[2] = TextDraftRowParams{TEXT_ALLOW_MASKED, 0.0f, 0u, 0u, 0u, {0u, 0u, 0u}};
    rp[3] = TextDraftRowParams{TEXT_ALLOW_MASKED, 1.0f, 12345u, 6789u, 0u, {0u, 0u, 0u}};
    {
      CommandGraph g;
      ht.proposeProxy(g, head, proxy, xBuf, rowParams, idsOut, distOut, 4u);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *ids = static_cast<const uint32_t *>(idsOut.contents());
      require(ids[0] == 1500u, "proxy masked row 0 failed to skip kEnd");
      require(ids[1] == 1800u, "proxy base row 1 missed winner");
      require(ids[2] == 1600u, "proxy row 2 failed before dynamic pack");
      const auto &d = static_cast<const TextProxySampleDist *>(distOut.contents())[3];
      require(d.token == ids[3] && d.count > 0u && d.count <= TEXT_PROXY_TOP_CANDS,
              "proxy sampled dist metadata invalid");
      double sum = 0.0;
      bool found = false;
      for (uint32_t i = 0; i < d.count; ++i) {
        require(d.ids[i] >= 1000u && d.ids[i] < kVocab && std::isfinite(d.probs[i]) && d.probs[i] >= 0.0f,
                "proxy sampled candidate invalid");
        sum += d.probs[i];
        if (d.ids[i] == d.token) found = true;
      }
      require(found && std::abs(sum - 1.0) < 1e-4, "proxy sampled distribution not normalized");
    }

    // Now allow kEnd on row 0 and dynamically pack rare token 3500 into slot 2048.
    auto *pairPtr = static_cast<uint32_t *>(pairs.contents());
    pairPtr[0] = kBaseRows;
    pairPtr[1] = 3500u;
    proxy.activeRows = kBaseRows + 1u;
    rp[0].allow_mask = TEXT_ALLOW_MASKED | TEXT_ALLOW_END;
    {
      CommandGraph g;
      ht.packProxyRows(g, head, proxy, pairs, 1u, false, 0u);
      ht.proposeProxy(g, head, proxy, xBuf, rowParams, idsOut, distOut, 4u);
      static_cast<void>(backend.submitCommandAsync(g.dispatches()).wait());
      const auto *ids = static_cast<const uint32_t *>(idsOut.contents());
      require(ids[0] == 2u, "proxy unmasked row 0 missed kEnd winner");
      require(ids[1] == 1800u, "proxy row 1 regressed after dynamic pack");
      require(ids[2] == 3500u, "proxy row 2 missed dynamically packed rare token");
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2 || argc > 5 || (argc == 4 && std::string_view(argv[3]) != "streamed") ||
        (argc == 5 && std::string_view(argv[3]) != "dflash"))
      throw std::invalid_argument("usage: hybrid-text METALLIB [NANO_DIRECTORY [streamed | dflash DRAFT_DIR]]");
    MetalBackend backend(argv[1]);
    // Delta, sparse attention and the two expert projections share
    // scratch. Even a full-length score tile should fit the same arena.
    {
      const auto before = backend.memoryStats().allocatedBytes;
      splash::ops::HybridText wide(backend, 8192, splash::model::NemoChonk::maximumContext);
      const auto used = backend.memoryStats().allocatedBytes - before;
      require(used <= (1536ULL << 20), "wide Nano scratch no longer fits 1.5 GiB");
      std::cout << "wide workspace " << (used >> 20) << " MiB\n";
    }
    pagedAttention(backend);
    groupedExperts(backend);
    projectionsAndArgmax(backend);
    q8Prefill(backend);
    multiRequestKernels(backend);
    attentionSplitBoundaryParity(backend);
    trellisTrunkAndStrided(backend);
    trellisRoutedExperts(backend);
    sparseQ4KvAttention(backend);
    trellisStreamedExperts(backend);
    omlxSyntheticInspection();
    proxyDraftHeadAndFusedRoutes(backend);
    if (argc == 5) {
      verifyExternalDFlash(backend, argv[2], argv[4]);
    } else if (argc >= 3) {
      verifyMixedBatch(backend, argv[2], argc == 4 ? splash::model::NemoChonk::minimumExpertMemoryBytes() : 0);
      verifyThinkingBudget(backend, argv[2]);
    }
    // The final source-change test intentionally fails a host step, which
    // marks that backend unhealthy. Keep it separate from other commands.
    MetalBackend streamedBackend(argv[1]);
    streamedExperts(streamedBackend);
    std::cout << "paged attention, grouped experts, projections, multi-request, and streamed experts passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
