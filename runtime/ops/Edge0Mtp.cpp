#include "ops/Edge0Mtp.hpp"

#include "ops/BufferExtent.hpp"
#include "ops/Edge0MtpState.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace splash::ops {
namespace {

constexpr uint32_t kRows = 128;
constexpr uint32_t kHidden = EDGE0_HIDDEN, kWidth = SPLASH_EDGE0_MTP_RESIDUAL, kKv = SPLASH_EDGE0_MTP_KV;
constexpr ops::HyperShape kShape{kHidden, EDGE0_MTP_STREAMS, EDGE0_MTP_RANK, ops::FloatOutput::BFloat16};
constexpr uint64_t kStreamsBytes = kRows * kWidth * sizeof(uint16_t);
constexpr uint64_t kMixedBytes = kRows * kHidden * sizeof(uint16_t);
constexpr uint64_t kKvBytes = kRows * kKv * sizeof(float);
constexpr uint64_t kPartialsBytes = EDGE0_MTP_HEADS * EDGE0_MTP_SPLITS * sizeof(Edge0MtpPartial);
static_assert(kRows <= SPLASH_EDGE0_MTP_WINDOW);
static_assert(kStreamsBytes >= 2 * EDGE0_MTP_ATTENTION * sizeof(float));
static_assert(kMixedBytes >= EDGE0_MTP_ATTENTION * sizeof(uint16_t));
static_assert(2 * kMixedBytes >= std::max({2 * kKvBytes, kPartialsBytes, ops::kEdge0MtpMoEScratchBytes}));

void requireRings(const metal::MetalBuffer &keys, const metal::MetalBuffer &values) {
  ops::requireBytes(keys, ops::Edge0MtpState::ringBytes, "Edge0 MTP key ring");
  ops::requireBytes(values, ops::Edge0MtpState::ringBytes, "Edge0 MTP value ring");
}

} // namespace

uint64_t Edge0Mtp::workspaceBytes() noexcept {
  // BF16 normalized FC inputs and their FP32 projections. All later dispatches reuse these four regions.
  return 3 * (kStreamsBytes + kMixedBytes);
}

Edge0Mtp::Edge0Mtp(const Edge0MtpWeights &weights, metal::MetalBackend &backend, const ops::ExecutionPlans &operators)
    : weights_(weights), operators_(operators),
      workspace_(backend.allocateBuffer(workspaceBytes(), metal::BufferStorage::Private, "Edge0 MTP workspace")),
      streams_(backend.view(workspace_, 0, kStreamsBytes)),
      mixed_(backend.view(workspace_, kStreamsBytes, kMixedBytes)),
      fcHidden_(backend.view(workspace_, kStreamsBytes + kMixedBytes, 2 * kStreamsBytes)),
      fcEmbedding_(backend.view(workspace_, 3 * kStreamsBytes + kMixedBytes, 2 * kMixedBytes)),
      normalized_(backend.view(fcHidden_, 0, kStreamsBytes)), gate_(backend.view(fcHidden_, kStreamsBytes, kStreamsBytes)),
      key_(backend.view(fcEmbedding_, 0, kKvBytes)), value_(backend.view(fcEmbedding_, kKvBytes, kKvBytes)) {
  for (uint32_t pair = 0; pair < EDGE0_MTP_PAIRS; ++pair) {
    const double frequency = std::pow(1.0e7, -double(pair) / EDGE0_MTP_PAIRS);
    frequencies_.high[pair] = float(frequency);
    frequencies_.low[pair] = float(frequency - frequencies_.high[pair]);
  }
}

void Edge0Mtp::addProjection(metal::CommandGraph &graph, const Buffer &input, const Buffer &weights,
                             const Buffer &output, uint32_t rows, uint32_t inputs, uint32_t outputs,
                             uint32_t format) const {
  // A step has just one row, or four sharing fc_hidden. Don't expand them to a matrix fragment.
  if (format == GGUF_FMT_Q80 && rows <= EDGE0_MTP_STREAMS) {
    graph.add("edge0_mtp_q8", {input, weights, output}, Edge0MtpProjectionParams{rows, inputs, outputs},
              {outputs / EDGE0_SIMDGROUPS, 1, 1}, {EDGE0_SIMDGROUPS * 32, 1, 1});
    return;
  }
  const auto segment = ops::QuantizedSegment::rows(format, outputs, inputs, weights);
  ops::addGgufFloat(graph, input, segment, output, rows, outputs, 0,
                    format == GGUF_FMT_Q80 ? ops::FloatOutput::Float32 : ops::FloatOutput::BFloat16,
                    operators_.draftLinear().floatPlan(rows, segment));
}

void Edge0Mtp::addMix(metal::CommandGraph &graph, const Edge0MtpWeights::Hyper &weights, const Buffer &streams,
                      const Buffer &output, uint32_t rows) const {
  // Unlike the pre-FC hidden norm, each hyper-connection normalizes the four streams independently. Keep
  // normalized_ live for the branch write; the packed injection weights are BF16 rather than the target's F32.
  ops::HyperConnection::addNorm(graph, streams, {weights.norm, true}, {}, normalized_, {}, kShape, rows, {}, {},
                                operators_.hyperNormGroupRows(rows));
  const Buffer &low = fcEmbedding_;
  addProjection(graph, normalized_, weights.down, low, rows, kWidth, kShape.rank, GGUF_FMT_BF16);
  ops::HyperConnection::addLow(graph, low, kShape, rows);
  addProjection(graph, low, weights.up, gate_, rows, kShape.rank, kWidth, GGUF_FMT_BF16);
  ops::HyperConnection::addMix(graph, normalized_, gate_, output, kShape, rows);
}

void Edge0Mtp::addInput(metal::CommandGraph &graph, const Buffer &residuals, const Buffer &embeddings,
                        const Buffer &streams, const Buffer &keys, const Buffer &values, uint32_t firstCell,
                        uint32_t rows, bool step) const {
  ops::Normalization::addRms(graph, residuals, {weights_.preFcNormHidden, true}, streams_, kWidth, rows);
  graph.beside([&] {
    ops::Normalization::addRms(graph, embeddings, {weights_.preFcNormEmbedding, true}, mixed_, kHidden, rows);
  });
  addProjection(graph, streams_, weights_.fcHidden, fcHidden_, rows * kShape.streams, kHidden, kHidden, GGUF_FMT_Q80);
  graph.beside([&] {
    addProjection(graph, mixed_, weights_.fcEmbedding, fcEmbedding_, rows, kHidden, kHidden, GGUF_FMT_Q80);
  });
  graph.add("edge0_mtp_combine", {fcHidden_, fcEmbedding_, streams}, {kHidden / 256, rows, 1});
  addMix(graph, weights_.attnHyper, streams, mixed_, rows);

  // The MTP layer attends densely to a fixed window; it never scores or selects indexer blocks.
  addProjection(graph, mixed_, weights_.key, key_, rows, kHidden, kKv, GGUF_FMT_Q80);
  graph.beside([&] { addProjection(graph, mixed_, weights_.value, value_, rows, kHidden, kKv, GGUF_FMT_Q80); });
  if (step) graph.beside([&] {
    addProjection(graph, mixed_, weights_.query, gate_, 1, kHidden, 2 * EDGE0_MTP_ATTENTION, GGUF_FMT_Q80);
  });
  graph.add("edge0_mtp_prepare", {key_, value_, gate_, weights_.keyNorm, weights_.queryNorm, keys, values}, firstCell,
            {EDGE0_MTP_KV_HEADS + (step ? EDGE0_MTP_HEADS : 0), rows, 1}, {32, 1, 1});
  graph.alsoBind(frequencies_);
}

void Edge0Mtp::addContext(metal::CommandGraph &graph, Buffer residuals, Buffer embeddings, Buffer keys, Buffer values,
                          uint32_t firstCell, uint32_t rows) const {
  if (!rows) return;
  requireRings(keys, values);
  // No reader can observe an earlier row overwritten by the same span before the next step.
  for (uint32_t first = rows > SPLASH_EDGE0_MTP_WINDOW ? rows - SPLASH_EDGE0_MTP_WINDOW : 0; first < rows;) {
    const uint32_t count = std::min(kRows, rows - first);
    addInput(graph, first ? residuals.from(uint64_t{first} * kWidth * 2) : residuals,
             first ? embeddings.from(uint64_t{first} * kHidden * 2) : embeddings, streams_, keys, values,
             firstCell + first, count, false);
    first += count;
  }
}

void Edge0Mtp::addStep(metal::CommandGraph &graph, Buffer residuals, Buffer embeddings, Buffer keys, Buffer values,
                       uint32_t cell, Buffer nextResiduals, Buffer hidden) const {
  requireRings(keys, values);
  ops::requireBytes(nextResiduals, kWidth * sizeof(uint16_t), "Edge0 MTP next residual");
  ops::requireBytes(hidden, kHidden * sizeof(uint16_t), "Edge0 MTP hidden");
  if (nextResiduals.overlaps(hidden, kWidth * sizeof(uint16_t), kHidden * sizeof(uint16_t)))
    throw std::invalid_argument("Edge0 MTP hidden and next residual overlap");
  addInput(graph, residuals, embeddings, nextResiduals, keys, values, cell, 1, true);

  const uint32_t cells = std::min(cell + 1, SPLASH_EDGE0_MTP_WINDOW);
  const Edge0MtpAttentionParams params{cell + 1 - cells, cells, (cells + EDGE0_MTP_CELL_TILE - 1) / EDGE0_MTP_CELL_TILE};
  const Buffer &partials = fcEmbedding_, &queryGate = gate_, &attention = mixed_;
  graph.add("edge0_mtp_attention", {queryGate, keys, values, partials}, params,
            {params.splits, EDGE0_MTP_HEADS / EDGE0_MTP_HEAD_TILE, 1});
  graph.add("edge0_mtp_merge", {partials, queryGate, attention}, params, {EDGE0_MTP_HEADS, 1, 1});
  const Buffer &projected = fcEmbedding_;
  addProjection(graph, attention, weights_.output, projected, 1, EDGE0_MTP_ATTENTION, kHidden, GGUF_FMT_Q80);
  graph.add("edge0_mtp_write_f32", {normalized_, weights_.attnHyper.inject, projected, nextResiduals},
            {kShape.streams, 1, 1});
  addMix(graph, weights_.mlpHyper, nextResiduals, mixed_, 1);
  const Buffer &moeScratch = fcEmbedding_, &moeOutput = gate_;
  ops::addEdge0MtpMoE(graph, weights_.moe, mixed_, moeScratch, moeOutput);
  graph.add("edge0_mtp_write_bf16", {normalized_, weights_.mlpHyper.inject, moeOutput, nextResiduals},
            {kShape.streams, 1, 1});
  addMix(graph, weights_.mixerHyper, nextResiduals, hidden, 1);
}

} // namespace splash::ops
