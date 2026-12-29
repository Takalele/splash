#include "ops/Edge0MtpState.hpp"

#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace splash::ops {
namespace {

using metal::CommandGraph;
using metal::MetalBuffer;
constexpr metal::DispatchSize kCopyThreads{SPLASH_EDGE0_MTP_COPY_THREADS, 1, 1};

Edge0MtpRowsParams rowParams(const Edge0MtpRows &rows, uint32_t cut) {
  const bool decode = bool(rows.retainedRows);
  if (!rows.rows || rows.kvRows() > SPLASH_EDGE0_MTP_WINDOW || cut > rows.rows ||
      uint64_t{rows.position} + rows.rows > SPLASH_MAXIMUM_PHYSICAL_KV_TOKENS ||
      decode != bool(rows.laneRows) || (decode && (rows.lane >= SPLASH_MAXIMUM_BATCH_WIDTH ||
                                                   rows.rows > SPLASH_TARGET_VERIFY_ROWS)))
    throw std::invalid_argument("invalid Edge0 MTP rows");
  if (decode) {
    requireBytes(rows.retainedRows, (rows.lane + 1) * sizeof(uint32_t), "MTP retained rows");
    requireBytes(rows.laneRows, (rows.lane + 1) * sizeof(LaneRows), "MTP lane rows");
  }
  // Decode packs at least one row per lane. Its exact row locations are written by draft_verify_rows.
  const uint64_t needed = decode ? rows.lane + 1 : uint64_t{rows.first} + rows.rows;
  requireBytes(rows.residuals, needed * Edge0MtpState::residualBytes, "MTP captured residual");
  return {rows.first, rows.rows, rows.position, rows.lane, decode, cut ? cut : rows.rows, rows.reset};
}

} // namespace

void Edge0MtpState::addGather(CommandGraph &graph, const MetalBuffer &window, const Edge0MtpRows &rows,
                              const MetalBuffer &tokensOut, const MetalBuffer &shiftedOut) {
  const auto params = rowParams(rows, 0);
  const uint32_t count = rows.kvRows();
  if (!count) return;
  requireBytes(rows.tokens, (params.decode ? rows.lane + 1 : rows.rows) * sizeof(uint32_t), "MTP input tokens");
  requireBytes(window, windowBytes, "MTP window");
  requireBytes(tokensOut, count * sizeof(uint32_t), "MTP paired tokens");
  requireBytes(shiftedOut, count * residualBytes, "MTP shifted residuals");
  graph.add("edge0_mtp_gather", {rows.tokens, rows.residuals, window,
                                 params.decode ? rows.retainedRows : rows.tokens,
                                 params.decode ? rows.laneRows : rows.tokens, tokensOut, shiftedOut},
            params, {SPLASH_EDGE0_MTP_RESIDUAL_GROUPS, count, 1}, kCopyThreads);
}

void Edge0MtpState::addCommit(CommandGraph &graph, const MetalBuffer &window, const Edge0MtpRows &rows,
                              const MetalBuffer &keys, const MetalBuffer &values, uint32_t cut) {
  const auto params = rowParams(rows, cut);
  requireBytes(window, windowBytes, "MTP window");
  const uint32_t cells = params.cut - (rows.position == 0);
  if (cells) {
    requireBytes(keys, ringBytes, "MTP staged keys");
    requireBytes(values, ringBytes, "MTP staged values");
  }
  const uint32_t slots = rows.reset ? std::min(SPLASH_EDGE0_MTP_WINDOW, rows.firstCell() + cells) : cells;
  graph.add("edge0_mtp_commit", {rows.residuals, cells ? keys : rows.residuals, cells ? values : rows.residuals,
                                 params.decode ? rows.retainedRows : rows.residuals,
                                 params.decode ? rows.laneRows : rows.residuals, window},
            params, {SPLASH_EDGE0_MTP_RESIDUAL_GROUPS + slots, 1, 1}, kCopyThreads);
}

void Edge0MtpState::addCopy(CommandGraph &graph, const MetalBuffer &source, const MetalBuffer &destination,
                            uint32_t length) {
  requireBytes(destination, windowBytes, "MTP destination window");
  if (length) {
    requireBytes(source, windowBytes, "MTP source window");
    if (source.sameView(destination)) return;
  }
  const uint32_t slots = length ? std::min(SPLASH_EDGE0_MTP_WINDOW, length - 1) : 0;
  graph.add("edge0_mtp_copy", {length ? source : destination, destination}, length,
            {SPLASH_EDGE0_MTP_RESIDUAL_GROUPS + slots, 1, 1}, kCopyThreads);
}

void Edge0MtpState::addSelect(CommandGraph &graph, const DraftSelectorBuffers &buffers, uint32_t lane,
                              uint32_t anchor, uint32_t depth, uint32_t step, const MetalBuffer &logits,
                              const MetalBuffer &vocabIds, uint32_t vocabCount, StopTokens stopTokens,
                              const DraftCalibration &calibration) {
  const float intercept = calibration.intercepts[std::min(step, SPLASH_DRAFT_PROPOSAL_TOKENS - 1)];
  if (lane >= SPLASH_MAXIMUM_BATCH_WIDTH || depth >= SPLASH_TARGET_VERIFY_ROWS || step >= std::max(depth, 1u) ||
      (depth && !vocabCount) || !std::isfinite(calibration.slope) || !std::isfinite(intercept))
    throw std::invalid_argument("invalid Edge0 MTP proposal");
  const uint64_t rows = (lane + 1) * SPLASH_TARGET_VERIFY_ROWS;
  requireBytes(buffers.treeTokens, rows * sizeof(uint32_t), "MTP tree tokens");
  requireBytes(buffers.trees, rows * sizeof(TreeRow), "MTP tree rows");
  requireBytes(buffers.treeScores, rows * 2 * sizeof(float), "MTP tree scores");
  requireBytes(buffers.treeSizes, (lane + 1) * sizeof(uint32_t), "MTP tree sizes");
  requireBytes(buffers.treeCaps, rows * sizeof(float), "MTP tree caps");
  const auto columns = std::min<uint64_t>(logits.sizeBytes() / sizeof(float), std::numeric_limits<uint32_t>::max());
  Edge0MtpSelectParams params{lane, anchor, depth, step, vocabCount, static_cast<uint32_t>(columns),
                              calibration.slope, intercept, {}};
  std::ranges::copy(stopTokens.ids, params.stop_tokens);
  if (depth) {
    requireBytes(logits, uint64_t{vocabCount} * sizeof(float), "MTP head logits");
    requireBytes(vocabIds, uint64_t{vocabCount} * sizeof(uint32_t), "MTP vocabulary IDs");
    requireBytes(buffers.partialIds, SPLASH_EDGE0_MTP_SHARDS * sizeof(uint32_t), "MTP partial IDs");
    requireBytes(buffers.partialValues, SPLASH_EDGE0_MTP_SHARDS * 2 * sizeof(float), "MTP partial values");
    graph.add("edge0_mtp_argmax", {logits, vocabIds, buffers.partialIds, buffers.partialValues}, params,
              {SPLASH_EDGE0_MTP_SHARDS, 1, 1});
  }
  graph.add("edge0_mtp_select", {depth ? buffers.partialIds : buffers.treeTokens,
                                 depth ? buffers.partialValues : buffers.treeScores, buffers.treeTokens,
                                 buffers.trees, buffers.treeScores, buffers.treeSizes, buffers.treeCaps},
            params, {1, 1, 1}, {32, 1, 1});
}

} // namespace splash::ops
