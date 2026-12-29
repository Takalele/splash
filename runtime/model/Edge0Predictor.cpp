#include "model/Edge0Predictor.hpp"
#include "ops/RowCopy.hpp"
#include "model/QwenTarget.hpp"
#include "metal/abi/Edge0.h"

namespace splash::model {
namespace {
using State = ops::Edge0MtpState;
constexpr uint32_t kRows = 128;
constexpr uint64_t kEmbedding = EDGE0_HIDDEN * sizeof(uint16_t);
constexpr uint64_t kScratch = State::windowBytes + kRows * (sizeof(uint32_t) + State::residualBytes + kEmbedding);
static_assert(SPLASH_EDGE0_MTP_WINDOW == SPLASH_DRAFT_SLIDING_WINDOW);
} // namespace

Edge0Predictor::Edge0Predictor(const ops::Edge0MtpWeights &weights, metal::MetalBackend &backend,
                               const ops::ExecutionPlans &operators, const QwenTarget &target)
    : weights_(weights), linear_(operators.decodeLinear()), target_(target), layer_(weights, backend, operators),
      scratch_(backend.allocateBuffer(kScratch, metal::BufferStorage::Private, "edge0-draft")),
      work_(backend.view(scratch_, 0, State::windowBytes)),
      tokens_(backend.view(scratch_, State::windowBytes, kRows * sizeof(uint32_t))),
      shifted_(backend.view(scratch_, State::windowBytes + tokens_.sizeBytes(), kRows * State::residualBytes)),
      embeddings_(backend.view(scratch_, kScratch - kRows * kEmbedding, kRows * kEmbedding)) {}

uint64_t Edge0Predictor::workspaceBytes() {
  return ops::Edge0Mtp::workspaceBytes() + ((kScratch + 16383) / 16384) * 16384;
}
uint64_t Edge0Predictor::allocatedBytes() const { return scratch_.allocatedBytes() + layer_.allocatedBytes(); }

void Edge0Predictor::addContext(metal::CommandGraph &graph, const metal::MetalBuffer &window,
                               const ops::Edge0MtpRows &rows, const metal::MetalBuffer &keys,
                               const metal::MetalBuffer &values) const {
  // Carry the last residual across tiles without committing speculative or padding rows.
  for (uint32_t at = 0; at < rows.rows;) {
    auto part = rows;
    if (at) {
      part.tokens = rows.tokens.from(at * sizeof(uint32_t));
      part.first += at;
      part.position += at;
      part.reset = false;
    }
    part.rows = std::min(kRows, rows.rows - at);
    ops::Edge0MtpState::addGather(graph, at ? work_ : window, part, tokens_, shifted_);
    if (part.kvRows()) {
      target_.addDraftEmbedding(graph, tokens_, embeddings_, part.kvRows());
      layer_.addContext(graph, shifted_, embeddings_, keys, values, part.firstCell(), part.kvRows());
    }
    at += part.rows;
    if (at < rows.rows) {
      ops::RowCopy::add(graph, rows.residuals, {rows.first + at - 1, SPLASH_EDGE0_MTP_RESIDUAL, 0},
                        State::residual(work_), {0, SPLASH_EDGE0_MTP_RESIDUAL, 0}, 1, SPLASH_EDGE0_MTP_RESIDUAL);
    }
  }
}

void Edge0Predictor::addDraft(metal::CommandGraph &graph, const metal::MetalBuffer &window, uint32_t position,
                             uint32_t lane, const ops::DraftTreeLane &tree, uint32_t depth,
                             const metal::MetalBuffer &anchor, const ops::DraftSelectorBuffers &selection,
                             ops::LinearScratch scratch, ops::StopTokens stop) const {
  if (!position || !depth) throw std::invalid_argument("Edge0 MTP needs a committed target token and a draft row");
  State::addCopy(graph, window, work_, position);
  const auto residual = State::residual(work_);
  const auto &head = target_.vocabularyProjection();
  const auto plan = linear_.plan(head, 1);
  for (uint32_t step = 0; step < depth; ++step) {
    const auto token = step ? selection.treeTokens.from((lane * SPLASH_TARGET_VERIFY_ROWS + step) * sizeof(uint32_t))
                            : anchor;
    target_.addDraftEmbedding(graph, token, embeddings_, 1);
    // The target's head may read a full tile even for one row. The context gather is idle during proposals.
    layer_.addStep(graph, residual, embeddings_, State::keys(work_), State::values(work_), position - 1 + step,
                   residual, shifted_);
    linear_.add(graph, {.input = shifted_, .output = selection.logits, .scratch = scratch}, head, plan);
    State::addSelect(graph, selection, lane, tree.anchor, depth, step, selection.logits, weights_.vocabIds,
                     weights_.vocabCount, stop, tree.calibration);
  }
}

} // namespace splash::model
