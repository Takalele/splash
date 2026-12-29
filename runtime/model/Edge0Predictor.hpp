#pragma once

#include "ops/Edge0Mtp.hpp"
#include "ops/Edge0MtpState.hpp"
#include "ops/ExecutionPlans.hpp"

namespace splash::model {

class QwenTarget;

// The active lane owns its committed KV and final residual. Speculation writes a private copy;
// only target-verified rows ever reach that lane's window or a checkpoint.
class Edge0Predictor final {
public:
  Edge0Predictor(const ops::Edge0MtpWeights &weights, metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                 const QwenTarget &target);
  [[nodiscard]] static uint64_t workspaceBytes();
  [[nodiscard]] uint64_t allocatedBytes() const;
  [[nodiscard]] const metal::MetalBuffer &scratch() const { return scratch_; }
  [[nodiscard]] const metal::MetalBuffer &layerScratch() const { return layer_.workspace(); }

  void addContext(metal::CommandGraph &graph, const metal::MetalBuffer &window, const ops::Edge0MtpRows &rows,
                  const metal::MetalBuffer &keys, const metal::MetalBuffer &values) const;
  void addDraft(metal::CommandGraph &graph, const metal::MetalBuffer &window, uint32_t position, uint32_t lane,
                const ops::DraftTreeLane &tree, uint32_t depth, const metal::MetalBuffer &anchor,
                const ops::DraftSelectorBuffers &selection, ops::LinearScratch scratch, ops::StopTokens stop) const;

private:
  const ops::Edge0MtpWeights &weights_;
  const ops::Linear &linear_;
  const QwenTarget &target_;
  ops::Edge0Mtp layer_;
  metal::MetalBuffer scratch_, work_, tokens_, shifted_, embeddings_;
};

} // namespace splash::model
