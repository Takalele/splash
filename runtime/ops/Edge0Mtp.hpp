#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Edge0Mtp.h"
#include "ops/Edge0MtpMoE.hpp"

#include <cstdint>

namespace splash::ops {
class ExecutionPlans;

// Native rows throughout: the F32 norms include Gemma's +1; hyper-connection matrices are BF16.
struct Edge0MtpWeights final {
  struct Hyper final {
    metal::MetalBuffer norm, down, up, inject;
  };
  metal::MetalBuffer fcEmbedding, fcHidden, preFcNormEmbedding, preFcNormHidden;
  Hyper mixerHyper, attnHyper, mlpHyper;
  metal::MetalBuffer query, key, value, output, queryNorm, keyNorm;
  metal::MetalBuffer indexQk, indexQueryNorm, indexKeyNorm;
  Edge0MtpMoEWeights moe;
  metal::MetalBuffer vocabIds;
  uint32_t vocabCount = 0;
};

// A single draft layer. The target supplies token embeddings and projects the final hidden row to logits.
// Calls on a command stream share the same GPU scratch; the per-lane KV rings are supplied by the caller.
class Edge0Mtp final {
public:
  Edge0Mtp(const Edge0MtpWeights &weights, metal::MetalBackend &backend, const ops::ExecutionPlans &operators);

  [[nodiscard]] static uint64_t workspaceBytes() noexcept;
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return workspace_.allocatedBytes(); }
  [[nodiscard]] const metal::MetalBuffer &workspace() const noexcept { return workspace_; }

  // Cell c pairs the BF16 residual of target token c with the BF16 embedding of token c + 1. K and V are
  // [window][2][256] BF16, addressed by c % window. A context call builds only these rows, in bounded chunks.
  void addContext(metal::CommandGraph &graph, metal::MetalBuffer residuals, metal::MetalBuffer embeddings,
                  metal::MetalBuffer keys, metal::MetalBuffer values, uint32_t firstCell, uint32_t rows) const;

  // Appends one cell and attends to the window ending there. The 4 x 2560 next residual may replace the input;
  // the 2560 hidden values for the target head must be separate. Both outputs are BF16.
  void addStep(metal::CommandGraph &graph, metal::MetalBuffer residuals, metal::MetalBuffer embeddings,
               metal::MetalBuffer keys, metal::MetalBuffer values, uint32_t cell,
               metal::MetalBuffer nextResiduals, metal::MetalBuffer hidden) const;

private:
  using Buffer = metal::MetalBuffer;
  void addInput(metal::CommandGraph &graph, const Buffer &residuals, const Buffer &embeddings, const Buffer &streams,
                const Buffer &keys, const Buffer &values, uint32_t firstCell, uint32_t rows, bool step) const;
  void addMix(metal::CommandGraph &graph, const Edge0MtpWeights::Hyper &weights, const Buffer &streams,
              const Buffer &output, uint32_t rows) const;
  void addProjection(metal::CommandGraph &graph, const Buffer &input, const Buffer &weights, const Buffer &output,
                     uint32_t rows, uint32_t inputs, uint32_t outputs, uint32_t format) const;

  const Edge0MtpWeights &weights_;
  const ops::ExecutionPlans &operators_;
  Edge0MtpFrequencies frequencies_{};
  Buffer workspace_, streams_, mixed_, fcHidden_, fcEmbedding_, normalized_, gate_, key_, value_;
};

} // namespace splash::ops
