#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Edge0MtpMoE.h"

#include <cstdint>

namespace splash::ops {

struct Edge0MtpMoEWeights final {
  metal::MetalBuffer experts;    // experts.bin, Q2_0 in router order
  metal::MetalBuffer router;     // BF16 [512, 2560]
  metal::MetalBuffer sharedGate; // BF16 [1, 2560]
  metal::MetalBuffer gate;       // shared Q8_0 [640, 2560]
  metal::MetalBuffer up;         // shared Q8_0 [640, 2560]
  metal::MetalBuffer down;       // shared Q8_0 [2560, 640]
};

inline constexpr uint64_t kEdge0MtpExpertsBytes = EDGE0_EXPERTS * sizeof(Edge0MtpExpert);
inline constexpr uint64_t kEdge0MtpMoEScratchBytes = sizeof(Edge0MtpMoEScratch);

// One BF16 hidden row in, one BF16 contribution out, before the hyper-connection write.
void addEdge0MtpMoE(metal::CommandGraph &graph, const Edge0MtpMoEWeights &weights, const metal::MetalBuffer &input,
                    const metal::MetalBuffer &scratch, const metal::MetalBuffer &output);

} // namespace splash::ops
