#include "ops/Edge0MtpMoE.hpp"

#include "ops/BufferExtent.hpp"

namespace splash::ops {

void addEdge0MtpMoE(metal::CommandGraph &graph, const Edge0MtpMoEWeights &weights, const metal::MetalBuffer &input,
                    const metal::MetalBuffer &scratch, const metal::MetalBuffer &output) {
  constexpr uint32_t row = EDGE0_HIDDEN * sizeof(uint16_t);
  constexpr uint32_t shared = EDGE0_HIDDEN * EDGE0_INTERMEDIATE / 32 * 34;
  requireBytes(input, row, "Edge0 MTP MoE input");
  requireBytes(output, row, "Edge0 MTP MoE output");
  requireBytes(scratch, kEdge0MtpMoEScratchBytes, "Edge0 MTP MoE scratch");
  requireBytes(weights.experts, kEdge0MtpExpertsBytes, "Edge0 MTP experts");
  requireBytes(weights.router, EDGE0_EXPERTS * row, "Edge0 MTP router");
  requireBytes(weights.sharedGate, row, "Edge0 MTP shared gate");
  requireBytes(weights.gate, shared, "Edge0 MTP shared gate projection");
  requireBytes(weights.up, shared, "Edge0 MTP shared up projection");
  requireBytes(weights.down, shared, "Edge0 MTP shared down projection");

  constexpr metal::DispatchSize threads{EDGE0_SIMDGROUPS * 32, 1, 1};
  graph.add("edge0_mtp_logits", {input, weights.router, weights.sharedGate, scratch},
            {EDGE0_EXPERTS / EDGE0_SIMDGROUPS + 1, 1, 1}, threads);
  graph.add("edge0_mtp_route", {scratch}, {1, 1, 1}, {32, 1, 1});
  graph.add("edge0_mtp_gate_up", {input, weights.experts, weights.gate, weights.up, scratch},
            {EDGE0_INTERMEDIATE / EDGE0_SIMDGROUPS, EDGE0_ROUTES, 1}, threads);
  graph.add("edge0_mtp_down", {scratch, weights.experts, weights.down, output},
            {EDGE0_HIDDEN / EDGE0_SIMDGROUPS, 1, 1}, threads);
}

} // namespace splash::ops
