#include "ops/Edge0.hpp"

#include "ops/BufferExtent.hpp"
#include "ops/MoE.hpp"

#include <stdexcept>

namespace splash::ops {

void addEdge0Experts(metal::CommandGraph &graph, const MoeBuffers &buffers, const Edge0Weights &weights, uint32_t rows) {
  const auto &[d, u, labels, experts, inverse, latent, nvfp4] = weights;
  if (!rows || rows > SPLASH_PREFILL_EXPERT_ROWS || (latent != 1280 && latent != 1792))
    throw std::invalid_argument("invalid Edge0 routed expert shape");
  requireBytes(d, edge0ProjectionBytes(latent), "Edge0 D");
  requireBytes(u, edge0ProjectionBytes(latent), "Edge0 U");
  requireBytes(labels, EDGE0_EXPERTS * sizeof(uint32_t), "Edge0 group labels");
  requireBytes(experts, uint64_t{EDGE0_EXPERTS} * edge0ExpertBytes(latent, nvfp4), "Edge0 experts");
  if (!nvfp4) requireBytes(inverse, latent * sizeof(float), "Edge0 inverse column scales");

  const auto &s = buffers.scratch;
  const uint64_t routes = uint64_t{rows} * EDGE0_ROUTES;
  requireBytes(buffers.input, uint64_t{rows} * EDGE0_HIDDEN * sizeof(uint16_t), "Edge0 input");
  requireBytes(s.selectedExperts, routes * sizeof(uint32_t), "Edge0 selected experts");
  requireBytes(s.routeRows, routes * sizeof(uint32_t), "Edge0 route rows");
  requireBytes(s.groupedInput, edge0GroupedBytes(rows, latent), "Edge0 latent rows");
  requireBytes(s.expertIntermediate, edge0IntermediateBytes(rows), "Edge0 intermediate");
  requireBytes(s.expertOutput, routes * EDGE0_HIDDEN * sizeof(uint16_t), "Edge0 expert output");

  constexpr metal::DispatchSize threads{EDGE0_SIMDGROUPS * 32, 1, 1};
  for (uint32_t first = 0; first < rows; first += kEdge0ChunkRows) {
    const uint32_t count = std::min(rows - first, kEdge0ChunkRows);
    const Edge0Params params{first, latent, nvfp4, buffers.skipShared};
    graph.add("edge0_d", {buffers.input, d, labels, s.selectedExperts, nvfp4 ? labels : inverse, s.groupedInput,
                          s.routeRows}, params, {latent / EDGE0_SIMDGROUPS, EDGE0_GROUPS, count}, threads);
    graph.add("edge0_gate_up", {s.groupedInput, experts, labels, s.selectedExperts, s.expertIntermediate}, params,
              {EDGE0_INTERMEDIATE / EDGE0_SIMDGROUPS, EDGE0_TOP_K, count}, threads);
    graph.add("edge0_down", {s.expertIntermediate, experts, s.selectedExperts, s.groupedInput}, params,
              {latent / EDGE0_SIMDGROUPS, EDGE0_TOP_K, count}, threads);
    graph.add("edge0_u", {s.groupedInput, u, labels, s.selectedExperts, s.expertOutput}, params,
              {EDGE0_HIDDEN / EDGE0_SIMDGROUPS, EDGE0_TOP_K, count}, threads);
  }
}

} // namespace splash::ops
