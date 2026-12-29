#include "ops/Edge0.hpp"

#include "ops/AneMoe.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/MoE.hpp"

#include <stdexcept>

namespace splash::ops {

void addEdge0Experts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &block,
                     uint32_t rows, Edge0Pass pass) {
  const auto &[d, u, labels, experts, inverse, latent, nvfp4] = *block.edge0;
  if (!rows || rows > SPLASH_PREFILL_EXPERT_ROWS || (latent != 1280 && latent != 1792))
    throw std::invalid_argument("invalid Edge0 routed expert shape");
  requireBytes(d, edge0ProjectionBytes(latent), "Edge0 D");
  requireBytes(u, edge0ProjectionBytes(latent), "Edge0 U");
  requireBytes(labels, EDGE0_EXPERTS * sizeof(uint32_t), "Edge0 group labels");
  const auto &records = experts ? experts : pass == Edge0Pass::Loaded ? block.loadSlotTable : block.slotTable;
  if (experts) {
    requireBytes(experts, uint64_t{EDGE0_EXPERTS} * edge0ExpertBytes(latent, nvfp4), "Edge0 experts");
  } else {
    if (!block.chunks.checkedRaw(block.slots, edge0ExpertBytes(latent, nvfp4)))
      throw std::invalid_argument("Edge0 expert chunks do not match the packed records");
    requireBytes(records, EDGE0_EXPERTS * sizeof(uint32_t), "Edge0 expert slots");
  }
  if (buffers.lanes)
    requireBytes(buffers.laneRows, uint64_t{buffers.lanes} * sizeof(SplashLaneRows), "Edge0 lane rows");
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
  const bool pooled = edge0Pooled(rows, buffers.lanes);
  if (pooled) {
    requireBytes(s.routingWeights, routes * sizeof(float), "Edge0 route weights");
    requireBytes(s.groupedRoutes, routes * sizeof(float), "Edge0 combine weights");
    requireBytes(s.expertSlots, sizeof(Edge0Chunk), "Edge0 group indices");
  }
  const auto bindChunks = [&] {
    if (experts) graph.alsoBind(uint64_t{0}); // direct records need no address table
    else graph.addresses(block.chunks.planes());
  };
  // D and U share their staged weights. Gather one full ANE batch while the GPU recycles its 64-row scratch.
  static_assert(AneEdge0::kRows % kEdge0ChunkRows == 0);
  // Multiple batches exhaust the ANE queue at the expense of the mixer and shared expert.
  auto *split = pooled && pass != Edge0Pass::Project && rows >= AneEdge0::kRows && rows < 2 * AneEdge0::kRows
                    ? buffers.aneEdge0
                    : nullptr;
  auto *ane = split && split->remainingEvaluations() > buffers.futureMixers ? split->edge0() : nullptr;
  // The first streamed D already overlaps the read. Reserve the last available evaluation for U.
  const bool aneD = ane && pass == Edge0Pass::All && split->remainingEvaluations() > buffers.futureMixers + 1;
  const auto scales = ane && split->prepared() ? split->edgeScales(buffers.edge0Layer) : metal::MetalBuffer{};
  if (aneD) {
    ane->packD(graph, *block.edge0, buffers.input, 0, bool(scales));
    split->addEdge0Projection(graph, buffers.edge0Layer, false);
  }
  for (uint32_t first = 0; first < rows; first += kEdge0ChunkRows) {
    const uint32_t count = std::min(rows - first, kEdge0ChunkRows);
    const Edge0Params params{first, latent, nvfp4, buffers.skipShared, buffers.lanes,
                             experts ? 0u : block.chunks.floorSlots(), block.chunks.chunkSlots()};
    const bool project = first || pass != Edge0Pass::Loaded;
    if (pooled) {
      const auto &chunk = s.expertSlots;
      const Edge0PrefillParams p{params, count};
      const uint32_t tiles = (count + EDGE0_TILE_ROWS - 1) / EDGE0_TILE_ROWS;
      // Four lanes per output was fastest on M5 Max, except for Q3_K gate/up's larger unpack.
      constexpr uint32_t columns = EDGE0_SIMDGROUPS * 32 / 4;
      const uint32_t gateColumns = nvfp4 ? columns : EDGE0_SIMDGROUPS * 32 / 8;
      const uint32_t part = first / kEdge0ChunkRows;
      if (project) {
        graph.add("edge0_group", {s.selectedExperts, labels, s.routingWeights, chunk, s.routeRows, s.groupedRoutes},
                  p, {1, 1, 1}, {EDGE0_EXPERTS, 1, 1});
        if (aneD && first < AneEdge0::kRows) ane->scatterD(graph, *block.edge0, s.groupedInput, part, scales);
        else graph.add("edge0_d_4", {buffers.input, d, chunk, nvfp4 ? labels : inverse, s.groupedInput}, params,
                       {latent / columns, tiles, EDGE0_GROUPS}, threads);
        if (pass == Edge0Pass::Project) return;
      }
      graph.add(nvfp4 ? "edge0_gate_up_4" : "edge0_gate_up_8",
                {s.groupedInput, records, labels, chunk, s.expertIntermediate, s.routeRows}, params,
                {EDGE0_INTERMEDIATE / gateColumns, count * EDGE0_TOP_K, 1}, threads);
      bindChunks();
      graph.add("edge0_down_4", {s.expertIntermediate, records, chunk, s.groupedInput, s.routeRows}, params,
                {latent / columns, count * EDGE0_TOP_K, 1}, threads);
      bindChunks();
      graph.add("edge0_pool", {s.groupedInput, chunk, s.routingWeights}, params,
                {(latent / 4 + threads.x - 1) / threads.x, count, EDGE0_GROUPS}, threads);
      if (ane && first < AneEdge0::kRows) {
        ane->packU(graph, chunk, s.groupedInput, part);
        if (first + count == AneEdge0::kRows) {
          if (!scales) ane->packUWeights(graph, *block.edge0);
          split->addEdge0Projection(graph, buffers.edge0Layer, true);
          ane->scatterU(graph, s.expertOutput, 0, scales);
        }
      } else {
        graph.add("edge0_u_4", {s.groupedInput, u, chunk, s.expertOutput}, params,
                  {EDGE0_HIDDEN / columns, tiles, EDGE0_GROUPS}, threads);
      }
      continue;
    }
    if (project) {
      graph.add("edge0_d", {buffers.input, d, labels, s.selectedExperts, nvfp4 ? labels : inverse, s.groupedInput,
                            s.routeRows, buffers.lanes ? buffers.laneRows : labels},
                params, {latent / EDGE0_SIMDGROUPS, EDGE0_GROUPS, count}, threads);
      if (pass == Edge0Pass::Project) return;
    }
    graph.add("edge0_gate_up", {s.groupedInput, records, labels, s.selectedExperts, s.expertIntermediate, s.routeRows},
              params, {EDGE0_INTERMEDIATE / EDGE0_SIMDGROUPS, EDGE0_TOP_K, count}, threads);
    bindChunks();
    graph.add("edge0_down", {s.expertIntermediate, records, s.selectedExperts, s.groupedInput, s.routeRows}, params,
              {latent / EDGE0_SIMDGROUPS, EDGE0_TOP_K, count}, threads);
    bindChunks();
    graph.add("edge0_u", {s.groupedInput, u, labels, s.selectedExperts, s.expertOutput, s.routeRows}, params,
              {EDGE0_HIDDEN / EDGE0_SIMDGROUPS, EDGE0_TOP_K, count}, threads);
  }
}

} // namespace splash::ops
