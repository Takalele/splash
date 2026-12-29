#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/Edge0.h"

#include <algorithm>
#include <cstdint>

namespace splash::ops {

struct MoeBuffers;
struct BlockMoeWeights;

// One layer's raw packed weights. Experts are contiguous in router id order. NVFP4 has a float4 tail
// per expert (gate, up, down, padding); Q3_K has one inverse column scale vector for the layer.
struct Edge0Weights final {
  metal::MetalBuffer d;       // Q8_0 [8][latent][2560]
  metal::MetalBuffer u;       // Q8_0 [8][2560][latent]
  metal::MetalBuffer labels;  // int32 [512], projection group of each expert
  metal::MetalBuffer experts; // Q3_K gate/up and IQ4_NL down, or all NVFP4; empty with ExpertChunks
  metal::MetalBuffer inverse; // fp32 [latent], absent for NVFP4
  uint32_t latent = 0;
  bool nvfp4 = false;
};

[[nodiscard]] constexpr uint32_t edge0ExpertBytes(uint32_t latent, bool nvfp4) {
  return edge0_expert_bytes(latent, nvfp4);
}
[[nodiscard]] constexpr uint32_t edge0ProjectionBytes(uint32_t latent) {
  return EDGE0_GROUPS * latent * (EDGE0_HIDDEN / 32 * 34);
}

// The D projections (8 groups) and down results (10 routes) reuse the same fp32 rows.
inline constexpr uint32_t kEdge0ChunkRows = EDGE0_CHUNK_ROWS;
[[nodiscard]] constexpr bool edge0Pooled(uint32_t rows, uint32_t lanes) {
  return !lanes && rows >= 8;
}
[[nodiscard]] constexpr uint64_t edge0GroupedBytes(uint32_t rows, uint32_t latent) {
  return uint64_t{std::min(rows, kEdge0ChunkRows)} * EDGE0_TOP_K * latent * sizeof(float);
}
[[nodiscard]] constexpr uint64_t edge0IntermediateBytes(uint32_t rows) {
  return uint64_t{std::min(rows, kEdge0ChunkRows)} * EDGE0_TOP_K * EDGE0_INTERMEDIATE * sizeof(float);
}

// After route selection, before MoE::addCombine. Pooled prompts write one weighted output per active U group;
// other steps keep one unweighted output per selected expert. The shared route stays last and unweighted.
// A streamed step projects its first chunk beside the load, then runs all routed products on the load table.
// A step without loads does both together.
enum class Edge0Pass { Project, Loaded, All };
void addEdge0Experts(metal::CommandGraph &graph, const MoeBuffers &buffers, const BlockMoeWeights &block,
                     uint32_t rows, Edge0Pass pass);

} // namespace splash::ops
