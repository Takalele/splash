#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define EDGE0_HIDDEN 2560u
#define EDGE0_INTERMEDIATE 640u
#define EDGE0_EXPERTS 512u
#define EDGE0_GROUPS 8u
#define EDGE0_TOP_K 10u
#define EDGE0_ROUTES (EDGE0_TOP_K + 1u)
#define EDGE0_SIMDGROUPS 4u
#define EDGE0_CHUNK_ROWS 64u
#define EDGE0_TILE_ROWS 4u

// One chunk's two orderings: compact lists of tokens visiting each D/U group, and nonzero routes sorted by expert.
struct Edge0GroupRow {
  uint32_t token;
  uint32_t mask; // bits in the token's top-k, disjoint between groups
};
struct Edge0ExpertRoute {
  uint32_t slot; // token * top-k + rank within this chunk
  uint32_t expert;
};
struct Edge0Chunk {
  uint32_t counts[EDGE0_GROUPS];
  Edge0GroupRow groups[EDGE0_GROUPS][EDGE0_CHUNK_ROWS];
  uint32_t routes;
  Edge0ExpertRoute sorted[EDGE0_CHUNK_ROWS * EDGE0_TOP_K];
};

struct Edge0Params {
  uint32_t first_row;
  uint32_t latent;
  uint32_t nvfp4;
  uint32_t skip_shared;
  uint32_t lanes;
  uint32_t floor_slots; // 0 for contiguous experts in router id order
  uint32_t chunk_slots;
};
static_assert(sizeof(Edge0Params) == 28, "Edge0 parameters are 28 bytes on both sides");

struct Edge0PrefillParams {
  Edge0Params layer;
  uint32_t rows;
};

// Each expert is a gate matrix, an up matrix and a down matrix. IQ4_NL and NVFP4 have the same down row size.
constexpr uint32_t edge0_gate_row_bytes(uint32_t latent, bool nvfp4) {
  return nvfp4 ? latent / 64 * 36 : latent / 256 * 110;
}
constexpr uint32_t edge0_down_row_bytes() { return EDGE0_INTERMEDIATE / 32 * 18; }
constexpr uint32_t edge0_expert_bytes(uint32_t latent, bool nvfp4) {
  return 2 * EDGE0_INTERMEDIATE * edge0_gate_row_bytes(latent, nvfp4) + latent * edge0_down_row_bytes() +
         (nvfp4 ? 4 * sizeof(float) : 0);
}
