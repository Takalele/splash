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

struct Edge0Params {
  uint32_t first_row;
  uint32_t latent;
  uint32_t nvfp4;
  uint32_t skip_shared;
};
static_assert(sizeof(Edge0Params) == 16, "Edge0 parameters are 16 bytes on both sides");

// Each expert is a gate matrix, an up matrix and a down matrix. IQ4_NL and NVFP4 have the same down row size.
constexpr uint32_t edge0_gate_row_bytes(uint32_t latent, bool nvfp4) {
  return nvfp4 ? latent / 64 * 36 : latent / 256 * 110;
}
constexpr uint32_t edge0_down_row_bytes() { return EDGE0_INTERMEDIATE / 32 * 18; }
constexpr uint32_t edge0_expert_bytes(uint32_t latent, bool nvfp4) {
  return 2 * EDGE0_INTERMEDIATE * edge0_gate_row_bytes(latent, nvfp4) + latent * edge0_down_row_bytes() +
         (nvfp4 ? 4 * sizeof(float) : 0);
}
