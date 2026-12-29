#pragma once

#include "metal/abi/Edge0.h"

#define ANE_EDGE0_ROWS 512u
#define ANE_EDGE0_SIMDGROUPS 4u
#define ANE_EDGE0_TILE 16u

struct AneEdge0Params {
  uint32_t latent;
  uint32_t first; // input or output row, or first row within the 512-token evaluation
  uint32_t nvfp4;
};

// A compact U slot retains its original token even after the next chunk replaces the route lists.
struct AneEdge0Slot {
  uint32_t token;
  float scale;
};
