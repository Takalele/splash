#pragma once

#include "Edge0.h"

// experts.bin stores eight consecutive 2-bit codes per word, then a separate plane of fp16 scales.
// Gate and up rows alternate in both planes. The down rows follow all gate/up rows.
struct Edge0MtpExpert {
  uint16_t gate_up[2 * EDGE0_INTERMEDIATE][EDGE0_HIDDEN / 8];
  uint16_t down[EDGE0_HIDDEN][EDGE0_INTERMEDIATE / 8];
  uint16_t gate_up_scales[2 * EDGE0_INTERMEDIATE][EDGE0_HIDDEN / 64];
  uint16_t down_scales[EDGE0_HIDDEN][EDGE0_INTERMEDIATE / 64];
};
static_assert(sizeof(Edge0MtpExpert) == 3 * EDGE0_HIDDEN * EDGE0_INTERMEDIATE / 64 * 18, "Q2_0 expert layout");

struct Edge0MtpMoEScratch {
  float middle[EDGE0_ROUTES][EDGE0_INTERMEDIATE];
  float logits[EDGE0_EXPERTS];
  uint32_t ids[EDGE0_TOP_K];
  float weights[EDGE0_ROUTES];
};
