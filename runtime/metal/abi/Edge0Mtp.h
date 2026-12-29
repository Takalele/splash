#pragma once

#include "Edge0.h"
#include "Edge0MtpState.h"

#define EDGE0_MTP_STREAMS 4u
#define EDGE0_MTP_RANK 320u
#define EDGE0_MTP_HEADS 24u
#define EDGE0_MTP_KV_HEADS 2u
#define EDGE0_MTP_DIM 256u
#define EDGE0_MTP_PAIRS 32u
#define EDGE0_MTP_ATTENTION (EDGE0_MTP_HEADS * EDGE0_MTP_DIM)
#define EDGE0_MTP_HEAD_TILE 4u
#define EDGE0_MTP_CELL_TILE 64u
#define EDGE0_MTP_SPLITS ((SPLASH_EDGE0_MTP_WINDOW + EDGE0_MTP_CELL_TILE - 1) / EDGE0_MTP_CELL_TILE)
static_assert(SPLASH_EDGE0_MTP_RESIDUAL == EDGE0_MTP_STREAMS * EDGE0_HIDDEN, "one residual row");
static_assert(SPLASH_EDGE0_MTP_KV == EDGE0_MTP_KV_HEADS * EDGE0_MTP_DIM, "one KV row");
static_assert(EDGE0_MTP_HEADS % (EDGE0_MTP_HEAD_TILE * EDGE0_MTP_KV_HEADS) == 0, "tiles share a KV head");

struct Edge0MtpProjectionParams {
  uint32_t rows;
  uint32_t inputs;
  uint32_t outputs;
};

// The low part preserves the phase of frequencies at large absolute cell positions.
struct Edge0MtpFrequencies {
  float high[EDGE0_MTP_PAIRS];
  float low[EDGE0_MTP_PAIRS];
};

struct Edge0MtpAttentionParams {
  uint32_t first_cell;
  uint32_t cells;
  uint32_t splits;
};

struct Edge0MtpPartial {
  float values[EDGE0_MTP_DIM];
  float maximum;
  float sum;
};
static_assert(sizeof(Edge0MtpPartial) == (EDGE0_MTP_DIM + 2) * sizeof(float), "one softmax partial per head and split");
