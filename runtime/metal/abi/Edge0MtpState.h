#pragma once

#include "metal/abi/Sampling.h"

#define SPLASH_EDGE0_MTP_WINDOW 2048u
#define SPLASH_EDGE0_MTP_KV 512u
#define SPLASH_EDGE0_MTP_RESIDUAL 10240u
#define SPLASH_EDGE0_MTP_SHARDS 64u

// A committed token at position p > 0 has cell p - 1, stored at cell % SPLASH_EDGE0_MTP_WINDOW.
struct Edge0MtpRowsParams {
  uint32_t first;
  uint32_t rows;
  uint32_t position;
  uint32_t lane;
  uint32_t decode;
  uint32_t cut;
  uint32_t reset;
};
static_assert(sizeof(Edge0MtpRowsParams) == 28, "Edge0 MTP rows are 28 bytes on both sides");

// One threadgroup copies a pair of rows as uint4 vectors, or a slice of a residual of the same size.
#define SPLASH_EDGE0_MTP_COPY_THREADS (2u * SPLASH_EDGE0_MTP_KV / 8u)
#define SPLASH_EDGE0_MTP_RESIDUAL_GROUPS (SPLASH_EDGE0_MTP_RESIDUAL / (2u * SPLASH_EDGE0_MTP_KV))

struct Edge0MtpSelectParams {
  uint32_t lane;
  uint32_t anchor;
  uint32_t depth;
  uint32_t step;
  uint32_t count;
  uint32_t vocabulary;
  float slope;
  float intercept;
  uint32_t stop_tokens[SPLASH_STOP_TOKENS];
};
static_assert(sizeof(Edge0MtpSelectParams) == 32 + 4 * SPLASH_STOP_TOKENS,
              "Edge0 MTP selection parameters are the same size on both sides");
