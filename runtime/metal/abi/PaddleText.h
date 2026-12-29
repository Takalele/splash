#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Eight query heads share one key/value head. KV rows are K0,K1,V0,V1.
#define PADDLE_TEXT_MAX_LANES 8u
#define PADDLE_TEXT_HEAD 128u
#define PADDLE_TEXT_QUERY_HEADS 16u
#define PADDLE_TEXT_KV_HEADS 2u
#define PADDLE_TEXT_HIDDEN 1024u
#define PADDLE_TEXT_VOCAB 103424u
#define PADDLE_TEXT_KV_WIDTH (2u * PADDLE_TEXT_KV_HEADS * PADDLE_TEXT_HEAD)
#define PADDLE_TEXT_QUERY_WIDTH (PADDLE_TEXT_QUERY_HEADS * PADDLE_TEXT_HEAD)
#define PADDLE_TEXT_QKV_WIDTH (PADDLE_TEXT_QUERY_WIDTH + PADDLE_TEXT_KV_WIDTH)

struct PaddleTextFrequencies {
  float inverse[PADDLE_TEXT_HEAD / 2];
};

struct PaddleTextProjection {
  uint32_t width;
  uint32_t outputs;
  uint32_t rows;
};

// Token offsets in a layer's KV buffer. Each query sees [base, base + position] inclusive.
struct PaddleTextCacheRow {
  uint32_t base;
  uint32_t position;
};

// Either one contiguous prefill range starting at cache[0], or one token per packed decode row.
struct PaddleTextAttention {
  uint32_t rowsPerLane;
  PaddleTextCacheRow cache[PADDLE_TEXT_MAX_LANES];
};

static_assert(sizeof(PaddleTextFrequencies) == 256);
static_assert(sizeof(PaddleTextProjection) == 12);
static_assert(sizeof(PaddleTextAttention) == 4 + 8 * PADDLE_TEXT_MAX_LANES);
