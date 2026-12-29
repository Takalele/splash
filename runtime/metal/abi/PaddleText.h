#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// Eight query heads share one key/value head. KV rows are K0,K1,V0,V1.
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

// The first row sees keys 0 through position inclusive. This is the cache position, not a RoPE coordinate.
struct PaddleTextAttention {
  uint32_t position;
  uint32_t rows;
};

static_assert(sizeof(PaddleTextFrequencies) == 256);
static_assert(sizeof(PaddleTextAttention) == 8);
