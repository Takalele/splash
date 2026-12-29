#pragma once

// SigLIP's 384-pixel training grid has 27 complete patches on each axis. A projected patch row takes five
// 128-column dense tiles; only the first 3 x 14 x 14 values carry pixels.
#define SPLASH_PADDLE_VISION_PATCH 14u
#define SPLASH_PADDLE_VISION_PATCH_COLUMNS 640u
#define SPLASH_PADDLE_VISION_POSITION_SIDE 27u
#define SPLASH_PADDLE_VISION_HIDDEN 1152u
#define SPLASH_PADDLE_VISION_HEAD_DIM 72u
#define SPLASH_PADDLE_VISION_ROPE_THETA 10000.0
