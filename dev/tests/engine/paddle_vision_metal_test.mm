// The PaddleOCR image path against raster-order CPU samples, including grids that upsample just one axis.
#include "LinearNumerics.hpp"
#include "TestBuffers.hpp"
#include "metal/abi/PaddleVision.h"
#include "metal/abi/Vision.h"
#include "ops/Vision.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {

using namespace splash;
using metal::MetalBackend;
using metal::MetalBuffer;
using test::bf16ToFloat;
using test::floatToBf16;
using test::require;
using test::sharedBuffer;

constexpr uint32_t kHidden = SPLASH_PADDLE_VISION_HIDDEN, kHead = SPLASH_PADDLE_VISION_HEAD_DIM;
constexpr uint32_t kColumns = SPLASH_PADDLE_VISION_PATCH_COLUMNS;

uint16_t *words(const MetalBuffer &buffer) { return static_cast<uint16_t *>(buffer.contents()); }
float *floats(const MetalBuffer &buffer) { return static_cast<float *>(buffer.contents()); }

void checkImage(MetalBackend &backend, const MetalBuffer &table, ops::ImageGrid grid) {
  const auto tokens = static_cast<uint32_t>(grid.patches());
  const MetalBuffer pixels = sharedBuffer(backend, grid.pixelBytes(14));
  auto *rgb = static_cast<uint8_t *>(pixels.contents());
  for (uint64_t i = 0; i < pixels.sizeBytes(); ++i) rgb[i] = static_cast<uint8_t>(i * 73 + i / 127);
  const MetalBuffer patches = sharedBuffer(backend, tokens * kColumns * 2);
  const MetalBuffer hidden = sharedBuffer(backend, tokens * kHidden * 2);
  const MetalBuffer cosines = sharedBuffer(backend, tokens * kHead * 4);
  const MetalBuffer sines = sharedBuffer(backend, tokens * kHead * 4);
  metal::CommandGraph graph;
  graph.add("paddle_vision_prepare", {pixels, table, patches, hidden, cosines, sines},
            VisionGridParams{grid.height, grid.width}, {tokens, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());

  // Projector row, then the four concatenated patches within that row.
  for (uint32_t unit = 0; unit < grid.mergedTokens(); ++unit) {
    for (uint32_t part = 0; part < 4; ++part) {
      const uint32_t token = unit * 4 + part;
      const uint32_t y = 2 * (unit / grid.mergedWidth()) + part / 2;
      const uint32_t x = 2 * (unit % grid.mergedWidth()) + part % 2;
      for (uint32_t c = 0; c < kColumns; ++c) {
        double expected = 0;
        if (c < 588) {
          const uint32_t pixel = (14 * y + c % 196 / 14) * (grid.width * 14) + 14 * x + c % 14;
          expected = (rgb[pixel * 3 + c / 196] / 255.0 - 0.5) / 0.5;
        }
        require(std::abs(bf16ToFloat(words(patches)[token * kColumns + c]) - expected) <=
                    0x1p-8 * std::abs(expected) + 1e-6,
                "PaddleOCR normalized channel/row/column patch or padding differs");
      }

      const double sy = std::clamp((y + 0.5) * 27 / grid.height - 0.5, 0.0, 26.0);
      const double sx = std::clamp((x + 0.5) * 27 / grid.width - 0.5, 0.0, 26.0);
      for (uint32_t d = 0; d < kHidden; ++d) {
        double expected = 0;
        for (uint32_t row = uint32_t(sy); row <= std::min(uint32_t(sy) + 1, 26U); ++row)
          for (uint32_t col = uint32_t(sx); col <= std::min(uint32_t(sx) + 1, 26U); ++col)
            expected += (1.0 - std::abs(row - sy)) * (1.0 - std::abs(col - sx)) *
                        bf16ToFloat(words(table)[(row * 27 + col) * kHidden + d]);
        require(std::abs(bf16ToFloat(words(hidden)[token * kHidden + d]) - expected) <=
                    0x1p-8 * std::abs(expected) + 5e-4,
                "PaddleOCR bilinear position differs");
      }
      for (uint32_t d = 0; d < kHead; ++d) {
        const double axis = d % 36 < 18 ? y : x;
        const double angle = axis / std::pow(10000.0, double(d % 18) / 18);
        require(std::abs(floats(cosines)[token * kHead + d] - std::cos(angle)) < 2e-5 &&
                    std::abs(floats(sines)[token * kHead + d] - std::sin(angle)) < 2e-5,
                "PaddleOCR split-half axial RoPE differs");
      }
    }
  }
}

void checkResidual(MetalBackend &backend) {
  const MetalBuffer hidden = sharedBuffer(backend, 4 * kHidden * 2), update = sharedBuffer(backend, hidden.sizeBytes());
  for (uint32_t i = 0; i < 4 * kHidden; ++i) {
    words(hidden)[i] = floatToBf16(float(i % 63) - 31);
    words(update)[i] = floatToBf16(float(i % 17) / 64);
  }
  metal::CommandGraph graph;
  graph.add("paddle_vision_residual", {hidden, update}, {4, 1, 1});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t i = 0; i < 4 * kHidden; ++i)
    require(words(hidden)[i] == floatToBf16(float(i % 63) - 31 + float(i % 17) / 64),
            "PaddleOCR bf16 residual differs");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: paddle-vision-metal METALLIB\n";
    return 2;
  }
  @autoreleasepool {
    try {
      MetalBackend backend(argv[1]);
      const MetalBuffer table = sharedBuffer(backend, 27 * 27 * kHidden * 2);
      for (uint32_t i = 0; i < 27 * 27 * kHidden; ++i) words(table)[i] = floatToBf16(float(i * 19 % 97) - 48);
      constexpr ops::ImageGrid grids[] = {{2, 2}, {6, 10}, {4, 64}, {64, 4}};
      for (ops::ImageGrid grid : grids) checkImage(backend, table, grid);
      checkResidual(backend);
      std::cout << "PaddleOCR vision PASS\n";
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
}
