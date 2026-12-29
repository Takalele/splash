#include "TestChecks.hpp"
#include "model/PaddleDecoder.hpp"

#include <array>
#include <iostream>
#include <span>
#include <vector>

int main() {
  using splash::ImageSpan;
  using splash::model::PaddleDecoder;
  using splash::model::PaddlePositions;
  using splash::test::require;
  constexpr uint32_t image = PaddleDecoder::imageToken;
  constexpr std::array<uint32_t, 16> tokens{101305, image, image, image, image, image, image, 101306,
                                             101305, image, image, image, 101306, 12, 13, 14};
  constexpr std::array images{ImageSpan{.offset = 1, .tokens = 6, .gridHeight = 4, .gridWidth = 6},
                              ImageSpan{.offset = 9, .tokens = 3, .gridHeight = 6, .gridWidth = 2}};
  // Row-major 2 x 3 followed by 3 x 1. Delimiters, the question and generated text advance all three axes.
  constexpr std::array<PaddlePositions::Row, tokens.size()> expected{{
      {101305, 0, 0, 0}, {image, 1, 1, 1}, {image, 1, 1, 2}, {image, 1, 1, 3},
      {image, 1, 2, 1}, {image, 1, 2, 2}, {image, 1, 2, 3}, {101306, 4, 4, 4},
      {101305, 5, 5, 5}, {image, 6, 6, 6}, {image, 6, 7, 6}, {image, 6, 8, 6},
      {101306, 9, 9, 9}, {12, 10, 10, 10}, {13, 11, 11, 11}, {14, 12, 12, 12},
  }};
  for (size_t split = 1; split <= tokens.size(); ++split) {
    PaddlePositions cursor;
    std::array<PaddlePositions::Row, tokens.size()> rows{};
    std::vector<uint32_t> sources;
    for (size_t start = 0; start < tokens.size(); start += split) {
      const auto chunk = std::span(tokens).subspan(start, std::min(split, tokens.size() - start));
      cursor.write(chunk, images, rows.data() + start, [&](size_t index, uint32_t first, uint32_t local, uint32_t count) {
        require(first + count <= chunk.size(), "overlay crossed the chunk boundary");
        require(start + first == images[index].offset + local, "overlay shifted in the prompt");
        for (uint32_t i = 0; i < count; ++i) sources.push_back(static_cast<uint32_t>(100 * index) + local + i);
      });
    }
    require(rows == expected, "Paddle image or following text used the wrong rotary position");
    require(sources == std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 100, 101, 102}, "wrong image embedding rows");
  }
  std::cout << "PaddleOCR multimodal positions passed\n";
}
