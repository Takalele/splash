// Fixed INT8 matmuls, sharing fp16 scales and rotation across procedures, cold and from the service's cache.
#include "TestFiles.hpp"
#include "ane/Constants.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

using namespace splash;
using ane::Program;
using ane::Surface;

namespace {

constexpr uint32_t kWidth = 64;
const Program::Limits kLimits{std::chrono::seconds(30), {}};

template <class T> T *row(const Surface &surface, uint32_t index) {
  return static_cast<T *>(surface.buffer.contents()) + index * surface.strideBytes / sizeof(T);
}

int weight(uint32_t i, uint32_t j, bool up) { return int((11 * i + 3 * j + (up ? 71 : 0)) % 255) - 127; }

void exercise(metal::MetalBackend &backend, const std::filesystem::path &cache) {
  const auto x = Surface::create(backend, kWidth, kWidth, Surface::Element::Int8);
  const auto y = Surface::create(backend, kWidth, kWidth, Surface::Element::Float16);
  const auto weights = Surface::create(backend, kWidth, kWidth + 1, Surface::Element::Int8);
  const auto scales = Surface::create(backend, kWidth, 1, Surface::Element::Float16);
  std::array<_Float16, kWidth> rotation;
  for (uint32_t i = 0; i < kWidth; ++i) {
    std::fill_n(row<int8_t>(x, i), kWidth, 0);
    row<int8_t>(x, i)[i] = 64;
    std::fill_n(row<_Float16>(scales, i), scales.strideBytes / 2, std::numeric_limits<float>::infinity());
    row<_Float16>(scales, i)[0] = i % 2 ? 0.5f : 2.0f;
    rotation[i] = _Float16(int(i) - 32) / 128;
  }
  ane::Constants constants(ane::constantBlob(rotation));
  try {
    static_cast<void>(constants.tensor("bad", scales, kWidth, 2));
    throw std::runtime_error("accepted a nonfinite scale");
  } catch (const std::invalid_argument &) {
  }
  std::string mil = "program(1.3)\n{\n";
  for (bool up : {false, true}) {
    const std::string w = up ? "uw" : "dw";
    for (uint32_t i = 0; i < kWidth; ++i)
      for (uint32_t j = 0; j < kWidth; ++j) row<int8_t>(weights, i)[j] = weight(i, j, up);
    mil += "    func " + w + "_product<ios18>(" + x.bufferType(kWidth, kWidth) + " x) {\n";
    mil += constants.tensor(w, weights, kWidth, kWidth);
    mil += constants.tensor("s", scales, kWidth, 1);
    mil += "        tensor<fp16, [1, 1, 64, 1]> r = const()[name = string(\"r\"), val = tensor<fp16, [1, 1, 64, 1]>"
           "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" +
           std::to_string(ane::kConstantOffset) + ")))];\n"
           "        tensor<int8, [1, 1, 64, 64]> xt = tensor_buffer_to_tensor<ios17>(input = x);\n"
           "        tensor<fp16, [1, 1, 64, 64]> xf = dequantize(input = xt, scale = fp16(0x1p-7));\n"
           "        tensor<fp16, [1, 1, 64, 64]> wf = dequantize(input = " + w + ", scale = fp16(0x1p-7));\n"
           "        tensor<fp16, [1, 1, 64, 64]> p = matmul(transpose_x = bool(false), transpose_y = bool(false), "
           "x = wf, y = xf);\n"
           "        tensor<fp16, [1, 1, 64, 64]> q = mul(x = p, y = s);\n"
           "        tensor<fp16, [1, 1, 64, 64]> z = add(x = q, y = r);\n        " + y.bufferType(kWidth, kWidth) +
           " y = tensor_to_tensor_buffer<ios17>(input = z, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
           "strides = tensor<int64, [4]>(" + y.strides(kWidth) + "));\n    } -> (y);\n";
  }
  mil += "}\n";
  // Header, four records, two packed weight matrices, one rotation and one shared scale vector.
  if (constants.bytes().size() != 5 * 64 + 2 * kWidth * kWidth + 2 * sizeof(rotation))
    throw std::runtime_error("constants were not packed once each");
  const Program::Kept kept{cache.filename().string()};
  const auto evaluate = [&](Program &program, bool up) {
    const auto binding = program.bind(program.procedure(up ? "uw_product" : "dw_product"), {&x, 1}, y);
    auto event = backend.newSharedEvent();
    const auto result = std::make_shared<std::promise<bool>>();
    auto done = result->get_future();
    event.signal(1);
    program.enqueue(binding, event, 1, 2, [result](bool success) { result->set_value(success); });
    if (done.wait_for(std::chrono::seconds(10)) != std::future_status::ready || !done.get())
      throw std::runtime_error("constant matmul evaluation failed");
    for (uint32_t i = 0; i < kWidth; ++i)
      for (uint32_t j = 0; j < kWidth; ++j) {
        const float expected = weight(i, j, up) / 256.0f * row<_Float16>(scales, i)[0] + rotation[i];
        if (row<_Float16>(y, i)[j] != expected) throw std::runtime_error("incorrect constant matmul");
      }
  };
  {
    Program program(mil, constants.bytes(), kept, kLimits, cache);
    evaluate(program, false);
  }
  {
    Program program(kept, kLimits, cache);
    if (program.load(kLimits)) throw std::runtime_error("recompiled an already kept program");
    evaluate(program, true);
  }
  Program::discard(kept, kLimits, cache);
  if (std::filesystem::exists(cache / kept.key)) throw std::runtime_error("kept files survived discard");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "usage: ane-constants METALLIB\n";
    return 2;
  }
  try {
    metal::MetalBackend backend(argv[1]);
    const test::TemporaryDirectory cache("splash-ane-constants");
    exercise(backend, cache.path());
  } catch (const std::exception &error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
  std::cout << "ane-constants: all checks passed\n";
  return 0;
}
