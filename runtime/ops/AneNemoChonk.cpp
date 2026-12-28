#include "ops/AneNemoChonk.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/Trellis.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;

// 2048 splits both K=3072 into {2048, 1024} (aligned to rotIn=1024) and K=4096 into {2048, 2048}.
constexpr uint32_t kSegment = 2048;
static_assert(kSegment % ANE_FFN_INPUT_BLOCK == 0 && kSegment % ANE_FFN_TILE == 0,
              "ANE NemoChonk segments hold whole 128-channel rotation blocks and 32x32 tiles");
constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
constexpr auto kProgramLimit = std::chrono::seconds(210);
constexpr auto kReloadLimit = std::chrono::seconds(10);
constexpr double kIntermediateFloor = 0x1p-9;
constexpr double kMaximumAneError = 0.10;
constexpr double kMaximumAneInt4Error = 0.25;
constexpr uint16_t kHalfNaN = 0x7e00;

std::vector<uint32_t> segments(uint32_t channels) {
  std::vector<uint32_t> result;
  for (uint32_t begin = 0; begin < channels; begin += kSegment) result.push_back(std::min(kSegment, channels - begin));
  return result;
}

std::vector<uint32_t> rowBuckets() {
  std::vector<uint32_t> rows;
  for (uint32_t r = AneNemoChonk::kMinimumRows; r <= AneNemoChonk::kMaxSingleRows; r += AneNemoChonk::kProgramStep)
    rows.push_back(r);
  return rows;
}

bool validTrellis(const TextMatrix &m, uint32_t rowOffset, uint32_t rows) {
  if (!m.isTrellis() || !m.values || !m.signs || !m.scales) return false;
  if (!trellis_words(m.trellisCode) || !trellis_rotation_block(m.trellisRotIn)) return false;
  if (uint64_t{rowOffset} + rows > m.outputs || !rows) return false;
  if (rowOffset % TRELLIS_OUTPUT_BLOCK != 0 || rows % TRELLIS_OUTPUT_BLOCK != 0) return false;
  if (m.inputs % m.trellisRotIn != 0 || m.inputs % 64u != 0) return false;
  return true;
}

std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> rotationSigns() {
  std::mt19937 generator(20260930);
  std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> signs{};
  for (float &sign : signs) sign = (generator() & 1) ? -1.0f : 1.0f;
  return signs;
}

// 128-channel grouped 1x1 convolution rotation blob for the shared expert intermediate channels.
std::vector<uint8_t> rotationBlob128(uint32_t channels, const std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> &signs) {
  constexpr uint32_t block = ANE_FFN_INPUT_BLOCK;
  std::vector<_Float16> values(uint64_t{channels} * block);
  const float norm = 1.0f / std::sqrt(float(block));
  for (uint32_t channel = 0; channel < channels; ++channel)
    for (uint32_t input = 0; input < block; ++input) {
      const uint32_t output = channel % block;
      const float hadamard = (std::popcount(output & input) & 1) ? -1.0f : 1.0f;
      values[uint64_t{channel} * block + input] = _Float16(signs[output] * hadamard * norm);
    }
  return ane::constantBlob(values);
}

std::string dimensions(uint64_t rows, uint64_t width) {
  return "[1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]";
}
std::string tensor(const char *type, uint64_t rows, uint64_t width) {
  return std::string("tensor<") + type + ", " + dimensions(rows, width) + ">";
}
std::string fp16(double value) {
  char text[32];
  std::snprintf(text, sizeof text, "fp16(%a)", value);
  return text;
}

std::string mixerFuncName(uint32_t rows) { return "nmix_" + std::to_string(rows); }
std::string sharedFuncName(uint32_t rows) { return "nshr_" + std::to_string(rows); }

std::vector<float> bf16Values(const metal::MetalBuffer &buffer, uint64_t count) {
  const auto *bits = static_cast<const uint16_t *>(buffer.contents());
  if (!bits || buffer.sizeBytes() < count * sizeof(uint16_t))
    throw std::invalid_argument("ANE NemoChonk check reads rows the CPU cannot");
  std::vector<float> values(count);
  for (uint64_t i = 0; i < count; ++i) values[i] = widenBfloat16(bits[i]);
  return values;
}

void fillNormalized(const metal::MetalBuffer &input) {
  auto *bits = static_cast<uint16_t *>(input.contents());
  if (!bits) throw std::invalid_argument("ANE NemoChonk check writes rows the CPU cannot");
  std::mt19937 random(20261002);
  std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
  for (uint64_t i = 0; i < input.sizeBytes() / sizeof(uint16_t); ++i)
    bits[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(uniform(random)) >> 16);
}

void emitSliceRows(std::string &body, const char *type, const std::string &name, const std::string &source,
                   uint64_t begin, uint64_t count, uint64_t width) {
  body += "        " + tensor(type, count, width) + " " + name + " = slice_by_size(x = " + source +
          ", begin = tensor<int32, [4]>([0, 0, " + std::to_string(begin) + ", 0]), size = tensor<int32, [4]>(" +
          dimensions(count, width) + "));\n";
}

void emitMatmul(std::string &body, const std::string &name, const std::string &wTensor, const std::string &gsTensor,
                const std::string &xTensor, uint64_t height, uint64_t fullWidth, uint32_t rows, bool int4) {
  const std::string unit = fp16(1.0 / ANE_FFN_INT8_UNIT);
  const std::string nibbleUnit = fp16(1.0 / 16.0);
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto f16 = [&](const std::string &n, uint64_t h, uint64_t w, const std::string &expr) {
    line(tensor("fp16", h, w) + " " + n + " = " + expr);
  };
  if (!int4) {
    f16(name + "_wd", height, fullWidth, "dequantize(input = " + wTensor + ", scale = " + unit + ")");
    f16(name, height, rows,
        "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + name + "_wd, y = " + xTensor + ")");
    return;
  }
  const uint64_t halfW = fullWidth / 2, halfG = halfW / ANE_FFN_INT4_GROUP;
  f16(name + "_wf", height, halfW, "dequantize(input = " + wTensor + ", scale = " + nibbleUnit + ")");
  f16(name + "_wu", height, halfW, "add(x = " + name + "_wf, y = " + fp16(8.0) + ")");
  f16(name + "_whi0", height, halfW, "floor(x = " + name + "_wu)");
  f16(name + "_wlo0", height, halfW, "sub(x = " + name + "_wu, y = " + name + "_whi0)");
  f16(name + "_whi", height, halfW, "sub(x = " + name + "_whi0, y = " + fp16(8.0) + ")");
  f16(name + "_wlo1", height, halfW, "sub(x = " + name + "_wlo0, y = " + fp16(0.5) + ")");
  line(tensor("fp16", height, halfG) + " " + name + "_s0 = slice_by_size(x = " + gsTensor +
       ", begin = tensor<int32, [4]>([0, 0, 0, 0]), size = tensor<int32, [4]>(" + dimensions(height, halfG) + "))");
  line(tensor("fp16", height, halfG) + " " + name + "_s1 = slice_by_size(x = " + gsTensor +
       ", begin = tensor<int32, [4]>([0, 0, 0, " + std::to_string(halfG) + "]), size = tensor<int32, [4]>(" +
       dimensions(height, halfG) + "))");
  f16(name + "_s0u", height, halfW,
      "upsample_nearest_neighbor(scale_factor_height = int32(1), scale_factor_width = int32(" +
          std::to_string(ANE_FFN_INT4_GROUP) + "), x = " + name + "_s0)");
  f16(name + "_s1u", height, halfW,
      "upsample_nearest_neighbor(scale_factor_height = int32(1), scale_factor_width = int32(" +
          std::to_string(ANE_FFN_INT4_GROUP) + "), x = " + name + "_s1)");
  f16(name + "_w0", height, halfW, "mul(x = " + name + "_wlo1, y = " + name + "_s0u)");
  f16(name + "_w1", height, halfW, "mul(x = " + name + "_whi, y = " + name + "_s1u)");
  f16(name + "_y0", height, rows,
      "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + name + "_w0, y = " + xTensor + "_lo)");
  f16(name + "_y1", height, rows,
      "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + name + "_w1, y = " + xTensor + "_hi)");
  f16(name, height, rows, "add(x = " + name + "_y0, y = " + name + "_y1)");
}

std::vector<std::pair<uint32_t, uint32_t>> splitRowRanges(uint32_t rows) {
  if (rows <= AneNemoChonk::kMaxSingleRows) return {{0u, rows}};
  const uint32_t first = rows / 2u;
  return {{0u, first}, {first, rows - first}};
}

} // namespace

std::optional<std::string> AneNemoChonk::unavailable() { return ane::unavailable(); }

const char *AneNemoChonk::unsupported(std::span<const AneNemoMixer> mixers, std::span<const AneNemoShared> shared) {
  if (mixers.empty() || shared.empty()) return "ANE NemoChonk split has no mixer or shared layers";
  if ((mixers.size() + shared.size()) * kSlots > kMostInFlight)
    return "ANE NemoChonk split exceeds Neural Engine in-flight evaluation limit";
  const AneNemoMixer &m0 = mixers.front();
  const AneNemoShared &s0 = shared.front();
  if (!m0.input || !s0.up || !s0.down) return "ANE NemoChonk layer is missing weights";
  const uint32_t hidden = s0.up->inputs;
  const uint32_t mixerW = m0.aneWidth;
  const uint32_t sharedI = s0.up->outputs;
  if (!AneFfn::rotateThreads(hidden)) return "ANE NemoChonk split needs a hidden size ane_ffn_rotate takes";
  if (!mixerW || mixerW % ANE_FFN_INPUT_BLOCK || mixerW > AneFfn::kMostAneChannels)
    return "ANE NemoChonk split needs a 128-aligned mixer slice within ANE limits";
  if (!sharedI || sharedI % ANE_FFN_INPUT_BLOCK || sharedI > AneFfn::kMostAneChannels)
    return "ANE NemoChonk split needs a 128-aligned shared expert width within ANE limits";
  for (const AneNemoMixer &m : mixers) {
    if (!m.input || m.input->inputs != hidden || m.aneWidth != mixerW || m.aneOffset != m0.aneOffset)
      return "ANE NemoChonk mixer layers differ in shape";
    if (!validTrellis(*m.input, m.aneOffset, m.aneWidth))
      return "ANE NemoChonk split requires oQh v2 Trellis mixer projections";
  }
  for (const AneNemoShared &s : shared) {
    if (!s.up || !s.down || s.up->inputs != hidden || s.up->outputs != sharedI || s.down->inputs != sharedI ||
        s.down->outputs != hidden)
      return "ANE NemoChonk shared expert layers differ in shape";
    if (!validTrellis(*s.up, 0, sharedI) || !validTrellis(*s.down, 0, hidden))
      return "ANE NemoChonk split requires oQh v2 Trellis shared expert projections";
  }
  return nullptr;
}

AneNemoChonk::Shape AneNemoChonk::shapeOf(std::span<const AneNemoMixer> mixers,
                                          std::span<const AneNemoShared> shared) {
  if (const char *why = unsupported(mixers, shared)) throw std::invalid_argument(why);
  Shape s;
  s.hidden = shared.front().up->inputs;
  s.mixerWidth = mixers.front().aneWidth;
  s.sharedIntermediate = shared.front().up->outputs;
  s.mixers = static_cast<uint32_t>(mixers.size());
  s.shared = static_cast<uint32_t>(shared.size());
  s.inputSegments = segments(s.hidden);
  s.downSegments = segments(s.sharedIntermediate);
  return s;
}

template <class MakeBuffer, class MakeSurface>
AneNemoChonk::Memory AneNemoChonk::allocate(const Shape &shape, Precision precision, MakeBuffer &&buffer,
                                            MakeSurface &&surface) {
  Memory memory;
  memory.signs = buffer(ANE_FFN_INTERMEDIATE_BLOCK * sizeof(float), "ane nemo signs");
  memory.codes = buffer(uint64_t{kMaxSingleRows} * shape.hidden, "ane nemo input codes");
  memory.status = buffer(sizeof(uint32_t), "ane nemo status");
  memory.onesScale = buffer(uint64_t{kMaxSingleRows} * sizeof(_Float16), "ane nemo ones scale");
  memory.oqhScratch = buffer(
      uint64_t{ANE_FFN_OQH_CHUNK_ROWS} * std::max(shape.hidden, shape.sharedIntermediate) * sizeof(_Float16),
      "ane nemo oqh scratch");
  memory.mixerRowScales =
      buffer(uint64_t{shape.mixers} * shape.mixerWidth * sizeof(_Float16), "ane nemo mixer scales");
  memory.sharedRowScales =
      buffer(uint64_t{shape.shared} * (shape.sharedIntermediate + shape.hidden) * sizeof(_Float16),
             "ane nemo shared scales");
  for (Slot &slot : memory.slots) {
    for (const uint32_t width : shape.inputSegments)
      slot.inputs.push_back(surface(width, kMaxSingleRows, Element::Int8));
    slot.tokenScale = surface(1, kMaxSingleRows, Element::Float16);
    slot.mixerPartial = surface(shape.mixerWidth, kMaxSingleRows, Element::Float16);
    slot.sharedPartial = surface(shape.hidden + 1, kMaxSingleRows, Element::Float16);
  }
  const bool int4 = precision == Precision::Int4;
  for (WeightSet &set : memory.sets) {
    for (const uint32_t width : shape.inputSegments) {
      const uint32_t ww = int4 ? width / 2 : width;
      set.mixer.push_back(surface(shape.mixerWidth, ww, Element::Int8));
      set.up.push_back(surface(shape.sharedIntermediate, ww, Element::Int8));
      if (int4) {
        const uint32_t groups = width / ANE_FFN_INT4_GROUP;
        set.mixerGroupScale.push_back(surface(shape.mixerWidth, groups, Element::Float16));
        set.upGroupScale.push_back(surface(shape.sharedIntermediate, groups, Element::Float16));
      }
    }
    for (const uint32_t width : shape.downSegments) {
      const uint32_t ww = int4 ? width / 2 : width;
      set.down.push_back(surface(shape.hidden, ww, Element::Int8));
      if (int4)
        set.downGroupScale.push_back(surface(shape.hidden, width / ANE_FFN_INT4_GROUP, Element::Float16));
    }
    set.mixerScale = surface(shape.mixerWidth, 1, Element::Float16);
    set.upScale = surface(shape.sharedIntermediate, 1, Element::Float16);
    set.downScale = surface(shape.hidden, 1, Element::Float16);
  }
  return memory;
}

uint64_t AneNemoChonk::plannedBytes(std::span<const AneNemoMixer> mixers, std::span<const AneNemoShared> shared,
                                    Precision precision) {
  uint64_t bytes = 0;
  static_cast<void>(allocate(
      shapeOf(mixers, shared), precision,
      [&](uint64_t size, const char *) {
        bytes += alignUp(size);
        return metal::MetalBuffer{};
      },
      [&](uint32_t rows, uint32_t width, Element element) {
        bytes += ane::Surface::bytes(rows, width, element);
        return ane::Surface{};
      }));
  return bytes;
}

std::vector<AneNemoChonk::Input> AneNemoChonk::mixerInputs(const Shape &shape, const Memory &memory,
                                                           Precision precision) {
  const bool int4 = precision == Precision::Int4;
  std::vector<Input> inputs;
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k)
    inputs.push_back({"x" + std::to_string(k),
                      {&memory.slots[0].inputs[k], &memory.slots[1].inputs[k]},
                      shape.inputSegments[k],
                      0});
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
    const uint32_t width = shape.inputSegments[k], ww = int4 ? width / 2 : width;
    inputs.push_back(
        {"wm" + std::to_string(k), {&memory.sets[0].mixer[k], &memory.sets[1].mixer[k]}, shape.mixerWidth, ww});
    if (int4)
      inputs.push_back({"gsm" + std::to_string(k),
                        {&memory.sets[0].mixerGroupScale[k], &memory.sets[1].mixerGroupScale[k]},
                        shape.mixerWidth,
                        width / ANE_FFN_INT4_GROUP});
  }
  inputs.push_back({"sm", {&memory.sets[0].mixerScale, &memory.sets[1].mixerScale}, shape.mixerWidth, 1});
  return inputs;
}

std::vector<AneNemoChonk::Input> AneNemoChonk::sharedInputs(const Shape &shape, const Memory &memory,
                                                            Precision precision) {
  const bool int4 = precision == Precision::Int4;
  std::vector<Input> inputs;
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k)
    inputs.push_back({"x" + std::to_string(k),
                      {&memory.slots[0].inputs[k], &memory.slots[1].inputs[k]},
                      shape.inputSegments[k],
                      0});
  inputs.push_back({"tx", {&memory.slots[0].tokenScale, &memory.slots[1].tokenScale}, 1, 0});
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
    const uint32_t width = shape.inputSegments[k], ww = int4 ? width / 2 : width;
    inputs.push_back(
        {"wu" + std::to_string(k), {&memory.sets[0].up[k], &memory.sets[1].up[k]}, shape.sharedIntermediate, ww});
    if (int4)
      inputs.push_back({"gsu" + std::to_string(k),
                        {&memory.sets[0].upGroupScale[k], &memory.sets[1].upGroupScale[k]},
                        shape.sharedIntermediate,
                        width / ANE_FFN_INT4_GROUP});
  }
  inputs.push_back({"su", {&memory.sets[0].upScale, &memory.sets[1].upScale}, shape.sharedIntermediate, 1});
  for (uint32_t i = 0; i < shape.downSegments.size(); ++i) {
    const uint32_t width = shape.downSegments[i], ww = int4 ? width / 2 : width;
    inputs.push_back(
        {"wd" + std::to_string(i), {&memory.sets[0].down[i], &memory.sets[1].down[i]}, shape.hidden, ww});
    if (int4)
      inputs.push_back({"gsd" + std::to_string(i),
                        {&memory.sets[0].downGroupScale[i], &memory.sets[1].downGroupScale[i]},
                        shape.hidden,
                        width / ANE_FFN_INT4_GROUP});
  }
  inputs.push_back({"sd", {&memory.sets[0].downScale, &memory.sets[1].downScale}, shape.hidden, 1});
  return inputs;
}

std::string AneNemoChonk::mixerFunction(const Shape &shape, std::span<const Input> inputs, const ane::Surface &output,
                                        uint32_t rows, Precision precision) {
  const bool int4 = precision == Precision::Int4;
  const std::string unit = fp16(1.0 / ANE_FFN_INT8_UNIT);
  std::string parameters, body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto f16 = [&](const std::string &name, uint64_t h, uint64_t w, const std::string &expr) {
    line(tensor("fp16", h, w) + " " + name + " = " + expr);
  };
  for (const Input &input : inputs) {
    const uint32_t width = input.width ? input.width : rows;
    parameters +=
        (parameters.empty() ? "" : ", ") + input.surfaces[0]->bufferType(input.rows, width) + " " + input.name;
    line(tensor(ane::Surface::milType(input.surfaces[0]->element), input.rows, width) + " " + input.name +
         "_t = tensor_buffer_to_tensor<ios17>(input = " + input.name + ")");
  }
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
    const std::string x = "x" + std::to_string(k);
    const uint32_t segW = shape.inputSegments[k];
    f16(x + "_d", segW, rows, "dequantize(input = " + x + "_t, scale = " + unit + ")");
    if (int4) {
      emitSliceRows(body, "fp16", x + "_d_lo", x + "_d", 0, segW / 2, rows);
      emitSliceRows(body, "fp16", x + "_d_hi", x + "_d", segW / 2, segW / 2, rows);
    }
  }
  std::string total;
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
    const std::string idx = std::to_string(k), prod = "m" + idx;
    emitMatmul(body, prod, "wm" + idx + "_t", "gsm" + idx + "_t", "x" + idx + "_d", shape.mixerWidth,
               shape.inputSegments[k], rows, int4);
    if (k) {
      const std::string next = "m_sum" + idx;
      f16(next, shape.mixerWidth, rows, "add(x = " + total + ", y = " + prod + ")");
      total = next;
    } else {
      total = prod;
    }
  }
  f16("yt", shape.mixerWidth, rows, "mul(x = " + total + ", y = sm_t)");
  line(output.bufferType(shape.mixerWidth, rows) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + output.strides(shape.mixerWidth) + "))");
  return "    func " + mixerFuncName(rows) + "<ios18>(" + parameters + ") {\n" + body + "    } -> (y);\n";
}

std::string AneNemoChonk::sharedFunction(const Shape &shape, std::span<const Input> inputs, const ane::Surface &output,
                                         uint32_t rows, Precision precision) {
  const bool int4 = precision == Precision::Int4;
  const uint32_t channels = shape.sharedIntermediate;
  const std::string unit = fp16(1.0 / ANE_FFN_INT8_UNIT);
  std::string parameters, body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto f16 = [&](const std::string &name, uint64_t h, uint64_t w, const std::string &expr) {
    line(tensor("fp16", h, w) + " " + name + " = " + expr);
  };
  for (const Input &input : inputs) {
    const uint32_t width = input.width ? input.width : rows;
    parameters +=
        (parameters.empty() ? "" : ", ") + input.surfaces[0]->bufferType(input.rows, width) + " " + input.name;
    line(tensor(ane::Surface::milType(input.surfaces[0]->element), input.rows, width) + " " + input.name +
         "_t = tensor_buffer_to_tensor<ios17>(input = " + input.name + ")");
  }
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
    const std::string x = "x" + std::to_string(k);
    const uint32_t segW = shape.inputSegments[k];
    f16(x + "_d", segW, rows, "dequantize(input = " + x + "_t, scale = " + unit + ")");
    if (int4) {
      emitSliceRows(body, "fp16", x + "_d_lo", x + "_d", 0, segW / 2, rows);
      emitSliceRows(body, "fp16", x + "_d_hi", x + "_d", segW / 2, segW / 2, rows);
    }
  }
  std::string upTotal;
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
    const std::string idx = std::to_string(k), prod = "um" + idx;
    emitMatmul(body, prod, "wu" + idx + "_t", "gsu" + idx + "_t", "x" + idx + "_d", channels, shape.inputSegments[k],
               rows, int4);
    if (k) {
      const std::string next = "um_sum" + idx;
      f16(next, channels, rows, "add(x = " + upTotal + ", y = " + prod + ")");
      upTotal = next;
    } else {
      upTotal = prod;
    }
  }
  f16("us", channels, rows, "mul(x = " + upTotal + ", y = su_t)");
  // Apply tokenScale before the non-homogeneous clamped ReLU^2: (16 * tanh(max(0, x) / 16))^2 in [0, 256].
  f16("ut", channels, rows, "mul(x = us, y = tx_t)");
  f16("z0", channels, rows, "maximum(x = ut, y = " + fp16(0.0) + ")");
  f16("z1", channels, rows, "mul(x = z0, y = " + fp16(1.0 / 16.0) + ")");
  f16("z2", channels, rows, "tanh(x = z1)");
  f16("z3", channels, rows, "mul(x = z2, y = " + fp16(16.0) + ")");
  f16("h", channels, rows, "mul(x = z3, y = z3)");

  const std::string c = std::to_string(channels), r = std::to_string(rows),
                    block = std::to_string(ANE_FFN_INPUT_BLOCK);
  line("tensor<fp16, [1, " + c + ", 1, " + r + "]> h4 = reshape(x = h, shape = tensor<int32, [4]>([1, " + c + ", 1, " +
       r + "]))");
  line("tensor<fp16, [" + c + ", " + block +
       ", 1, 1]> rotation = const()[name = string(\"rotation\"), val = tensor<fp16, [" + c + ", " + block +
       ", 1, 1]>(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" +
       std::to_string(ane::kConstantOffset) + ")))]");
  line("tensor<fp16, [1, " + c + ", 1, " + r + "]> hr4 = conv(dilations = tensor<int32, [2]>([1, 1]), groups = int32(" +
       std::to_string(channels / ANE_FFN_INPUT_BLOCK) +
       "), pad = tensor<int32, [4]>([0, 0, 0, 0]), pad_type = string(\"valid\"), strides = tensor<int32, [2]>([1, "
       "1]), weight = rotation, x = h4)");
  f16("hr", channels, rows, "reshape(x = hr4, shape = tensor<int32, [4]>(" + dimensions(channels, rows) + "))");
  f16("habs", channels, rows, "abs(x = hr)");
  f16("peak", 1, rows, "reduce_max(x = habs, axes = tensor<int32, [1]>([2]), keep_dims = bool(true))");
  f16("floor", 1, rows, "maximum(x = peak, y = " + fp16(kIntermediateFloor) + ")");
  f16("inverse", 1, rows, "real_div(x = " + fp16(ANE_FFN_INT8_PEAK) + ", y = floor)");
  f16("hs", channels, rows, "mul(x = hr, y = inverse)");
  line(tensor("int8", channels, rows) + " hq = quantize(input = hs, scale = fp16(1), output_dtype = string(\"int8\"))");
  f16("hd", channels, rows, "dequantize(input = hq, scale = " + unit + ")");
  f16("hscale", 1, rows, "mul(x = floor, y = " + fp16(double(ANE_FFN_INT8_UNIT) / ANE_FFN_INT8_PEAK) + ")");
  uint32_t begin = 0;
  std::string downTotal;
  for (size_t i = 0; i < shape.downSegments.size(); ++i) {
    const uint32_t width = shape.downSegments[i];
    const std::string idx = std::to_string(i), part = "hd" + idx, prod = "dm" + idx;
    emitSliceRows(body, "fp16", part, "hd", begin, width, rows);
    if (int4) {
      emitSliceRows(body, "fp16", part + "_lo", part, 0, width / 2, rows);
      emitSliceRows(body, "fp16", part + "_hi", part, width / 2, width / 2, rows);
    }
    emitMatmul(body, prod, "wd" + idx + "_t", "gsd" + idx + "_t", part, shape.hidden, width, rows, int4);
    if (i) {
      const std::string next = "dm_sum" + idx;
      f16(next, shape.hidden, rows, "add(x = " + downTotal + ", y = " + prod + ")");
      downTotal = next;
    } else {
      downTotal = prod;
    }
    begin += width;
  }
  f16("ds", shape.hidden, rows, "mul(x = " + downTotal + ", y = sd_t)");
  f16("yt", shape.hidden + 1, rows, "concat(axis = int32(2), interleave = bool(false), values = (ds, hscale))");
  line(output.bufferType(shape.hidden + 1, rows) +
       " y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
       "strides = tensor<int64, [4]>(" + output.strides(shape.hidden + 1) + "))");
  return "    func " + sharedFuncName(rows) + "<ios18>(" + parameters + ") {\n" + body + "    } -> (y);\n";
}

AneNemoChonk::AneNemoChonk(metal::MetalBackend &backend, std::span<const AneNemoMixer> mixers,
                           std::span<const AneNemoShared> shared, std::function<bool()> interrupted,
                           Precision precision)
    : backend_(backend), precision_(precision), shape_(shapeOf(mixers, shared)),
      mixerAneOffset_(mixers.front().aneOffset), handoff_(backend, kHandoffBound) {
  const auto buffer = [&](uint64_t bytes, const char *label) {
    metal::MetalBuffer made = backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    allocatedBytes_ += made.allocatedBytes();
    return made;
  };
  memory_ = allocate(shape_, precision_, buffer, [&](uint32_t rows, uint32_t width, Element element) {
    ane::Surface surface = ane::Surface::create(backend_, rows, width, element);
    allocatedBytes_ += surface.buffer.allocatedBytes();
    return surface;
  });
  const std::array<float, ANE_FFN_INTERMEDIATE_BLOCK> signs = rotationSigns();
  std::memcpy(memory_.signs.contents(), signs.data(), sizeof signs);
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
  std::fill_n(static_cast<_Float16 *>(memory_.onesScale.contents()), kMaxSingleRows, _Float16(1.0f));

  const auto makeSrc = [](const TextMatrix &m, uint32_t rowOffset, uint32_t rows) {
    return SourceMatrix{m.values, m.signs, m.scales, rowOffset, rows, m.inputs, m.trellisCode, m.trellisRotIn};
  };
  mixers_.reserve(mixers.size());
  for (const AneNemoMixer &m : mixers) mixers_.push_back(makeSrc(*m.input, m.aneOffset, m.aneWidth));
  shared_.reserve(shared.size());
  for (const AneNemoShared &s : shared)
    shared_.emplace_back(makeSrc(*s.up, 0, shape_.sharedIntermediate), makeSrc(*s.down, 0, shape_.hidden));

  const std::vector<Input> mixIn = mixerInputs(shape_, memory_, precision_);
  const std::vector<Input> shrIn = sharedInputs(shape_, memory_, precision_);
  const std::vector<uint32_t> buckets = rowBuckets();
  std::string text = "program(1.3)\n{\n";
  for (const uint32_t rows : buckets) {
    text += mixerFunction(shape_, mixIn, memory_.slots[0].mixerPartial, rows, precision_);
    text += sharedFunction(shape_, shrIn, memory_.slots[0].sharedPartial, rows, precision_);
  }
  program_ = std::make_unique<ane::Program>(text + "}\n", rotationBlob128(shape_.sharedIntermediate, signs),
                                            ane::Program::Limits{kProgramLimit, std::move(interrupted)});

  const auto bindEval = [&](const std::string &name, const std::vector<Input> &inDesc, bool isShared, uint32_t rows) {
    const uint32_t proc = program_->procedure(name);
    const auto bindPair = [&](uint32_t set, uint32_t slot) {
      std::vector<ane::Surface> surfaces;
      for (const std::string &sym : program_->inputs(proc)) {
        const auto found = std::ranges::find(inDesc, sym, &Input::name);
        if (found == inDesc.end()) throw std::logic_error("ANE NemoChonk program has unknown input " + sym);
        surfaces.push_back(*found->surfaces[found->width ? set : slot]);
      }
      const ane::Surface &out = isShared ? memory_.slots[slot].sharedPartial : memory_.slots[slot].mixerPartial;
      return program_->bind(proc, surfaces, out);
    };
    return Evaluation{rows, {{{bindPair(0, 0), bindPair(0, 1)}, {bindPair(1, 0), bindPair(1, 1)}}}};
  };
  for (const uint32_t rows : buckets) {
    mixerEvals_.push_back(bindEval(mixerFuncName(rows), mixIn, false, rows));
    sharedEvals_.push_back(bindEval(sharedFuncName(rows), shrIn, true, rows));
  }

  // Precompute per-row int8 scales for all mixer slices and shared experts once at startup.
  metal::CommandGraph graph;
  const auto addRowScales = [&](const SourceMatrix &src, const metal::MetalBuffer &scalesBuf) {
    for (uint32_t chunkRow0 = 0; chunkRow0 < src.rows; chunkRow0 += ANE_FFN_OQH_CHUNK_ROWS) {
      const uint32_t chunkRows = std::min(ANE_FFN_OQH_CHUNK_ROWS, src.rows - chunkRow0);
      graph.add("ane_ffn_oqh_unrotate_cols", {src.words, src.signs, src.scales, memory_.oqhScratch},
                AneFfnOqhUnrotateParams{.full_k = src.cols,
                                        .row_base = src.rowOffset,
                                        .total_rows = src.rows,
                                        .chunk_row0 = chunkRow0,
                                        .col_base = 0u,
                                        .cols = src.cols,
                                        .scratch_stride = src.cols,
                                        .rows_descend = 0u,
                                        .cols_descend = 0u},
                {chunkRows / TRELLIS_OUTPUT_BLOCK, src.cols / 64u, 1}, {TRELLIS_OUTPUT_BLOCK, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.code}});
      const uint32_t rowGroups = src.rotIn <= 512u ? chunkRows / ANE_FFN_WEIGHT_ROWS : chunkRows;
      graph.add("ane_ffn_oqh_row_scale_inputs", {memory_.oqhScratch, src.signs, scalesBuf, memory_.signs},
                AneFfnOqhPackParams{.rot_in = src.rotIn,
                                    .chunk_row0 = chunkRow0,
                                    .chunk_rows = chunkRows,
                                    .src_col_base = 0u,
                                    .scratch_col0 = 0u,
                                    .scratch_stride = src.cols,
                                    .width = src.cols,
                                    .stride = 0u,
                                    .scale_stride = 0u,
                                    .group_scale_stride = 0u,
                                    .cols_descend = 0u,
                                    .flag = 0u},
                {rowGroups, 1, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
    }
  };
  for (uint32_t i = 0; i < shape_.mixers; ++i) addRowScales(mixers_[i], mixerScales(i));
  for (uint32_t i = 0; i < shape_.shared; ++i) {
    addRowScales(shared_[i].first, sharedScales(i, false));
    addRowScales(shared_[i].second, sharedScales(i, true));
  }
  static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
}

metal::MetalBuffer AneNemoChonk::mixerScales(uint32_t index) const {
  const uint64_t bytes = uint64_t{shape_.mixerWidth} * sizeof(_Float16);
  return backend_.view(memory_.mixerRowScales, uint64_t{index} * bytes, bytes);
}

metal::MetalBuffer AneNemoChonk::sharedScales(uint32_t index, bool down) const {
  const uint64_t perLayer = uint64_t{shape_.sharedIntermediate} + shape_.hidden;
  const uint64_t off = uint64_t{index} * perLayer + (down ? shape_.sharedIntermediate : 0u);
  const uint64_t count = down ? shape_.hidden : shape_.sharedIntermediate;
  return backend_.view(memory_.sharedRowScales, off * sizeof(_Float16), count * sizeof(_Float16));
}

void AneNemoChonk::addPackInputs(metal::CommandGraph &graph, const metal::MetalBuffer &input, uint32_t rowBegin,
                                 uint32_t rows, uint32_t slot) const {
  const uint64_t rowBytes = uint64_t{shape_.hidden} * sizeof(uint16_t);
  const metal::MetalBuffer slice = backend_.view(input, uint64_t{rowBegin} * rowBytes, uint64_t{rows} * rowBytes);
  const Slot &dst = memory_.slots[slot];
  graph.add("ane_ffn_rotate", {slice, memory_.signs, memory_.codes, dst.tokenScale.buffer},
            AneFfnRotateParams{shape_.hidden}, {rows, 1, 1}, {AneFfn::rotateThreads(shape_.hidden), 1, 1});
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  uint32_t channel = 0;
  for (size_t k = 0; k < shape_.inputSegments.size(); ++k) {
    const uint32_t width = shape_.inputSegments[k];
    graph.add("ane_ffn_pack", {memory_.codes, dst.inputs[k].buffer},
              AneFfnPackParams{shape_.hidden, channel, dst.inputs[k].strideBytes},
              {tiles, width / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
    channel += width;
  }
}

void AneNemoChonk::addStageMatrix(metal::CommandGraph &graph, const SourceMatrix &src,
                                  const metal::MetalBuffer &rowScales, std::span<const ane::Surface> outputs,
                                  std::span<const ane::Surface> groupScales, const ane::Surface &scale,
                                  std::span<const uint32_t> segs) const {
  const bool int4 = precision_ == Precision::Int4;
  const uint32_t scaleStride = scale.strideBytes / uint32_t{sizeof(_Float16)};
  for (uint32_t chunkRow0 = 0; chunkRow0 < src.rows; chunkRow0 += ANE_FFN_OQH_CHUNK_ROWS) {
    const uint32_t chunkRows = std::min(ANE_FFN_OQH_CHUNK_ROWS, src.rows - chunkRow0);
    graph.add("ane_ffn_oqh_unrotate_cols", {src.words, src.signs, src.scales, memory_.oqhScratch},
              AneFfnOqhUnrotateParams{.full_k = src.cols,
                                      .row_base = src.rowOffset,
                                      .total_rows = src.rows,
                                      .chunk_row0 = chunkRow0,
                                      .col_base = 0u,
                                      .cols = src.cols,
                                      .scratch_stride = src.cols,
                                      .rows_descend = 0u,
                                      .cols_descend = 0u},
              {chunkRows / TRELLIS_OUTPUT_BLOCK, src.cols / 64u, 1}, {TRELLIS_OUTPUT_BLOCK, 1, 1});
    graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.code}});
    uint32_t input = 0;
    for (size_t k = 0; k < segs.size(); ++k) {
      const uint32_t width = segs[k];
      const uint32_t rowGroups = src.rotIn <= 512u ? chunkRows / ANE_FFN_WEIGHT_ROWS : chunkRows;
      const uint32_t colGroups =
          src.rotIn <= 512u ? (width + 511u) / 512u : ((input + width - 1u) / src.rotIn) - (input / src.rotIn) + 1u;
      if (!int4) {
        graph.add("ane_ffn_oqh_weights_int8_inputs",
                  {memory_.oqhScratch, src.signs, rowScales, outputs[k].buffer, scale.buffer, memory_.signs},
                  AneFfnOqhPackParams{.rot_in = src.rotIn,
                                      .chunk_row0 = chunkRow0,
                                      .chunk_rows = chunkRows,
                                      .src_col_base = 0u,
                                      .scratch_col0 = input,
                                      .scratch_stride = src.cols,
                                      .width = width,
                                      .stride = outputs[k].strideBytes,
                                      .scale_stride = scaleStride,
                                      .group_scale_stride = 0u,
                                      .cols_descend = 0u,
                                      .flag = k == 0 ? 1u : 0u},
                  {rowGroups, colGroups, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
      } else {
        const uint32_t gsStride = groupScales[k].strideBytes / uint32_t{sizeof(_Float16)};
        for (uint32_t halfPass = 0; halfPass < 2; ++halfPass)
          graph.add("ane_ffn_oqh_weights_int4_inputs",
                    {memory_.oqhScratch, src.signs, rowScales, outputs[k].buffer, scale.buffer,
                     groupScales[k].buffer, memory_.signs},
                    AneFfnOqhPackParams{.rot_in = src.rotIn,
                                        .chunk_row0 = chunkRow0,
                                        .chunk_rows = chunkRows,
                                        .src_col_base = 0u,
                                        .scratch_col0 = input,
                                        .scratch_stride = src.cols,
                                        .width = width,
                                        .stride = outputs[k].strideBytes,
                                        .scale_stride = scaleStride,
                                        .group_scale_stride = gsStride,
                                        .cols_descend = 0u,
                                        .flag = halfPass},
                    {rowGroups, colGroups, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
      }
      input += width;
    }
  }
}

void AneNemoChonk::stageMixer(metal::CommandGraph &graph, uint32_t index, uint32_t set) const {
  const WeightSet &target = memory_.sets[set];
  addStageMatrix(graph, mixers_.at(index), mixerScales(index), target.mixer, target.mixerGroupScale, target.mixerScale,
                 shape_.inputSegments);
}

void AneNemoChonk::stageShared(metal::CommandGraph &graph, uint32_t index, uint32_t set) const {
  const WeightSet &target = memory_.sets[set];
  const auto &[up, down] = shared_.at(index);
  addStageMatrix(graph, up, sharedScales(index, false), target.up, target.upGroupScale, target.upScale,
                 shape_.inputSegments);
  addStageMatrix(graph, down, sharedScales(index, true), target.down, target.downGroupScale, target.downScale,
                 shape_.downSegments);
}

uint32_t AneNemoChonk::bucketIndex(uint32_t rows) const {
  if (rows < kMinimumRows || rows > kMaxSingleRows)
    throw std::invalid_argument("ANE NemoChonk slice rows out of range");
  for (uint32_t i = 0; i < mixerEvals_.size(); ++i)
    if (mixerEvals_[i].rows >= rows) return i;
  throw std::invalid_argument("ANE NemoChonk has no bucket for these rows");
}

bool AneNemoChonk::begin() {
  if (std::exchange(unfinished_, false)) {
    handoff_.cancel("a command it split did not finish");
    warnStopped();
  }
  jobs_.clear();
  mixerStagedLayer_ = {~0u, ~0u};
  sharedStagedLayer_ = {~0u, ~0u};
  pendingMixer_.clear();
  pendingShared_.clear();
  committedEvaluations_ = 0;
  return !handoff_.retired();
}

void AneNemoChonk::launchMixer(metal::CommandGraph &graph, uint32_t mixerIndex, const metal::MetalBuffer &input,
                               uint32_t rows) {
  if (!pendingMixer_.empty()) throw std::logic_error("ANE NemoChonk mixer launched before previous finished");
  const auto ranges = splitRowRanges(rows);
  const uint32_t set = mixerIndex & 1u;
  if (mixerStagedLayer_[set] != mixerIndex) {
    stageMixer(graph, mixerIndex, set);
    mixerStagedLayer_[set] = mixerIndex;
  }
  for (uint32_t slot = 0; slot < ranges.size(); ++slot) {
    const auto [r0, count] = ranges[slot];
    addPackInputs(graph, input, r0, count, slot);
    const uint64_t ready = handoff_.next(slot);
    graph.signal(handoff_.event(slot), ready);
    const uint64_t done = handoff_.next(slot);
    jobs_.push_back({false, bucketIndex(count), set, slot, ready, done});
    pendingMixer_.push_back({r0, count, slot, done});
  }
  if (mixerIndex + 1 < shape_.mixers && mixerStagedLayer_[set ^ 1u] != mixerIndex + 1) {
    stageMixer(graph, mixerIndex + 1, set ^ 1u);
    mixerStagedLayer_[set ^ 1u] = mixerIndex + 1;
  }
}

void AneNemoChonk::finishMixer(metal::CommandGraph &graph, const metal::MetalBuffer &packedOutput, uint32_t outStride) {
  const std::vector<PendingSlice> slices = std::exchange(pendingMixer_, {});
  const uint64_t rowBytes = uint64_t{outStride} * sizeof(uint16_t);
  for (const PendingSlice &s : slices) {
    graph.wait(handoff_.event(s.slot), s.done);
    const Slot &src = memory_.slots[s.slot];
    const metal::MetalBuffer dst = backend_.view(packedOutput, uint64_t{s.rowBegin} * rowBytes, uint64_t{s.rows} * rowBytes);
    const uint32_t tiles = (s.rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
    graph.add("ane_moe_write_mixer", {dst, src.mixerPartial.buffer, src.tokenScale.buffer, memory_.status},
              AneMoeWriteMixerParams{shape_.mixerWidth, outStride, mixerAneOffset_,
                                     src.mixerPartial.strideBytes / uint32_t{sizeof(_Float16)}, s.rows},
              {tiles, shape_.mixerWidth / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  }
}

void AneNemoChonk::addShared(metal::CommandGraph &graph, uint32_t sharedIndex, const metal::MetalBuffer &input,
                             uint32_t rows) {
  if (!pendingShared_.empty()) throw std::logic_error("ANE NemoChonk shared expert launched before previous join");
  const auto ranges = splitRowRanges(rows);
  const uint32_t set = sharedIndex & 1u;
  if (sharedStagedLayer_[set] != sharedIndex) {
    stageShared(graph, sharedIndex, set);
    sharedStagedLayer_[set] = sharedIndex;
  }
  for (uint32_t slot = 0; slot < ranges.size(); ++slot) {
    const auto [r0, count] = ranges[slot];
    addPackInputs(graph, input, r0, count, slot);
    const uint64_t ready = handoff_.next(slot);
    graph.signal(handoff_.event(slot), ready);
    const uint64_t done = handoff_.next(slot);
    jobs_.push_back({true, bucketIndex(count), set, slot, ready, done});
    pendingShared_.push_back({r0, count, slot, done});
  }
  if (sharedIndex + 1 < shape_.shared && sharedStagedLayer_[set ^ 1u] != sharedIndex + 1) {
    stageShared(graph, sharedIndex + 1, set ^ 1u);
    sharedStagedLayer_[set ^ 1u] = sharedIndex + 1;
  }
}

void AneNemoChonk::joinShared(metal::CommandGraph &graph, const metal::MetalBuffer &output) {
  const std::vector<PendingSlice> slices = std::exchange(pendingShared_, {});
  const uint64_t rowBytes = uint64_t{shape_.hidden} * sizeof(uint16_t);
  for (const PendingSlice &s : slices) {
    graph.wait(handoff_.event(s.slot), s.done);
    const Slot &src = memory_.slots[s.slot];
    const metal::MetalBuffer dst = backend_.view(output, uint64_t{s.rowBegin} * rowBytes, uint64_t{s.rows} * rowBytes);
    const uint32_t tiles = (s.rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
    // tokenScale was already folded before the non-homogeneous clamped ReLU^2, so join with unit scale.
    graph.add("ane_ffn_join", {dst, src.sharedPartial.buffer, memory_.onesScale, memory_.status},
              AneFfnJoinParams{shape_.hidden, src.sharedPartial.strideBytes / uint32_t{sizeof(_Float16)}, s.rows},
              {tiles, shape_.hidden / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
  }
}

void AneNemoChonk::queue(const Job &job) {
  const auto &evals = job.shared ? sharedEvals_ : mixerEvals_;
  const ane::Program::Binding &binding = evals.at(job.evaluation).bindings.at(job.set).at(job.slot);
  handoff_.queue(
      job.ready, job.done,
      [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
        program_->enqueue(binding, event, wait, signal, std::move(report));
      },
      job.slot);
}

metal::CommandTicket AneNemoChonk::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  if (!pendingMixer_.empty() || !pendingShared_.empty())
    throw std::logic_error("ANE NemoChonk commits with unjoined evaluations");
  if (jobs_.size() > kMostInFlight)
    throw std::logic_error("ANE NemoChonk command queues " + std::to_string(jobs_.size()) +
                           " evaluations, more than the Neural Engine holds in flight");
  const std::vector<Job> jobs = std::exchange(jobs_, {});
  unfinished_ = !jobs.empty();
  committedEvaluations_ = static_cast<uint32_t>(jobs.size());
  const auto cancel = [&](const std::string &reason) {
    if (!std::exchange(unfinished_, false)) return;
    handoff_.cancel(reason);
    warnStopped();
  };
  metal::CommandTicket ticket;
  try {
    ticket = backend_.submitCommandAsync(graph.command(), std::move(completion));
  } catch (const std::exception &error) {
    cancel(std::string("its Metal command was not submitted: ") + error.what());
    throw;
  } catch (...) {
    cancel("its Metal command was not submitted");
    throw;
  }
  for (const Job &job : jobs) queue(job);
  return ticket;
}

std::optional<ane::Handoff::Ran> AneNemoChonk::completed() {
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  if (std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) && ran) {
    handoff_.retire("the Neural Engine's NemoChonk output or scales were not finite");
    ran.reset();
  }
  return ran;
}

bool AneNemoChonk::finish() {
  if (!unfinished_) return true;
  const std::optional<ane::Handoff::Ran> ran = completed();
  if (!ran) {
    warnStopped();
    return false;
  }
  ++served_.commands;
  served_.evaluations += committedEvaluations_;
  served_.milliseconds += std::chrono::duration<double, std::milli>(ran->total).count();
  return true;
}

bool AneNemoChonk::release() {
  if (unfinished_ || !jobs_.empty())
    throw std::logic_error("ANE NemoChonk split released while a command it encoded is unfinished");
  if (released_ || (handoff_.retired() && !handoff_.idle())) return false;
  try {
    program_->unload({kReloadLimit, {}});
  } catch (const std::exception &error) {
    handoff_.retire(std::string("its program did not unload: ") + error.what());
    warnStopped();
    return false;
  }
  released_ = true;
  logLine("Neural Engine NemoChonk program unloaded while idle");
  return true;
}

void AneNemoChonk::restore() noexcept {
  if (!released_ || handoff_.retired()) return;
  released_ = false;
  const auto start = AwakeClock::now();
  std::string failure = "an unknown exception";
  try {
    program_->load({kReloadLimit, {}});
    logLine("Neural Engine NemoChonk program reloaded in ", std::fixed, std::setprecision(2),
            millisecondsSince(start) / 1000.0, " s");
    return;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  handoff_.retire("its program did not load again: " + failure);
  warnStopped();
}

void AneNemoChonk::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine NemoChonk split stopped (", handoff_.reason(),
             "); the GPU runs prefill alone until the engine restarts.");
}

double AneNemoChonk::verify(const HybridText &text, std::span<const AneNemoMixer> mixers,
                            std::span<const AneNemoShared> shared) {
  if (mixers.size() != shape_.mixers || shared.size() != shape_.shared)
    throw std::invalid_argument("ANE NemoChonk split verified on other layers");
  if (handoff_.retired()) throw std::runtime_error("ANE NemoChonk split stopped (" + handoff_.reason() + ")");
  const uint32_t fullMixerOut = mixers[0].input->outputs;
  const auto alloc = [&](uint64_t bytes, const char *label) {
    return backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  const metal::MetalBuffer input = alloc(uint64_t{kMaxSingleRows} * shape_.hidden * 2u, "ane nemo verify in");
  const metal::MetalBuffer mixRef = alloc(uint64_t{kMaxSingleRows} * fullMixerOut * 2u, "ane nemo verify mref");
  const metal::MetalBuffer mixOut = alloc(uint64_t{kMaxSingleRows} * fullMixerOut * 2u, "ane nemo verify mout");
  const metal::MetalBuffer shRef = alloc(uint64_t{kMaxSingleRows} * shape_.hidden * 2u, "ane nemo verify sref");
  const metal::MetalBuffer shOut = alloc(uint64_t{kMaxSingleRows} * shape_.hidden * 2u, "ane nemo verify sout");
  fillNormalized(input);

  const double maxError = precision_ == Precision::Int4 ? kMaximumAneInt4Error : kMaximumAneError;
  double worst = 0.0;
  for (const uint32_t rows : {kMinimumRows, kMaxSingleRows}) {
    // 1. GPU reference for mixer 0 and shared expert 0.
    {
      metal::CommandGraph gpu;
      text.project(gpu, *mixers[0].input, input, mixRef, rows);
      std::memcpy(text.input.contents(), input.contents(), uint64_t{rows} * shape_.hidden * 2u);
      text.dense(gpu, *shared[0].up, *shared[0].down, rows);
      static_cast<void>(backend_.submitCommandAsync(gpu.command()).wait());
      std::memcpy(shRef.contents(), text.update.contents(), uint64_t{rows} * shape_.hidden * 2u);
    }
    // 2. ANE split for mixer 0 (GPU lead [0, aneOffset) + ANE tail [aneOffset, +aneWidth)) and shared expert 0.
    std::memset(mixOut.contents(), 0, uint64_t{rows} * fullMixerOut * 2u);
    std::memset(shOut.contents(), 0, uint64_t{rows} * shape_.hidden * 2u);
    for (Slot &slot : memory_.slots) {
      std::fill_n(static_cast<uint16_t *>(slot.mixerPartial.buffer.contents()),
                  slot.mixerPartial.buffer.sizeBytes() / sizeof(uint16_t), kHalfNaN);
      std::fill_n(static_cast<uint16_t *>(slot.sharedPartial.buffer.contents()),
                  slot.sharedPartial.buffer.sizeBytes() / sizeof(uint16_t), kHalfNaN);
    }
    {
      metal::CommandGraph graph;
      static_cast<void>(begin());
      TextMatrix gpuLead = *mixers[0].input;
      gpuLead.outputs = mixerAneOffset_;
      launchMixer(graph, 0, input, rows);
      text.projectStrided(graph, gpuLead, input, mixOut, rows, fullMixerOut, 0u);
      finishMixer(graph, mixOut, fullMixerOut);
      addShared(graph, 0, input, rows);
      joinShared(graph, shOut);
      static_cast<void>(commit(graph, {}).wait());
      if (!completed())
        throw ane::Refused("ANE NemoChonk verify failed (" + reason() + ")");
    }
    const auto checkErr = [&](const char *what, const std::vector<float> &got, const std::vector<float> &ref,
                              uint32_t stride, uint32_t col0, uint32_t width) {
      double diff = 0.0, mag = 0.0;
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t c = 0; c < width; ++c) {
          const uint64_t idx = uint64_t{r} * stride + col0 + c;
          if (!std::isfinite(got[idx])) {
            handoff_.retire(std::string(what) + " output is not finite");
            throw ane::Refused(std::string("ANE NemoChonk ") + what + " output is not finite");
          }
          const double d = double(got[idx]) - double(ref[idx]);
          diff += d * d;
          mag += double(ref[idx]) * double(ref[idx]);
        }
      const double err = mag > 0.0 ? std::sqrt(diff / mag) : 0.0;
      if (!(err <= maxError)) {
        const std::string msg =
            std::string("ANE NemoChonk ") + what + " differs from GPU by " + std::to_string(100.0 * err) + "%";
        handoff_.retire(msg);
        throw ane::Refused(msg);
      }
      worst = std::max(worst, err);
    };
    const uint64_t mVals = uint64_t{rows} * fullMixerOut;
    checkErr("mixer", bf16Values(mixOut, mVals), bf16Values(mixRef, mVals), fullMixerOut, mixerAneOffset_,
             shape_.mixerWidth);
    const uint64_t sVals = uint64_t{rows} * shape_.hidden;
    checkErr("shared expert", bf16Values(shOut, sVals), bf16Values(shRef, sVals), shape_.hidden, 0u, shape_.hidden);
  }
  return worst;
}

} // namespace splash::ops
