#include "ops/AneMoe.hpp"
#include "ane/Constants.hpp"

#include "Bfloat16.hpp"
#include "Checked.hpp"
#include "StderrLine.hpp"
#include "Supervision.hpp"
#include "metal/abi/AneFfn.h"
#include "metal/abi/QuantFormat.h"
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

constexpr uint32_t kSegment = 2560;
static_assert(kSegment % ANE_FFN_INPUT_BLOCK == 0 && kSegment % ANE_FFN_TILE == 0,
              "ANE MoE segments hold whole 128-channel rotation blocks and 32x32 tiles");
constexpr auto kHandoffBound = std::chrono::seconds(2);
static_assert(kHandoffBound < supervision::kGpuWaitLimit);
constexpr auto kProgramLimit = std::chrono::seconds(210);
constexpr auto kReloadLimit = std::chrono::seconds(10);
constexpr double kIntermediateFloor = 0x1p-9;
constexpr double kMaximumAneError = 0.10;
constexpr double kMaximumAneInt4Error = 0.25;
constexpr double kMaximumOutputError = 0.01;
constexpr uint16_t kHalfNaN = 0x7e00;

std::vector<uint32_t> segments(uint32_t channels) {
  std::vector<uint32_t> result;
  for (uint32_t begin = 0; begin < channels; begin += kSegment) result.push_back(std::min(kSegment, channels - begin));
  return result;
}

std::vector<uint32_t> rowBuckets() {
  std::vector<uint32_t> rows;
  for (uint32_t r = AneMoe::kMinimumRows; r <= AneMoe::kMaximumRows; r += AneMoe::kProgramStep) rows.push_back(r);
  return rows;
}

bool validSegment(const QuantizedSegment &segment, uint32_t rowOffset, uint32_t rows) {
  if (segment.isFloat()) return false;
  if (uint64_t{rowOffset} + rows > segment.outputSize || !rows) return false;
  if (segment.isTrellis()) {
    if (!segment.plane0 || !segment.plane1 || !segment.meta) return false;
    if (segment.rotOut != TRELLIS_OUTPUT_BLOCK || !trellis_rotation_block(segment.rotIn)) return false;
    if (rowOffset % TRELLIS_OUTPUT_BLOCK != 0 || rows % TRELLIS_OUTPUT_BLOCK != 0) return false;
    if (segment.inputSize % segment.rotIn != 0) return false;
    return true;
  }
  if (segment.layout != QuantizedSegment::Layout::Planes) return false;
  if (rowOffset % QUANT_TILE_ROWS != 0 || rows % QUANT_TILE_ROWS != 0) return false;
  return segment.plane0 && segment.meta;
}

struct MixerMatch final {
  size_t segmentIndex = 0;
  uint32_t rowOffset = 0;
};

std::optional<MixerMatch> findMixerSlice(const Projection &projection, uint32_t aneOffset, uint32_t aneWidth) {
  if (projection.lora || projection.planeInputs() || (projection.rotation && !projection.isTrellis()))
    return std::nullopt;
  const auto &segs = projection.blocks().segments;
  for (size_t i = 0; i < segs.size(); ++i) {
    const QuantizedSegment &s = segs[i];
    if (s.columnOffset == aneOffset && s.outputSize == aneWidth) {
      if (!validSegment(s, 0, aneWidth)) return std::nullopt;
      return MixerMatch{i, 0};
    }
    if (s.columnOffset == 0 && s.outputSize == 2 * aneWidth && aneOffset == aneWidth) {
      if (!validSegment(s, aneWidth, aneWidth)) return std::nullopt;
      return MixerMatch{i, aneWidth};
    }
  }
  return std::nullopt;
}

// Equal K segments keep the fp16 matmuls narrow (four 1024-wide segments on Qwen3.6-35B).
uint32_t outputSegmentsOf(const AneMoeLayer &layer) {
  const Projection *p = layer.mixerOutput;
  if (!p || p->lora || p->planeInputs() || p->destination != FloatOutput::BFloat16 ||
      p->inputSize != layer.mixerAneWidth || p->outputSize != layer.mixerInput->inputSize ||
      (p->rotation && !p->isTrellis()))
    return 0;
  uint32_t segments = 2;
  while (segments < 8 && p->inputSize / segments > 1536) segments *= 2;
  if (p->inputSize % (segments * ANE_FFN_ROTATION_UNIT)) return 0;
  uint32_t covered = 0;
  for (const QuantizedSegment &s : p->blocks().segments) {
    if (s.columnOffset != covered || s.quantizedRows() || s.isTrellis() != p->isTrellis() ||
        (s.isFloat() ? !s.plane0 : !validSegment(s, 0, s.outputSize)))
      return 0;
    covered += s.outputSize;
  }
  return covered == p->outputSize ? segments : 0;
}

bool anyTrellis(std::span<const AneMoeLayer> layers) {
  for (const AneMoeLayer &layer : layers) {
    if (layer.sharedGate->isTrellis() || layer.sharedUp->isTrellis() || layer.sharedDown->isTrellis()) return true;
    const auto match = findMixerSlice(*layer.mixerInput, layer.mixerAneOffset, layer.mixerAneWidth);
    if (match && layer.mixerInput->blocks().segments[match->segmentIndex].isTrellis()) return true;
  }
  return false;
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

std::string mixerFuncName(uint32_t rows) { return "mix_" + std::to_string(rows); }
std::string sharedFuncName(uint32_t rows) { return "shr_" + std::to_string(rows); }
std::string outputFuncName(uint32_t rows) { return "out_" + std::to_string(rows); }

void fillNormalized(const metal::MetalBuffer &normalized) {
  auto *bits = static_cast<uint16_t *>(normalized.contents());
  if (!bits) throw std::invalid_argument("ANE MoE check writes rows the CPU cannot");
  std::mt19937 random(20261001);
  std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
  for (uint64_t i = 0; i < normalized.sizeBytes() / sizeof(uint16_t); ++i)
    bits[i] = static_cast<uint16_t>(std::bit_cast<uint32_t>(uniform(random)) >> 16);
}

} // namespace

const char *AneMoe::unsupported(std::span<const AneMoeLayer> layers) {
  if (layers.empty()) return "ANE MoE split has no layers";
  if (uint64_t{layers.size()} * 2 > kMostInFlight)
    return "ANE MoE split queues more evaluations than the Neural Engine holds in flight";
  const AneMoeLayer &first = layers.front();
  if (!first.mixerInput || !first.sharedGate || !first.sharedUp || !first.sharedDown)
    return "ANE MoE split layer is missing mixer or shared expert weights";
  const uint32_t hidden = first.mixerInput->inputSize;
  const uint32_t mixerW = first.mixerAneWidth;
  const uint32_t sharedI = first.sharedGate->outputSize;
  if (!AneFfn::rotateThreads(hidden)) return "ANE MoE split needs a hidden size ane_ffn_rotate takes";
  if (!mixerW || mixerW % ANE_FFN_INPUT_BLOCK || mixerW > AneFfn::kMostAneChannels)
    return "ANE MoE split needs a mixer slice aligned to 128 channels within ANE limits";
  if (!sharedI || sharedI % ANE_FFN_INPUT_BLOCK || sharedI > AneFfn::kMostAneChannels)
    return "ANE MoE split needs a shared expert intermediate size aligned to 128 channels within ANE limits";
  for (const AneMoeLayer &layer : layers) {
    if (!layer.mixerInput || !layer.sharedGate || !layer.sharedUp || !layer.sharedDown)
      return "ANE MoE split layer is missing mixer or shared expert weights";
    if (layer.sharedLora) return "ANE MoE split does not apply shared expert LoRA updates";
    if (layer.mixerInput->inputSize != hidden || layer.mixerAneWidth != mixerW)
      return "ANE MoE split layers differ in mixer shape";
    if (layer.sharedGate->outputSize != sharedI || layer.sharedGate->inputSize != hidden ||
        layer.sharedUp->outputSize != sharedI || layer.sharedUp->inputSize != hidden ||
        layer.sharedDown->outputSize != hidden || layer.sharedDown->inputSize != sharedI)
      return "ANE MoE split layers differ in shared expert shape";
    if (!findMixerSlice(*layer.mixerInput, layer.mixerAneOffset, layer.mixerAneWidth))
      return "ANE MoE split needs a quantized or oQh v2 Trellis mixer gate slice";
    if (!validSegment(*layer.sharedGate, 0, sharedI) || !validSegment(*layer.sharedUp, 0, sharedI) ||
        !validSegment(*layer.sharedDown, 0, hidden))
      return "ANE MoE split needs quantized or oQh v2 Trellis shared expert projections";
    if (layer.sharedDown->isTrellis() && layer.sharedDown->rotIn > 512u &&
        layer.sharedDown->inputSize > kSegment)
      return "ANE MoE split shared expert down projection exceeds single-segment rotation limit";
  }
  return nullptr;
}

AneMoe::Shape AneMoe::shapeOf(std::span<const AneMoeLayer> layers, uint32_t gateColumns) {
  if (const char *reason = unsupported(layers)) throw std::invalid_argument(reason);
  Shape shape;
  shape.hidden = layers.front().mixerInput->inputSize;
  shape.mixerWidth = gateColumns ? gateColumns : layers.front().mixerAneWidth;
  if (shape.mixerWidth > layers.front().mixerAneWidth || shape.mixerWidth % ANE_FFN_INPUT_BLOCK)
    throw std::invalid_argument("invalid ANE mixer gate column count");
  shape.sharedIntermediate = layers.front().sharedGate->outputSize;
  shape.layers = static_cast<uint32_t>(layers.size());
  shape.edge0Latent = layers.front().edge0Latent;
  shape.inputSegments = segments(shape.hidden);
  shape.downSegments = segments(shape.sharedIntermediate);
  if (anyTrellis(layers))
    shape.oqhScratchBytes = uint64_t{ANE_FFN_OQH_CHUNK_ROWS} * std::max(shape.hidden, shape.sharedIntermediate) *
                            sizeof(_Float16);
  // Partial inputs are tried only if overlapping outputs lost their timing comparison.
  if (shape.mixerWidth != layers.front().mixerAneWidth) return shape;
  for (const AneMoeLayer &layer : layers) {
    const uint32_t count = outputSegmentsOf(layer);
    if (!count) continue;
    shape.outputSegments = count;
    if (layer.mixerOutput->isTrellis()) {
      // Staging decodes a segment at a time; the same scratch then holds rotated activations.
      const uint64_t weights = uint64_t{shape.hidden} * (shape.mixerWidth / count) * sizeof(_Float16);
      const uint64_t rotated = trellisRotatedBytes(kMaximumRows, shape.mixerWidth, layer.mixerOutput->rotation.block,
                                                  sizeof(uint16_t));
      shape.oqhScratchBytes = std::max({shape.oqhScratchBytes, weights, rotated});
    }
  }
  return shape;
}

template <class MakeBuffer, class MakeSurface>
AneMoe::Memory AneMoe::allocate(const Shape &shape, Precision precision, MakeBuffer &&buffer,
                                MakeSurface &&surface) {
  Memory memory;
  memory.signs = buffer(ANE_FFN_INTERMEDIATE_BLOCK * sizeof(float), "ane moe signs");
  memory.codes = buffer(uint64_t{kMaximumRows} * shape.hidden, "ane moe input codes");
  memory.status = buffer(sizeof(uint32_t), "ane moe status");
  if (shape.oqhScratchBytes) memory.oqhScratch = buffer(shape.oqhScratchBytes, "ane moe oqh scratch");
  if (shape.outputSegments) {
    const uint32_t width = shape.mixerWidth / shape.outputSegments;
    for (uint32_t s = 0; s < shape.outputSegments; ++s)
      memory.outputWeights.push_back(surface(shape.hidden, width, Element::Float16));
    for (OutputSlot &slot : memory.outputs) {
      slot.scales = buffer(kMaximumRows * sizeof(float), "ane moe output scales");
      for (uint32_t s = 0; s < shape.outputSegments; ++s)
        slot.inputs.push_back(surface(width, kMaximumRows, Element::Float16));
      slot.partial = surface(shape.hidden, kMaximumRows, Element::Float16);
    }
  }
  memory.mixerRowScales =
      buffer(uint64_t{shape.layers} * shape.mixerWidth * sizeof(_Float16), "ane moe mixer scales");
  memory.sharedRowScales =
      buffer(uint64_t{shape.layers} * (2 * shape.sharedIntermediate + shape.hidden) * sizeof(_Float16),
             "ane moe shared scales");
  for (const uint32_t width : shape.inputSegments)
    memory.inputs.push_back(surface(width, kMaximumRows, Element::Int8));
  memory.tokenScale = surface(1, kMaximumRows, Element::Float16);
  memory.mixerPartial = surface(shape.mixerWidth, kMaximumRows, Element::Float16);
  memory.sharedPartial = surface(shape.hidden + 1, kMaximumRows, Element::Float16);
  const bool int4 = precision == Precision::Int4;
  for (WeightSet &set : memory.sets) {
    for (const uint32_t width : shape.inputSegments) {
      const uint32_t ww = int4 ? width / 2 : width;
      set.mixer.push_back(surface(shape.mixerWidth, ww, Element::Int8));
      set.gate.push_back(surface(shape.sharedIntermediate, ww, Element::Int8));
      set.up.push_back(surface(shape.sharedIntermediate, ww, Element::Int8));
      if (int4) {
        const uint32_t groups = width / ANE_FFN_INT4_GROUP;
        set.mixerGroupScale.push_back(surface(shape.mixerWidth, groups, Element::Float16));
        set.gateGroupScale.push_back(surface(shape.sharedIntermediate, groups, Element::Float16));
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
    set.gateScale = surface(shape.sharedIntermediate, 1, Element::Float16);
    set.upScale = surface(shape.sharedIntermediate, 1, Element::Float16);
    set.downScale = surface(shape.hidden, 1, Element::Float16);
  }
  return memory;
}

uint64_t AneMoe::plannedBytes(std::span<const AneMoeLayer> layers, Precision precision) {
  uint64_t bytes = 0;
  static_cast<void>(allocate(
      shapeOf(layers), precision,
      [&](uint64_t size, const char *) {
        bytes += alignUp(size);
        return metal::MetalBuffer{};
      },
      [&](uint32_t rows, uint32_t width, Element element) {
        bytes += ane::Surface::bytes(rows, width, element);
        return ane::Surface{};
      }));
  if (layers.front().edge0Latent && precision == Precision::Int8)
    bytes += AneEdge0::plannedBytes(layers.front().edge0Latent);
  return bytes;
}

std::vector<AneMoe::Input> AneMoe::mixerInputs(const Shape &shape, const Memory &memory, Precision precision) {
  const bool int4 = precision == Precision::Int4;
  std::vector<Input> inputs;
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k)
    inputs.push_back({"x" + std::to_string(k), {&memory.inputs[k], &memory.inputs[k]}, shape.inputSegments[k], 0});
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

std::vector<AneMoe::Input> AneMoe::sharedInputs(const Shape &shape, const Memory &memory, Precision precision) {
  const bool int4 = precision == Precision::Int4;
  std::vector<Input> inputs;
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k)
    inputs.push_back({"x" + std::to_string(k), {&memory.inputs[k], &memory.inputs[k]}, shape.inputSegments[k], 0});
  inputs.push_back({"tx", {&memory.tokenScale, &memory.tokenScale}, 1, 0});
  for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
    const uint32_t width = shape.inputSegments[k], ww = int4 ? width / 2 : width;
    inputs.push_back({"wg" + std::to_string(k),
                      {&memory.sets[0].gate[k], &memory.sets[1].gate[k]},
                      shape.sharedIntermediate,
                      ww});
    inputs.push_back({"wu" + std::to_string(k),
                      {&memory.sets[0].up[k], &memory.sets[1].up[k]},
                      shape.sharedIntermediate,
                      ww});
    if (int4) {
      const uint32_t groups = width / ANE_FFN_INT4_GROUP;
      inputs.push_back({"gsg" + std::to_string(k),
                        {&memory.sets[0].gateGroupScale[k], &memory.sets[1].gateGroupScale[k]},
                        shape.sharedIntermediate,
                        groups});
      inputs.push_back({"gsu" + std::to_string(k),
                        {&memory.sets[0].upGroupScale[k], &memory.sets[1].upGroupScale[k]},
                        shape.sharedIntermediate,
                        groups});
    }
  }
  inputs.push_back({"sg", {&memory.sets[0].gateScale, &memory.sets[1].gateScale}, shape.sharedIntermediate, 1});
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

namespace {

// Emits either W8A8 dequantize+matmul or packed int4 (split-half + upsample_nearest_neighbor) matmul.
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

void emitSliceRows(std::string &body, const char *type, const std::string &name, const std::string &source,
                   uint64_t begin, uint64_t count, uint64_t width) {
  body += "        " + tensor(type, count, width) + " " + name + " = slice_by_size(x = " + source +
          ", begin = tensor<int32, [4]>([0, 0, " + std::to_string(begin) + ", 0]), size = tensor<int32, [4]>(" +
          dimensions(count, width) + "));\n";
}

} // namespace

std::vector<uint8_t> AneMoe::rotation(uint32_t channels) { return rotationBlob128(channels, rotationSigns()); }

std::string AneMoe::mixerFunction(const Shape &shape, std::span<const Input> inputs, const ane::Surface &output,
                                  uint32_t rows, Precision precision, ane::Constants *constants) {
  const bool int4 = precision == Precision::Int4;
  const std::string unit = fp16(1.0 / ANE_FFN_INT8_UNIT);
  std::string parameters, body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto f16 = [&](const std::string &name, uint64_t h, uint64_t w, const std::string &expr) {
    line(tensor("fp16", h, w) + " " + name + " = " + expr);
  };
  for (const Input &input : inputs) {
    if (constants && input.width) {
      body += constants->tensor(input.name + "_t", *input.surfaces[0], input.rows, input.width);
      continue;
    }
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

std::string AneMoe::sharedFunction(const Shape &shape, std::span<const Input> inputs, const ane::Surface &output,
                                   uint32_t rows, Precision precision, ane::Constants *constants) {
  const bool int4 = precision == Precision::Int4;
  const uint32_t channels = shape.sharedIntermediate;
  const std::string unit = fp16(1.0 / ANE_FFN_INT8_UNIT);
  std::string parameters, body;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto f16 = [&](const std::string &name, uint64_t h, uint64_t w, const std::string &expr) {
    line(tensor("fp16", h, w) + " " + name + " = " + expr);
  };
  for (const Input &input : inputs) {
    if (constants && input.width) {
      body += constants->tensor(input.name + "_t", *input.surfaces[0], input.rows, input.width);
      continue;
    }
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
  for (const char *proj : {"g", "u"}) {
    const std::string p = proj;
    std::string total;
    for (uint32_t k = 0; k < shape.inputSegments.size(); ++k) {
      const std::string idx = std::to_string(k), prod = p + "m" + idx;
      emitMatmul(body, prod, "w" + p + idx + "_t", "gs" + p + idx + "_t", "x" + idx + "_d", channels,
                 shape.inputSegments[k], rows, int4);
      if (k) {
        const std::string next = p + "m_sum" + idx;
        f16(next, channels, rows, "add(x = " + total + ", y = " + prod + ")");
        total = next;
      } else {
        total = prod;
      }
    }
    f16(p + "s", channels, rows, "mul(x = " + total + ", y = s" + p + "_t)");
  }
  f16("gt", channels, rows, "mul(x = gs, y = tx_t)");
  f16("gh", channels, rows, "mul(x = gt, y = " + fp16(0.5) + ")");
  f16("th", channels, rows, "tanh(x = gh)");
  f16("tp", channels, rows, "add(x = th, y = " + fp16(1.0) + ")");
  f16("silu", channels, rows, "mul(x = gh, y = tp)");
  f16("h", channels, rows, "mul(x = silu, y = us)");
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

ane::Program::Binding AneMoe::bind(const ane::Program &program, uint32_t proc, std::span<const Input> inputs,
                                    const ane::Surface &output, uint32_t set) {
  const auto &symbols = program.inputs(proc);
  if (symbols.size() != inputs.size()) throw ane::Refused("unexpected ANE MoE input count");
  std::vector<ane::Surface> surfaces;
  surfaces.reserve(symbols.size());
  for (const std::string &sym : symbols) {
    const auto found = std::ranges::find(inputs, sym, &Input::name);
    if (found == inputs.end()) throw ane::Refused("unknown ANE MoE input " + sym);
    surfaces.push_back(*found->surfaces[set]);
  }
  return program.bind(proc, surfaces, output);
}

AneMoe::AneMoe(metal::MetalBackend &backend, const Linear &linear, std::span<const AneMoeLayer> layers,
               std::function<bool()> interrupted, Precision precision, uint32_t gateColumns)
    : backend_(backend), linear_(linear), precision_(precision), shape_(shapeOf(layers, gateColumns)),
      handoff_(backend, kHandoffBound) {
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

  const auto makeSlice = [](const QuantizedSegment &seg, uint32_t rowOffset, uint32_t rows) {
    SourceSlice src;
    src.rowOffset = rowOffset;
    src.rows = rows;
    src.cols = seg.inputSize;
    if (seg.isTrellis()) {
      src.trellis = true;
      src.trellisCode = seg.trellisCode;
      src.rotIn = seg.rotIn;
      src.fullK = seg.inputSize;
      src.buffers = {seg.plane0, seg.plane1, seg.meta};
    } else {
      src.groups = seg.inputSize / 32u;
      src.format = seg.kernelFormat();
      src.buffers = {seg.plane0, seg.plane1Slot(), seg.meta};
    }
    return src;
  };

  layers_.reserve(layers.size());
  for (const AneMoeLayer &layer : layers) {
    const auto match = findMixerSlice(*layer.mixerInput, layer.mixerAneOffset, layer.mixerAneWidth);
    if (!match) throw std::invalid_argument("ANE MoE layer has no valid mixer slice");
    const auto &segs = layer.mixerInput->blocks().segments;
    // Keep the prefix on the GPU: a packed attention Q and its first gate columns stay one segment,
    // and a Trellis view retains its original input rotation. The ANE writes the disjoint suffix.
    const uint32_t gpuGate = layer.mixerAneWidth - shape_.mixerWidth;
    const uint32_t leading = match->rowOffset + gpuGate;
    BlockWeights gpuWeights;
    for (size_t i = 0; i < segs.size(); ++i) {
      if (i != match->segmentIndex) {
        gpuWeights.segments.push_back(segs[i]);
      } else if (leading) {
        QuantizedSegment s = segs[i];
        s.columnOffset = 0;
        Projection single(s.outputSize, s.inputSize, BlockWeights{{s}});
        QuantizedSegment lead = single.rows(backend_, {{0, leading}}).blocks().segments.front();
        lead.columnOffset = segs[i].columnOffset;
        gpuWeights.segments.push_back(std::move(lead));
      }
    }
    Projection gpuMixer(layer.mixerInput->outputSize, layer.mixerInput->inputSize, std::move(gpuWeights), true);
    gpuMixer.destination = layer.mixerInput->destination;
    layers_.push_back({std::move(gpuMixer), layer.mixerInput->outputSize, layer.mixerAneOffset + gpuGate,
                       makeSlice(segs[match->segmentIndex], leading, shape_.mixerWidth),
                       makeSlice(*layer.sharedGate, 0, shape_.sharedIntermediate),
                       makeSlice(*layer.sharedUp, 0, shape_.sharedIntermediate),
                       makeSlice(*layer.sharedDown, 0, shape_.hidden)});
    if (shape_.outputSegments && outputSegmentsOf(layer)) layers_.back().output = *layer.mixerOutput;
  }

  if (layers.front().edge0Latent && precision_ == Precision::Int8) {
    try {
      edge0_ = std::make_unique<AneEdge0>(backend_, layers.front().edge0Latent,
                                          ane::Program::Limits{kProgramLimit, interrupted});
      allocatedBytes_ += edge0_->allocatedBytes();
    } catch (const ane::Refused &error) {
      logWarning("Edge0 D/U projections stay on the GPU: ", error.what());
    }
  }
  const std::vector<Input> mixIn = mixerInputs(shape_, memory_, precision_);
  const std::vector<Input> shrIn = sharedInputs(shape_, memory_, precision_);
  const std::vector<uint32_t> buckets = rowBuckets();
  std::string text = "program(1.3)\n{\n";
  for (const uint32_t rows : buckets) {
    text += mixerFunction(shape_, mixIn, memory_.mixerPartial, rows, precision_);
    text += sharedFunction(shape_, shrIn, memory_.sharedPartial, rows, precision_);
  }
  program_ = std::make_unique<ane::Program>(text + "}\n", rotationBlob128(shape_.sharedIntermediate, signs),
                                            ane::Program::Limits{kProgramLimit, interrupted});

  const auto bindList = [&](const std::string &name, const std::vector<Input> &inDesc, const ane::Surface &outSurf,
                            uint32_t rows) {
    const uint32_t proc = program_->procedure(name);
    return Evaluation{rows, {bind(*program_, proc, inDesc, outSurf, 0), bind(*program_, proc, inDesc, outSurf, 1)}};
  };
  for (const uint32_t rows : buckets) {
    mixerEvals_.push_back(bindList(mixerFuncName(rows), mixIn, memory_.mixerPartial, rows));
    sharedEvals_.push_back(bindList(sharedFuncName(rows), shrIn, memory_.sharedPartial, rows));
  }

  // Precompute per-row int8 scales for every layer's mixer slice and shared expert matrices.
  metal::CommandGraph graph;
  const auto addRowScales = [&](const SourceSlice &src, const metal::MetalBuffer &scalesBuf) {
    if (!src.trellis) {
      graph.add("ane_moe_row_scale_gguf",
                {src.buffers[0], src.buffers[1], src.buffers[2], scalesBuf, memory_.signs},
                AneFfnWeightParams{src.groups, src.rowOffset, 0u, src.cols, 0u, 0u, src.rows},
                {src.rows / ANE_FFN_WEIGHT_ROWS, 1, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.format}});
      return;
    }
    for (uint32_t chunkRow0 = 0; chunkRow0 < src.rows; chunkRow0 += ANE_FFN_OQH_CHUNK_ROWS) {
      const uint32_t chunkRows = std::min(ANE_FFN_OQH_CHUNK_ROWS, src.rows - chunkRow0);
      graph.add("ane_ffn_oqh_unrotate_cols",
                {src.buffers[0], src.buffers[1], src.buffers[2], memory_.oqhScratch},
                AneFfnOqhUnrotateParams{.full_k = src.fullK,
                                        .row_base = src.rowOffset,
                                        .total_rows = src.rows,
                                        .chunk_row0 = chunkRow0,
                                        .col_base = 0u,
                                        .cols = src.cols,
                                        .scratch_stride = src.cols,
                                        .rows_descend = 0u,
                                        .cols_descend = 0u},
                {chunkRows / TRELLIS_OUTPUT_BLOCK, src.cols / 64u, 1}, {TRELLIS_OUTPUT_BLOCK, 1, 1});
      graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.trellisCode}});
      const uint32_t rowGroups = src.rotIn <= 512u ? chunkRows / ANE_FFN_WEIGHT_ROWS : chunkRows;
      graph.add("ane_ffn_oqh_row_scale_inputs",
                {memory_.oqhScratch, src.buffers[1], scalesBuf, memory_.signs},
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
  for (uint32_t layer = 0; layer < shape_.layers; ++layer) {
    addRowScales(layers_[layer].mixer, mixerScales(layer));
    addRowScales(layers_[layer].sharedGate, sharedScales(layer, SharedMatrix::Gate));
    addRowScales(layers_[layer].sharedUp, sharedScales(layer, SharedMatrix::Up));
    addRowScales(layers_[layer].sharedDown, sharedScales(layer, SharedMatrix::Down));
  }
  static_cast<void>(backend_.submitCommandAsync(graph.dispatches()).wait());
  if (shape_.outputSegments) {
    try {
      prepareOutputs(interrupted);
    } catch (const ane::Refused &error) {
      outputEvals_.clear();
      outputProgram_.reset();
      logWarning("MoE mixer output projections stay on the GPU: ", error.what());
    }
  }
}

// The gate and shared expert already use 14 procedures. Give outputs a separate program and queue, with two
// bindings per bucket so the GPU can pack a second chunk before taking the first one's result.
std::string AneMoe::outputFunction(uint32_t rows) const {
  const uint32_t width = shape_.mixerWidth / shape_.outputSegments;
  const OutputSlot &slot = memory_.outputs.front();
  const std::string type = tensor("fp16", shape_.hidden, rows);
  std::string parameters, body, total;
  const auto line = [&](const std::string &text) { body += "        " + text + ";\n"; };
  const auto read = [&](const std::string &name, const ane::Surface &surface, uint32_t height, uint32_t columns) {
    parameters += (parameters.empty() ? "" : ", ") + surface.bufferType(height, columns) + " " + name;
    line(tensor("fp16", height, columns) + " " + name + "_t = tensor_buffer_to_tensor<ios17>(input = " + name + ")");
  };
  for (uint32_t s = 0; s < shape_.outputSegments; ++s) {
    const std::string index = std::to_string(s), x = "x" + index, w = "w" + index, m = "m" + index;
    read(x, slot.inputs[s], width, rows);
    read(w, memory_.outputWeights[s], shape_.hidden, width);
    line(type + " " + m + " = matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + w +
         "_t, y = " + x + "_t)");
    if (s) line(type + " sum" + index + " = add(x = " + total + ", y = " + m + ")");
    total = s ? "sum" + index : m;
  }
  line(slot.partial.bufferType(shape_.hidden, rows) + " y = tensor_to_tensor_buffer<ios17>(input = " + total +
       ", interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>(" +
       slot.partial.strides(shape_.hidden) + "))");
  return "    func " + outputFuncName(rows) + "<ios18>(" + parameters + ") {\n" + body + "    } -> (y);\n";
}

void AneMoe::prepareOutputs(const std::function<bool()> &interrupted) {
  std::string text = "program(1.3)\n{\n";
  for (const Evaluation &eval : mixerEvals_) text += outputFunction(eval.rows);
  outputProgram_ = std::make_unique<ane::Program>(text + "}\n", std::span<const uint8_t>{},
                                                   ane::Program::Limits{kProgramLimit, interrupted});
  for (const Evaluation &eval : mixerEvals_) {
    const uint32_t proc = outputProgram_->procedure(outputFuncName(eval.rows));
    const auto bind = [&](const OutputSlot &slot) {
      std::vector<ane::Surface> surfaces;
      for (const std::string &name : outputProgram_->inputs(proc)) {
        const auto s = static_cast<size_t>(name.back() - '0');
        surfaces.push_back(name.front() == 'x' ? slot.inputs.at(s) : memory_.outputWeights.at(s));
      }
      return outputProgram_->bind(proc, surfaces, slot.partial);
    };
    outputEvals_.push_back({eval.rows, {bind(memory_.outputs[0]), bind(memory_.outputs[1])}});
  }
  for (uint32_t layer = 0; layer < shape_.layers; ++layer) {
    if (!layers_[layer].output) continue;
    if (interrupted && interrupted()) throw ane::Interrupted("ANE MoE output preparation interrupted");
    layers_[layer].outputFactor = outputFactor(layer);
  }
}

void AneMoe::stageOutput(metal::CommandGraph &graph, uint32_t layer) const {
  const LayerData &data = layers_.at(layer);
  const uint32_t inputs = shape_.mixerWidth, width = inputs / shape_.outputSegments;
  for (const QuantizedSegment &src : data.output->blocks().segments) {
    const uint32_t rows = src.outputSize;
    for (uint32_t s = 0; s < shape_.outputSegments; ++s) {
      const ane::Surface &to = memory_.outputWeights[s];
      const metal::MetalBuffer output = backend_.view(to.buffer, uint64_t{src.columnOffset} * to.strideBytes,
                                                      uint64_t{rows} * to.strideBytes);
      const uint32_t stride = to.strideBytes / uint32_t{sizeof(_Float16)};
      if (src.isTrellis()) {
        // Undo the output rotation on the weights; rotate the input rows with Linear's own kernel instead of
        // unrotating the weights a second time. No int8 rounding in this path.
        graph.add("ane_ffn_oqh_unrotate_cols", {src.plane0, src.plane1, src.meta, memory_.oqhScratch},
                  AneFfnOqhUnrotateParams{inputs, 0, rows, 0, s * width, width, width, 0, 0},
                  {rows / TRELLIS_OUTPUT_BLOCK, width / 64, 1}, {TRELLIS_OUTPUT_BLOCK, 1, 1});
        graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.trellisCode}});
        graph.add("ane_mixer_weights_f16", {memory_.oqhScratch, output},
                  AneMixerWeightParams{width, 0, 0, width, stride, rows, data.outputFactor},
                  {width / 32, rows, 1}, {32, 1, 1});
      } else if (src.isFloat()) {
        graph.add(src.formatId == QuantizedSegment::kFloat32 ? "ane_mixer_weights_f32" : "ane_mixer_weights_bf16",
                  {src.plane0, output}, AneMixerWeightParams{inputs, 0, s * width, width, stride, rows, data.outputFactor},
                  {width / 32, rows, 1}, {32, 1, 1});
      } else {
        graph.add("ane_mixer_weights_gguf", {src.plane0, src.plane1Slot(), src.meta, output},
                  AneMixerWeightParams{inputs / 32, 0, s * width, width, stride, rows, data.outputFactor},
                  {(rows + ANE_FFN_WEIGHT_ROWS - 1) / ANE_FFN_WEIGHT_ROWS, width / ANE_FFN_ROTATION_UNIT, 1},
                  {ANE_FFN_WEIGHT_THREADS, 1, 1});
        graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.kernelFormat()}});
      }
    }
  }
}

float AneMoe::outputFactor(uint32_t layer) const {
  // Reuse a result surface before the first evaluation. Lift small weights above fp16's normal floor while
  // bounding the sum of absolute products for a row of inputs scaled to at most one.
  const metal::MetalBuffer &peaks = memory_.outputs.front().partial.buffer;
  const uint32_t width = shape_.mixerWidth / shape_.outputSegments;
  const uint64_t bytes = uint64_t{shape_.hidden} * sizeof(float);
  metal::CommandGraph graph;
  stageOutput(graph, layer);
  for (uint32_t s = 0; s < shape_.outputSegments; ++s) {
    const ane::Surface &weights = memory_.outputWeights[s];
    graph.add("ane_mixer_peaks_f16", {weights.buffer, backend_.view(peaks, s * bytes, bytes)},
              AneMixerRowsParams{width, shape_.hidden, weights.strideBytes / uint32_t{sizeof(_Float16)}, 0, 1.0f},
              {shape_.hidden, 1, 1}, {32, 1, 1});
  }
  static_cast<void>(backend_.submitCommandAsync(graph.command()).wait());
  const auto *values = static_cast<const float *>(peaks.contents());
  const float peak = *std::max_element(values, values + shape_.hidden * shape_.outputSegments);
  if (!std::isfinite(peak)) throw ane::Refused("a mixer's output weights exceed fp16 range");
  return std::exp2(std::floor(std::log2(65504.0f / (float(shape_.mixerWidth) * peak))));
}

metal::MetalBuffer AneMoe::mixerScales(uint32_t layer) const {
  const uint64_t bytes = uint64_t{shape_.mixerWidth} * sizeof(_Float16);
  return backend_.view(memory_.mixerRowScales, uint64_t{layer} * bytes, bytes);
}

metal::MetalBuffer AneMoe::sharedScales(uint32_t layer, SharedMatrix matrix) const {
  const uint64_t perLayer = 2 * shape_.sharedIntermediate + shape_.hidden;
  const uint64_t part = static_cast<uint64_t>(matrix);
  const uint64_t count = matrix == SharedMatrix::Down ? shape_.hidden : shape_.sharedIntermediate;
  return backend_.view(memory_.sharedRowScales,
                       (uint64_t{layer} * perLayer + part * shape_.sharedIntermediate) * sizeof(_Float16),
                       count * sizeof(_Float16));
}

void AneMoe::addPackInputs(metal::CommandGraph &graph, const metal::MetalBuffer &normalized, uint32_t rows) const {
  graph.add("ane_ffn_rotate", {normalized, memory_.signs, memory_.codes, memory_.tokenScale.buffer},
            AneFfnRotateParams{shape_.hidden}, {rows, 1, 1}, {AneFfn::rotateThreads(shape_.hidden), 1, 1});
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  uint32_t channel = 0;
  for (size_t k = 0; k < shape_.inputSegments.size(); ++k) {
    const uint32_t width = shape_.inputSegments[k];
    graph.add("ane_ffn_pack", {memory_.codes, memory_.inputs[k].buffer},
              AneFfnPackParams{shape_.hidden, channel, memory_.inputs[k].strideBytes},
              {tiles, width / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
    channel += width;
  }
}

void AneMoe::addStageMatrix(metal::CommandGraph &graph, const SourceSlice &src, const metal::MetalBuffer &rowScales,
                            std::span<const ane::Surface> outputs, std::span<const ane::Surface> groupScales,
                            const ane::Surface &scale, std::span<const uint32_t> segs) const {
  const bool int4 = precision_ == Precision::Int4;
  const uint32_t scaleStride = scale.strideBytes / uint32_t{sizeof(_Float16)};
  if (!src.trellis) {
    uint32_t input = 0;
    for (size_t k = 0; k < segs.size(); ++k) {
      const uint32_t width = segs[k];
      const uint32_t colGroups = (width + ANE_FFN_INTERMEDIATE_BLOCK - 1) / ANE_FFN_INTERMEDIATE_BLOCK;
      if (!int4) {
        graph.add("ane_moe_weights_gguf",
                  {src.buffers[0], src.buffers[1], src.buffers[2], rowScales, outputs[k].buffer, scale.buffer,
                   memory_.signs},
                  AneFfnWeightParams{src.groups, src.rowOffset, input, width, outputs[k].strideBytes, scaleStride,
                                     src.rows},
                  {src.rows / ANE_FFN_WEIGHT_ROWS, colGroups, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
        graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.format}});
      } else {
        const uint32_t gsStride = groupScales[k].strideBytes / uint32_t{sizeof(_Float16)};
        for (uint32_t halfPass = 0; halfPass < 2; ++halfPass) {
          graph.add("ane_moe_weights_gguf_int4",
                    {src.buffers[0], src.buffers[1], src.buffers[2], rowScales, outputs[k].buffer, scale.buffer,
                     groupScales[k].buffer, memory_.signs},
                    AneFfnInt4WeightParams{src.groups, src.rowOffset, input, width, outputs[k].strideBytes, scaleStride,
                                           gsStride, src.rows, halfPass},
                    {src.rows / ANE_FFN_WEIGHT_ROWS, colGroups, 1}, {ANE_FFN_WEIGHT_THREADS, 1, 1});
          graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.format}});
        }
      }
      input += width;
    }
    return;
  }
  for (uint32_t chunkRow0 = 0; chunkRow0 < src.rows; chunkRow0 += ANE_FFN_OQH_CHUNK_ROWS) {
    const uint32_t chunkRows = std::min(ANE_FFN_OQH_CHUNK_ROWS, src.rows - chunkRow0);
    graph.add("ane_ffn_oqh_unrotate_cols",
              {src.buffers[0], src.buffers[1], src.buffers[2], memory_.oqhScratch},
              AneFfnOqhUnrotateParams{.full_k = src.fullK,
                                      .row_base = src.rowOffset,
                                      .total_rows = src.rows,
                                      .chunk_row0 = chunkRow0,
                                      .col_base = 0u,
                                      .cols = src.cols,
                                      .scratch_stride = src.cols,
                                      .rows_descend = 0u,
                                      .cols_descend = 0u},
              {chunkRows / TRELLIS_OUTPUT_BLOCK, src.cols / 64u, 1}, {TRELLIS_OUTPUT_BLOCK, 1, 1});
    graph.specialize({{ANE_FFN_CONSTANT_FORMAT, src.trellisCode}});
    uint32_t input = 0;
    for (size_t k = 0; k < segs.size(); ++k) {
      const uint32_t width = segs[k];
      const uint32_t rowGroups = src.rotIn <= 512u ? chunkRows / ANE_FFN_WEIGHT_ROWS : chunkRows;
      const uint32_t colGroups =
          src.rotIn <= 512u ? (width + 511u) / 512u : ((input + width - 1u) / src.rotIn) - (input / src.rotIn) + 1u;
      if (!int4) {
        graph.add("ane_ffn_oqh_weights_int8_inputs",
                  {memory_.oqhScratch, src.buffers[1], rowScales, outputs[k].buffer, scale.buffer, memory_.signs},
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
                    {memory_.oqhScratch, src.buffers[1], rowScales, outputs[k].buffer, scale.buffer,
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

void AneMoe::stageMixer(metal::CommandGraph &graph, uint32_t layer, uint32_t set) const {
  const WeightSet &target = memory_.sets[set];
  addStageMatrix(graph, layers_.at(layer).mixer, mixerScales(layer), target.mixer, target.mixerGroupScale,
                 target.mixerScale, shape_.inputSegments);
}

void AneMoe::stageShared(metal::CommandGraph &graph, uint32_t layer, uint32_t set) const {
  const WeightSet &target = memory_.sets[set];
  const LayerData &src = layers_.at(layer);
  addStageMatrix(graph, src.sharedGate, sharedScales(layer, SharedMatrix::Gate), target.gate, target.gateGroupScale,
                 target.gateScale, shape_.inputSegments);
  addStageMatrix(graph, src.sharedUp, sharedScales(layer, SharedMatrix::Up), target.up, target.upGroupScale,
                 target.upScale, shape_.inputSegments);
  addStageMatrix(graph, src.sharedDown, sharedScales(layer, SharedMatrix::Down), target.down, target.downGroupScale,
                 target.downScale, shape_.downSegments);
}

uint32_t AneMoe::bucketIndex(uint32_t rows) const {
  if (rows < kMinimumRows || rows > kMaximumRows)
    throw std::invalid_argument("ANE MoE split does not take these rows");
  for (uint32_t i = 0; i < mixerEvals_.size(); ++i)
    if (mixerEvals_[i].rows >= rows) return i;
  throw std::invalid_argument("ANE MoE split has no bucket for these rows");
}

bool AneMoe::begin() {
  if (std::exchange(unfinished_, false)) {
    if (prepared_) drainPrepared(false);
    handoff_.cancel("a command it split did not finish");
    warnStopped();
  }
  jobs_.clear();
  mixerStagedLayer_ = {~0u, ~0u};
  sharedStagedLayer_ = {~0u, ~0u};
  pendingSharedDone_ = 0;
  pendingSharedRows_ = 0;
  outputStagedLayer_ = ~0u;
  outputJobs_ = pendingOutputs_ = 0;
  committedEvaluations_ = 0;
  lastPreparedLayer_ = 0;
  return !handoff_.retired();
}

void AneMoe::addMixer(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized,
                      const metal::MetalBuffer &output, uint32_t rows, const LinearScratch &linearScratch,
                      PreparedInput prepared) {
  if (pendingSharedDone_) throw std::logic_error("ANE MoE mixer launched before shared expert join");
  if (prepared_) requirePrepared(layer);
  const LayerData &data = layers_.at(layer);
  const uint32_t set = layer & 1u, bucket = bucketIndex(rows);
  if (!prepared_ && mixerStagedLayer_[set] != layer) {
    stageMixer(graph, layer, set);
    mixerStagedLayer_[set] = layer;
  }
  addPackInputs(graph, normalized, rows);
  const uint64_t ready = handoff_.next(0);
  graph.signal(handoff_.event(0), ready);
  const LinearPlan gpuPlan = linear_.plan(data.gpuMixer, rows);
  linear_.add(graph,
              {.input = normalized,
               .output = output,
               .scratch = linearScratch,
               .prepared = prepared.layout == gpuPlan.input() ? std::move(prepared) : PreparedInput{}},
              data.gpuMixer, gpuPlan);
  if (!prepared_ && layer + 1 < shape_.layers && mixerStagedLayer_[set ^ 1u] != layer + 1) {
    stageMixer(graph, layer + 1, set ^ 1u);
    mixerStagedLayer_[set ^ 1u] = layer + 1;
  }
  const uint64_t done = handoff_.next(0);
  jobs_.push_back({program_.get(), &mixerEvals_.at(bucket).bindings.at(set), ready, done, 0, layer, Operation::Mixer, rows});
  graph.wait(handoff_.event(0), done);
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  graph.add("ane_moe_write_mixer",
            {output, memory_.mixerPartial.buffer, memory_.tokenScale.buffer, memory_.status},
            AneMoeWriteMixerParams{shape_.mixerWidth, data.mixerOutStride, data.mixerAneOffset,
                                   memory_.mixerPartial.strideBytes / uint32_t{sizeof(_Float16)}, rows},
            {tiles, shape_.mixerWidth / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
}

bool AneMoe::canQueueOutput(uint32_t layer, uint32_t rows) const noexcept {
  return takesOutputs() && layer < layers_.size() && layers_[layer].output && outputJobs_ < kMostInFlight &&
         pendingOutputs_ < kOutputSlots && (!pendingOutputs_ || outputStagedLayer_ == layer) && splits(rows);
}

void AneMoe::addOutput(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &input, uint32_t rows) {
  if (!canQueueOutput(layer, rows)) throw std::logic_error("ANE MoE cannot queue this mixer output");
  const uint32_t inputs = shape_.mixerWidth, width = inputs / shape_.outputSegments;
  requireBytes(input, uint64_t{rows} * inputs * sizeof(uint16_t), "ANE MoE mixer output input");
  if (outputStagedLayer_ != layer) {
    stageOutput(graph, layer);
    outputStagedLayer_ = layer;
  }
  const uint32_t slotIndex = outputJobs_ % kOutputSlots, lane = slotIndex + 1;
  OutputSlot &slot = memory_.outputs[slotIndex];
  const Projection &projection = *layers_[layer].output;
  if (projection.isTrellis()) {
    const uint32_t block = projection.rotation.block;
    graph.add("gguf_rotate_bits_b" + std::to_string(block), {input, projection.rotation.signs, memory_.oqhScratch},
              TrellisRotationParams{inputs, static_cast<uint32_t>(trellisSumsOffset(rows, inputs, sizeof(uint16_t))), 0},
              {inputs / block, rows, 1}, {trellis_rotation_threads(block), 1, 1});
  }
  const metal::MetalBuffer &x = projection.isTrellis() ? memory_.oqhScratch : input;
  graph.add("ane_mixer_peaks_bf16", {x, slot.scales}, AneMixerRowsParams{inputs, rows, inputs, 0, 1.0f},
            {rows, 1, 1}, {32, 1, 1});
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  for (uint32_t s = 0; s < shape_.outputSegments; ++s) {
    const ane::Surface &to = slot.inputs[s];
    graph.add("ane_mixer_pack", {x, slot.scales, to.buffer},
              AneMixerRowsParams{inputs, rows, to.strideBytes / uint32_t{sizeof(_Float16)}, s * width, 1.0f},
              {width / ANE_FFN_TILE, tiles, 1}, {ANE_FFN_TILE, 1, 1});
  }
  // Wait only for staging, not for the previous chunk's projection. A separate event per slot prevents a later
  // GPU signal from satisfying the earlier chunk's wait for the ANE.
  if (pendingOutputs_) {
    const uint32_t previous = (outputJobs_ - 1) % kOutputSlots;
    graph.wait(handoff_.event(previous + 1), memory_.outputs[previous].ready);
  }
  slot.rows = rows;
  slot.ready = handoff_.next(lane);
  slot.done = handoff_.next(lane);
  graph.signal(handoff_.event(lane), slot.ready);
  jobs_.push_back({outputProgram_.get(), &outputEvals_.at(bucketIndex(rows)).bindings[slotIndex], slot.ready,
                   slot.done, lane});
  ++outputJobs_;
  ++pendingOutputs_;
}

void AneMoe::joinOutput(metal::CommandGraph &graph, const metal::MetalBuffer &projected,
                        const metal::MetalBuffer &residual) {
  if (!pendingOutputs_) throw std::logic_error("ANE MoE joins a mixer output it did not queue");
  const uint32_t slotIndex = (outputJobs_ - pendingOutputs_) % kOutputSlots;
  const OutputSlot &slot = memory_.outputs[slotIndex];
  const uint64_t bytes = uint64_t{slot.rows} * shape_.hidden * sizeof(uint16_t);
  requireBytes(projected, bytes, "ANE MoE projected output");
  if (residual) requireBytes(residual, bytes, "ANE MoE output residual");
  graph.wait(handoff_.event(slotIndex + 1), slot.done);
  const uint32_t tiles = (slot.rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  graph.add(residual ? "ane_mixer_join_residual" : "ane_mixer_join",
            {slot.partial.buffer, slot.scales, projected, memory_.status, residual ? residual : projected},
            AneMixerRowsParams{shape_.hidden, slot.rows, slot.partial.strideBytes / uint32_t{sizeof(_Float16)}, 0,
                               1.0f / layers_[outputStagedLayer_].outputFactor},
            {shape_.hidden / ANE_FFN_TILE, tiles, 1}, {ANE_FFN_TILE, 1, 1});
  --pendingOutputs_;
}

void AneMoe::addShared(metal::CommandGraph &graph, uint32_t layer, const metal::MetalBuffer &normalized,
                       uint32_t rows) {
  if (pendingSharedDone_) throw std::logic_error("ANE MoE shared expert launched before previous join");
  if (prepared_) requirePrepared(layer);
  const uint32_t set = layer & 1u, bucket = bucketIndex(rows);
  if (!prepared_ && sharedStagedLayer_[set] != layer) {
    stageShared(graph, layer, set);
    sharedStagedLayer_[set] = layer;
  }
  addPackInputs(graph, normalized, rows);
  const uint64_t ready = handoff_.next(0);
  graph.signal(handoff_.event(0), ready);
  const uint64_t done = handoff_.next(0);
  jobs_.push_back({program_.get(), &sharedEvals_.at(bucket).bindings.at(set), ready, done, 0, layer, Operation::Shared, rows});
  pendingSharedDone_ = done;
  pendingSharedRows_ = rows;
  if (!prepared_ && layer + 1 < shape_.layers && sharedStagedLayer_[set ^ 1u] != layer + 1) {
    stageShared(graph, layer + 1, set ^ 1u);
    sharedStagedLayer_[set ^ 1u] = layer + 1;
  }
}

void AneMoe::joinShared(metal::CommandGraph &graph, const metal::MetalBuffer &output,
                        const metal::MetalBuffer &routingWeights, uint32_t routesPerRow, uint32_t sharedSlot,
                        uint32_t rows) {
  const uint64_t done = std::exchange(pendingSharedDone_, 0u);
  if (!done) return;
  if (rows != pendingSharedRows_) throw std::logic_error("ANE MoE joinShared row count mismatch");
  graph.wait(handoff_.event(0), done);
  const uint32_t tiles = (rows + ANE_FFN_TILE - 1) / ANE_FFN_TILE;
  graph.add("ane_moe_join_shared",
            {output, memory_.sharedPartial.buffer, memory_.tokenScale.buffer, routingWeights, memory_.status},
            AneMoeJoinSharedParams{shape_.hidden, memory_.sharedPartial.strideBytes / uint32_t{sizeof(_Float16)}, rows,
                                   routesPerRow, sharedSlot},
            {tiles, shape_.hidden / ANE_FFN_TILE, 1}, {ANE_FFN_TILE, ANE_FFN_TILE_ROWS, 1});
}

void AneMoe::addEdge0Projection(metal::CommandGraph &graph, uint32_t layer, bool up) {
  if (!edge0_) throw std::logic_error("ANE MoE split has no Edge0 projections");
  if (prepared_) requirePrepared(layer);
  // D/U may run before joinShared. A GPU ready signal must not also satisfy the shared expert's done wait.
  const uint64_t ready = handoff_.next(kEdgeLane), done = handoff_.next(kEdgeLane);
  graph.signal(handoff_.event(kEdgeLane), ready);
  jobs_.push_back({&edge0_->program(), &edge0_->binding(up), ready, done, kEdgeLane, layer,
                   up ? Operation::U : Operation::D});
  graph.wait(handoff_.event(kEdgeLane), done);
}

void AneMoe::queue(const Job &job) {
  handoff_.queue(
      job.ready, job.done,
      [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal, ane::Handoff::Report report) {
        job.program->enqueue(*job.binding, event, wait, signal, std::move(report));
      },
      job.lane);
}

metal::CommandTicket AneMoe::commit(const metal::CommandGraph &graph, metal::CommandCompletion completion) {
  if (unfinished_) throw std::logic_error("ANE MoE commits before its previous command finished");
  if (pendingSharedDone_) throw std::logic_error("ANE MoE commits with an unjoined shared expert");
  if (pendingOutputs_) throw std::logic_error("ANE MoE commits with an unjoined mixer output");
  if (jobs_.size() - outputJobs_ > kMostInFlight || outputJobs_ > kMostInFlight)
    throw std::logic_error("ANE MoE command exceeds a program's in-flight evaluation limit");
  unfinished_ = !jobs_.empty();
  committedEvaluations_ = static_cast<uint32_t>(jobs_.size());
  const auto cancel = [&](const std::string &reason) {
    if (!std::exchange(unfinished_, false)) return;
    jobs_.clear();
    outputJobs_ = 0;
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
  try {
    if (prepared_) queuePrepared();
    else for (const Job &job : jobs_) queue(job);
  } catch (...) {
    // Metal is already waiting. Raise all outstanding events and make finish() reject the command.
    handoff_.retire("its evaluations could not be queued");
  }
  jobs_.clear();
  outputJobs_ = 0;
  return ticket;
}

std::optional<ane::Handoff::Ran> AneMoe::completed() {
  unfinished_ = false;
  std::optional<ane::Handoff::Ran> ran = handoff_.finish();
  if (prepared_) drainPrepared(ran.has_value() && !handoff_.retired());
  if (handoff_.retired()) ran.reset();
  const bool projectionsFinite = !edge0_ || edge0_->finite();
  if ((std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) || !projectionsFinite) && ran) {
    handoff_.retire("the Neural Engine's MoE output or scales were not finite");
    ran.reset();
  }
  return ran;
}

bool AneMoe::finish() {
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

bool AneMoe::release() {
  if (unfinished_ || !jobs_.empty())
    throw std::logic_error("ANE MoE split released while a command it encoded is unfinished");
  if (released_ || (handoff_.retired() && !handoff_.idle())) return false;
  try {
    if (prepared_) restPrepared();
    program_->unload({kReloadLimit, {}});
    if (outputProgram_) outputProgram_->unload({kReloadLimit, {}});
    if (edge0_) edge0_->program().unload({kReloadLimit, {}});
  } catch (const std::exception &error) {
    handoff_.retire(std::string("its program did not unload: ") + error.what());
    warnStopped();
    return false;
  }
  released_ = true;
  logLine("Neural Engine MoE program unloaded while idle");
  return true;
}

void AneMoe::restore() noexcept {
  if (!released_ || handoff_.retired()) return;
  released_ = false;
  const auto start = AwakeClock::now();
  std::string failure = "an unknown exception";
  try {
    program_->load({kReloadLimit, {}});
    if (outputProgram_) outputProgram_->load({kReloadLimit, {}});
    if (edge0_) edge0_->program().load({kReloadLimit, {}});
    logLine("Neural Engine MoE program reloaded in ", std::fixed, std::setprecision(2),
            millisecondsSince(start) / 1000.0, " s");
    return;
  } catch (const std::exception &error) {
    failure = error.what();
  } catch (...) {
  }
  handoff_.retire("its program did not load again: " + failure);
  warnStopped();
}

void AneMoe::warnStopped() {
  if (std::exchange(warned_, true)) return;
  logWarning("Neural Engine MoE split stopped (", handoff_.reason(),
             "); the GPU runs the mixer and shared expert alone until the engine restarts.");
}

double AneMoe::verifyOutputs(const metal::MetalBuffer &input, const metal::MetalBuffer &reference,
                             const std::array<metal::MetalBuffer, kOutputSlots> &outputs,
                             const Linear &linear, const LinearScratch &scratch) {
  fillNormalized(input);
  const uint64_t rowBytes = uint64_t{shape_.mixerWidth} * sizeof(uint16_t);
  const metal::MetalBuffer shifted = backend_.view(input, rowBytes, input.sizeBytes() - rowBytes);
  const auto *gpu = static_cast<const uint16_t *>(reference.contents());
  double worst = 0.0;
  std::vector<uint32_t> checked;
  for (uint32_t layer = 0; layer < shape_.layers; ++layer) {
    const LayerData &data = layers_[layer];
    if (!data.output) continue;
    const auto sameLayout = [&](uint32_t previous) {
      const LayerData &other = layers_[previous];
      return data.mixerAneOffset == other.mixerAneOffset && data.mixerOutStride == other.mixerOutStride &&
             std::ranges::equal(data.output->blocks().segments, other.output->blocks().segments,
                                [](const QuantizedSegment &a, const QuantizedSegment &b) {
                                  return a.layout == b.layout && a.kernelFormat() == b.kernelFormat() &&
                                         a.trellisCode == b.trellisCode && a.rotIn == b.rotIn &&
                                         a.outputSize == b.outputSize;
                                });
    };
    if (std::ranges::any_of(checked, sameLayout)) continue;
    checked.push_back(layer);
    metal::CommandGraph alone;
    linear.addProjection(alone, input, *data.output, reference, kMaximumRows, scratch);
    static_cast<void>(backend_.submitCommandAsync(alone.command()).wait());
    for (const Evaluation &eval : outputEvals_) {
      // Offset the second chunk's rows so a swapped result or an overwritten input cannot pass this check.
      const uint32_t rows[] = {eval.rows, std::max(kMinimumRows, eval.rows - 1)};
      metal::CommandGraph graph;
      static_cast<void>(begin());
      for (uint32_t i = 0; i < kOutputSlots; ++i) {
        const metal::MetalBuffer &partial = memory_.outputs[i].partial.buffer;
        std::fill_n(static_cast<uint16_t *>(partial.contents()), partial.sizeBytes() / sizeof(uint16_t), kHalfNaN);
        addOutput(graph, layer, i ? shifted : input, rows[i]);
      }
      for (const metal::MetalBuffer &output : outputs) joinOutput(graph, output);
      static_cast<void>(commit(graph, {}).wait());
      if (!completed()) throw ane::Refused("ANE MoE mixer output check failed (" + reason() + ")");
      for (uint32_t i = 0; i < kOutputSlots; ++i) {
        const auto *result = static_cast<const uint16_t *>(outputs[i].contents());
        double diff = 0.0, mag = 0.0;
        for (uint64_t at = 0; at < uint64_t{rows[i]} * shape_.hidden; ++at) {
          const double expected = widenBfloat16(gpu[at + i * shape_.hidden]);
          const double delta = widenBfloat16(result[at]) - expected;
          diff += delta * delta;
          mag += expected * expected;
        }
        const double error = diff == 0.0 ? 0.0 : std::sqrt(diff / mag);
        if (!(error <= kMaximumOutputError)) {
          const std::string why = "ANE MoE mixer output at layer " + std::to_string(layer) + " for " +
                                  std::to_string(rows[i]) + " rows differs from GPU by " +
                                  std::to_string(100.0 * error) + "%";
          handoff_.retire(why);
          throw ane::Refused(why);
        }
        worst = std::max(worst, error);
      }
    }
  }
  return worst;
}

double AneMoe::verify(std::span<const AneMoeLayer> layers) {
  if (layers.size() != shape_.layers) throw std::invalid_argument("ANE MoE split verified on other layers");
  if (handoff_.retired()) throw std::runtime_error("ANE MoE split stopped (" + handoff_.reason() + ")");
  // Dynamic procedures are shared by all layers. With constants, check each prepared program, including
  // those of the same layout, and test the largest bucket once per layout (GDN and full attention).
  const uint32_t count = prepared_ ? preparedCount() : shape_.layers;
  std::vector<uint32_t> layouts, checkLayers;
  uint32_t maxMixerOut = 0;
  LinearScratchSize scratchSize;
  for (uint32_t l = 0; l < count; ++l) {
    const bool seen = std::ranges::any_of(layouts, [&](uint32_t prior) {
      return layers_[prior].mixerOutStride == layers_[l].mixerOutStride &&
             layers_[prior].mixerAneOffset == layers_[l].mixerAneOffset;
    });
    if (!seen) layouts.push_back(l);
    else if (!prepared_) continue;
    checkLayers.push_back(l);
    const AneMoeLayer &src = layers[l];
    maxMixerOut = std::max(maxMixerOut, layers_[l].mixerOutStride);
    scratchSize.include(linear_.scratchSize(src.mixerInput->shape(), kMaximumRows));
    scratchSize.include(linear_.scratchSize(layers_[l].gpuMixer.shape(), kMaximumRows));
    const Projection shGate(shape_.sharedIntermediate, shape_.hidden, BlockWeights{{*src.sharedGate}});
    const Projection shUp(shape_.sharedIntermediate, shape_.hidden, BlockWeights{{*src.sharedUp}});
    const Projection shDown(shape_.hidden, shape_.sharedIntermediate, BlockWeights{{*src.sharedDown}});
    scratchSize.include(linear_.scratchSize(shGate.shape(), kMaximumRows));
    scratchSize.include(linear_.scratchSize(shUp.shape(), kMaximumRows));
    scratchSize.include(linear_.scratchSize(shDown.shape(), kMaximumRows));
  }
  // Compare fp16 to the unquantized GPU activation path, independently of the gate/shared precision.
  const Linear outputReference(backend_.capabilities(), Int8Activations::Off, StepKind::Prefill);
  if (takesOutputs())
    for (const LayerData &layer : layers_)
      if (layer.output) scratchSize.include(outputReference.scratchSize(layer.output->shape(), kMaximumRows));
  const auto alloc = [&](uint64_t bytes, const char *label) {
    return bytes ? backend_.allocateBuffer(bytes, metal::BufferStorage::Shared, label) : metal::MetalBuffer{};
  };
  const metal::MetalBuffer normalized = alloc(uint64_t{kMaximumRows} * shape_.hidden * sizeof(uint16_t), "ane moe verify in");
  const metal::MetalBuffer mixerOutput = alloc(uint64_t{kMaximumRows} * maxMixerOut * sizeof(uint16_t), "ane moe verify mix");
  const metal::MetalBuffer mixerRef = alloc(uint64_t{kMaximumRows} * maxMixerOut * sizeof(uint16_t), "ane moe verify mixref");
  const metal::MetalBuffer sharedOut = alloc(uint64_t{kMaximumRows} * shape_.hidden * sizeof(uint16_t), "ane moe verify sh");
  const metal::MetalBuffer sharedRef = alloc(uint64_t{kMaximumRows} * shape_.hidden * sizeof(uint16_t), "ane moe verify shref");
  const metal::MetalBuffer gateScratch =
      alloc(uint64_t{kMaximumRows} * shape_.sharedIntermediate * sizeof(uint16_t), "ane moe verify gate");
  const metal::MetalBuffer interScratch =
      alloc(uint64_t{kMaximumRows} * shape_.sharedIntermediate * sizeof(uint16_t), "ane moe verify inter");
  const LinearScratch linearScratch{
      .input = alloc(scratchSize.input, "ane moe verify ls in"),
      .sums = alloc(scratchSize.sums, "ane moe verify ls sums"),
      .partials = alloc(scratchSize.partials, "ane moe verify ls part"),
      .counters = alloc(scratchSize.counters, "ane moe verify ls cnt"),
      .rotated = alloc(scratchSize.rotated, "ane moe verify ls rot"),
  };
  fillNormalized(normalized);
  const double maxError = precision_ == Precision::Int4 ? kMaximumAneInt4Error : kMaximumAneError;
  const metal::MetalBuffer onesGate = alloc(uint64_t{kMaximumRows} * sizeof(float), "ane moe verify w");
  std::fill_n(static_cast<float *>(onesGate.contents()), kMaximumRows, 1.0f);
  const metal::MetalBuffer zeros = alloc(uint64_t{kMaximumRows} * shape_.hidden * sizeof(uint16_t), "ane moe verify zero");
  std::memset(zeros.contents(), 0, zeros.sizeBytes());

  double worst = 0.0;
  for (const uint32_t rows : {kMinimumRows, kMaximumRows}) {
    for (const uint32_t l : rows == kMinimumRows ? checkLayers : layouts) {
      const AneMoeLayer &src = layers[l];
      const LayerData &data = layers_[l];
      // 1. GPU reference for mixer and shared expert.
      {
        metal::CommandGraph gpu;
        linear_.add(gpu, {.input = normalized, .output = mixerRef, .scratch = linearScratch}, *src.mixerInput,
                    linear_.plan(*src.mixerInput, rows));
        Projection shGate(shape_.sharedIntermediate, shape_.hidden, BlockWeights{{*src.sharedGate}});
        Projection shUp(shape_.sharedIntermediate, shape_.hidden, BlockWeights{{*src.sharedUp}});
        Projection shDown(shape_.hidden, shape_.sharedIntermediate, BlockWeights{{*src.sharedDown}});
        linear_.addSwiGlu(gpu, {&shGate, &shUp, &shDown}, {normalized, gateScratch, interScratch, linearScratch},
                          zeros, sharedRef, rows);
        static_cast<void>(backend_.submitCommandAsync(gpu.command()).wait());
      }
      // 2. ANE split for mixer + shared expert.
      std::memset(mixerOutput.contents(), 0, uint64_t{rows} * data.mixerOutStride * sizeof(uint16_t));
      std::memset(sharedOut.contents(), 0, uint64_t{rows} * shape_.hidden * sizeof(uint16_t));
      std::fill_n(static_cast<uint16_t *>(memory_.mixerPartial.buffer.contents()),
                  memory_.mixerPartial.buffer.sizeBytes() / sizeof(uint16_t), kHalfNaN);
      std::fill_n(static_cast<uint16_t *>(memory_.sharedPartial.buffer.contents()),
                  memory_.sharedPartial.buffer.sizeBytes() / sizeof(uint16_t), kHalfNaN);
      {
        metal::CommandGraph graph;
        static_cast<void>(begin());
        addMixer(graph, l, normalized, mixerOutput, rows, linearScratch);
        addShared(graph, l, normalized, rows);
        joinShared(graph, sharedOut, onesGate, 1u, 0u, rows);
        static_cast<void>(commit(graph, {}).wait());
        if (!completed())
          throw ane::Refused("ANE MoE verify at layer " + std::to_string(l) + " failed (" + reason() + ")");
      }
      const auto checkError = [&](const char *what, const metal::MetalBuffer &output, const metal::MetalBuffer &reference,
                                  uint32_t stride, uint32_t col0, uint32_t width) {
        const auto *got = static_cast<const uint16_t *>(output.contents());
        const auto *ref = static_cast<const uint16_t *>(reference.contents());
        double diff = 0.0, mag = 0.0;
        for (uint32_t r = 0; r < rows; ++r)
          for (uint32_t c = 0; c < width; ++c) {
            const uint64_t idx = uint64_t{r} * stride + col0 + c;
            const double expected = widenBfloat16(ref[idx]);
            const double d = widenBfloat16(got[idx]) - expected;
            diff += d * d;
            mag += expected * expected;
          }
        const double err = diff == 0.0 ? 0.0 : std::sqrt(diff / mag);
        if (!(err <= maxError)) {
          const std::string msg = std::string("ANE MoE ") + what + " at layer " + std::to_string(l) +
                                  " differs from GPU by " + std::to_string(100.0 * err) + "%";
          handoff_.retire(msg);
          throw ane::Refused(msg);
        }
        worst = std::max(worst, err);
      };
      if (data.mixerAneOffset != src.mixerAneOffset)
        checkError("GPU mixer prefix", mixerOutput, mixerRef, data.mixerOutStride, src.mixerAneOffset,
                   data.mixerAneOffset - src.mixerAneOffset);
      checkError("mixer", mixerOutput, mixerRef, data.mixerOutStride, data.mixerAneOffset, shape_.mixerWidth);
      checkError("shared expert", sharedOut, sharedRef, shape_.hidden, 0, shape_.hidden);
    }
  }
  if (takesOutputs()) {
    const auto input = backend_.view(mixerOutput, 0, uint64_t{kMaximumRows} * shape_.mixerWidth * sizeof(uint16_t));
    worst = std::max(worst, verifyOutputs(input, sharedRef, {sharedOut, normalized}, outputReference, linearScratch));
  }
  return worst;
}

} // namespace splash::ops
