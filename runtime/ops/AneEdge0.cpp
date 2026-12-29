#include "ops/AneEdge0.hpp"

#include "Checked.hpp"
#include "ane/Constants.hpp"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

using Element = ane::Surface::Element;
constexpr uint32_t kHidden = EDGE0_HIDDEN, kGroups = EDGE0_GROUPS, kRows = ANE_EDGE0_ROWS;
constexpr uint32_t kTile = ANE_EDGE0_TILE, kSimds = ANE_EDGE0_SIMDGROUPS;
static_assert(kRows % kEdge0ChunkRows == 0 && kEdge0ChunkRows % kTile == 0 && kEdge0ChunkRows % kSimds == 0);

uint32_t chunkStart(uint32_t chunk) {
  if (chunk >= kRows / kEdge0ChunkRows) throw std::invalid_argument("invalid ANE Edge0 chunk");
  return chunk * kEdge0ChunkRows;
}

std::string dimensions(uint32_t rows, uint32_t width) {
  return "[1, 1, " + std::to_string(rows) + ", " + std::to_string(width) + "]";
}

const char *name(bool up) { return up ? "edge0u" : "edge0d"; }

} // namespace

template <class Buffer, class Surface>
AneEdge0::Memory AneEdge0::allocate(uint32_t latent, Buffer &&buffer, Surface &&surface) {
  if (latent != 1280 && latent != 1792) throw std::invalid_argument("invalid ANE Edge0 latent width");
  return {surface(kGroups * kHidden, latent, Element::Int8),
          surface(kGroups * latent, kRows, Element::Int8),
          surface(kGroups * kHidden, kRows, Element::Float16),
          buffer(kGroups * kHidden * sizeof(float), "ane edge0 weight scales"),
          buffer(kRows * sizeof(float), "ane edge0 input scales"),
          buffer(kGroups * kRows * sizeof(AneEdge0Slot), "ane edge0 pooled slots"),
          buffer(sizeof(uint32_t), "ane edge0 status")};
}

uint64_t AneEdge0::plannedBytes(uint32_t latent) {
  uint64_t bytes = 0;
  static_cast<void>(allocate(
      latent,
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

AneEdge0::AneEdge0(metal::MetalBackend &backend, uint32_t latent, ane::Program::Limits limits)
    : latent_(latent),
      memory_(allocate(
          latent,
          [&](uint64_t bytes, const char *label) {
            auto buffer = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
            allocatedBytes_ += buffer.allocatedBytes();
            return buffer;
          },
          [&](uint32_t rows, uint32_t width, Element element) {
            auto surface = ane::Surface::create(backend, rows, width, element);
            allocatedBytes_ += surface.buffer.allocatedBytes();
            return surface;
          })),
      program_("program(1.3)\n{\n" + function(false) + function(true) + "}\n", {}, std::move(limits)),
      bindings_{bind(false), bind(true)} {
  *static_cast<uint32_t *>(memory_.status.contents()) = 0;
}

// A single request for all eight products. D's input is shared; U has one matrix of pooled inputs per group.
// The two int8 operands are each divided by 128 to keep the accumulations in fp16 range. Their row and token
// scales, applied in fp32 at scatter, include that factor. Both projections use the same flat weight layout.
std::string AneEdge0::function(bool up, ane::Constants *constants) const {
  const uint32_t inputs = up ? latent_ : kHidden, outputs = up ? kHidden : latent_;
  const uint32_t xRows = up ? kGroups * inputs : inputs, wRows = kGroups * kHidden, yRows = kGroups * outputs;
  std::string text = std::string("    func ") + name(up) + "<ios18>(" + memory_.input.bufferType(xRows, kRows) + " x";
  if (!constants) text += ", " + memory_.weights.bufferType(wRows, latent_) + " w";
  text += ") {\n";
  const auto line = [&](const char *type, uint32_t rows, uint32_t width, const std::string &variable,
                        const std::string &expression) {
    text += std::string("        tensor<") + type + ", " + dimensions(rows, width) + "> " + variable + " = " +
            expression + ";\n";
  };
  const auto unpack = [&](const std::string &value, uint32_t rows, uint32_t width) {
    line("fp16", rows, width, value + "f", "dequantize(input = " + value + ", scale = fp16(0.0078125))");
  };
  line("int8", xRows, kRows, "xt", "tensor_buffer_to_tensor<ios17>(input = x)");
  const char *weight = constants ? (up ? "uwt" : "dwt") : "wt";
  if (constants) text += constants->tensor(weight, memory_.weights, wRows, latent_);
  else line("int8", wRows, latent_, weight, "tensor_buffer_to_tensor<ios17>(input = w)");
  if (!up) unpack("xt", inputs, kRows);
  std::string pieces;
  for (uint32_t group = 0; group < kGroups; ++group) {
    const std::string id = std::to_string(group), x = up ? "x" + id : "xt", w = "w" + id, z = "z" + id;
    const auto slice = [&](const char *source, const std::string &part, uint32_t rows, uint32_t width) {
      line("int8", rows, width, part,
           std::string("slice_by_size(x = ") + source + ", begin = tensor<int32, [4]>([0, 0, " +
               std::to_string(group * rows) + ", 0]), size = tensor<int32, [4]>(" + dimensions(rows, width) + "))");
    };
    if (up) {
      slice("xt", x, inputs, kRows);
      unpack(x, inputs, kRows);
    }
    slice(weight, up ? w : w + "r", kHidden, latent_);
    if (!up)
      line("int8", outputs, inputs, w,
           "reshape(x = " + w + "r, shape = tensor<int32, [4]>(" + dimensions(outputs, inputs) + "))");
    unpack(w, outputs, inputs);
    line("fp16", outputs, kRows, z,
         "matmul(transpose_x = bool(false), transpose_y = bool(false), x = " + w + "f, y = " + x + "f)");
    pieces += (group ? ", " : "") + z;
  }
  line("fp16", yRows, kRows, "products", "concat(axis = int32(2), interleave = bool(false), values = (" + pieces + "))");
  return text + "        " + memory_.output.bufferType(yRows, kRows) +
         " y = tensor_to_tensor_buffer<ios17>(input = products, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
         "strides = tensor<int64, [4]>(" + memory_.output.strides(yRows) + "));\n    } -> (y);\n";
}

ane::Program::Binding AneEdge0::bind(bool up) const {
  const uint32_t procedure = program_.procedure(name(up));
  std::vector<ane::Surface> inputs;
  for (const auto &input : program_.inputs(procedure)) {
    if (input == "x") inputs.push_back(memory_.input);
    else if (input == "w") inputs.push_back(memory_.weights);
    else throw ane::Refused("unexpected ANE Edge0 input " + input);
  }
  return program_.bind(procedure, inputs, memory_.output);
}

void AneEdge0::appendPrepared(std::string &functions, ane::Constants &constants, metal::MetalBackend &backend,
                              const Edge0Weights &weights, std::vector<float> &scales) const {
  scales.reserve(scales.size() + kGroups * (latent_ + kHidden));
  for (bool up : {false, true}) {
    metal::CommandGraph graph(1);
    packWeights(graph, weights, up);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    functions += function(up, &constants);
    const auto *rows = static_cast<const float *>(memory_.weightScales.contents());
    scales.insert(scales.end(), rows, rows + kGroups * (up ? kHidden : latent_));
  }
}

ane::Program::Binding AneEdge0::bindPrepared(const ane::Program &program, bool up) const {
  const uint32_t procedure = program.procedure(name(up));
  const auto &inputs = program.inputs(procedure);
  if (inputs.size() != 1 || inputs.front() != "x") throw ane::Refused("unexpected prepared ANE Edge0 inputs");
  return program.bind(procedure, {&memory_.input, 1}, memory_.output);
}

bool AneEdge0::finite() noexcept {
  return std::exchange(*static_cast<uint32_t *>(memory_.status.contents()), 0u) == 0;
}

void AneEdge0::packWeights(metal::CommandGraph &graph, const Edge0Weights &weights, bool up) const {
  if (weights.latent != latent_) throw std::invalid_argument("ANE Edge0 weight shape mismatch");
  const auto &matrix = up ? weights.u : weights.d;
  requireBytes(matrix, edge0ProjectionBytes(latent_), "ANE Edge0 projection");
  const uint32_t inputs = up ? latent_ : kHidden, outputs = up ? kHidden : latent_;
  graph.add("ane_edge0_weights", {matrix, memory_.weights.buffer, memory_.weightScales}, inputs,
            {kGroups * outputs / kSimds, 1, 1}, {32 * kSimds, 1, 1});
}

void AneEdge0::packD(metal::CommandGraph &graph, const Edge0Weights &weights, const metal::MetalBuffer &input,
                     uint32_t first, bool prepared) const {
  requireBytes(input, (uint64_t{first} + kRows) * kHidden * sizeof(uint16_t), "ANE Edge0 input");
  const auto packInput = [&] {
    graph.add("ane_edge0_pack_d", {input, memory_.input.buffer, memory_.inputScales, memory_.status}, first,
              {kRows / kSimds, 1, 1}, {32 * kSimds, 1, 1});
  };
  if (prepared) return packInput();
  packWeights(graph, weights, false);
  graph.beside(packInput);
}

void AneEdge0::scatterD(metal::CommandGraph &graph, const Edge0Weights &weights, const metal::MetalBuffer &latentOut,
                        uint32_t chunk, const metal::MetalBuffer &scales) const {
  if (scales) requireBytes(scales, kGroups * latent_ * sizeof(float), "ANE Edge0 D scales");
  if (!weights.nvfp4) requireBytes(weights.inverse, latent_ * sizeof(float), "ANE Edge0 inverse");
  requireBytes(latentOut, kEdge0ChunkRows * kGroups * latent_ * sizeof(float), "ANE Edge0 D output");
  const AneEdge0Params p{latent_, chunkStart(chunk), weights.nvfp4};
  graph.add("ane_edge0_scatter_d", {memory_.output.buffer, scales ? scales : memory_.weightScales, memory_.inputScales,
                                    weights.nvfp4 ? weights.labels : weights.inverse, latentOut, memory_.status},
            p, {kGroups * latent_ / kTile, kEdge0ChunkRows / kTile, 1}, {kTile, kTile, 1});
}

void AneEdge0::packUWeights(metal::CommandGraph &graph, const Edge0Weights &weights) const {
  packWeights(graph, weights, true);
}

void AneEdge0::packU(metal::CommandGraph &graph, const metal::MetalBuffer &chunkData, const metal::MetalBuffer &down,
                     uint32_t chunk) const {
  requireBytes(chunkData, sizeof(Edge0Chunk), "ANE Edge0 group indices");
  requireBytes(down, edge0GroupedBytes(kEdge0ChunkRows, latent_), "ANE Edge0 pooled input");
  const AneEdge0Params p{latent_, chunkStart(chunk), 0};
  graph.add("ane_edge0_pack_u", {chunkData, down, memory_.input.buffer, memory_.slots, memory_.status}, p,
            {kEdge0ChunkRows / kSimds, kGroups, 1}, {32 * kSimds, 1, 1});
}

void AneEdge0::scatterU(metal::CommandGraph &graph, const metal::MetalBuffer &output, uint32_t first,
                        const metal::MetalBuffer &scales) const {
  requireBytes(output, (uint64_t{first} + kRows) * EDGE0_ROUTES * kHidden * sizeof(uint16_t), "ANE Edge0 U output");
  if (scales) requireBytes(scales, kGroups * (latent_ + kHidden) * sizeof(float), "ANE Edge0 U scales");
  graph.add("ane_edge0_scatter_u",
            {memory_.output.buffer, scales ? scales.from(kGroups * latent_ * sizeof(float)) : memory_.weightScales,
             memory_.slots, output, memory_.status},
            first, {kHidden / kTile, kRows / kTile, kGroups}, {kTile, kTile, 1});
}

} // namespace splash::ops
