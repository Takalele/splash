#include "ops/DeltaProduct.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"
#include "ops/StateCodec.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace splash::ops {

void DeltaProduct::add(metal::CommandGraph &graph, const DeltaSnapshotWeights &w, DeltaProductState &s,
                       const DeltaProductBuffers &b, uint32_t rows, bool capture) {
  if (!rows || rows > UINT32_MAX / GDP_K - GDP_TAPS)
    throw std::invalid_argument("invalid delta product row count");
  const uint32_t snapshots = capture ? rows : 1;
  const uint32_t requiredSlots = std::max(snapshots, s.slot + 1);
  const bool usePacked = static_cast<bool>(b.packed);
  if (usePacked) requireBytes(b.packed, uint64_t{rows} * GDP_PACKED_WIDTH * 2, "delta packed projection");
  for (uint32_t i = 0; i < widths.size(); ++i) {
    const uint64_t width = widths[i];
    requireBytes(w.convolution[i], width * GDP_TAPS * 2, "delta convolution");
    requireBytes(s.history[i], width * (GDP_TAPS - 1) * 2 * requiredSlots, "delta carry");
    if (!usePacked) requireBytes(b.projected[i], width * rows * 2, "delta projection");
    requireBytes(b.convolved[i], width * rows * 4, "delta convolved");
  }
  requireBytes(w.logA, GDP_HEADS * 2, "delta log A");
  requireBytes(w.bias, GDP_HEADS * 2, "delta bias");
  requireBytes(w.norm, GDP_OUTPUT * 2, "delta norm");
  requireBytes(s.memory, stateBytes * requiredSlots, "delta state");
  const uint64_t heads = uint64_t{rows} * GDP_HEADS;
  if (!usePacked) {
    requireBytes(b.strength, heads * GDP_STEPS * 2, "delta strength");
    requireBytes(b.decay, heads * 2, "delta decay");
    requireBytes(b.gate, heads * GDP_VALUE * 2, "delta gate");
  }
  requireBytes(b.recurrent, heads * GDP_VALUE * 4, "delta recurrent");
  requireBytes(b.output, heads * GDP_VALUE * 2, "delta output");

  const uint32_t readSlot = s.slot;
  if (usePacked) {
    const DeltaConvParams p{rows, 0u, 0u, 1.0F / std::sqrt(float(GDP_KEY)), snapshots, readSlot, GDP_PACKED_WIDTH, 0u};
    if (rows <= 8) {
      graph.add("delta_conv_carry_qkv",
                {b.packed, s.history[0], s.history[1], s.history[2], w.convolution[0], w.convolution[1],
                 w.convolution[2], b.convolved[0], b.convolved[1], b.convolved[2]},
                p, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, 1, 1}, {GDP_KEY, 1, 1});
    } else {
      graph.add("delta_conv_qkv",
                {b.packed, s.history[0], s.history[1], s.history[2], w.convolution[0], w.convolution[1],
                 w.convolution[2], b.convolved[0], b.convolved[1], b.convolved[2]},
                p, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, (rows + 31u) / 32u, 1}, {GDP_KEY, 1, 1});
      graph.add("delta_carry_qkv", {b.packed, s.history[0], s.history[1], s.history[2]}, p,
                {(GDP_Q + GDP_K + GDP_V) / 128u, 1, 1}, {128, 1, 1});
    }
  } else {
    for (uint32_t i = 0; i < widths.size(); ++i) {
      const DeltaConvParams p{rows, widths[i], i == 2 ? GDP_VALUE : GDP_KEY,
                              i == 0 ? 1.0F / std::sqrt(float(GDP_KEY)) : i == 1 ? 1.0F : 0.0F, snapshots, readSlot,
                              widths[i], 0u};
      graph.add("delta_conv", {b.projected[i], s.history[i], w.convolution[i], b.convolved[i]}, p,
                {p.width / p.head_width, rows, 1}, {p.head_width, 1, 1});
      graph.add("delta_carry", {b.projected[i], s.history[i]}, p, {p.width / 128, 1, 1}, {128, 1, 1});
    }
  }
  const DeltaScanParams scan{rows,
                             snapshots,
                             readSlot,
                             usePacked ? GDP_PACKED_WIDTH : GDP_HEADS * GDP_STEPS,
                             usePacked ? GDP_PACKED_BETA_OFFSET : 0u,
                             usePacked ? GDP_PACKED_WIDTH : GDP_HEADS,
                             usePacked ? GDP_PACKED_DECAY_OFFSET : 0u,
                             usePacked ? GDP_PACKED_WIDTH : GDP_OUTPUT,
                             usePacked ? GDP_PACKED_GATE_OFFSET : 0u};
  if (rows <= 16) {
    graph.add("delta_product_snapshot_gate",
              {b.convolved[0], b.convolved[1], b.convolved[2], usePacked ? b.packed : b.strength,
               usePacked ? b.packed : b.decay, w.logA, w.bias, s.memory, usePacked ? b.packed : b.gate, w.norm,
               b.output},
              scan, {GDP_HEADS, 1, 1}, {256, 1, 1});
  } else {
    graph.add("delta_product",
              {b.convolved[0], b.convolved[1], b.convolved[2], usePacked ? b.packed : b.strength,
               usePacked ? b.packed : b.decay, w.logA, w.bias, s.memory, b.recurrent},
              scan, {GDP_HEADS * (GDP_VALUE / 16u), 1, 1}, {128, 1, 1});
    const DeltaGateParams gateParams{usePacked ? GDP_PACKED_WIDTH : GDP_OUTPUT,
                                     usePacked ? GDP_PACKED_GATE_OFFSET : 0u};
    graph.add("delta_gate", {b.recurrent, usePacked ? b.packed : b.gate, w.norm, b.output}, gateParams,
              {heads, 1, 1}, {GDP_VALUE, 1, 1});
  }
  if (!capture) s.slot = 0;
}

void DeltaProduct::addBatch(metal::CommandGraph &graph, const DeltaSnapshotWeights &w,
                            std::span<const DeltaBatchLane> lanes, const DeltaProductBuffers &b, uint32_t totalRows) {
  if (lanes.empty() || lanes.size() > GDP_MAX_BATCH_LANES || !totalRows || !b.packed)
    throw std::invalid_argument("invalid delta product batch");
  requireBytes(b.packed, uint64_t{totalRows} * GDP_PACKED_WIDTH * 2, "delta batch packed");
  for (uint32_t i = 0; i < widths.size(); ++i) {
    requireBytes(w.convolution[i], uint64_t{widths[i]} * GDP_TAPS * 2, "delta convolution");
    requireBytes(b.convolved[i], uint64_t{totalRows} * widths[i] * 4, "delta batch convolved");
  }
  requireBytes(w.logA, GDP_HEADS * 2, "delta log A");
  requireBytes(w.bias, GDP_HEADS * 2, "delta bias");
  requireBytes(w.norm, GDP_OUTPUT * 2, "delta norm");
  requireBytes(b.output, uint64_t{totalRows} * GDP_OUTPUT * 2, "delta batch output");

  DeltaBatchConvParams cp{static_cast<uint32_t>(lanes.size()), 1.0F / std::sqrt(float(GDP_KEY)), {}};
  DeltaBatchScanParams sp{static_cast<uint32_t>(lanes.size()), {}};
  auto histAddrs = std::make_shared<std::vector<metal::MetalBuffer>>();
  auto memAddrs = std::make_shared<std::vector<metal::MetalBuffer>>();
  histAddrs->reserve(lanes.size() * 3);
  memAddrs->reserve(lanes.size());
  for (size_t l = 0; l < lanes.size(); ++l) {
    const auto &lane = lanes[l];
    if (!lane.state || !lane.rows || lane.rows > 8 || lane.rowOffset + lane.rows > totalRows)
      throw std::invalid_argument("invalid delta product batch lane");
    auto &s = *lane.state;
    const uint32_t snapshots = lane.capture ? lane.rows : 1u;
    const uint32_t requiredSlots = std::max(snapshots, s.slot + 1u);
    for (uint32_t i = 0; i < widths.size(); ++i) {
      requireBytes(s.history[i], uint64_t{widths[i]} * (GDP_TAPS - 1) * 2 * requiredSlots, "delta carry");
      histAddrs->push_back(s.history[i]);
    }
    requireBytes(s.memory, stateBytes * requiredSlots, "delta state");
    memAddrs->push_back(s.memory);
    const DeltaLaneMeta meta{lane.rowOffset, lane.rows, snapshots, s.slot};
    cp.lane[l] = meta;
    sp.lane[l] = meta;
    if (!lane.capture) s.slot = 0;
  }
  const uint32_t nLanes = static_cast<uint32_t>(lanes.size());
  graph.add("delta_conv_carry_qkv_batch",
            {b.packed, w.convolution[0], w.convolution[1], w.convolution[2], b.convolved[0], b.convolved[1],
             b.convolved[2]},
            cp, {GDP_HEADS + 2u * GDP_HEADS * GDP_STEPS, nLanes, 1}, {GDP_KEY, 1, 1});
  graph.addresses(std::move(histAddrs), true);

  graph.add("delta_product_gate_batch",
            {b.convolved[0], b.convolved[1], b.convolved[2], b.packed, w.logA, w.bias, w.norm, b.output},
            sp, {GDP_HEADS, nLanes, 1}, {256, 1, 1});
  graph.addresses(std::move(memAddrs), true);
}

void DeltaProduct::commit(DeltaProductState &state, uint32_t acceptedRows) {
  if (!acceptedRows) throw std::invalid_argument("empty verified prefix");
  requireBytes(state.memory, stateBytes * acceptedRows, "delta snapshot");
  for (uint32_t i = 0; i < widths.size(); ++i)
    requireBytes(state.history[i], widths[i] * (GDP_TAPS - 1) * 2 * acceptedRows, "delta snapshot");
  state.slot = acceptedRows - 1;
}

namespace {

// Of the prompt's kernels: a threadgroup's threads, and the state rows it scans.
constexpr uint32_t kBlockThreads = 128, kScanRows = 16, kScanAluRows = 32;
constexpr uint32_t kGateSimdgroups = 8;

// Specializes the last dispatch, as every kernel is.
void specialize(metal::CommandGraph &graph, DeltaProductShape shape) {
  graph.specialize({{DELTA_PRODUCT_CONSTANT_HEADS, shape.heads},
                    {DELTA_PRODUCT_CONSTANT_PACKED_WIDTH, shape.packedWidth}});
}

std::string stateKernel(std::string name, GdnStateFormat format) {
  return format == GdnStateFormat::BFloat16 ? name + "_bf16_state" : name;
}

uint64_t packedBytes(DeltaProductShape shape, uint64_t rows) {
  return rowBytes(rows, shape.packedWidth, shape.packedValues(), 2);
}
uint64_t hiddenBytes(DeltaProductShape shape, uint64_t rows) { return rows * shape.outputWidth() * 2; }
// One layer's carried convolution rows, and its recurrent state.
uint64_t carriedBytes(DeltaProductShape shape) {
  return uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.channels() * 2;
}
uint64_t recurrentBytes(DeltaProductShape shape, GdnStateFormat format) {
  return uint64_t{shape.outputWidth()} * DELTA_PRODUCT_KEY * elementBytes(format);
}
// One layer's cached state: its codes, or the state as it is.
StateCodecShape cachedShape(DeltaProductShape shape, GdnStateFormat format, bool codes) {
  const uint64_t running = recurrentBytes(shape, format),
                 coded = state_codec_layer_bytes(shape.outputWidth(), DELTA_PRODUCT_KEY);
  return {1, shape.outputWidth(), DELTA_PRODUCT_KEY, running, codes ? coded : running, format};
}
// The bytes of a cell to the end of `layer`, whose recurrent layers are `strideBytes` apart.
uint64_t cellBytes(DeltaProductShape shape, GdnStateStrides state, uint32_t layer, uint64_t strideBytes,
                   uint64_t layerBytes) {
  return std::max(uint64_t{layer} * state.convolutionLayerBytes + carriedBytes(shape),
                  state.convolutionStateBytes + uint64_t{layer} * strideBytes + layerBytes);
}

void requireShape(DeltaProductShape shape) {
  if (!shape.valid()) throw std::invalid_argument("invalid delta product shape");
}

void requireWeights(const DeltaProductWeights &weights, DeltaProductShape shape) {
  requireBytes(weights.convolution, uint64_t{shape.channels()} * SPLASH_GDN_CONVOLUTION_TAPS * 2,
               "delta product convolution weight");
  requireBytes(weights.decay, uint64_t{shape.heads} * sizeof(float), "delta product decay weight");
  requireBytes(weights.timeBias, uint64_t{shape.heads} * sizeof(float), "delta product time bias");
  if (!weights.norm.float32 || weights.norm.epsilon != SPLASH_RMS_EPSILON_E5)
    throw std::invalid_argument("a delta product's norm is F32, of epsilon 1e-5");
  requireBytes(weights.norm.buffer, weights.norm.bytes(shape.outputWidth()), "delta product norm weight");
}

} // namespace

void DeltaProduct::addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                              const DeltaProductPrefillBuffers &buffers, const DeltaProductWeights &weights,
                              DeltaProductShape shape, uint32_t tokens, GdnStateFormat state,
                              std::span<const GdnPrefillCapture> captures, bool codes, MatmulLanes lanes) {
  requireShape(shape);
  requireWeights(weights, shape);
  if (!tokens || !validFormat(state)) throw std::invalid_argument("invalid delta product prefill geometry");
  requireBytes(buffers.packed, packedBytes(shape, tokens), "delta product packed");
  requireBytes(buffers.convolutionIn, carriedBytes(shape), "delta product convolution state");
  requireBytes(buffers.convolutionOut, carriedBytes(shape), "delta product next convolution state");
  requireBytes(buffers.recurrentIn, recurrentBytes(shape, state), "delta product recurrent state");
  requireBytes(buffers.recurrentOut, recurrentBytes(shape, state), "delta product next recurrent state");
  requireBytes(buffers.outputs, hiddenBytes(shape, tokens), "delta product output");
  if (buffers.firstRead >= tokens) throw std::invalid_argument("a delta product outputs no row");
  const uint32_t readRows = tokens - buffers.firstRead;
  requireBytes(buffers.hidden, hiddenBytes(shape, readRows), "delta product hidden");
  requireBytes(buffers.keyBlocks, workspace(shape, tokens).keyBlocks, "delta product key block");
  const StateCodecShape cached = cachedShape(shape, state, codes);
  uint32_t previous = 0;
  for (const GdnPrefillCapture &capture : captures) {
    if (capture.tokens <= previous || capture.tokens > tokens)
      throw std::invalid_argument("delta product captures are not ascending within its rows");
    previous = capture.tokens;
    if (capture.tokens < tokens)
      requireBytes(capture.convolution, carriedBytes(shape), "delta product captured convolution state");
    requireBytes(capture.recurrent, cached.codesLayerBytes, "delta product captured recurrent state");
  }
  const bool accelerators = lanes == MatmulLanes::Quads;
  const std::string blocksKernel =
      stateKernel(accelerators ? "delta_product_blocks" : "delta_product_blocks_alu", state);
  const uint32_t scans = shape.outputWidth() / (accelerators ? kScanRows : kScanAluRows);
  metal::MetalBuffer convolution = buffers.convolutionIn, recurrent = buffers.recurrentIn;
  // A capture ends a run too. A scan's threadgroup loads its state before it stores it, so runs continue in place.
  for (uint32_t begin = 0; begin < tokens;) {
    const GdnPrefillCapture *capture = captures.empty() ? nullptr : &captures.front();
    const uint32_t end = capture ? capture->tokens : tokens, count = end - begin;
    const metal::MetalBuffer convolutionOut = end < tokens ? capture->convolution : buffers.convolutionOut;
    const metal::MetalBuffer packed =
        backend.view(buffers.packed, uint64_t{begin} * shape.packedWidth * 2, packedBytes(shape, count));
    const metal::MetalBuffer outputs =
        backend.view(buffers.outputs, hiddenBytes(shape, begin), hiddenBytes(shape, count));
    // Each dispatch scans the run that the one before it solved.
    constexpr uint32_t Run = DELTA_PRODUCT_RUN_TOKENS, Block = DELTA_PRODUCT_BLOCK_TOKENS;
    for (uint32_t first = 0; first < count + Run; first += Run) {
      const uint32_t blocks = (std::min(count - std::min(first, count), Run) + Block - 1) / Block;
      graph.add(blocksKernel,
                {packed, weights.convolution, convolution, convolutionOut, weights.decay, weights.timeBias,
                 buffers.keyBlocks, recurrent, buffers.recurrentOut, outputs},
                DeltaProductPrefillParams{count, first}, {(first ? scans : 0) + shape.heads * blocks, 1, 1},
                {kBlockThreads, 1, 1});
      specialize(graph, shape);
      if (first) recurrent = buffers.recurrentOut;
    }
    if (capture) {
      if (codes) StateCodec::addQuantize(graph, buffers.recurrentOut, capture->recurrent, cached);
      else StateCodec::addCopy(graph, buffers.recurrentOut, capture->recurrent, cached);
      captures = captures.subspan(1);
    }
    convolution = convolutionOut;
    begin = end;
  }
  const uint32_t rowTasks = (shape.outputWidth() - 1) / DELTA_PRODUCT_GATE_VALUES + 1;
  const GDNGatePrefillParams params{0, readRows};
  const metal::DispatchSize groups{(uint64_t{readRows} * rowTasks - 1) / kGateSimdgroups + 1, 1, 1},
      threads{32 * kGateSimdgroups, 1, 1};
  const metal::MetalBuffer outputs =
      backend.view(buffers.outputs, hiddenBytes(shape, buffers.firstRead), hiddenBytes(shape, readRows));
  const metal::MetalBuffer packed = backend.view(
      buffers.packed, uint64_t{buffers.firstRead} * shape.packedWidth * 2, packedBytes(shape, readRows));
  graph.add("delta_product_gate", {outputs, packed, weights.norm.buffer, buffers.hidden}, params, groups, threads);
  specialize(graph, shape);
}

PreparedInput DeltaProduct::addDecode(metal::CommandGraph &graph, const DeltaProductDecodeBuffers &buffers,
                                      const DeltaProductWeights &weights, DeltaProductShape shape, uint32_t layer,
                                      GdnStateStrides state, LinearInput input) {
  requireShape(shape);
  requireWeights(weights, shape);
  const auto lanes = static_cast<uint32_t>(buffers.pendingPaths.size());
  requireStepRows({lanes, buffers.rows, buffers.laneCap});
  if (!state.valid()) throw std::invalid_argument("invalid delta product decode state");
  const uint32_t rows = buffers.rows;
  requireBytes(buffers.packed, packedBytes(shape, rows), "delta product packed");
  requireBytes(buffers.hidden, hiddenBytes(shape, rows), "delta product hidden");
  requireBytes(buffers.tree, uint64_t{rows} * sizeof(SplashTreeRow), "delta product tree rows");
  requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "delta product lane rows");
  GDNDecodeBatchParams params{0,
                              layer,
                              state.convolutionLayerBytes,
                              state.recurrentLayerBytes,
                              state.convolutionStateBytes,
                              {}};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t path = buffers.pendingPaths[lane];
    // A pending path starts with a step's anchor.
    if ((path && !(path & 1)) || path >> SPLASH_TARGET_VERIFY_ROWS)
      throw std::invalid_argument("invalid delta product decode tape");
    params.pending_path[lane] = path;
  }
  const uint64_t cell =
      cellBytes(shape, state, layer, state.recurrentLayerBytes, recurrentBytes(shape, state.format));
  const uint64_t tape = (uint64_t{layer} + 1) * tapeLayerBytes(shape);
  requireLaneTable(buffers.states, lanes,
                   {{cell, "delta product current state"},
                    {cell, "delta product next state"},
                    {tape, "delta product pending tape"},
                    {tape, "delta product step tape"}});
  metal::BufferList bindings{buffers.packed, weights.convolution, weights.decay, weights.timeBias,
                             weights.norm.buffer, buffers.hidden, buffers.tree, buffers.laneRows};
  const bool prepare = input != LinearInput::Plain;
  if (prepare) {
    requireTableScratch(buffers.linearScratch, input, shape.outputWidth(), rows);
    bindings.insert(bindings.end(), {buffers.linearScratch.input, buffers.linearScratch.sums});
  }
  graph.add(stateKernel(std::string("delta_product_decode") + tableSuffix(input), state.format), std::move(bindings),
            params, {shape.heads, lanes, 1}, {32 * SPLASH_GDN_DECODE_SIMDGROUPS, 1, 1});
  specialize(graph, shape);
  graph.addresses(buffers.states, true);
  if (!prepare) return {};
  return {buffers.hidden, input};
}

void DeltaProduct::addFold(metal::CommandGraph &graph, const GdnFoldBuffers &buffers, DeltaProductShape shape,
                           uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                           bool codes) {
  requireShape(shape);
  const uint64_t cached = cachedShape(shape, state.format, codes).codesLayerBytes;
  if (!layers || !rows || rows > SPLASH_TARGET_VERIFY_ROWS || !state.valid() || codesLayerBytes < cached)
    throw std::invalid_argument("invalid delta product fold geometry");
  requireBytes(buffers.tape, layers * tapeLayerBytes(shape), "delta product tape");
  requireBytes(buffers.retainedRows, sizeof(uint32_t), "delta product retained rows");
  requireBytes(buffers.state,
               cellBytes(shape, state, layers - 1, state.recurrentLayerBytes, recurrentBytes(shape, state.format)),
               "delta product state");
  // The cached cell keeps the lane cell's convolution rows where they are.
  requireBytes(buffers.fold, cellBytes(shape, state, layers - 1, codesLayerBytes, cached),
               "delta product folded state");
  graph.add(stateKernel(codes ? "delta_product_fold" : "delta_product_fold_exact", state.format),
            {buffers.state, buffers.fold, buffers.tape, buffers.retainedRows},
            GDNFoldParams{state.convolutionLayerBytes, state.recurrentLayerBytes, state.convolutionStateBytes,
                          codesLayerBytes, rows, 0},
            {shape.heads, layers, 1}, {32 * SPLASH_GDN_DECODE_SIMDGROUPS, 1, 1});
  specialize(graph, shape);
}

} // namespace splash::ops
