// Modified for activation steering. See NOTICE.
#include "ops/Steering.hpp"

#include "Bfloat16.hpp"
#include "metal/abi/Steering.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"
#include "ops/RowCopy.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::ops {
namespace {

// The scalar Metal loop increments its last column in uint, even on exit.
constexpr bool validWidth(uint32_t hidden) {
  return hidden && hidden <= UINT32_MAX - (kSteeringWide - 1);
}

bool active(const Steering::Direction &op) { return op.proj != 0 || op.add != 0; }

} // namespace

SteeringVector Steering::loadVector(metal::MetalBackend &backend,
                                    const std::filesystem::path &path,
                                    uint32_t expectedHidden,
                                    float scale) {
  if (!expectedHidden || !validWidth(expectedHidden))
    throw std::invalid_argument("steering vector: invalid hidden size");
  if (!std::isfinite(scale))
    throw std::invalid_argument("steering vector: scale must be finite");
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file)
    throw std::runtime_error("steering vector: cannot open " + path.string());
  const std::streamsize fileSize = file.tellg();
  if (fileSize <= 0)
    throw std::runtime_error("steering vector: empty file " + path.string());
  file.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(fileSize));
  if (!file.read(reinterpret_cast<char *>(raw.data()), fileSize))
    throw std::runtime_error("steering vector: failed reading " + path.string());

  const size_t expectedDataBytes = size_t{expectedHidden} * sizeof(uint16_t);
  int32_t layer = -1;
  size_t dataOffset = 0;
  if (raw.size() >= 12 && std::memcmp(raw.data(), "SPLS", 4) == 0) {
    uint32_t fileHidden = 0;
    std::memcpy(&fileHidden, raw.data() + 4, sizeof(uint32_t));
    std::memcpy(&layer, raw.data() + 8, sizeof(int32_t));
    if (fileHidden != expectedHidden)
      throw std::invalid_argument("steering vector: hidden size mismatch in " + path.string() +
                                  " (file " + std::to_string(fileHidden) + ", model " +
                                  std::to_string(expectedHidden) + ")");
    dataOffset = 12;
  }
  if (raw.size() - dataOffset != expectedDataBytes)
    throw std::invalid_argument("steering vector: expected " + std::to_string(expectedDataBytes) +
                                " BF16 bytes for hidden=" + std::to_string(expectedHidden) +
                                " in " + path.string());

  std::vector<float> values(expectedHidden);
  double normSq = 0.0;
  for (uint32_t i = 0; i < expectedHidden; ++i) {
    uint16_t bits = 0;
    std::memcpy(&bits, raw.data() + dataOffset + size_t{i} * sizeof(uint16_t), sizeof(uint16_t));
    const float v = widenBfloat16(bits);
    if (!std::isfinite(v))
      throw std::invalid_argument("steering vector: non-finite value in " + path.string());
    values[i] = v;
    normSq += double{v} * double{v};
  }
  if (!(normSq > 0.0))
    throw std::invalid_argument("steering vector: zero-norm direction in " + path.string());
  const double invNorm = 1.0 / std::sqrt(normSq);
  std::vector<uint16_t> normalized(expectedHidden);
  for (uint32_t i = 0; i < expectedHidden; ++i)
    normalized[i] = roundBfloat16(static_cast<float>(double{values[i]} * invNorm));

  metal::MetalBuffer buffer = backend.allocateBuffer(expectedDataBytes, metal::BufferStorage::Shared,
                                                     "steering direction");
  std::memcpy(buffer.contents(), normalized.data(), expectedDataBytes);
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(raw.data(), static_cast<CC_LONG>(raw.size()), digest);
  std::string hex;
  hex.reserve(CC_SHA256_DIGEST_LENGTH * 2);
  char pair[3];
  for (unsigned char byte : digest) {
    std::snprintf(pair, sizeof(pair), "%02x", byte);
    hex.append(pair, 2);
  }
  return SteeringVector{
      .direction = std::move(buffer),
      .hidden = expectedHidden,
      .layer = layer,
      .scale = scale,
      .sha256 = std::move(hex),
  };
}

bool Steering::shouldSteerLayer(const SteeringVector &vector, uint32_t layer, uint32_t totalLayers) noexcept {
  if (!vector.direction || vector.scale == 0.0f || !totalLayers) return false;
  if (vector.layer >= 0) return layer == static_cast<uint32_t>(vector.layer);
  const uint32_t begin = totalLayers / 3u;
  const uint32_t end = (2u * totalLayers) / 3u;
  return layer >= begin && layer < (end > begin ? end : begin + 1u);
}

void Steering::apply(metal::CommandGraph &graph, metal::MetalBuffer activations,
                     const SteeringVector &vector, uint32_t rows, bool fp32) {
  if (!vector.direction || vector.scale == 0.0f || !rows) return;
  add(graph, std::move(activations), vector.direction, rows, vector.hidden, vector.scale, 0.0f, fp32);
}

void Steering::addMixerResidual(metal::CommandGraph &graph, metal::MetalBuffer input, metal::MetalBuffer output,
                                metal::MetalBuffer layout, LayoutRows rows, uint32_t hidden, uint64_t active,
                                Residual action) {
  static_assert(SPLASH_MAXIMUM_BATCH_WIDTH <= 64);
  requireLayoutRows(rows);
  const uint64_t stride = uint64_t{hidden} * sizeof(uint16_t);
  if (!validWidth(hidden) || rows.rows > UINT64_MAX / stride ||
      (rows.sequences < 64 && (active >> rows.sequences)))
    throw std::invalid_argument("invalid steering residual dimensions or lanes");
  const bool last = action == Residual::JoinLast;
  const uint64_t read = rows.rows * stride, written = (last ? rows.sequences : rows.rows) * stride;
  const uint64_t table = rows.sequences * sizeof(SplashLaneRows);
  requireBytes(input, read, "steering residual");
  requireBytes(output, written, "steering mixer");
  requireBytes(layout, table, "steering lane rows");
  if (output.overlaps(input, written, read) || output.overlaps(layout, written, table))
    throw std::invalid_argument("steering mixer overlaps a read-only input");
  // Distribute the average number of rows per lane, not the longest prompt times the batch width.
  const uint32_t groups = last ? 1 : 1 + (rows.rows - 1) / rows.sequences;
  const SteeringResidualParams p{active, rows.rows, hidden, action != Residual::Stage, last};
  graph.add("steer_mixer_residual", {input, output, layout}, p, {groups, rows.sequences, 1}, {kSteeringNarrow, 1, 1});
}

void Steering::add(metal::CommandGraph &graph, metal::MetalBuffer activations,
                   metal::MetalBuffer direction, uint32_t rows, uint32_t hidden,
                   float projScale, float addScale, bool fp32) {
  const Direction op{std::move(direction), projScale, addScale};
  addSequence(graph, std::move(activations), {&op, 1}, rows, hidden, fp32);
}

void Steering::addLane(metal::CommandGraph &graph, metal::MetalBuffer activations,
                       metal::MetalBuffer direction, metal::MetalBuffer laneRows,
                       uint32_t lane, uint32_t laneCap, uint32_t hidden,
                       float projScale, float addScale, uint32_t streams,
                       bool fp32) {
  const Direction op{std::move(direction), projScale, addScale};
  addSequence(graph, std::move(activations), {&op, 1}, laneCap, hidden, fp32,
              Lane{std::move(laneRows), lane, streams});
}

void Steering::addSequence(metal::CommandGraph &graph, metal::MetalBuffer activations,
                           std::span<const Direction> directions, uint32_t rows, uint32_t hidden,
                           bool fp32, std::optional<Lane> lane) {
  if (directions.empty()) return;
  const uint32_t streams = lane ? lane->streams : 1;
  const uint64_t stride = uint64_t{hidden} * (fp32 ? 4u : 2u);
  if (!rows || !validWidth(hidden) || (!lane && rows > UINT64_MAX / stride))
    throw std::invalid_argument("invalid steering dimensions");
  if (!streams || rows > UINT32_MAX / streams)
    throw std::invalid_argument("invalid steering lane dimensions");
  if (std::ranges::none_of(directions, active)) return;

  // A lane's first token is known only on the GPU. Protect every complete
  // token it can reach, and validate the entire stack before recording step 1.
  const uint64_t capacity = lane ? activations.sizeBytes() / stride / streams : rows;
  if (!capacity || capacity > UINT32_MAX) throw std::invalid_argument("invalid steering lane extent");
  const uint64_t written = capacity * streams * stride;
  requireBytes(activations, written, "steering activations");
  const auto requireInput = [&](const metal::MetalBuffer &input, uint64_t bytes, std::string_view what) {
    requireBytes(input, bytes, what);
    if (activations.overlaps(input, written, bytes))
      throw std::invalid_argument("steering activations overlap a read-only input");
  };
  if (lane) requireInput(lane->layout, (uint64_t{lane->index} + 1) * sizeof(SplashLaneRows), "steering lane rows");
  for (const auto &op : directions)
    if (active(op)) requireInput(op.buffer, uint64_t{hidden} * 2, "steering direction");

  constexpr metal::RowWidths widths{kSteeringSimd, kSteeringNarrow, kSteeringWide};
  const uint32_t groups = rows * streams;
  const metal::DispatchSize grid{groups, 1, 1}, block{steering_threads(groups), 1, 1};
  if (directions.size() == 1 || directions.size() > kSteeringDirections || hidden > kSteeringColumns) {
    for (const auto &op : directions) {
      if (!active(op)) continue;
      if (lane) {
        const SteeringLaneParams p{lane->index, rows, hidden, op.proj, op.add, streams, static_cast<uint32_t>(capacity)};
        graph.add(fp32 ? "steer_f32_lane_rows" : "steer_bf16_lane_rows",
                  {activations, op.buffer, lane->layout}, p, grid, block);
      } else {
        graph.add(fp32 ? "steer_f32_rows" : "steer_bf16_rows", {activations, op.buffer},
                  SteeringParams{rows, hidden, op.proj, op.add}, grid, block);
      }
      graph.rowWidths(widths);
    }
    return;
  }
  SteeringSequenceParams p{};
  p.hidden = hidden;
  p.rows = groups;
  if (lane) {
    p.lane = lane->index;
    p.capacity = static_cast<uint32_t>(capacity);
    p.streams = streams;
  }
  metal::BufferList buffers{std::move(activations)};
  for (const auto &op : directions) {
    if (!active(op)) continue;
    p.proj[p.count] = op.proj;
    p.add[p.count++] = op.add;
    buffers.push_back(op.buffer);
  }
  // Fixed Metal slots: unused read-only bindings alias the first direction.
  while (buffers.size() <= kSteeringDirections) buffers.push_back(buffers[1]);
  buffers.push_back(lane ? lane->layout : buffers[1]);
  graph.add(fp32 ? "steer_f32_sequence" : "steer_bf16_sequence", std::move(buffers), p, grid, block);
  graph.rowWidths(widths);
  graph.specialize({{STEERING_CONSTANT_WIDTH, hidden}});
}

namespace {
std::mutex gHiddenDumpMutex;
} // namespace

HiddenDump::HiddenDump() {
  if (const char *env = std::getenv("SPLASH_DUMP_HIDDEN_FILE"); env && *env)
    path_ = env;
  if (const char *env = std::getenv("SPLASH_DUMP_HIDDEN_LAYER"); env && *env) {
    char *end = nullptr;
    const long parsed = std::strtol(env, &end, 10);
    if (end && *end == '\0' && parsed >= -1 && parsed <= INT32_MAX)
      layer_ = static_cast<int32_t>(parsed);
  }
}

bool HiddenDump::enabled() noexcept {
  static const bool active = [] {
    const char *env = std::getenv("SPLASH_DUMP_HIDDEN_FILE");
    return env && *env;
  }();
  return active;
}

bool HiddenDump::shouldCaptureLayer(uint32_t layer, uint32_t totalLayers) noexcept {
  if (!enabled() || !totalLayers) return false;
  const int32_t target = instance().layer_;
  const uint32_t idx = target >= 0 ? static_cast<uint32_t>(target) : (totalLayers / 2u);
  return layer == idx;
}

HiddenDump &HiddenDump::instance() {
  static HiddenDump singleton;
  return singleton;
}

void HiddenDump::setBackend(metal::MetalBackend &backend) noexcept {
  std::lock_guard<std::mutex> lock(gHiddenDumpMutex);
  backend_ = &backend;
}

void HiddenDump::record(metal::CommandGraph &graph, metal::MetalBuffer activations,
                        uint32_t row, uint32_t hidden, bool fp32, uint32_t count) {
  if (path_.empty() || !hidden || !count) return;
  std::lock_guard<std::mutex> lock(gHiddenDumpMutex);
  if (!backend_) return;
  const uint64_t bytes = uint64_t{hidden} * uint64_t{count} * sizeof(float);
  if (!buffer_ || hidden_ != hidden || count_ != count) {
    buffer_ = backend_->allocateBuffer(bytes, metal::BufferStorage::Shared, "hidden dump row");
    hidden_ = hidden;
    count_ = count;
  }
  const RowRegion from{row, hidden, 0, fp32 ? FloatOutput::Float32 : FloatOutput::BFloat16};
  const RowRegion to{0, hidden, 0, FloatOutput::Float32};
  RowCopy::add(graph, std::move(activations), from, buffer_, to, count, hidden);
  pending_ = true;
}

void HiddenDump::flush() {
  if (!enabled()) return;
  std::lock_guard<std::mutex> lock(gHiddenDumpMutex);
  if (!pending_ || !buffer_ || !hidden_ || !count_ || path_.empty()) return;
  pending_ = false;
  std::ofstream out(path_, std::ios::binary | std::ios::app);
  if (!out) return;
  if (count_ == 1) {
    out.write(static_cast<const char *>(buffer_.contents()),
              static_cast<std::streamsize>(uint64_t{hidden_} * sizeof(float)));
    return;
  }
  const auto *src = static_cast<const float *>(buffer_.contents());
  std::vector<float> avg(hidden_, 0.0f);
  const float inv = 1.0f / static_cast<float>(count_);
  for (uint32_t s = 0; s < count_; ++s) {
    const float *row = src + size_t{s} * hidden_;
    for (uint32_t c = 0; c < hidden_; ++c) avg[c] += row[c];
  }
  for (uint32_t c = 0; c < hidden_; ++c) avg[c] *= inv;
  out.write(reinterpret_cast<const char *>(avg.data()),
            static_cast<std::streamsize>(uint64_t{hidden_} * sizeof(float)));
}

} // namespace splash::ops
