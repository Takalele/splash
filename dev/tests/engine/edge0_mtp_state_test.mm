#include "TestBuffers.hpp"
#include "ops/Edge0MtpState.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>

namespace {

using namespace splash;
using metal::CommandGraph;
using metal::MetalBackend;
using metal::MetalBuffer;
using State = ops::Edge0MtpState;
using test::require;
using test::sharedBuffer;
constexpr uint32_t width = SPLASH_EDGE0_MTP_RESIDUAL;
constexpr uint32_t window = SPLASH_EDGE0_MTP_WINDOW;
constexpr uint32_t kv = SPLASH_EDGE0_MTP_KV;

template <class T> T *data(const MetalBuffer &buffer) { return static_cast<T *>(buffer.contents()); }

void checkWindow(MetalBackend &backend) {
  const auto alloc = [&](uint64_t bytes) { return sharedBuffer(backend, bytes); };
  const auto live = alloc(State::windowBytes), checkpoint = alloc(State::windowBytes), rebuilt = alloc(State::windowBytes);
  const auto keys = alloc(State::ringBytes), values = alloc(State::ringBytes);
  const auto ids = alloc(6 * sizeof(uint32_t)), captured = alloc(6 * State::residualBytes);
  const auto tokens = alloc(4 * sizeof(uint32_t)), shifted = alloc(4 * State::residualBytes);
  std::iota(data<uint32_t>(ids), data<uint32_t>(ids) + 6, 40u);
  std::iota(data<uint16_t>(captured), data<uint16_t>(captured) + 6 * width, 110u);
  for (uint32_t slot = 0; slot < window; ++slot) {
    std::fill_n(data<uint16_t>(keys) + slot * kv, kv, slot + 101);
    std::fill_n(data<uint16_t>(values) + slot * kv, kv, slot + 4001);
  }
  const auto sameRow = [&](const MetalBuffer &buffer, uint32_t row, uint32_t source) {
    return std::memcmp(data<uint16_t>(buffer) + row * width, data<uint16_t>(captured) + source * width,
                       State::residualBytes) == 0;
  };
  const auto pair = [&](const MetalBuffer &state, uint32_t slot, bool staged) {
    const auto matches = [&](const MetalBuffer &ring, uint16_t expected) {
      const auto *start = data<uint16_t>(ring) + slot * kv;
      return std::all_of(start, start + kv, [&](uint16_t value) { return value == expected; });
    };
    return matches(State::keys(state), staged ? slot + 101 : 0) && matches(State::values(state), staged ? slot + 4001 : 0);
  };
  // The token view and compact capture do not share an offset. At position zero we retain R[0] but no KV.
  ops::Edge0MtpRows prompt{ids.from(sizeof(uint32_t)), captured, {}, {}, 2, 4};
  CommandGraph prefill;
  State::addGather(prefill, live, prompt, tokens, shifted);
  State::addCommit(prefill, checkpoint, prompt, {}, {}, 1);
  State::addCommit(prefill, live, prompt, keys, values);
  static_cast<void>(backend.submitCommandAsync(prefill.dispatches()).wait());
  for (uint32_t i = 0; i < 3; ++i) {
    require(data<uint32_t>(tokens)[i] == 42 + i && sameRow(shifted, i, 2 + i), "shifted prefill pair");
    require(pair(live, i, true), "prefill KV cell");
  }
  require(sameRow(State::residual(checkpoint), 0, 2) && sameRow(State::residual(live), 0, 5), "prefill cut residual");

  // A tail-only prefill must not reuse stale cells or the predecessor of an unrelated prompt.
  prompt.position = 3;
  prompt.reset = true;
  CommandGraph reset;
  State::addGather(reset, live, prompt, tokens, shifted);
  State::addCommit(reset, live, prompt, keys, values);
  static_cast<void>(backend.submitCommandAsync(reset.dispatches()).wait());
  require(std::all_of(data<uint16_t>(shifted), data<uint16_t>(shifted) + width, [](uint16_t x) { return x == 0; }),
          "tail-only prefill read stale residual");
  require(pair(live, 0, false) && pair(live, 1, false) && pair(live, 2, true), "tail-only prefill read stale KV");

  // Lane 1 keeps packed rows 2, 4, 5. The first pair finishes the ring and the next two wrap.
  std::memset(live.contents(), 0, 2 * State::ringBytes);
  const auto mask = alloc(2 * sizeof(uint32_t)), layout = alloc(2 * sizeof(ops::LaneRows));
  data<uint32_t>(mask)[1] = 0b1101;
  data<ops::LaneRows>(layout)[1] = {2, 4};
  const ops::Edge0MtpRows decode{ids, captured, mask, layout, 0, 4, window, 1};
  CommandGraph commit;
  State::addGather(commit, live, decode, tokens, shifted);
  State::addCopy(commit, live, checkpoint, window);
  State::addCommit(commit, checkpoint, decode, keys, values, 2);
  State::addCommit(commit, live, decode, keys, values);
  State::addCopy(commit, checkpoint, rebuilt, window + 2);
  static_cast<void>(backend.submitCommandAsync(commit.dispatches()).wait());
  const std::array<uint32_t, 3> wanted{42, 44, 45};
  require(std::ranges::equal(wanted, std::span(data<uint32_t>(tokens), wanted.size())), "decode read rejected token");
  require(sameRow(shifted, 0, 5) && sameRow(shifted, 1, 2) && sameRow(shifted, 2, 4), "retained predecessor rows");
  require(pair(live, window - 1, true) && pair(live, 0, true) && pair(live, 1, true) && pair(live, 2, false),
          "commit wrote a rejected cell or failed to wrap");
  require(pair(checkpoint, window - 1, true) && pair(checkpoint, 0, true) && pair(checkpoint, 1, false),
          "checkpoint retained KV beyond cut");
  require(sameRow(State::residual(checkpoint), 0, 4) && sameRow(State::residual(live), 0, 5), "decode cut residual");
  require(std::memcmp(checkpoint.contents(), rebuilt.contents(), State::windowBytes) == 0, "checkpoint restore");
}

void checkSelection(MetalBackend &backend) {
  constexpr uint32_t n = 17000, stride = n + 2, rows = 2 * SPLASH_TARGET_VERIFY_ROWS;
  const auto alloc = [&](uint64_t bytes) { return sharedBuffer(backend, bytes); };
  const auto ids = alloc(n * sizeof(uint32_t)), logits = alloc(4 * stride * sizeof(float));
  for (uint32_t i = 0; i < n; ++i) data<uint32_t>(ids)[i] = n - i;
  ops::DraftSelectorBuffers b;
  b.partialIds = alloc(SPLASH_EDGE0_MTP_SHARDS * sizeof(uint32_t));
  b.partialValues = alloc(SPLASH_EDGE0_MTP_SHARDS * 2 * sizeof(float));
  b.treeTokens = alloc(rows * sizeof(uint32_t));
  b.trees = alloc(rows * sizeof(ops::TreeRow));
  b.treeScores = alloc(rows * 2 * sizeof(float));
  b.treeSizes = alloc(2 * sizeof(uint32_t));
  b.treeCaps = alloc(rows * sizeof(float));
  b.inputTokens = alloc(6 * sizeof(uint32_t));
  b.treeRows = alloc(6 * sizeof(ops::TreeRow));
  b.laneRows = alloc(2 * sizeof(ops::LaneRows));
  CommandGraph graph;
  State::addSelect(graph, b, 0, 9, 0, 0, {}, {}, 0, {});
  const std::array<uint32_t, 4> picks{3, 15000, 57, 91};
  for (uint32_t i = 0; i < picks.size(); ++i) {
    const auto row = backend.view(logits, i * stride * sizeof(float), stride * sizeof(float));
    auto *s = data<float>(row);
    std::fill_n(s, stride, -INFINITY);
    s[0] = 50; // Not in the draft vocabulary.
    s[picks[i]] = 0;
    if (!i) {
      s[16700] = 0; // Earlier in the subset, but the smaller full vocabulary ID wins ties.
      s[830] = std::log(0.5F);
    }
    State::addSelect(graph, b, 1, 11, 4, i, row, ids, n, {57});
  }
  ops::DraftSelector::addVerifyRows(graph, b, {2, 6, 5});
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *lanes = data<ops::LaneRows>(b.laneRows);
  require(lanes[0].rows == 1 && lanes[1].first == 1 && lanes[1].rows == 3, "chain not cut before stop");
  const std::array<uint32_t, 4> expected{9, 11, 3, 15000};
  require(std::ranges::equal(expected, std::span(data<uint32_t>(b.inputTokens), expected.size())), "packed proposals");
  for (uint32_t i = 0; i < 3; ++i) {
    const auto &r = data<ops::TreeRow>(b.treeRows)[i + 1];
    require(r.parent == (i ? i - 1 : SPLASH_TREE_ROOT) && r.depth == i && r.ancestors == (2u << i) - 1u,
            "packed path ancestors");
  }
  const auto *scores = data<float>(b.treeScores) + 2 * (SPLASH_TARGET_VERIFY_ROWS + 1);
  require(std::abs(scores[0] - 0.4F) < 1e-5F && std::abs(scores[3] - 0.4F) < 1e-5F,
          "draft probability or cumulative estimate");
  require(data<uint32_t>(b.treeTokens)[SPLASH_TARGET_VERIFY_ROWS + 3] == 57, "missing stop input for next step");
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: edge0-mtp-state METALLIB");
    MetalBackend backend(argv[1]);
    checkWindow(backend);
    checkSelection(backend);
    std::cout << "edge0-mtp-state: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
