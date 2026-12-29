#include "model/ModelSizing.hpp"

#include "model/DraftCheckpoint.hpp"
#include "model/Edge0.hpp"
#include "model/Edge0Ple.hpp"
#include "model/Edge0MtpWeights.hpp"
#include "model/ExpertStore.hpp"
#include "model/Fv51File.hpp"
#include "model/GgufPreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/LoraAdapter.hpp"
#include "model/ModelFactory.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"

#include <span>
#include <vector>

namespace splash::model {
namespace {

// The prompt whose table rows an automatic row cache holds.
constexpr uint64_t kTableShareTokens = 128 * 1024;

uint64_t loadedBytes(std::span<const gguf::Image> images) {
  uint64_t bytes = 0;
  for (const gguf::Image &image : images)
    bytes += gguf::loadedBytes(image);
  return bytes;
}

// What a target's weights take with every part `streams` lets stream, and what each such part adds where it loads.
template <class Layout, class Plan>
StreamableWeights targetWeights(const Layout &layout, const Plan &plan, gguf::PlanOptions streams,
                                uint32_t layerImages) {
  streams.streamExperts = streams.streamExperts && layout.ffnKind == QwenFfnKind::SparseMoe && !layout.edge0Latent;
  StreamableWeights result{.tableName = layout.streamsTokenTable ? "token table" : "PLE table",
                           .tableLoads = layout.streamsTokenTable};
  std::vector<gguf::Image> streamed;
  try {
    streamed = plan(streams);
  } catch (const GgufError &error) {
    if (!streams.streamTable)
      throw;
    // A table that cannot stream loads with the weights; any other failure recurs in the plan without it.
    result.tableRefusal = error.what();
    streams.streamTable = false;
    streamed = plan(streams);
  }
  result.loadedBytes = loadedBytes(streamed);
  for (const gguf::Image &image : streamed)
    if (image.streamedRows) {
      result.tableBytes = layout.edge0Latent
                              ? image.streamedRows->rows * image.streamedRows->rowBytes
                              : loadedBytes(plan({.streamExperts = streams.streamExperts,
                                                  .weights = streams.weights,
                                                  .tokenWeights = streams.tokenWeights})) -
                                    result.loadedBytes;
      const SparseRowStoreOptions rows = streamedTableRows(layout);
      const uint32_t rowBytes = image.streamedRows->rowBytes;
      result.tableRowBytes = rowBytes;
      const uint64_t working = SparseRowStore::workingBytes(rowBytes, rows.prefetchRows, rows.stageRows);
      // The cache holds every row read ahead until its stage.
      result.tableMinimumBytes = working + SparseRowStore::cacheBytesFor(rows.prefetchRows, rowBytes);
      // A stage takes a prefill chunk's ids (SparseRowStoreOptions::stageRows), of which a text repeats most tokens.
      result.tableShareBytes =
          layout.streamsTokenTable
              ? result.tableMinimumBytes
              : working + SparseRowStore::cacheBytesFor(
                              kTableShareTokens / ExecutionLimits::prefillTokenBudget * rows.stageRows, rowBytes);
    }
  if (streams.streamExperts) {
    result.expertBytes =
        loadedBytes(plan({.streamTable = result.tableBytes != 0,
                          .weights = streams.weights,
                          .tokenWeights = streams.tokenWeights})) -
        result.loadedBytes + residentExpertSlotsBytes(layout.experts);
    StreamedBlocks blocks;
    blocks.blocks = gguf::streamedExperts(std::span(streamed).first(layerImages));
    result.expertMinimumBytes = ExpertStore::minimumBytes(blocks, layout.moeBlockShape());
    result.expertWholeStoreBytes = ExpertStore::wholeBytes(blocks, layout.moeBlockShape());
  }
  return result;
}

} // namespace

StreamableWeights streamableWeights(const std::filesystem::path &root, const ModelDescriptor &descriptor,
                                    gguf::PlanOptions streams) {
  StreamableWeights result = std::visit(
      [&](const auto &layout) {
        const std::filesystem::path directory = root / "target";
        if (descriptor.targetSource == TargetSource::Fv51) {
          const std::filesystem::path fv51Path = findTargetFv51(directory);
          StreamableWeights fv51;
          // The FV51 file holds quantized weights plus small BF16/FP32 norms,
          // gates, and taps unpacked on load (~71 MiB measured; 80 MiB budget).
          fv51.loadedBytes = std::filesystem::file_size(fv51Path) + (80ULL << 20);
          return fv51;
        }
        if (descriptor.targetSource == TargetSource::Gguf) {
          const OpenGguf target(findTargetGgufs(directory, layout.edge0Latent != 0));
          const GgufTargetPlan plan = ggufTargetPlan(layout);
          if (layout.edge0Latent && !streams.streamTable)
            throw WeightStoreError("Edge0 requires a streaming PLE cache (--ple-memory auto)");
          StreamableWeights weights = targetWeights(
              layout,
              [&](gguf::PlanOptions options) {
                auto images = plan.images(target.file(), readingValues(options));
                if (layout.edge0Latent) {
                  const OpenGguf ple({directory / "ple-fp8.gguf"});
                  images.push_back(edge0PleImage(ple.file(), layout.pleLayer, layout.pleHeadDimension));
                }
                return images;
              },
              streams, plan.layerImages);
          if (layout.edge0Latent)
            sizeEdge0Weights(weights, directory, layout.moeBlockShape(), layout.edge0Nvfp4, streams.streamExperts);
          return weights;
        }
        const SafetensorsCheckpoint checkpoint(directory, SourceContents::Files, &descriptor.oqh);
        const SafetensorsTargetPlan plan = safetensorsTargetPlan(layout, descriptor.integerSchemes);
        return targetWeights(
            layout,
            [&](gguf::PlanOptions options) { return plan.images(checkpoint, readingValues(options)).images; },
            streams, plan.layerImages);
      },
      descriptor.target);
  result.draftBytes = descriptor.draft.edge0Mtp ? edge0MtpWeightBytes(root / "draft")
                                              : draftImageBytes(root / "draft", descriptor.draft);
  result.loadedBytes += result.draftBytes;
  if (descriptor.loopAdapter)
    result.loadedBytes += qwen4LoopImageBytes(*descriptor.loopAdapter, std::get<Qwen4ExpLayout>(descriptor.target));
  if (descriptor.lora)
    result.loadedBytes += loraAdapterBytes(
        root / "lora", *descriptor.lora,
        std::visit([](const auto &layout) { return loraTargetShapes(layout); }, descriptor.target));
  if (const auto vision = planVisionLoader(root, descriptor)) result.loadedBytes += vision->image().bytes;
  return result;
}

} // namespace splash::model
