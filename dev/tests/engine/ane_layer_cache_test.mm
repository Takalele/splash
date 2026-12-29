#include "AneProgramFixture.hpp"
#include "TestBuffers.hpp"
#include "TestFiles.hpp"
#include "ane/LayerCache.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace splash;
using namespace std::chrono_literals;
namespace fs = std::filesystem;
using ane::LayerCache;
using ane::LayerSource;
using ane::Program;
using test::rejects;
using test::require;
const Program::Limits kLimits{120s, {}};

void digests(metal::MetalBackend &backend) {
  const auto buffer = test::sharedBuffer(backend, 64);
  auto *bytes = static_cast<uint8_t *>(buffer.contents());
  std::fill_n(bytes, 64, 42);
  const std::array views{backend.view(buffer, 0, 32), buffer.from(32)};
  const auto original = ane::layerDigest(views);
  require(original != ane::layerDigest(std::array{buffer}), "layer digest omitted tensor boundaries");
  ++bytes[63];
  require(original != ane::layerDigest(views) &&
              ane::layerDigest(views) != ane::layerDigest(std::array{views[1], views[0]}),
          "layer digest missed a byte or tensor order");
  const auto gpu = backend.allocateBuffer(64, metal::BufferStorage::Private, "private source");
  rejects([&] { (void)ane::layerDigest(std::array{buffer, gpu}); }, "shared", "private weights were silently skipped");
}

LayerSource addition(const test::AneSum &sum, float value) {
  const auto &surface = sum.output();
  const auto type = surface.bufferType(test::AneSum::kRows, test::AneSum::kWidth);
  const std::string tensor = "tensor<fp16, [1, 1, 64, 64]>";
  const std::vector<_Float16> weights(64 * 64, _Float16(value));
  return {"program(1.3)\n{\n    func cached_add<ios18>(" + type + " a) {\n        " + tensor +
              " at = tensor_buffer_to_tensor<ios17>(input = a);\n        " + tensor +
              " w = const()[name = string(\"w\"), val = " + tensor +
              "(BLOBFILE(path = string(\"@model_path/weights.bin\"), offset = uint64(" +
              std::to_string(ane::kConstantOffset) + ")))];\n        " + tensor +
              " s = add(x = at, y = w);\n        " + type +
              " y = tensor_to_tensor_buffer<ios17>(input = s, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), "
              "strides = tensor<int64, [4]>(" + surface.strides(64) + "));\n    } -> (y);\n}\n",
          ane::constantBlob(weights), {value, value * 2}};
}

void evaluate(const LayerCache &cache, test::AneSum &sum, float value) {
  auto program = cache.open(3, kLimits);
  const auto input = sum.oneInput().front().buffer;
  std::memset(input.contents(), 0, input.sizeBytes());
  std::memset(sum.output().buffer.contents(), 0, sum.output().buffer.sizeBytes());
  require(sum.evaluate(*program, sum.bind(*program, "cached_add"), 10s) == true &&
              std::ranges::all_of(sum.values(), [value](_Float16 actual) { return float(actual) == value; }),
          "cached program loaded stale weights");
  require(cache.scales(3) == std::vector<float>{value, value * 2}, "cached scales did not match the program");
}

void layers(metal::MetalBackend &backend, const fs::path &root) {
  test::AneSum sum(backend);
  const auto input = test::sharedBuffer(backend, sizeof(float));
  auto &value = *static_cast<float *>(input.contents());
  value = 2;
  int builds = 0;
  const auto prepare = [&](LayerCache &cache) {
    cache.prepare(3, ane::layerDigest(std::array{input}), kLimits, [&] {
      ++builds;
      return addition(sum, value);
    });
  };
  constexpr auto identity = "cached_add 64x64 fp16";
  {
    LayerCache cold(identity, root);
    prepare(cold);
    evaluate(cold, sum, value);
  }
  LayerCache cache(identity, root);
  prepare(cache);
  require(builds == 1, "reopening a kept layer repacked its weights");
  const auto directory = test::programDirectory(cache.directory());
  const auto sidecar = fs::path(directory.string() + ".scales");
  const auto mil = directory / "model.mil", weights = directory / "weights.bin";

  // Purge the service's key while preserving the original files and their timestamps.
  const auto saved = root / "saved";
  fs::rename(directory, saved);
  fs::copy(saved, directory, fs::copy_options::recursive);
  Program::discard({directory.filename().string()}, kLimits, cache.directory());
  fs::rename(saved, directory);
  evaluate(cache, sum, value);
  require(builds == 1, "service eviction repacked a kept layer");

  for (const auto &file : {mil, weights, sidecar}) {
    const auto original = test::readFile(file);
    const auto modified = fs::last_write_time(file);
    test::flipByte(file, original.size() - 1);
    fs::last_write_time(file, modified);
    const int before = builds;
    prepare(cache);
    require(builds == before + 1, "same-size damage was accepted: " + file.string());
    if (file != sidecar) require(test::readFile(file) == original, "corrupt program data was not replaced");
    evaluate(cache, sum, value);
  }
  fs::resize_file(sidecar, uint64_t{1} << 32);
  prepare(cache);
  require(fs::file_size(sidecar) < 1024, "oversize receipt was accepted");
  fs::remove(sidecar);
  fs::rename(weights, directory / "weights.bin.123.partial");
  prepare(cache);
  require(!fs::exists(directory / "weights.bin.123.partial"), "an interrupted write was left behind");
  evaluate(cache, sum, value);

  const auto outside = root / "outside";
  test::writeFile(outside, "untouched");
  const auto link = root / "alias";
  fs::create_directory_symlink(root, link);
  rejects([&] { LayerCache unsafe(identity, link / "."); }, "open ANE", "a linked cache root was followed");
  fs::remove(weights);
  fs::create_symlink(outside, weights);
  rejects([&] { (void)cache.open(3, kLimits); }, "unsafe", "a symlink installed after setup was followed");
  rejects([&] { prepare(cache); }, "unsafe", "a linked weights file was followed");
  fs::remove(weights);
  fs::remove(sidecar);
  fs::create_symlink(outside, sidecar);
  rejects([&] { prepare(cache); }, "open ANE", "a linked sidecar was followed");
  require(fs::file_size(outside) == 9, "cache damaged a symlink target");
  fs::remove(sidecar);
  prepare(cache);

  const int before = builds;
  value = 3;
  prepare(cache);
  evaluate(cache, sum, value);
  LayerCache changed("cached_add 32x128 fp16", root);
  prepare(changed);
  require(builds == before + 2, "source or dimension change reused a stale program");
  value = 2;
  prepare(cache);
  require(builds == before + 2, "another source evicted a valid layer");
  evaluate(cache, sum, value);
  for (const auto &item : fs::directory_iterator(cache.directory()))
    if (item.is_directory() && !item.is_symlink()) Program::discard({item.path().filename().string()}, kLimits, root);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: ane-layer-cache METALLIB");
    metal::MetalBackend backend(argv[1]);
    const test::TemporaryDirectory temporary("splash-ane-layer-cache");
    digests(backend);
    layers(backend, temporary.path());
    std::cout << "ane-layer-cache: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
