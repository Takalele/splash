#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "model/Edge0Cache.hpp"

#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <string>

namespace {
namespace fs = std::filesystem;
using splash::model::cacheEdge0Experts;
using splash::model::edge0ExpertPath;
using splash::test::readFile;
using splash::test::rejects;
using splash::test::require;
using splash::test::writeFile;

void check(const fs::path &directory) {
  const auto source = directory / "experts.bin", link = directory / "assembly", root = directory / "ssd";
  writeFile(source, "original");
  fs::create_symlink(source, link);
  require(edge0ExpertPath(link) == link, "a local assembly link was copied instead of used directly");

  // Exercise the network branch with ordinary temporary files, without needing a network mount.
  const auto stage = [&] { return cacheEdge0Experts(link, root); };
  auto other = std::async(std::launch::async, [&] { return cacheEdge0Experts(source, root); });
  const auto cached = stage();
  require(other.get() == cached && cached.parent_path().parent_path() == root &&
              !fs::equivalent(source, cached) && readFile(source) == readFile(cached),
          "concurrent assemblies did not share one independent local copy");
  const auto originalTime = fs::last_write_time(cached);
  require(stage() == cached && fs::last_write_time(cached) == originalTime,
          "unchanged experts were copied on the next launch");

  std::ifstream reader(cached);
  const auto before = fs::last_write_time(source);
  const auto replacement = directory / "new";
  writeFile(replacement, "replaced");
  fs::last_write_time(replacement, before);
  fs::rename(replacement, source);
  require(readFile(stage()) == readFile(source), "a same-size source replacement with preserved mtime was missed");
  require(std::string(std::istreambuf_iterator<char>(reader), {}) == "original",
          "refresh changed a running server's open file");

  const auto partial = cached.parent_path() / "experts.partial";
  fs::create_symlink(source, partial);
  writeFile(cached, "poisoned");
  require(readFile(stage()) == readFile(source) && fs::file_size(source) == 8 && !fs::is_symlink(partial),
          "damaged cached data or an abandoned partial link was trusted");
  fs::resize_file(cached.parent_path() / "receipt", 0);
  fs::resize_file(cached, 3);
  require(readFile(stage()) == readFile(source), "a truncated publication was served");

  fs::remove(cached);
  fs::create_symlink(source, cached);
  rejects([&] { (void)stage(); }, "unsafe Edge0 cache file", "an expert cache link escaped the local SSD");
  fs::remove(cached);
  const auto receipt = cached.parent_path() / "receipt";
  fs::remove(receipt);
  fs::create_symlink(source, receipt);
  rejects([&] { (void)stage(); }, "receipt", "a receipt symlink was followed");
  require(fs::file_size(source) == 8, "the cache overwrote a symlink target");
  fs::remove(receipt);
  const auto unsafe = directory / "unsafe";
  fs::create_directory_symlink(root, unsafe);
  for (const auto &alias : {unsafe, unsafe / "", unsafe / "."})
    rejects([&] { (void)cacheEdge0Experts(source, alias); }, "open Edge0", "a symlink cache root was followed");
  rejects([&] { (void)cacheEdge0Experts(source, "relative"); }, "absolute", "a launch-relative cache was used");
  fs::remove(source);
  rejects([&] { (void)stage(); }, "canonical", "the cache concealed a missing source");
}
} // namespace

int main() {
  try {
    const splash::test::TemporaryDirectory directory("splash-edge0-cache");
    check(directory.path());
    std::cout << "edge0-cache: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
