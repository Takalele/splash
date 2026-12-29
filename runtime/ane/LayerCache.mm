#include "ane/LayerCache.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>

namespace splash::ane {
namespace {

namespace fs = std::filesystem;
// Bump for changes to the MIL generator, packing, or receipt layout.
constexpr std::string_view kVersion = "edge0-fixed-layers-1";
constexpr size_t kDigestBytes = 2 * CC_SHA256_DIGEST_LENGTH;
constexpr size_t kMostScales = 1 << 20;
constexpr int kDirectory = O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW;

class Hash final {
public:
  Hash() { CC_SHA256_Init(&context_); }
  void number(uint64_t value) { CC_SHA256_Update(&context_, &value, sizeof(value)); }
  void bytes(const void *data, size_t size) {
    number(size);
    const auto *p = static_cast<const uint8_t *>(data);
    while (size) {
      const auto count = static_cast<CC_LONG>(std::min<size_t>(size, 1 << 30));
      CC_SHA256_Update(&context_, p, count);
      p += count;
      size -= count;
    }
  }
  void text(std::string_view value) { bytes(value.data(), value.size()); }
  std::string hex() {
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &context_);
    constexpr char digits[] = "0123456789abcdef";
    std::string result;
    result.reserve(kDigestBytes);
    for (unsigned char byte : digest) {
      result.push_back(digits[byte >> 4]);
      result.push_back(digits[byte & 15]);
    }
    return result;
  }

private:
  CC_SHA256_CTX context_;
};

[[noreturn]] void fail(const char *what) { throw std::system_error(errno, std::generic_category(), what); }

struct Descriptor final {
  int fd;
  explicit Descriptor(int fd) : fd(fd) {
    if (fd < 0) fail("open ANE layer cache");
  }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  ~Descriptor() { ::close(fd); }
};

struct stat status(int fd) {
  struct stat result {};
  if (::fstat(fd, &result)) fail("stat ANE layer cache");
  return result;
}

void local(int fd) {
  struct statfs volume {};
  if (::fstatfs(fd, &volume)) fail("locate ANE layer cache");
  if (!(volume.f_flags & MNT_LOCAL)) throw std::runtime_error("ANE layer cache must be local");
}

void checkDirectory(int fd, bool root) {
  local(fd);
  const auto s = status(fd);
  // Program also uses the root and may already have created it with the user's umask.
  if (s.st_uid != ::geteuid() || (s.st_mode & (root ? 0022 : 0077)))
    throw std::runtime_error("unsafe ANE layer cache directory");
}

void checkFile(const struct stat &s) {
  if (!S_ISREG(s.st_mode) || s.st_nlink != 1 || s.st_uid != ::geteuid() || (s.st_mode & 0077))
    throw std::runtime_error("unsafe ANE layer cache file");
}

fs::path cachePath(const fs::path &path) {
  if (path.empty() || path.native().find('\0') != std::string::npos) throw std::invalid_argument("invalid ANE cache path");
  fs::path result = fs::absolute(path);
  // macOS names its temporary and per-user cache directories under these two system aliases.
  if (result.native().starts_with("/var/") || result.native().starts_with("/tmp/"))
    result = "/private" / result.relative_path();
  Descriptor directory(::open("/", kDirectory));
  for (const auto &part : result.relative_path()) {
    if (part.empty() || part == ".") continue;
    if (part == "..") throw std::invalid_argument("invalid ANE cache path");
    int child = ::openat(directory.fd, part.c_str(), kDirectory);
    if (child < 0 && errno == ENOENT) {
      local(directory.fd);
      if (::mkdirat(directory.fd, part.c_str(), 0700) && errno != EEXIST) fail("create ANE layer cache");
      child = ::openat(directory.fd, part.c_str(), kDirectory);
    }
    if (child < 0) fail("open ANE layer cache");
    ::close(std::exchange(directory.fd, child));
  }
  checkDirectory(directory.fd, true);
  return result;
}

// A replacement, truncation or in-place write (even with mtime restored) changes the receipt. As for Edge0's
// expert copy, this avoids reading gigabytes of immutable cache files on every launch.
std::string programStamp(int root, const std::string &key) {
  const int raw = ::openat(root, key.c_str(), kDirectory);
  if (raw < 0 && errno == ENOENT) return {};
  const Descriptor directory(raw);
  checkDirectory(directory.fd, false);
  Hash hash;
  hash.text(key);
  bool complete = true;
  for (const char *name : {"model.mil", "weights.bin"}) {
    struct stat s {};
    if (::fstatat(directory.fd, name, &s, AT_SYMLINK_NOFOLLOW)) {
      if (errno != ENOENT) fail("stat ANE layer cache file");
      complete = false;
      continue;
    }
    checkFile(s);
    hash.number(s.st_dev);
    hash.number(s.st_ino);
    hash.number(s.st_size);
    hash.number(s.st_mtimespec.tv_sec);
    hash.number(s.st_mtimespec.tv_nsec);
    hash.number(s.st_ctimespec.tv_sec);
    hash.number(s.st_ctimespec.tv_nsec);
  }
  return complete ? hash.hex() : std::string();
}

// The sidecar doubles as the per-key lock. It is never renamed: competing preparers serialize on the same inode.
void lock(int fd, const Program::Limits &limits) {
  const auto deadline = AwakeClock::now() + limits.limit;
  while (::flock(fd, LOCK_EX | LOCK_NB)) {
    if (errno != EINTR && errno != EWOULDBLOCK) fail("lock ANE layer cache");
    if (limits.interrupted && limits.interrupted()) throw Interrupted("interrupted waiting for ANE layer cache");
    if (AwakeClock::now() >= deadline) throw std::runtime_error("timed out waiting for ANE layer cache");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

std::string receipt(std::string_view stamp, std::span<const float> scales) {
  Hash hash;
  hash.text(stamp);
  hash.bytes(scales.data(), scales.size_bytes());
  return hash.hex();
}

bool readScales(int fd, off_t size, std::string_view stamp, std::vector<float> &scales) {
  constexpr off_t header = kDigestBytes;
  if (stamp.empty() || size < header || (size - header) % sizeof(float) ||
      (size - header) / sizeof(float) > kMostScales) return false;
  std::array<char, kDigestBytes> digest;
  if (::pread(fd, digest.data(), digest.size(), 0) != header) return false;
  scales.resize((size - header) / sizeof(float));
  if (!scales.empty() && ::pread(fd, scales.data(), size - header, header) != size - header) return false;
  return std::string_view(digest.data(), digest.size()) == receipt(stamp, scales);
}

void publish(int fd, std::string_view stamp, std::span<const float> scales) {
  // The checksum commits the two fsynced Program files and all scales, last. A torn write is a cache miss.
  const std::string digest = receipt(stamp, scales);
  const auto bytes = static_cast<ssize_t>(scales.size_bytes());
  if (::ftruncate(fd, 0) || (bytes && ::pwrite(fd, scales.data(), bytes, kDigestBytes) != bytes) ||
      ::pwrite(fd, digest.data(), digest.size(), 0) != static_cast<ssize_t>(digest.size()) || ::fsync(fd))
    throw std::runtime_error("unable to publish ANE layer scales");
}

} // namespace

std::string layerDigest(std::span<const metal::MetalBuffer> inputs) {
  Hash hash;
  for (const auto &input : inputs) {
    const void *data = input.contents();
    if (!data) throw std::invalid_argument("ANE layer digest requires shared buffers");
    hash.bytes(data, input.sizeBytes());
  }
  return hash.hex();
}

LayerCache::LayerCache(std::string_view identity, fs::path cache) : directory_(cachePath(cache)) {
  Hash hash;
  hash.text(kVersion);
  hash.text(identity);
  for (const char *name : {"hw.machine", "hw.model", "kern.osversion"}) {
    std::array<char, 128> value;
    size_t size = value.size();
    if (::sysctlbyname(name, value.data(), &size, nullptr, 0)) fail(name);
    hash.bytes(value.data(), size);
  }
  identity_ = hash.hex();
}

void LayerCache::prepare(uint32_t layer, std::string_view digest, Program::Limits limits,
                         const std::function<LayerSource()> &build) {
  if (digest.empty()) throw std::invalid_argument("missing ANE layer source digest");
  entries_.erase(layer);
  Hash hash;
  hash.text(identity_);
  hash.number(layer);
  hash.text(digest);
  Entry entry{{"edge0-" + hash.hex()}, {}, {}};
  const auto &key = entry.kept.key;
  const Descriptor root(::open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW_ANY | O_CLOEXEC));
  checkDirectory(root.fd, true);
  const Descriptor file(::openat(root.fd, (key + ".scales").c_str(),
                                 O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600));
  lock(file.fd, limits);
  const auto info = status(file.fd);
  checkFile(info);
  entry.stamp = programStamp(root.fd, key);
  if (readScales(file.fd, info.st_size, entry.stamp, entry.scales)) {
    Program program(entry.kept, limits, directory_);
    program.compile(limits);
  } else {
    LayerSource source = build();
    if (source.scales.size() > kMostScales) throw std::invalid_argument("too many ANE layer scales");
    // Keep room for macOS, the compiler's copy and scratch while publishing large layer files.
    const uint64_t available = fs::space(directory_).available;
    if (available < (uint64_t{10} << 30) + 4 * source.weights.size())
      throw std::runtime_error("insufficient free disk space for another prepared ANE layer");
    // Discard also removes abandoned Program writes, and avoids reading a damaged blob back for comparison.
    Program::discard(entry.kept, limits, directory_);
    Program program(source.mil, source.weights, entry.kept, limits, directory_);
    program.unload(limits);
    entry.stamp = programStamp(root.fd, key);
    if (entry.stamp.empty()) throw std::runtime_error("ANE layer files disappeared during preparation");
    publish(file.fd, entry.stamp, source.scales);
    entry.scales = std::move(source.scales);
  }
  entries_.emplace(layer, std::move(entry));
}

std::unique_ptr<Program> LayerCache::open(uint32_t layer, Program::Limits limits) const {
  const Entry &entry = entries_.at(layer);
  const Descriptor root(::open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW_ANY | O_CLOEXEC));
  checkDirectory(root.fd, true);
  if (programStamp(root.fd, entry.kept.key) != entry.stamp) throw std::runtime_error("ANE layer files changed");
  auto program = std::make_unique<Program>(entry.kept, limits, directory_);
  program->load(std::move(limits), true);
  return program;
}

std::vector<float> LayerCache::scales(uint32_t layer) const { return entries_.at(layer).scales; }

} // namespace splash::ane
