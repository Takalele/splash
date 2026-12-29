#include "model/Edge0Cache.hpp"

#include "StderrLine.hpp"
#include "model/WeightStore.hpp"

#include <CommonCrypto/CommonDigest.h>
#include <copyfile.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mount.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <system_error>

namespace splash::model {
namespace {

namespace fs = std::filesystem;
constexpr char kExperts[] = "experts.bin";
constexpr char kPartial[] = "experts.partial";

[[noreturn]] void fail(const char *operation, const fs::path &path) {
  throw fs::filesystem_error(operation, path, std::error_code(errno, std::generic_category()));
}

struct Descriptor final {
  int fd;
  explicit Descriptor(int fd, const fs::path &path) : fd(fd) {
    if (fd < 0) fail("open Edge0 experts or cache", path);
  }
  ~Descriptor() { ::close(fd); }
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
};

struct stat status(int fd, const fs::path &path) {
  struct stat result {};
  if (::fstat(fd, &result)) fail("stat Edge0 experts or cache", path);
  return result;
}

bool local(const fs::path &path) {
  struct statfs volume {};
  if (::statfs(path.c_str(), &volume)) fail("locate Edge0 volume", path);
  return volume.f_flags & MNT_LOCAL;
}

fs::path cacheRoot() {
  if (const char *root = std::getenv("SPLASH_EDGE0_CACHE"); root && *root) return root;
  const char *home = std::getenv("HOME");
  if (!home || !*home) throw WeightStoreError("set SPLASH_EDGE0_CACHE to a local SSD directory (no HOME)");
  return fs::path(home) / "Library/Caches/Splash/Edge0";
}

bool owned(const struct stat &s) {
  return s.st_uid == ::geteuid() && !(s.st_mode & (S_IWGRP | S_IWOTH));
}

void checkDirectory(int fd, const fs::path &path) {
  struct statfs volume {};
  if (::fstatfs(fd, &volume)) fail("locate Edge0 cache volume", path);
  if (!(volume.f_flags & MNT_LOCAL) || !owned(status(fd, path)))
    throw WeightStoreError("Edge0 cache must be local, owned by you and not writable by others: " + path.string());
}

std::string cacheKey(const fs::path &source) {
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256(source.c_str(), static_cast<CC_LONG>(source.native().size()), digest);
  return digestHex(digest);
}

// A replacement, rewrite (even with mtime restored), or truncated receipt
// invalidates the copy without re-reading tens of GB. The receipt is written only after publishing the data.
using Stamp = std::array<int64_t, 7>;
using Receipt = std::array<Stamp, 2>;

Stamp stamp(const struct stat &s) {
  return {s.st_dev, int64_t(s.st_ino), s.st_size, s.st_mtimespec.tv_sec, s.st_mtimespec.tv_nsec,
          s.st_ctimespec.tv_sec, s.st_ctimespec.tv_nsec};
}

bool cached(int directory, int receipt, const Stamp &source, const fs::path &path) {
  struct stat file {};
  if (::fstatat(directory, kExperts, &file, AT_SYMLINK_NOFOLLOW)) {
    if (errno == ENOENT) return false;
    fail("stat cached Edge0 experts", path);
  }
  if (!S_ISREG(file.st_mode) || file.st_nlink != 1 || !owned(file))
    throw WeightStoreError("unsafe Edge0 cache file: " + path.string());
  Receipt recorded{};
  const ssize_t count = ::pread(receipt, &recorded, sizeof(recorded), 0);
  if (count < 0) fail("read Edge0 cache receipt", path);
  return count == sizeof(recorded) && recorded == Receipt{source, stamp(file)};
}

void unchanged(const fs::path &path, const Stamp &source) {
  struct stat current {};
  if (::stat(path.c_str(), &current)) fail("stat Edge0 source", path);
  if (stamp(current) != source) throw WeightStoreError("Edge0 source changed while staging: " + path.string());
}

} // namespace

fs::path cacheEdge0Experts(const fs::path &path, const fs::path &configured) {
  if (!configured.is_absolute()) throw WeightStoreError("SPLASH_EDGE0_CACHE must be an absolute local path");
  // O_NOFOLLOW checks only the last component: a trailing slash or /. would follow a linked root.
  fs::path root = configured;
  while (root.has_relative_path() && (!root.has_filename() || root.filename() == ".")) root = root.parent_path();
  fs::path existing = root;
  while (!fs::exists(existing)) existing = existing.parent_path();
  if (!local(existing)) throw WeightStoreError("SPLASH_EDGE0_CACHE must be on a local volume: " + root.string());
  fs::create_directories(root.parent_path());
  if (::mkdir(root.c_str(), 0700) && errno != EEXIST) fail("create Edge0 cache root", root);
  constexpr int directoryFlags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
  const Descriptor parent(::open(root.c_str(), directoryFlags), root);
  checkDirectory(parent.fd, root);

  const auto source = fs::canonical(path);
  const auto key = cacheKey(source);
  const auto folder = root / key, destination = folder / kExperts;
  if (::mkdirat(parent.fd, key.c_str(), 0700) && errno != EEXIST) fail("create Edge0 cache entry", folder);
  const Descriptor directory(::openat(parent.fd, key.c_str(), directoryFlags), folder);
  checkDirectory(directory.fd, folder);
  while (::flock(directory.fd, LOCK_EX)) {
    if (errno != EINTR) fail("lock Edge0 cache", folder);
  }
  const Descriptor receipt(::openat(directory.fd, "receipt", O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK,
                                    0600), folder / "receipt");
  const auto info = status(receipt.fd, folder);
  if (!S_ISREG(info.st_mode) || info.st_nlink != 1 || !owned(info))
    throw WeightStoreError("unsafe Edge0 cache receipt: " + folder.string());

  const Descriptor input(::open(source.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK), source);
  const auto file = status(input.fd, source);
  if (!S_ISREG(file.st_mode)) throw WeightStoreError("not a regular Edge0 expert file: " + source.string());
  const auto original = stamp(file);
  if (cached(directory.fd, receipt.fd, original, destination)) {
    unchanged(path, original);
    return destination;
  }

  // A killed writer can leave a partial file. Never follow it or truncate a previous reader's open file.
  if (::unlinkat(directory.fd, kPartial, 0) && errno != ENOENT) fail("remove partial Edge0 copy", folder);
  const Descriptor output(::openat(directory.fd, kPartial, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600),
                          folder / kPartial);
  try {
    logLine("Edge0: copying ", file.st_size, " bytes of streamed experts from ", source.string(), " to ",
            destination.string());
    if (::fcopyfile(input.fd, output.fd, nullptr, COPYFILE_DATA | COPYFILE_NOCACHE) || ::fsync(output.fd))
      fail("copy Edge0 experts to local SSD", destination);
    if (status(output.fd, destination).st_size != file.st_size)
      throw WeightStoreError("incomplete Edge0 expert copy: " + destination.string());
    unchanged(path, original);
    if (::renameat(directory.fd, kPartial, directory.fd, kExperts)) fail("publish Edge0 experts", destination);
  } catch (...) {
    ::unlinkat(directory.fd, kPartial, 0);
    throw;
  }
  const Receipt written{original, stamp(status(output.fd, destination))};
  const ssize_t count = ::pwrite(receipt.fd, &written, sizeof(written), 0);
  if (count < 0) fail("write Edge0 cache receipt", destination);
  if (count != sizeof(written)) throw WeightStoreError("incomplete Edge0 cache receipt: " + destination.string());
  if (::fsync(receipt.fd)) fail("sync Edge0 cache receipt", destination);
  return destination;
}

fs::path edge0ExpertPath(const fs::path &path) {
  return local(path) ? path : cacheEdge0Experts(path, cacheRoot());
}

} // namespace splash::model
