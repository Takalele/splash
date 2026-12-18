#include "engine/DiskSpace.hpp"

#include "StderrLine.hpp"

#include <fcntl.h>
#include <sys/mount.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace splash::engine {
namespace {

constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kFloorBytes = 10 * kGiB;

// The volume fstatfs describes.
DiskVolume volumeFrom(const struct statfs &status) {
  const uint64_t block = status.f_bsize;
  return {status.f_mntonname, uint64_t{status.f_bavail} * block,
          uint64_t{status.f_blocks} * block, (status.f_flags & MNT_LOCAL) != 0};
}

} // namespace

std::optional<DiskVolume> volumeOf(const std::filesystem::path &path) {
  std::filesystem::path directory = path;
  for (;;) {
    const int descriptor = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (descriptor >= 0) {
      struct statfs status {};
      const bool measured = ::fstatfs(descriptor, &status) == 0;
      ::close(descriptor);
      return measured ? std::optional(volumeFrom(status)) : std::nullopt;
    }
    if (!directory.has_relative_path())
      return std::nullopt;
    directory = directory.parent_path();
  }
}

uint64_t diskFloorBytes(uint64_t volumeBytes) noexcept {
  return std::min(kFloorBytes, volumeBytes / 20);
}

uint64_t diskRoomBytes(uint64_t availableBytes, uint64_t heldBytes, uint64_t floorBytes) noexcept {
  const uint64_t room = availableBytes + heldBytes;
  return room > floorBytes ? room - floorBytes : 0;
}

uint64_t diskLimitBytes(uint64_t quotaBytes, uint64_t availableBytes, uint64_t heldBytes,
                        uint64_t floorBytes) noexcept {
  return std::min(quotaBytes, diskRoomBytes(availableBytes, heldBytes, floorBytes) / 4);
}

uint64_t diskActiveLimitBytes(uint64_t quotaBytes, uint64_t availableBytes, uint64_t heldBytes,
                              uint64_t floorBytes) noexcept {
  return std::min(quotaBytes, diskRoomBytes(availableBytes, heldBytes, floorBytes));
}

uint64_t volumeActiveLimitBytes(uint64_t quotaBytes, const std::optional<DiskVolume> &volume,
                                uint64_t heldBytes) noexcept {
  if (!volume || !volume->local)
    return quotaBytes;
  return diskActiveLimitBytes(quotaBytes, volume->availableBytes, heldBytes, diskFloorBytes(volume->sizeBytes));
}

std::optional<std::string> automaticDiskRefusal(const std::optional<DiskVolume> &volume,
                                                uint64_t heldBytes, uint64_t minimumBytes) {
  if (!volume)
    return "its volume cannot be measured";
  if (!volume->local)
    return volume->mountPoint + " is not a local volume";
  const uint64_t floor = diskFloorBytes(volume->sizeBytes);
  if (diskLimitBytes(kAutomaticCacheDiskBytes, volume->availableBytes, heldBytes, floor) <
      minimumBytes)
    return gibibytes(volume->availableBytes) + " available on " + volume->mountPoint +
           " is too little beyond the " + gibibytes(floor) + " it keeps free";
  return std::nullopt;
}

std::string gibibytes(uint64_t bytes) {
  char text[32];
  std::snprintf(text, sizeof(text), "%.1f GiB", static_cast<double>(bytes) / kGiB);
  return text;
}

DiskSpace::DiskSpace(std::shared_ptr<model::DiskBudget> budget, bool automatic,
                     std::vector<std::shared_ptr<model::SlotFile>> files,
                     std::function<std::optional<DiskVolume>()> readVolume,
                     std::vector<CacheDirectory::Idle> others,
                     SharePolicy share)
    : budget_(std::move(budget)), automatic_(automatic), files_(std::move(files)),
      readVolume_(std::move(readVolume)),
      others_(std::make_move_iterator(others.begin()), std::make_move_iterator(others.end())),
      share_(std::move(share)) {
  if (!budget_ || files_.empty() || !readVolume_)
    throw std::invalid_argument("a disk tier's space needs its budget, a file and its volume's reader");
  share_.expectedModels = std::max<uint32_t>(1, share_.expectedModels);
  if (!share_.now)
    share_.now = std::chrono::system_clock::now;
  measure();
}

void DiskSpace::measure() {
  const bool full = budget_->takeFullReport();
  volume_ = readVolume_();
  uint64_t own = 0;
  for (const std::shared_ptr<model::SlotFile> &file : files_)
    own += file->allocatedBytes();
  // Another cache someone removed meanwhile, its owner or the user, holds
  // nothing any more: counted, it would keep the limit low by its bytes.
  std::erase_if(others_, [](const CacheDirectory::Idle &cache) {
    std::error_code error;
    return !std::filesystem::exists(cache.path, error) && !error;
  });
  othersBytes_ = 0;
  for (const CacheDirectory::Idle &cache : others_)
    othersBytes_ += cache.bytes;
  heldBytes_ = own + othersBytes_;
  if (volume_)
    budget_->setVolumeAvailableBytes(volume_->availableBytes);
  const uint64_t floor = volume_ ? diskFloorBytes(volume_->sizeBytes) : 0;
  // A write found the volume full while it shows room above the floor, or on
  // a volume the tier does not follow. The first such write may have met a
  // volume that filled and freed again before this measure; from the second
  // on, each met a limit the measure cannot see.
  if (full && (!followed() || volume_->availableBytes > floor) &&
      std::exchange(fullWithRoom_, true) && budget_->usedBytes() < heldCapBytes_) {
    const bool first = heldCapBytes_ == kNoCap;
    heldCapBytes_ = budget_->usedBytes();
    const std::string seen =
        !volume_          ? "its volume full, which cannot be measured"
        : !volume_->local ? volume_->mountPoint + " full, a volume whose free space it does not follow"
                          : volume_->mountPoint + " full while it shows " +
                                gibibytes(volume_->availableBytes) + " available";
    if (first)
      logLine("SSD cache: a second write found ", seen, "; the cache keeps within the ",
              gibibytes(heldCapBytes_), " it holds while this server runs.");
  }
  const uint64_t quota = budget_->capacityBytes();
  const uint64_t activeLimit = volumeActiveLimitBytes(quota, volume_, heldBytes_);
  // The automatic quota's copies keep a quarter of the room; a size's may
  // take all of it, as active KV may.
  const uint64_t rootLimit = automatic_ && followed()
                                 ? diskLimitBytes(quota, volume_->availableBytes, heldBytes_, floor)
                                 : activeLimit;
  rootLimitBytes_ = rootLimit;
  const auto now = share_.now();
  const auto isRecent = [&](const CacheDirectory::Idle &cache) {
    return share_.dwell > std::chrono::hours::zero() &&
           (now <= cache.lastUsed || now - cache.lastUsed < share_.dwell);
  };
  uint64_t recentPeers = 0;
  for (const CacheDirectory::Idle &cache : others_)
    if (isRecent(cache))
      ++recentPeers;
  uint64_t sharing =
      std::max<uint64_t>(share_.expectedModels, 1 + recentPeers + evictedRecentPeers_);
  if (share_.minimumShareBytes > 0 && sharing > 1) {
    const uint64_t maxSplits = std::max<uint64_t>(1, rootLimit / share_.minimumShareBytes);
    sharing = std::min(sharing, maxSplits);
  }
  sharingModels_ = sharing;
  const uint64_t perModelLimit = sharing > 1 ? rootLimit / sharing : rootLimit;
  // Active Spill KV can legitimately hold more than perModelLimit after
  // fitDiskLimit() has already trimmed cached copies to it; otherwise keep
  // recent peers safe from transient unpunched holes and from an oversized
  // own cache that adoptPersistentCache() / fitDiskLimit() is about to trim.
  const uint64_t spillExcess =
      budget_->usedBytes() > perModelLimit && budget_->limitBytes() <= perModelLimit
          ? budget_->usedBytes() - perModelLimit
          : 0;
  const uint64_t recentOwn = std::min(own, perModelLimit) + spillExcess;
  // The root holds more than its limit: another model's cache nobody holds
  // goes, the oldest first, before a copy of this one's. Older caches are
  // checked against physical bytes as before; recent caches are only removed
  // when they still overflow the root beside this tier's fair share (or
  // active Spill KV). One someone took meanwhile is that process's to count.
  while (!others_.empty()) {
    const bool recent = isRecent(others_.front());
    const uint64_t effectiveOwn = recent ? recentOwn : own;
    if (effectiveOwn + othersBytes_ <= rootLimit)
      break;
    const CacheDirectory::Idle oldest = std::move(others_.front());
    others_.pop_front();
    othersBytes_ -= oldest.bytes;
    if (recent)
      ++evictedRecentPeers_;
    if (CacheDirectory::remove(oldest))
      logLine("Persistent cache: removed ", oldest.path.string(), " (", gibibytes(oldest.bytes),
              "), the oldest cache nobody holds, to keep the cache root within ",
              gibibytes(rootLimit), ".");
  }
  // When sharing the root with other active models, cap this tier's cached
  // copies to its fair share so each model trims its own oldest entries
  // instead of evicting another model's entire namespace on every switch.
  // Active KV keeps the full activeLimit so Spill requests are not starved.
  budget_->setLimitBytes(std::min(perModelLimit, heldCapBytes_));
  budget_->setActiveLimitBytes(std::min(activeLimit, heldCapBytes_));
}

} // namespace splash::engine
