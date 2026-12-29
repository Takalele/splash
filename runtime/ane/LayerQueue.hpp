#pragma once

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace splash::ane {

// One worker loads, reports and unloads programs. At most `ahead` are resident, including those being evaluated.
// The engine thread drives the queue; only ended() runs on other threads.
class LayerQueue final {
public:
  using Load = std::function<void(uint32_t)>;
  using Unload = std::function<void(uint32_t)>;
  // A throwing load leaves no program; unload relinquishes the program even if it reports an error.
  LayerQueue(uint32_t ahead, Load load, Unload unload);
  ~LayerQueue();
  LayerQueue(const LayerQueue &) = delete;
  LayerQueue &operator=(const LayerQueue &) = delete;

  // Distinct layers in execution order. ready queues all evaluations of one layer; the first worker error stops
  // issuance and calls fail once. Neither callback may wait for this queue.
  void start(std::vector<uint32_t> layers, std::function<void(uint32_t)> ready,
             std::function<void(const std::string &)> fail);
  // The last evaluation ended. May run on any thread, including inside ready.
  void ended(uint32_t layer) noexcept;
  // Waits for the worker and, on success, all evaluations. Leaves programs available for the next pass.
  void drain();
  // For a retired handoff: stops issuing layers and waits for callbacks, not missing reports. After cancellation
  // or a worker error call rest() before another pass.
  void cancel();
  // Releases every program. As for destruction, no evaluation may remain in flight.
  void rest();

private:
  struct Program final {
    uint32_t layer;
    bool active;
  };
  enum class Work : uint8_t { Idle, Pass, Rest, Stop };
  void run();
  void pass();
  void release();

  const uint32_t ahead_;
  const Load load_;
  const Unload unload_;
  std::mutex mutex_;
  std::condition_variable changed_, idle_;
  Work work_ = Work::Idle;
  bool cancelled_ = false;
  std::exception_ptr error_;
  std::vector<uint32_t> layers_;
  std::function<void(uint32_t)> ready_;
  std::function<void(const std::string &)> fail_;
  std::vector<Program> window_;
  uint32_t active_ = 0;
  std::thread worker_;
};

} // namespace splash::ane
