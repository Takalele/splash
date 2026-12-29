#include "ane/LayerQueue.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace splash::ane {

LayerQueue::LayerQueue(uint32_t ahead, Load load, Unload unload)
    : ahead_(ahead), load_(std::move(load)), unload_(std::move(unload)) {
  if (!ahead_) throw std::invalid_argument("the ANE layer queue needs room for at least one program");
  worker_ = std::thread([this] { run(); });
}

LayerQueue::~LayerQueue() {
  cancel();
  {
    std::lock_guard lock(mutex_);
    work_ = Work::Stop;
  }
  changed_.notify_one();
  worker_.join();
}

void LayerQueue::start(std::vector<uint32_t> layers, std::function<void(uint32_t)> ready,
                       std::function<void(const std::string &)> fail) {
  {
    std::lock_guard lock(mutex_);
    if (work_ != Work::Idle || cancelled_) throw std::logic_error("the ANE layer queue is not ready for a pass");
    // Recording a successful load must not allocate.
    window_.reserve(std::min<size_t>(window_.size() + layers.size(), ahead_));
    layers_ = std::move(layers);
    ready_ = std::move(ready);
    fail_ = std::move(fail);
    work_ = Work::Pass;
  }
  changed_.notify_one();
}

void LayerQueue::ended(uint32_t layer) noexcept {
  std::lock_guard lock(mutex_);
  if (work_ != Work::Pass) return;
  const auto found = std::ranges::find(window_, layer, &Program::layer);
  if (found == window_.end() || !found->active) return;
  found->active = false;
  --active_;
  changed_.notify_one();
}

void LayerQueue::drain() {
  std::unique_lock lock(mutex_);
  idle_.wait(lock, [&] { return work_ == Work::Idle; });
  if (error_) std::rethrow_exception(std::exchange(error_, {}));
}

void LayerQueue::cancel() {
  std::unique_lock lock(mutex_);
  if (work_ == Work::Pass) {
    cancelled_ = true;
    changed_.notify_one();
    idle_.wait(lock, [&] { return work_ == Work::Idle; });
  }
}

void LayerQueue::rest() {
  cancel();
  {
    std::lock_guard lock(mutex_);
    work_ = Work::Rest;
  }
  changed_.notify_one();
  drain();
}

void LayerQueue::pass() {
  std::unique_lock lock(mutex_);
  for (const uint32_t layer : layers_) {
    changed_.wait(lock, [&] { return cancelled_ || active_ < ahead_; });
    if (cancelled_) return;
    auto found = std::ranges::find(window_, layer, &Program::layer);
    if (found == window_.end()) {
      if (window_.size() == ahead_) {
        // Completions need not be in issue order. Reuse the oldest free place, never an active one.
        const auto free = std::ranges::find(window_, false, &Program::active);
        const uint32_t old = free->layer;
        window_.erase(free);
        lock.unlock();
        unload_(old);
        lock.lock();
        if (cancelled_) return;
      }
      lock.unlock();
      load_(layer);
      lock.lock();
      window_.push_back({layer, false});
      if (cancelled_) return;
      found = window_.end() - 1;
    }
    found->active = true;
    ++active_;
    lock.unlock();
    ready_(layer);
    lock.lock();
  }
  changed_.wait(lock, [&] { return cancelled_ || !active_; });
}

void LayerQueue::release() {
  // No evaluations remain. Try every unload even when one fails, propagating the first error from rest().
  for (const Program &program : window_) {
    try {
      unload_(program.layer);
    } catch (...) {
      if (!error_) error_ = std::current_exception();
    }
  }
  window_.clear();
  active_ = 0;
}

void LayerQueue::run() {
  std::unique_lock lock(mutex_);
  for (;;) {
    changed_.wait(lock, [&] { return work_ != Work::Idle; });
    if (work_ == Work::Pass) {
      lock.unlock();
      std::string reason;
      try {
        pass();
      } catch (const std::exception &error) {
        reason = *error.what() ? error.what() : "ANE layer queue failed";
      } catch (...) {
        reason = "ANE layer queue failed";
      }
      if (!reason.empty()) {
        try {
          fail_(reason);
        } catch (...) {
          error_ = std::current_exception();
        }
      }
      ready_ = {};
      fail_ = {};
      lock.lock();
      cancelled_ |= !reason.empty();
    } else {
      lock.unlock();
      release();
      lock.lock();
      if (work_ == Work::Stop) return;
      cancelled_ = false;
    }
    work_ = Work::Idle;
    idle_.notify_all();
  }
}

} // namespace splash::ane
