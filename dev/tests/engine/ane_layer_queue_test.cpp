#include "TestChecks.hpp"
#include "ane/LayerQueue.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <future>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using splash::ane::LayerQueue;
using splash::test::rejects;
using splash::test::require;
using Layers = std::vector<uint32_t>;

void await(std::promise<void> &signal, const char *why) {
  require(signal.get_future().wait_for(std::chrono::seconds(2)) == std::future_status::ready, why);
}

void unexpectedFailure(const std::string &reason) { throw std::runtime_error(reason); }

void testOutOfOrder() {
  const auto engine = std::this_thread::get_id();
  std::thread::id worker;
  std::promise<void> second, reported, last;
  std::set<uint32_t> resident;
  Layers issued, released;
  LayerQueue queue(
      2,
      [&](uint32_t layer) {
        if (resident.empty()) worker = std::this_thread::get_id();
        require(worker != engine && std::this_thread::get_id() == worker, "load left the queue thread");
        require(resident.size() < 2 && resident.insert(layer).second, "duplicate load or residency over budget");
      },
      [&](uint32_t layer) {
        require(std::this_thread::get_id() == worker && resident.erase(layer) == 1, "bad program release");
        released.push_back(layer);
      });
  const Layers order{41, 11, 52, 6};
  queue.start(
      order,
      [&](uint32_t layer) {
        require(std::this_thread::get_id() == worker && resident.contains(layer), "ready before load");
        issued.push_back(layer);
        if (layer == 11) {
          second.set_value();
          await(reported, "a completion blocked inside ready");
        } else if (layer == 52) {
          queue.ended(layer);
        } else if (layer == 6) {
          last.set_value();
        }
      },
      unexpectedFailure);
  await(second, "the second load waited for the first evaluation");
  queue.ended(11); // On another thread while ready is still running.
  reported.set_value();
  await(last, "a free program behind an unfinished layer was not reused");
  queue.ended(6);
  queue.ended(41);
  queue.drain();
  require(issued == order && released == Layers{11, 52}, "wrong issue order or an active program was evicted");
  queue.rest();
  require(resident.empty(), "rest left a program loaded");
}

void testPasses() {
  Layers loaded, issued;
  std::multiset<uint32_t> unloaded;
  {
    LayerQueue queue(3, [&](uint32_t layer) { loaded.push_back(layer); },
                     [&](uint32_t layer) { unloaded.insert(layer); });
    const auto pass = [&](const Layers &order) {
      issued.clear();
      queue.start(
          order,
          [&](uint32_t layer) {
            queue.ended(layer);
            issued.push_back(layer); // drain must also wait for the rest of the callback.
          },
          unexpectedFailure);
      queue.drain();
      require(issued == order, "a partial pass issued stale or missing layers");
    };
    pass({8, 1, 7});
    pass({7, 1});
    pass({});
    pass({1, 8, 7});
    require(loaded == Layers{8, 1, 7} && unloaded.empty(), "programs that fit were reloaded between passes");
    queue.rest();
    require(unloaded == std::multiset<uint32_t>(loaded.begin(), loaded.end()), "rest did not release warm programs");
    pass({1, 7});
    require(loaded == Layers{8, 1, 7, 1, 7}, "a new pass reused unloaded programs");
  }
  require(unloaded == std::multiset<uint32_t>(loaded.begin(), loaded.end()), "destruction leaked warm programs");
}

void testCancellation() {
  std::promise<void> ready;
  Layers loaded, unloaded;
  LayerQueue queue(1, [&](uint32_t layer) { loaded.push_back(layer); },
                   [&](uint32_t layer) { unloaded.push_back(layer); });
  queue.start({9, 12}, [&](uint32_t) { ready.set_value(); }, unexpectedFailure);
  await(ready, "the first layer never ran");
  rejects([&] { queue.start({}, {}, {}); }, "not ready", "a pass replaced outstanding evaluations");
  queue.cancel(); // The handoff timed out; no report for 9 and no job for 12.
  queue.drain();
  require(loaded == Layers{9} && unloaded.empty(), "cancellation unloaded live work or started another layer");
  queue.ended(9);
  queue.rest();
  queue.start({9}, [&](uint32_t layer) { queue.ended(layer); }, unexpectedFailure);
  queue.drain();
  queue.rest();
  require(loaded == Layers{9, 9} && unloaded == loaded, "a late report crossed a pass boundary");
}

enum class Fault { Load, Ready, Unload };

void testFailure(Fault fault) {
  std::set<uint32_t> resident;
  Layers issued;
  std::vector<std::string> failures;
  LayerQueue queue(
      2,
      [&](uint32_t layer) {
        if (layer == 3 && fault == Fault::Load) throw std::runtime_error("load failed");
        resident.insert(layer);
      },
      [&](uint32_t layer) {
        require(resident.erase(layer) == 1, "unloaded a failed load or released a program twice");
        if (layer == 3 && fault == Fault::Unload) throw std::runtime_error("unload failed");
      });
  queue.start(
      {17, 3, 5},
      [&](uint32_t layer) {
        issued.push_back(layer);
        if (layer == 17) return; // In flight when another layer fails.
        if (fault == Fault::Ready) throw 3;
        queue.ended(layer);
      },
      [&](const std::string &reason) { failures.push_back(reason); });
  queue.drain();
  require(failures.size() == 1 && !failures.front().empty(), "the pass did not fail exactly once with a reason");
  if (fault == Fault::Load) require(failures.front() == "load failed", "load failure lost its reason");
  if (fault == Fault::Unload) require(failures.front() == "unload failed", "unload failure lost its reason");
  require(issued == (fault == Fault::Load ? Layers{17} : Layers{17, 3}) && resident.contains(17),
          "failure evicted a live program or allowed further issue");
  queue.ended(17);
  queue.rest();
  require(resident.empty() && failures.size() == 1, "cleanup leaked programs or repeated a failure");
}

void testCallbackErrors() {
  std::set<uint32_t> resident;
  LayerQueue queue(
      2, [&](uint32_t layer) { resident.insert(layer); },
      [&](uint32_t layer) {
        resident.erase(layer);
        if (resident.size() == 1) throw std::runtime_error("release failed");
      });
  queue.start(
      {1, 2},
      [&](uint32_t layer) {
        if (layer == 2) throw std::runtime_error("issue failed");
        queue.ended(layer);
      },
      unexpectedFailure);
  rejects([&] { queue.drain(); }, "issue failed", "a throwing failure callback was lost");
  rejects([&] { queue.rest(); }, "release failed", "rest hid a failed unload");
  require(resident.empty(), "rest stopped after the first failed unload");
}

} // namespace

int main() {
  try {
    testOutOfOrder();
    testPasses();
    testCancellation();
    for (const auto fault : {Fault::Load, Fault::Ready, Fault::Unload}) testFailure(fault);
    testCallbackErrors();
    std::cout << "ane layer queue tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "ane layer queue tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
