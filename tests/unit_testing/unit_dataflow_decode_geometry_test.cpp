// The image geometries of pushed frames (src/pipeline/runtime/DataflowDecodeGeometry.h): which are
// kept, that one whose frame is on its way stays, and pushes of several threads against a Worker.

#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "pipeline/runtime/DataflowDecodeGeometry.h"
#include "test_main.h"
#include "test_utils.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using simaai::neat::Tensor;
using Table = simaai::neat::runtime::DataflowDecodeGeometries;
constexpr int kKept = static_cast<int>(Table::kKept);

// A frame of two tensors, of which the second says that its image is `width` wide (0: nothing).
std::vector<Tensor> frame(int width) {
  std::vector<Tensor> tensors(2);
  if (width > 0) {
    tensors[1].semantic.preprocess.emplace().original_width = width;
  }
  return tensors;
}

// Kernels that are the width of their frames, times `factor`.
Table::Make kernels(int factor, std::atomic<int>& made) {
  return [factor, &made](const Table::Facts& facts, const char* where) {
    if (facts && facts->original_width == 13) {
      throw std::invalid_argument(std::string(where) + ": 13");
    }
    ++made;
    return std::make_shared<int>(facts ? factor * facts->original_width : 0);
  };
}

int kernel(const Table& table, std::size_t decode, std::uint64_t word) {
  const std::shared_ptr<void> found = table.kernel(decode, word);
  return found ? *static_cast<const int*>(found.get()) : -1;
}

void keeps() {
  Table table;
  std::atomic<int> made{0};
  require(table.empty(), "no decode");
  require(table.add() == 0U && table.add() == 1U && !table.empty(), "two decodes");
  table.set(0, kernels(1, made));
  table.set(1, kernels(2, made));

  const Table::Held held = table.find(frame(100), "push");
  require(made == 2 && table.find(frame(100), "push") == held && made == 2, "made once");
  require(kernel(table, 0, held->word) == 100 && kernel(table, 1, held->word) == 200, "of each");
  const std::uint64_t silent = table.find(frame(0), "push")->word;
  require(silent != held->word && static_cast<std::int64_t>(silent) < 0, "a word of its own");

  const std::uint64_t oldest = table.find(frame(1000), "push")->word;
  std::uint64_t last = 0;
  for (int k = 1; k <= kKept; ++k) {
    (void)table.find(frame(100), "push"); // used all the time
    last = table.find(frame(1000 + k), "push")->word;
  }
  require(kernel(table, 0, last) == 1000 + kKept, "the newest stays");
  require(kernel(table, 0, oldest) == -1, "the one used longest ago goes");
  require(table.find(frame(100), "push") == held, "not one that is used");
  for (int k = 0; k <= kKept; ++k) {
    (void)table.find(frame(2000 + k), "push");
  }
  require(kernel(table, 1, held->word) == 200, "one whose frame is on its way stays");
  require(kernel(table, 0, silent) == 0, "that of the frames that say nothing stays");
  const Table::Held again = table.find(frame(100), "push");
  require(again->word != held->word && kernel(table, 0, again->word) == 100, "made again");

  const int before = made;
  bool refused = false;
  try {
    (void)table.find(frame(13), "this push");
  } catch (const std::invalid_argument& error) {
    refused = std::string(error.what()) == "this push: 13";
  }
  require(refused && made == before, "a refusal is the push's, and keeps nothing");
}

// The Worker finds every frame's kernel, whatever the other pushes bring meanwhile.
void threads() {
  Table table;
  std::atomic<int> made{0};
  table.set(table.add(), kernels(1, made));
  std::mutex mu;
  std::deque<std::pair<Table::Held, int>> queue;
  std::atomic<int> pushing{4};
  std::vector<std::thread> pushes;
  for (int t = 0; t < 4; ++t) {
    pushes.emplace_back([&, t] {
      std::mt19937 random(static_cast<unsigned>(t));
      for (int k = 0; k < 5000; ++k) {
        const int width = 100 + static_cast<int>(random() % 40U);
        Table::Held held = table.find(frame(width), "push");
        std::lock_guard<std::mutex> lock(mu);
        queue.emplace_back(std::move(held), width);
      }
      --pushing;
    });
  }
  int frames = 0;
  while (true) {
    const bool last = pushing == 0;
    std::pair<Table::Held, int> next;
    {
      std::lock_guard<std::mutex> lock(mu);
      if (!queue.empty()) {
        next = std::move(queue.front());
        queue.pop_front();
      }
    }
    if (!next.first) {
      if (last) {
        break;
      }
      std::this_thread::yield();
      continue;
    }
    ++frames;
    require(kernel(table, 0, next.first->word) == next.second, "a frame's own kernel");
  }
  for (std::thread& push : pushes) {
    push.join();
  }
  require(frames == 20000, "every frame");
}

} // namespace

RUN_TEST("unit_dataflow_decode_geometry_test", ([] {
           keeps();
           threads();
         }));
