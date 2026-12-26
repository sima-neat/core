// The frames of a Combine that wait (src/pipeline/runtime/DataflowCombine.h) against a Session of
// the runtime, with limits of a few frames: what waits, what is dropped and what is refused; all
// Feeds or none; and pushes of every input against a close or a stop at any moment. It needs the
// runtime alone, so it also builds and runs under ThreadSanitizer on the development host.

#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "pipeline/runtime/DataflowCombine.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace df = simaai::dataflow;
using simaai::neat::runtime::DataflowCombine;
using Answer = DataflowCombine::Answer;
using namespace std::chrono_literals;

void check(bool ok, int line, const char* what) {
  if (!ok) { // on any thread
    std::cerr << "[FAIL] line " << line << ": " << what << std::endl;
    std::_Exit(1);
  }
}
#define REQUIRE(what) check((what), __LINE__, #what)

df::Deadline in(std::chrono::nanoseconds time) {
  return std::chrono::steady_clock::now() + time;
}

template <class T> T must(df::Result<T> result) {
  if (const df::Error* error = df::failure(result)) {
    check(false, __LINE__, error->message);
  }
  return std::get<T>(std::move(result));
}

const df::PortSpec& spec() {
  static const df::PortSpec s{
      df::TensorSpec{.dtype = df::DType::UInt8, .shape = df::Shape::of({64})}};
  return s;
}

// An item of a frame, whose bytes say which. `out`: the items that have left and not stayed.
struct Item final : DataflowCombine::Item {
  std::int64_t key;
  std::atomic<int>* out;
  Item(std::int64_t k, std::size_t size, std::atomic<int>* o) : key(k), out(o) {
    bytes = size;
  }
  df::Result<DataflowCombine::Slot> slot(df::Session& session, df::FeedRef feed,
                                         df::Acquire acquire, df::Deadline room) const override {
    df::Result<df::WriteLoan> loan = session.alloc(feed, acquire, room);
    if (const df::Error* error = df::failure(loan)) {
      return *error;
    }
    DataflowCombine::Slot slot{std::get<df::WriteLoan>(std::move(loan)), {}, {}, 0};
    std::memcpy(slot.loan.bytes().data(), &key, sizeof key);
    slot.stamp.frame_id = key;
    slot.extents[0] = df::Extent::of({64});
    return slot;
  }
  void leave(DataflowCombine::Slot& slot) const override {
    slot.stamp.frame_id = key + 1000; // what is written here is what goes out
    ++*out;
  }
  void stay(const DataflowCombine::Slot& slot) const noexcept override {
    REQUIRE(slot.stamp.frame_id == key + 1000);
    --*out;
  }
};

// Feeds, one per input, into a match in turn, whose results an Output of `depth` holds.
struct Rig {
  std::vector<std::string> names;
  std::optional<df::Session> session;
  std::optional<df::FetchRef> fetch;
  std::atomic<int> starts{0}, out{0};
  std::optional<DataflowCombine> combine;

  Rig(std::size_t inputs, std::uint32_t depth, DataflowCombine::Limits limits) {
    for (std::size_t i = 0; i < inputs; ++i) {
      names.push_back("in" + std::to_string(i));
    }
    const auto make = [this, depth](const char*, DataflowCombine::Items) { return start(depth); };
    combine.emplace(names, false, make, limits);
  }
  DataflowCombine::Feeds start(std::uint32_t depth) {
    ++starts;
    df::Net net;
    std::vector<df::FeedRef> feeds;
    std::vector<df::OutputRef> from;
    df::TimeMatch::Options options;
    options.in_turn = true;
    for (const std::string& name : names) {
      const auto feed = net.add<df::Feed>(name, spec(), df::Feed::Options{});
      feeds.emplace_back(feed);
      from.push_back(feed.out());
      options.inputs.push_back({.spec = spec()});
    }
    const auto match = net.add<df::TimeMatch>("match", options);
    const auto output = net.add<df::Fetch>("out", df::TimeMatch::set_spec(), df::Fetch::Options{});
    const auto block = [](std::uint32_t n) {
      return df::LinkPolicy{.depth = n, .overflow = df::Overflow::Block, .stale_after = {}};
    };
    for (std::uint32_t i = 0; i < from.size(); ++i) {
      REQUIRE(!net.connect(from[i], match.in(i), block(2)));
    }
    REQUIRE(!net.connect(match.out(), output.in(), block(depth)));
    session.emplace(must(must(std::move(net).compile({})).instantiate(df::SessionOptions{})));
    REQUIRE(!session->start());
    fetch.emplace(output);
    return {.session = &*session, .of = feeds};
  }
  DataflowCombine::Pushed push(std::size_t input, std::int64_t key, bool block = true,
                               std::size_t size = 64, df::Deadline room = df::kNoDeadline) {
    return combine->push(input, key, std::make_shared<Item>(key, size, &out), block,
                         block ? room : df::Deadline{}, "push");
  }
  // The frame of the next bundle, whose items are all of that frame; none when it has ended, or
  // when nothing came within `time`.
  std::optional<std::int64_t> pull(std::chrono::nanoseconds time = 60s) {
    const df::Result<df::Message> got = session->pull(*fetch, in(time));
    if (const df::Error* error = df::failure(got)) {
      REQUIRE(error->code == df::ErrorCode::Closed ||
              (time < 60s && error->code == df::ErrorCode::Timeout));
      return std::nullopt;
    }
    const auto items = df::TimeMatch::items(std::get<df::Message>(got));
    REQUIRE(items.size() == names.size());
    std::int64_t frame = 0;
    std::memcpy(&frame, items[0].bytes().data(), sizeof frame);
    for (const df::Message& item : items) {
      std::int64_t own = 0;
      std::memcpy(&own, item.bytes().data(), sizeof own);
      REQUIRE(own == frame && item.stamp().frame_id == frame + 1000);
    }
    return frame;
  }
};

bool sent(const DataflowCombine::Pushed& pushed) {
  const auto* const result = std::get_if<df::PublishResult>(&pushed.session);
  return pushed.answer == Answer::Sent && result && result->published();
}
bool taken(const DataflowCombine::Pushed& pushed) {
  return pushed.answer == Answer::Waits || sent(pushed);
}

void a_limit_of_frames() {
  Rig r(2, 4, {.frames = 4, .bytes = 1U << 20});
  for (int frame = 0; frame < 4; ++frame) {
    REQUIRE(r.push(0, frame).answer == Answer::Waits);
  }
  const DataflowCombine::Pushed full = r.push(0, 4); // the other input is only behind
  REQUIRE(full.answer == Answer::Full && r.starts == 0);
  REQUIRE(full.why.starts_with("4 frames wait for \"in1\", which has given no item yet, and a "
                               "Combine keeps at most 4 frames"));
  REQUIRE(r.push(0, 4, false).answer == Answer::Full);
  REQUIRE(r.combine->text(false) == "\"in1\" has given no item yet; 4 frames of \"in0\" wait");
  REQUIRE(sent(r.push(1, 2)) && r.starts == 1 && r.pull() == 2); // 0 and 1 have lost an item
  REQUIRE(r.push(0, 4).answer == Answer::Waits && r.combine->dropped() == 0); // there is room
  REQUIRE(r.combine->text(false) == "\"in1\" has not given frame 0; 4 frames of \"in0\" wait");
  REQUIRE(r.push(0, 5).answer == Answer::Waits && r.combine->dropped() == 1); // 0 makes room
  REQUIRE(r.push(0, 6).answer == Answer::Waits && r.combine->dropped() == 2); // and 1
  REQUIRE(r.push(0, 7).answer == Answer::Full && r.combine->dropped() == 2);  // the others may come
  REQUIRE(r.push(0, 6).answer == Answer::Waits && r.combine->dropped() == 3); // 6 is replaced
  REQUIRE(sent(r.push(1, 6)) && r.pull() == 6);
  r.combine->close();
  REQUIRE(r.combine->dropped() == 6 && !r.pull());
  REQUIRE(r.combine->text(true) == "3 frames of \"in0\" found no partner");
  REQUIRE(r.push(0, 9).answer == Answer::Closed);
}

void a_limit_of_bytes() {
  Rig r(3, 4, {.frames = 100, .bytes = 1000});
  REQUIRE(r.push(0, 1, true, 400).answer == Answer::Waits);
  REQUIRE(r.push(1, 1, true, 400).answer == Answer::Waits);
  REQUIRE(r.push(0, 2, true, 400).answer == Answer::Full);
  REQUIRE(r.push(1, 2, true, 200).answer == Answer::Waits);
  REQUIRE(sent(r.push(2, 1, true, 900)) && r.pull() == 1); // the last item of a frame never waits
  REQUIRE(r.push(0, 2, true, 800).answer == Answer::Waits);
  REQUIRE(sent(r.push(2, 2)) && r.pull() == 2);
  REQUIRE(r.combine->text(false).empty());
  r.combine->close();
  REQUIRE(r.combine->dropped() == 0);
}

void never_whole() {
  Rig r(2, 4, {});
  REQUIRE(!r.combine->wait_started(in(1ms)));
  REQUIRE(r.push(1, 3).answer == Answer::Waits);
  r.combine->close();
  REQUIRE(!r.combine->wait_started(df::kNoDeadline) && r.combine->dropped() == 1);
  REQUIRE(!r.combine->stop(in(60s)) && r.starts == 0);
}

// All Feeds or none: under a full Output a refused push has changed nothing, and goes through once
// there is room.
void a_full_output() {
  Rig r(3, 1, {});
  std::int64_t frame = 0;
  for (;; ++frame) {
    REQUIRE(frame < 100 && r.push(0, frame).answer == Answer::Waits &&
            r.push(1, frame).answer == Answer::Waits);
    if (!sent(r.push(2, frame, true, 64, in(200ms)))) {
      break;
    }
  }
  for (int again = 0; again < 20; ++again) {
    REQUIRE(!taken(r.push(2, frame, false)) && !taken(r.push(2, frame, true, 64, in(1ms))));
  }
  REQUIRE(r.out == 3 * frame); // what left with a refused frame has come back
  for (std::int64_t i = 0; i < frame; ++i) {
    REQUIRE(r.pull() == i);
  }
  REQUIRE(sent(r.push(2, frame)) && r.pull() == frame);
  REQUIRE(!r.pull(20ms) && r.combine->dropped() == 0);
  REQUIRE(!r.session->stop(in(60s)));
}

// Two threads per input push the same frames, some twice, waiting, not waiting or for a moment,
// while a pull runs and another thread asks what waits. Then a close, or a stop. After a close
// every item that a push took is in a bundle or counted.
void pushes_against_the_end(int rounds) {
  std::mt19937 rng(7);
  std::uint64_t items = 0, bundles = 0;
  for (int round = 0; round < rounds; ++round) {
    const std::size_t inputs = 2 + rng() % 3;
    const bool stops = round % 2 == 1, twice = round % 3 == 0, waits = round % 5 != 0;
    Rig r(inputs, 1 + rng() % 3, {.frames = 8 + rng() % 64, .bytes = 1U << 20});
    std::atomic<std::uint64_t> took{0};
    std::atomic<bool> go{false};
    std::uint64_t pulled = 0;
    // Until the push is taken; false: the end has come.
    const auto push = [&](std::size_t input, std::int64_t frame, std::mt19937& own) {
      for (;;) {
        const df::Deadline room =
            own() % 2 != 0 ? df::kNoDeadline : in(std::chrono::microseconds(own() % 200));
        const DataflowCombine::Pushed p = r.push(input, frame, waits && own() % 4 != 0, 64, room);
        if (taken(p)) {
          ++took;
          return true;
        }
        if (p.answer == Answer::Closed) {
          return false;
        }
        if (p.answer == Answer::Full) {
          std::this_thread::yield();
          continue;
        }
        const df::Error* const error = df::failure(p.session);
        REQUIRE(error);
        if (error->code == df::ErrorCode::Closed) {
          return false;
        }
        REQUIRE(error->code == df::ErrorCode::Backpressure ||
                error->code == df::ErrorCode::Timeout);
      }
    };
    std::vector<std::thread> threads;
    for (std::size_t input = 0; input < inputs; ++input) {
      for (int half = 0; half < 2; ++half) {
        threads.emplace_back([&, input, half, seed = rng()] {
          std::mt19937 own(static_cast<std::uint32_t>(seed));
          while (!go) {
            std::this_thread::yield();
          }
          for (std::int64_t frame = half;; frame += 2) {
            if (!push(input, frame, own) || (twice && own() % 4 == 0 && !push(input, frame, own))) {
              return;
            }
          }
        });
      }
    }
    threads.emplace_back([&] {
      if (r.combine->wait_started(df::kNoDeadline)) {
        while (r.pull()) {
          ++pulled;
        }
      }
    });
    threads.emplace_back([&] {
      while (!go) {
        std::this_thread::yield();
      }
      for (int i = 0; i < 50; ++i) {
        (void)r.combine->text(false);
        (void)r.combine->dropped();
      }
    });
    go = true;
    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 5000));
    const auto stop = [&r] {
      if (df::Session* const session = r.combine->stop(in(60s))) {
        (void)session->stop(in(60s));
      }
    };
    if (stops) {
      stop();
    } else {
      r.combine->close();
    }
    for (std::thread& thread : threads) {
      thread.join();
    }
    if (!stops) {
      REQUIRE(took == pulled * inputs + r.combine->dropped());
      REQUIRE(static_cast<std::uint64_t>(r.out) == pulled * inputs);
    }
    REQUIRE(r.starts <= 1);
    items += took;
    bundles += pulled;
    stop();
  }
  std::cout << rounds << " rounds, " << items << " items, " << bundles << " bundles\n";
}

} // namespace

int main(int argc, char** argv) {
  a_limit_of_frames();
  a_limit_of_bytes();
  never_whole();
  a_full_output();
  pushes_against_the_end(argc > 1 ? std::atoi(argv[1]) : 100);
  std::cout << "[OK] unit_dataflow_combine_frames_test passed" << std::endl;
  return 0;
}
