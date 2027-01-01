#include "pipeline/runtime/RunCore.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <optional>

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

Clock::duration timed_pause(const std::optional<Clock::time_point>& deadline, bool& result) {
  const auto start = Clock::now();
  result = simaai::neat::runtime::pause_before_retry(deadline);
  return Clock::now() - start;
}

// Shortest of 10 pauses to a deadline `offset` away; a wrong result is left out of the minimum.
// A wrong `true` fails at once; a wrong `false` only warns, and fails if all 10 are wrong.
Clock::duration shortest_pause(Clock::duration offset, bool expected, const char* message) {
  Clock::duration shortest = Clock::duration::max();
  for (int run = 0; run < 10; ++run) {
    bool result = false;
    const Clock::duration took = timed_pause(Clock::now() + offset, result);
    if (result == expected) {
      shortest = std::min(shortest, took);
    } else {
      require(expected, message);
      std::cerr << "[WARN] " << message << " (run " << run << ")\n";
    }
  }
  require(shortest != Clock::duration::max(), message);
  return shortest;
}

} // namespace

RUN_TEST("unit_pull_retry_pause_test", [] {
  bool result = false;

  // One retry pause must stay below the 50 ms of the earlier poll; the rest is scheduler slack.
  Clock::duration took = timed_pause(std::nullopt, result);
  require(result, "a pause without a deadline must return true");
  require(took < 40ms, "a pause without a deadline took 40 ms or more");

  took = timed_pause(Clock::now() + 10s, result);
  require(result, "a pause before a far deadline must return true");
  require(took < 40ms, "a pause before a far deadline took 40 ms or more");

  took = shortest_pause(2ms, true, "a pause before a near deadline must return true");
  require(took < 4ms, "a pause overshot a near deadline");

  took = shortest_pause(-1ms, false, "a pause after the deadline must return false");
  require(took < 4ms, "a pause after the deadline must not sleep");
});
