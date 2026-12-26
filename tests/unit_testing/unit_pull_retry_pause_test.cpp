#include "pipeline/runtime/RunCore.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <optional>

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

Clock::duration timed_pause(const std::optional<Clock::time_point>& deadline, bool& result) {
  const auto start = Clock::now();
  result = simaai::neat::runtime::pause_before_retry(deadline);
  return Clock::now() - start;
}

} // namespace

RUN_TEST("unit_pull_retry_pause_test", [] {
  bool result = false;

  // One retry pause must stay well below the 50 ms of the earlier poll.
  Clock::duration took = timed_pause(std::nullopt, result);
  require(result, "a pause without a deadline must return true");
  require(took < 20ms, "a pause without a deadline took 20 ms or more");

  took = timed_pause(Clock::now() + 10s, result);
  require(result, "a pause before a far deadline must return true");
  require(took < 20ms, "a pause before a far deadline took 20 ms or more");

  const auto near_deadline = Clock::now() + 2ms;
  result = simaai::neat::runtime::pause_before_retry(near_deadline);
  require(result, "a pause before a near deadline must return true");
  require(Clock::now() <= near_deadline + 15ms, "a pause overshot a near deadline");

  took = timed_pause(Clock::now() - 1ms, result);
  require(!result, "a pause after the deadline must return false");
  require(took < 5ms, "a pause after the deadline must not sleep");
});
