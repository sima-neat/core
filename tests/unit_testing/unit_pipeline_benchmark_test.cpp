// benchmark_pipeline() with stand-in stages: plain functions in place of models and CPU steps, so
// no model archive, GStreamer or board is needed.
#include "pipeline/PipelineBenchmark.h"
#include "pipeline/internal/PipelineBenchmarkEngine.h"
#include "test_main.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using simaai::neat::BenchmarkReport;
using simaai::neat::PipelineBenchmarkOptions;
using simaai::neat::PipelineStage;
using simaai::neat::Sample;

const std::thread::id calling_thread = std::this_thread::get_id();

// The latency pass runs stages on the calling thread, the throughput pass on stage threads.
bool in_latency_pass() {
  return std::this_thread::get_id() == calling_thread;
}

Sample frame(std::int64_t id) {
  Sample sample;
  sample.frame_id = id;
  return sample;
}

std::vector<Sample> frames(std::int64_t first, std::int64_t count) {
  std::vector<Sample> out;
  for (std::int64_t id = first; id < first + count; ++id)
    out.push_back(frame(id));
  return out;
}

PipelineBenchmarkOptions quick_options(int warmup, int num_samples) {
  PipelineBenchmarkOptions options;
  options.warmup_samples = warmup;
  options.num_samples = num_samples;
  options.min_duration_ms = 0;
  return options;
}

using Clock = std::chrono::steady_clock;

double ms_between(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

void sleep_ms(int ms) {
  std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

// Calls per pass of one stage.
struct CallCount {
  std::atomic<int> latency{0};
  std::atomic<int> throughput{0};
  void count() {
    ++(in_latency_pass() ? latency : throughput);
  }
};

// Issue verification 1: two connected models and a known frame count.
void two_connected_stages_count_each_result_once() {
  CallCount model_a;
  CallCount model_b;
  std::vector<std::int64_t> throughput_order;
  const std::vector<PipelineStage> stages = {
      {"model_a",
       [&](Sample s) {
         model_a.count();
         return s;
       }},
      {"model_b",
       [&](Sample s) {
         model_b.count();
         if (!in_latency_pass())
           throughput_order.push_back(s.frame_id);
         return s;
       }},
  };
  PipelineBenchmarkOptions options = quick_options(5, 20);
  options.sequences = {frames(0, 4)};

  const BenchmarkReport report = simaai::neat::benchmark_pipeline(stages, options);

  require(report.throughput_samples == 20, "throughput pass must count each result once");
  require(model_a.latency == 25 && model_b.latency == 25,
          "latency pass must run warm-up plus num_samples inputs through every stage");
  require(model_a.throughput == model_b.throughput && model_b.throughput >= 25,
          "inputs queued when the window closes must reach the last stage");
  require(static_cast<int>(throughput_order.size()) == model_b.throughput,
          "the last stage must see every fed input");
  for (std::size_t i = 0; i < throughput_order.size(); ++i)
    require(throughput_order[i] == static_cast<std::int64_t>(i % 4),
            "the last stage must see inputs in feed order");
  require(report.fps > 0.0 && report.throughput_duration_ms > 0.0, "window must be measured");
  require(report.input == "provided", "inputs are supplied by the caller");
  require(report.mla_layer_stats.status == "not requested" &&
              report.mla_stage_stats.status == "not requested",
          "MLA profiling belongs to Model::benchmark");
}

// When each call enters and leaves. These times bound the report on a machine of any speed.
struct CallTimes {
  std::vector<Clock::time_point> entry;
  std::vector<Clock::time_point> exit;
};

void warmup_is_excluded() {
  CallTimes latency;
  CallTimes throughput;
  const std::vector<PipelineStage> stages = {{"cold_start", [&](Sample s) {
                                                CallTimes& calls =
                                                    in_latency_pass() ? latency : throughput;
                                                calls.entry.push_back(Clock::now());
                                                sleep_ms(calls.entry.size() <= 5 ? 100 : 1);
                                                calls.exit.push_back(Clock::now());
                                                return s;
                                              }}};
  PipelineBenchmarkOptions options = quick_options(5, 20);
  options.sequences = {frames(0, 1)};

  const BenchmarkReport report = simaai::neat::benchmark_pipeline(stages, options);
  const auto returned = Clock::now();

  require(latency.exit.size() == 25 && throughput.exit.size() >= 25, "warm-up plus num_samples");
  // Results 6 to 25 lie between the end of call 5 and the start of the next pass.
  const double latency_span = ms_between(latency.exit[4], throughput.entry[0]);
  require(report.latency_ms * 20.0 <= latency_span && report.latency_p99_ms <= latency_span,
          "warm-up calls must not reach the latency numbers");
  double inside = 0.0;
  for (std::size_t i = 5; i < 25; ++i)
    inside += ms_between(latency.entry[i], latency.exit[i]);
  require(report.latency_ms * 20.0 >= inside * (1.0 - 1e-9),
          "latency must contain every measured call");
  // The window runs from result 5 to result 25.
  require(report.throughput_duration_ms <= ms_between(throughput.exit[4], returned),
          "warm-up calls must not reach the throughput window");
  require(report.throughput_duration_ms >= ms_between(throughput.entry[5], throughput.exit[24]),
          "the throughput window must contain every measured call");
  require(report.throughput_samples == 20, "warm-up results must not be counted");
  require(std::abs(report.fps * report.throughput_duration_ms - 20.0 * 1000.0) <= 1e-6,
          "fps must be the counted results over the window");
}

void passes_last_at_least_min_duration() {
  const std::vector<PipelineStage> stages = {{"model", [](Sample s) { return s; }}};
  PipelineBenchmarkOptions options = quick_options(1, 1);
  options.min_duration_ms = 200;
  options.sequences = {frames(0, 1)};
  const auto start = Clock::now();

  const BenchmarkReport report = simaai::neat::benchmark_pipeline(stages, options);

  require(report.throughput_duration_ms >= 200.0, "throughput pass must last min_duration_ms");
  require(ms_between(start, Clock::now()) >= 200.0 + report.throughput_duration_ms,
          "latency pass must last min_duration_ms");
}

void stage_rows_add_up() {
  std::vector<double> inside(3, 0.0);
  const auto sleeping = [&inside](std::size_t row, int ms) {
    return [&inside, row, ms](Sample s) {
      const auto entry = Clock::now();
      sleep_ms(ms);
      if (in_latency_pass())
        inside[row] += ms_between(entry, Clock::now());
      return s;
    };
  };
  const std::vector<PipelineStage> stages = {
      {"preprocess", sleeping(0, 2)}, {"model", sleeping(1, 4)}, {"mask_restore", sleeping(2, 6)}};
  PipelineBenchmarkOptions options = quick_options(0, 10);
  options.sequences = {frames(0, 1)};

  const BenchmarkReport report = simaai::neat::benchmark_pipeline(stages, options);

  require(report.pipeline_stages.size() == 3, "one row per stage");
  double sum = 0.0;
  for (std::size_t s = 0; s < stages.size(); ++s) {
    const auto& row = report.pipeline_stages[s];
    require(row.name == stages[s].name, "rows must be in stage order with stage names");
    require(row.latency_ms * 10.0 >= inside[s] * (1.0 - 1e-9),
            "row " + row.name + " must time its stage, got " + std::to_string(row.latency_ms));
    require(row.latency_p50_ms <= row.latency_p95_ms && row.latency_p95_ms <= row.latency_p99_ms,
            "row percentiles must be ordered");
    sum += row.latency_ms;
  }
  require(std::abs(sum - report.latency_ms) <= 1e-9 * report.latency_ms,
          "stage means must add up to the end-to-end mean");
}

// The first pull waits until six inputs are in the stand-in runner. Without overlap, or with
// fewer inputs waiting between the stages, that never happens.
void push_and_pull_stages_keep_six_inputs_in_flight() {
  std::mutex mu;
  std::condition_variable changed;
  int pushed = 0;
  int pulled = 0;
  int most_in_flight = 0;
  bool reached_six = false;
  const std::vector<PipelineStage> stages = {
      {"push",
       [&](Sample s) {
         if (in_latency_pass())
           return s;
         std::lock_guard lock(mu);
         ++pushed;
         most_in_flight = std::max(most_in_flight, pushed - pulled);
         changed.notify_all();
         return s;
       }},
      {"pull",
       [&](Sample s) {
         if (in_latency_pass())
           return s;
         std::unique_lock lock(mu);
         if (pulled == 0)
           reached_six =
               changed.wait_for(lock, std::chrono::seconds(20), [&] { return pushed >= 6; });
         ++pulled;
         return s;
       }},
  };
  PipelineBenchmarkOptions options = quick_options(2, 40);
  options.sequences = {frames(0, 1)};

  const BenchmarkReport report = simaai::neat::benchmark_pipeline(stages, options);

  require(reached_six, "push must run ahead of pull until six inputs are in flight");
  require(most_in_flight == 6,
          "a slow pull stage must stop push at six inputs, got " + std::to_string(most_in_flight));
  require(report.throughput_samples == 40 && pushed == pulled,
          "inputs in flight must be finished and each result counted once");
}

// A stand-in for a tracker or streaming decoder: each output depends on every earlier input since
// the last reset.
struct StatefulStage {
  std::int64_t state = 0;
  std::int64_t step(std::int64_t input) {
    state = (state * 31 + input + 1) % 1000003;
    return state;
  }
};

std::vector<std::int64_t> manual_run(const std::vector<std::vector<Sample>>& sequences,
                                     std::size_t count, bool reset_each_sequence,
                                     StatefulStage& stage) {
  std::vector<std::int64_t> out;
  for (std::size_t seq = 0; out.size() < count; seq = (seq + 1) % sequences.size()) {
    if (reset_each_sequence)
      stage.state = 0;
    for (const auto& input : sequences[seq]) {
      if (out.size() == count)
        break;
      out.push_back(stage.step(input.frame_id));
    }
  }
  return out;
}

struct RecordedRun {
  std::vector<std::int64_t> latency;
  std::vector<std::int64_t> throughput;
};

BenchmarkReport run_stateful(StatefulStage& tracker, CallCount& first, RecordedRun& recorded,
                             PipelineBenchmarkOptions options) {
  const std::vector<PipelineStage> stages = {
      {"tracker",
       [&](Sample s) {
         first.count();
         s.frame_id = tracker.step(s.frame_id);
         return s;
       }},
      {"record",
       [&](Sample s) {
         (in_latency_pass() ? recorded.latency : recorded.throughput).push_back(s.frame_id);
         return s;
       }},
  };
  return simaai::neat::benchmark_pipeline(stages, options);
}

// Issue verification 2: an ordered stateful sequence against a manual run, and passes that start
// from the requested state.
void stateful_sequence_matches_manual_run() {
  StatefulStage tracker;
  CallCount tracker_calls;
  RecordedRun recorded;
  int resets = 0;
  bool reset_with_input_in_flight = false;
  PipelineBenchmarkOptions options = quick_options(3, 17);
  options.sequences = {frames(10, 3), frames(20, 5)};
  options.reset = [&] {
    ++resets;
    const int fed = tracker_calls.latency + tracker_calls.throughput;
    const auto done = static_cast<int>(recorded.latency.size() + recorded.throughput.size());
    reset_with_input_in_flight = reset_with_input_in_flight || fed != done;
    tracker.state = 0;
  };

  const BenchmarkReport report = run_stateful(tracker, tracker_calls, recorded, options);

  StatefulStage manual;
  require(recorded.latency.size() == 20, "latency pass must run warm-up plus num_samples inputs");
  require(recorded.latency == manual_run(options.sequences, 20, true, manual),
          "latency pass must equal a manual run that resets at each sequence");
  require(recorded.throughput ==
              manual_run(options.sequences, recorded.throughput.size(), true, manual),
          "throughput pass must equal a manual run that resets at each sequence");
  require(std::equal(recorded.latency.begin(), recorded.latency.end(), recorded.throughput.begin()),
          "both passes must start from the reset state and give the same results");
  require(!reset_with_input_in_flight, "reset must run with no input in flight");
  // Each pass resets before its first input and at every later sequence start.
  const auto sequence_starts = [](std::size_t count) {
    int starts = 0;
    for (std::size_t i = 0; i < count; i += 8)
      starts += 1 + (i + 3 < count ? 1 : 0);
    return starts;
  };
  require(resets == sequence_starts(recorded.latency.size()) +
                        sequence_starts(recorded.throughput.size()),
          "reset must run before each pass and before every sequence, got " +
              std::to_string(resets));
  require(report.throughput_samples == 17, "results after a reset count once");
}

void without_reset_state_continues() {
  StatefulStage tracker;
  CallCount tracker_calls;
  RecordedRun recorded;
  PipelineBenchmarkOptions options = quick_options(2, 6);
  options.sequences = {frames(10, 3), frames(20, 2)};

  run_stateful(tracker, tracker_calls, recorded, options);

  StatefulStage manual;
  require(recorded.latency == manual_run(options.sequences, recorded.latency.size(), false, manual),
          "without reset, state must carry across sequences");
  // The throughput pass replays the inputs from the start, on the state the latency pass left.
  require(recorded.throughput ==
              manual_run(options.sequences, recorded.throughput.size(), false, manual),
          "without reset, state must carry across passes");
}

void stage_error_in_latency_pass_propagates() {
  int later_calls = 0;
  int cancels = 0;
  int calls = 0;
  const std::vector<PipelineStage> stages = {
      {"model_a",
       [&](Sample s) {
         if (++calls == 3)
           throw std::runtime_error("stand-in model failed");
         return s;
       }},
      {"model_b",
       [&](Sample s) {
         ++later_calls;
         return s;
       }},
  };
  PipelineBenchmarkOptions options = quick_options(1, 10);
  options.sequences = {frames(0, 2)};
  options.cancel = [&] { ++cancels; };

  std::string message;
  try {
    simaai::neat::benchmark_pipeline(stages, options);
  } catch (const std::runtime_error& error) {
    message = error.what();
  }
  require(message == "stand-in model failed", "the stage error must reach the caller");
  require(later_calls == 2, "later stages must not run after the error");
  require(cancels == 0, "cancel belongs to the throughput pass");
}

void stage_error_in_throughput_pass_joins_and_cancels() {
  std::mutex mu;
  std::condition_variable changed;
  bool upstream_blocked = false;
  bool cancelled = false;
  bool released_by_cancel = false;
  int cancels = 0;
  int upstream_calls = 0;
  const std::vector<PipelineStage> stages = {
      // Stands in for a runner whose push() waits until its input is closed.
      {"push",
       [&](Sample s) {
         if (in_latency_pass() || ++upstream_calls < 2)
           return s;
         std::unique_lock lock(mu);
         upstream_blocked = true;
         changed.notify_all();
         released_by_cancel =
             changed.wait_for(lock, std::chrono::seconds(20), [&] { return cancelled; });
         return s;
       }},
      {"pull",
       [&](Sample s) {
         if (in_latency_pass())
           return s;
         std::unique_lock lock(mu);
         changed.wait_for(lock, std::chrono::seconds(20), [&] { return upstream_blocked; });
         throw std::runtime_error("stand-in pull failed");
       }},
  };
  PipelineBenchmarkOptions options = quick_options(0, 2);
  options.sequences = {frames(0, 2)};
  options.cancel = [&] {
    std::lock_guard lock(mu);
    ++cancels;
    cancelled = true;
    changed.notify_all();
  };

  std::string message;
  try {
    simaai::neat::benchmark_pipeline(stages, options);
  } catch (const std::runtime_error& error) {
    message = error.what();
  }

  require(message == "stand-in pull failed", "the first stage error must be rethrown");
  require(cancels == 1, "cancel must run once");
  require(released_by_cancel, "cancel must run before the blocked stage is joined");
}

// Signals when the thread that set it ends.
struct ThreadEnd {
  std::function<void()> signal;
  ~ThreadEnd() {
    if (signal)
      signal();
  }
};

// The window is complete and the calling thread has closed the pipeline when pull() fails on one
// of the last inputs. The first stage's thread ends only after that close.
void stage_error_while_draining_cancels() {
  std::mutex mu;
  std::condition_variable changed;
  bool feeding_ended = false;
  bool upstream_blocked = false;
  bool cancelled = false;
  bool released_by_cancel = false;
  const std::vector<PipelineStage> stages = {
      {"decode",
       [&](Sample s) {
         static thread_local ThreadEnd thread_end;
         if (!in_latency_pass())
           thread_end.signal = [&] {
             std::lock_guard lock(mu);
             feeding_ended = true;
             changed.notify_all();
           };
         return s;
       }},
      {"push",
       [&](Sample s) {
         if (in_latency_pass() || s.frame_id < 2)
           return s;
         std::unique_lock lock(mu);
         upstream_blocked = true;
         changed.notify_all();
         released_by_cancel =
             changed.wait_for(lock, std::chrono::seconds(20), [&] { return cancelled; });
         return s;
       }},
      {"pull",
       [&](Sample s) {
         if (in_latency_pass())
           return s;
         std::unique_lock lock(mu);
         // The first result completes the window, so all three inputs must be in by then.
         changed.wait_for(lock, std::chrono::seconds(20), [&] { return upstream_blocked; });
         if (s.frame_id == 0)
           return s;
         changed.wait_for(lock, std::chrono::seconds(20), [&] { return feeding_ended; });
         throw std::runtime_error("stand-in pull failed");
       }},
  };
  PipelineBenchmarkOptions options = quick_options(0, 1);
  options.sequences = {frames(0, 3)};
  options.reset = [] {}; // Stops feeding after the first sequence.
  options.cancel = [&] {
    std::lock_guard lock(mu);
    cancelled = true;
    changed.notify_all();
  };

  std::string message;
  try {
    simaai::neat::benchmark_pipeline(stages, options);
  } catch (const std::runtime_error& error) {
    message = error.what();
  }

  require(message == "stand-in pull failed", "an error on the last inputs must be rethrown");
  require(released_by_cancel, "an error on the last inputs must run cancel before the join");
}

// An output of a stand-in runner that lends out its buffers.
struct LentOutput {
  std::shared_ptr<int> buffer;
};

// pull() waits until its earlier outputs are released, as a runner without a free buffer does.
void stage_error_releases_the_outputs_pull_waits_for() {
  std::mutex mu;
  std::condition_variable changed;
  int lent = 0;
  bool pull_waits = false;
  bool all_released = false;
  const auto lend = [&] {
    ++lent;
    return LentOutput{std::shared_ptr<int>(new int(0), [&](int* buffer) {
      delete buffer;
      std::lock_guard lock(mu);
      --lent;
      changed.notify_all();
    })};
  };
  const std::function<LentOutput(LentOutput)> pull = [&](LentOutput item) {
    if (in_latency_pass())
      return item;
    std::unique_lock lock(mu);
    if (lent == 3) {
      pull_waits = true;
      changed.notify_all();
      all_released = changed.wait_for(lock, std::chrono::seconds(20), [&] { return lent == 0; });
    }
    return lend();
  };
  const std::function<LentOutput(LentOutput)> boxes = [&](LentOutput item) {
    if (in_latency_pass())
      return item;
    std::unique_lock lock(mu);
    changed.wait_for(lock, std::chrono::seconds(20), [&] { return pull_waits; });
    throw std::runtime_error("boxes failed");
  };

  std::string message;
  try {
    simaai::neat::pipeline_internal::run_pipeline_benchmark<LentOutput>(
        {"pull", "boxes"}, {&pull, &boxes}, {{LentOutput{}}}, quick_options(0, 100));
  } catch (const std::runtime_error& error) {
    message = error.what();
  }

  require(message == "boxes failed", "the stage error must be rethrown");
  require(all_released, "a failed pass must release its waiting items before the join");
}

// "forward" fails with item 2 waiting for "boxes" and item 4 waiting for "forward". Item 4 is slow
// to release, which gives "boxes" and the calling thread time to act too early.
void cancel_runs_after_every_waiting_item_is_released() {
  std::mutex mu;
  std::condition_variable changed;
  std::set<int> lent;
  std::set<int> lent_at_cancel;
  int lend_calls = 0;
  int forward_calls = 0;
  int boxes_calls = 0;
  bool releasing = false;
  bool cancelled = false;
  const auto wait_until = [&](std::unique_lock<std::mutex>& lock, const auto& ready) {
    changed.wait_for(lock, std::chrono::seconds(20), ready);
  };
  const auto release = [&](int* buffer) {
    std::unique_lock lock(mu);
    if (*buffer == 4) {
      releasing = true;
      changed.notify_all();
      changed.wait_for(lock, std::chrono::milliseconds(200), [&] { return cancelled; });
    }
    lent.erase(*buffer);
    delete buffer;
  };
  const std::function<LentOutput(LentOutput)> lend = [&](LentOutput item) {
    if (in_latency_pass())
      return item;
    std::unique_lock lock(mu);
    const int id = ++lend_calls;
    changed.notify_all();
    if (id == 5) {
      wait_until(lock, [&] { return cancelled; });
      return item;
    }
    lent.insert(id);
    return LentOutput{std::shared_ptr<int>(new int(id), release)};
  };
  const std::function<LentOutput(LentOutput)> forward = [&](LentOutput item) {
    if (in_latency_pass())
      return item;
    std::unique_lock lock(mu);
    if (++forward_calls < 3)
      return item;
    wait_until(lock, [&] { return lend_calls == 5 && boxes_calls == 1; });
    throw std::runtime_error("forward failed");
  };
  const std::function<LentOutput(LentOutput)> boxes = [&](LentOutput item) {
    if (in_latency_pass())
      return item;
    std::unique_lock lock(mu);
    ++boxes_calls;
    changed.notify_all();
    wait_until(lock, [&] { return releasing; });
    return item;
  };
  PipelineBenchmarkOptions options = quick_options(0, 100);
  options.cancel = [&] {
    std::lock_guard lock(mu);
    lent_at_cancel = lent;
    cancelled = true;
    changed.notify_all();
  };

  std::string message;
  try {
    simaai::neat::pipeline_internal::run_pipeline_benchmark<LentOutput>(
        {"lend", "forward", "boxes"}, {&lend, &forward, &boxes}, {{LentOutput{}}}, options);
  } catch (const std::runtime_error& error) {
    message = error.what();
  }

  require(message == "forward failed", "the stage error must be rethrown");
  require(cancelled, "cancel must run");
  require(lent_at_cancel.count(2) == 0 && lent_at_cancel.count(4) == 0,
          "cancel must run after every waiting item is released");
  require(boxes_calls == 1, "a waiting item must not start a stage call after the failure");
}

// Releasing a result takes time, as for an output that frees a large buffer. The telemetry window
// must start and end with the fps window, not after that release.
void telemetry_covers_the_throughput_window() {
  for (const std::size_t slow : {std::size_t{0}, std::size_t{1}}) {
    std::vector<Clock::time_point> returned;
    std::vector<Clock::time_point> released;
    const auto release = [&](int* buffer) {
      released.push_back(Clock::now());
      if (released.size() == slow + 1)
        sleep_ms(50);
      delete buffer;
    };
    const std::function<LentOutput(LentOutput)> model = [&](LentOutput item) {
      if (in_latency_pass())
        return item;
      LentOutput out{std::shared_ptr<int>(new int(0), release)};
      returned.push_back(Clock::now());
      return out;
    };

    const BenchmarkReport report =
        simaai::neat::pipeline_internal::run_pipeline_benchmark<LentOutput>(
            {"model"}, {&model}, {{LentOutput{}}}, quick_options(1, 1));

    // The window runs from result 1 to result 2.
    require(report.telemetry.duration_ms >= ms_between(released[0], returned[1]),
            "telemetry must start before the last warm-up result is released");
    require(report.telemetry.duration_ms <= ms_between(returned[0], released[1]),
            "telemetry must end before the last measured result is released");
  }
}

// A sample taken outside the fps window must not count. Each run compares two time stamps taken
// microseconds apart, so repeat it.
void telemetry_stays_inside_the_throughput_window() {
  const std::vector<PipelineStage> stages = {{"model", [](Sample s) { return s; }}};
  PipelineBenchmarkOptions options = quick_options(1, 1);
  options.sequences = {frames(0, 1)};
  for (int i = 0; i < 20; ++i) {
    const BenchmarkReport report = simaai::neat::benchmark_pipeline(stages, options);
    require(report.telemetry.duration_ms <= report.throughput_duration_ms,
            "the telemetry window must not reach past the fps window");
  }
}

// Tells when it moves into a queue.
struct QueuedItem {
  std::shared_ptr<int> buffer;
  std::atomic<bool>* queued = nullptr;
  QueuedItem(std::shared_ptr<int> held, std::atomic<bool>* flag)
      : buffer(std::move(held)), queued(flag) {}
  QueuedItem(QueuedItem&& other) noexcept : buffer(std::move(other.buffer)), queued(other.queued) {
    if (queued)
      *queued = true;
  }
};

void a_full_queue_releases_the_item_of_a_blocked_stage() {
  simaai::neat::pipeline_internal::pipeline_benchmark_detail::Handoff<QueuedItem> handoff;
  std::vector<std::weak_ptr<int>> buffers;
  const auto lend = [&] {
    auto buffer = std::make_shared<int>(0);
    buffers.push_back(buffer);
    return buffer;
  };
  for (std::size_t i = 0; i < handoff.kCapacity; ++i)
    require(handoff.put({lend(), nullptr}), "a queue with room must accept an item");
  std::atomic<bool> queued{false};
  bool accepted = true;
  auto last = lend();
  std::thread blocked([&] { accepted = handoff.put({std::move(last), &queued}); });
  const auto deadline = Clock::now() + std::chrono::seconds(20);
  while (!queued && Clock::now() < deadline)
    sleep_ms(1);
  handoff.abort();
  handoff.release();
  const bool all_released =
      std::all_of(buffers.begin(), buffers.end(), [](const auto& b) { return b.expired(); });
  blocked.join();

  require(queued, "the item of a blocked stage must be in the queue");
  require(all_released, "release must reach the item of a blocked stage");
  require(!accepted, "put must report the failed pass");
}

void a_failed_pass_takes_no_waiting_item() {
  simaai::neat::pipeline_internal::pipeline_benchmark_detail::Handoff<int> handoff;
  std::atomic<bool> failed{false};
  handoff.put(1);
  handoff.put(2);
  require(handoff.take(failed) == 1, "items must leave in order");
  failed = true;
  require(!handoff.take(failed), "no item may leave after a failure, even before the abort");
}

void throughput_samples_saturate() {
  simaai::neat::pipeline_internal::PipelineBenchmarkTimes times;
  times.latency_ms = {1.0};
  times.stage_ms = {{1.0}};
  times.throughput_samples = std::int64_t{std::numeric_limits<int>::max()} + 1;
  times.throughput_duration_ms = 1000.0;

  const BenchmarkReport report =
      simaai::neat::pipeline_internal::build_pipeline_benchmark_report({"model"}, times, 1);

  require(report.throughput_samples == std::numeric_limits<int>::max(),
          "throughput_samples must stop at INT_MAX");
  require(report.fps == 2147483648.0, "fps must use the full count");
}

void first_stage_and_reset_errors_end_the_throughput_pass() {
  std::atomic<bool> in_throughput_pass{false};
  std::string failing = "stage";
  const std::vector<PipelineStage> stages = {
      {"model",
       [&](Sample s) {
         if (!in_latency_pass()) {
           in_throughput_pass = true;
           if (failing == "stage")
             throw std::runtime_error("stage failed");
         }
         return s;
       }},
      {"boxes", [](Sample s) { return s; }},
  };
  PipelineBenchmarkOptions options = quick_options(0, 1000);
  options.sequences = {frames(0, 2)};
  options.reset = [&] {
    if (failing == "reset" && in_throughput_pass)
      throw std::runtime_error("reset failed");
  };
  options.cancel = [] { throw std::runtime_error("cancel failed"); };

  for (const char* source : {"stage", "reset"}) {
    failing = source;
    in_throughput_pass = false;
    std::string message;
    try {
      simaai::neat::benchmark_pipeline(stages, options);
    } catch (const std::runtime_error& error) {
      message = error.what();
    }
    require(message == failing + " failed", "the first error must be the one rethrown");
  }
}

void invalid_options_are_refused() {
  int calls = 0;
  const PipelineStage counted{"model", [&](Sample s) {
                                ++calls;
                                return s;
                              }};
  const auto refused = [&](std::vector<PipelineStage> stages,
                           const std::function<void(PipelineBenchmarkOptions&)>& change,
                           const std::string& fragment) {
    PipelineBenchmarkOptions options = quick_options(0, 1);
    options.sequences = {frames(0, 1)};
    change(options);
    require_neat_error([&] { simaai::neat::benchmark_pipeline(stages, options); },
                       "misconfig.option_out_of_range", fragment);
  };
  const auto keep = [](PipelineBenchmarkOptions&) {};

  refused({}, keep, "stages must not be empty");
  refused({counted, {"", counted.run}}, keep, "needs a name");
  refused({counted, counted}, keep, "'model' is used twice");
  refused({counted, {"post", {}}}, keep, "'post' has no run function");
  refused({counted}, [](auto& o) { o.sequences.clear(); }, "at least one sequence");
  refused({counted}, [](auto& o) { o.sequences.push_back({}); }, "sequence 1 is empty");
  refused({counted}, [](auto& o) { o.num_samples = 0; }, "num_samples must be > 0");
  refused({counted}, [](auto& o) { o.min_duration_ms = -1; }, "min_duration_ms must be >= 0");
  refused({counted}, [](auto& o) { o.warmup_samples = -1; }, "warmup_samples must be >= 0");
  require(calls == 0, "refused options must not run any stage");

  const PipelineBenchmarkOptions defaults;
  require(defaults.num_samples == 100 && defaults.min_duration_ms == 10000 &&
              defaults.warmup_samples == 100 && defaults.sequences.empty() && !defaults.reset &&
              !defaults.cancel,
          "option defaults");
}

void kpis_do_not_need_telemetry() {
  const std::vector<PipelineStage> stages = {{"model", [](Sample s) {
                                                sleep_ms(1);
                                                return s;
                                              }}};
  PipelineBenchmarkOptions options = quick_options(1, 5);
  options.sequences = {frames(0, 1)};

  const BenchmarkReport report = simaai::neat::benchmark_pipeline(stages, options);

  require(report.latency_ms >= 1.0 && report.fps > 0.0, "KPIs must not depend on Sentinel");
  require(!report.telemetry.status.empty(), "telemetry.status must say what happened");
  if (report.telemetry.status != "ok")
    require(report.avg_power_watts == 0.0 && report.peak_power_watts == 0.0 &&
                report.energy_joules == 0.0,
            "without telemetry the power fields stay zero");
}

} // namespace

RUN_TEST("unit_pipeline_benchmark_test", ([] {
           two_connected_stages_count_each_result_once();
           warmup_is_excluded();
           passes_last_at_least_min_duration();
           stage_rows_add_up();
           push_and_pull_stages_keep_six_inputs_in_flight();
           stateful_sequence_matches_manual_run();
           without_reset_state_continues();
           stage_error_in_latency_pass_propagates();
           stage_error_in_throughput_pass_joins_and_cancels();
           stage_error_while_draining_cancels();
           stage_error_releases_the_outputs_pull_waits_for();
           cancel_runs_after_every_waiting_item_is_released();
           telemetry_covers_the_throughput_window();
           telemetry_stays_inside_the_throughput_window();
           a_full_queue_releases_the_item_of_a_blocked_stage();
           a_failed_pass_takes_no_waiting_item();
           throughput_samples_saturate();
           first_stage_and_reset_errors_end_the_throughput_pass();
           invalid_options_are_refused();
           kpis_do_not_need_telemetry();
         }));
