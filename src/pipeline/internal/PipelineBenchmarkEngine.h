/**
 * @file
 * @brief The two passes of `benchmark_pipeline()`, shared by C++ and PyNeat (not part of the
 * public API).
 */
#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/ErrorCodes.h"
#include "pipeline/PipelineBenchmark.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/TelemetryMonitorInternal.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace simaai::neat::pipeline_internal {

/// Raw measurements of both passes, before percentiles.
struct PipelineBenchmarkTimes {
  std::vector<double> latency_ms;            ///< End to end, one per measured latency result.
  std::vector<std::vector<double>> stage_ms; ///< Per stage, for the same results.
  std::int64_t throughput_samples = 0;
  double throughput_duration_ms = 0.0;
  Telemetry telemetry;
};

/// Percentiles, fps and power of `times`; `names` label the stage rows.
BenchmarkReport build_pipeline_benchmark_report(const std::vector<std::string>& names,
                                                PipelineBenchmarkTimes times, int num_samples);

namespace pipeline_benchmark_detail {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point from, Clock::time_point to) {
  return std::chrono::duration<double, std::milli>(to - from).count();
}

[[noreturn]] inline void refuse(const std::string& summary) {
  error_util::throw_session_error(error_codes::kOptionOutOfRange, "benchmark_pipeline: " + summary);
}

// Replays the sequences in order and starts again at the first after the last.
template <class Item> class InputCursor {
public:
  explicit InputCursor(const std::vector<std::vector<Item>>& sequences) : sequences_(sequences) {}

  bool starts_sequence() const {
    return index_ == 0;
  }

  Item next() {
    Item item = sequences_[sequence_][index_];
    if (++index_ == sequences_[sequence_].size()) {
      index_ = 0;
      sequence_ = (sequence_ + 1) % sequences_.size();
    }
    return item;
  }

private:
  const std::vector<std::vector<Item>>& sequences_;
  std::size_t sequence_ = 0;
  std::size_t index_ = 0;
};

// Queue between two stage threads. A push and a pull stage keep up to kCapacity + 2 inputs in a
// runner with the default queue_depth of 4, unless waiting items hold that runner's outputs.
template <class Item> class Handoff {
public:
  static constexpr std::size_t kCapacity = 4;

  /// False when the queue is closed or the pass failed; the item is dropped. An item without room
  /// is queued before the wait, so `release()` reaches it too.
  bool put(Item item) {
    std::unique_lock lock(mu_);
    if (closed_ || aborted_)
      return false;
    items_.push_back(std::move(item));
    ready_.notify_one();
    space_.wait(lock, [&] { return items_.size() <= kCapacity || closed_ || aborted_; });
    return !aborted_;
  }

  /// Empty when the producer closed and nothing is left, or when the pass failed. `failed` is set
  /// before the queues are aborted one by one.
  std::optional<Item> take(const std::atomic<bool>& failed) {
    std::optional<Item> item;
    {
      std::unique_lock lock(mu_);
      ready_.wait(lock, [&] { return !items_.empty() || closed_ || aborted_; });
      if (failed || aborted_ || items_.empty())
        return std::nullopt;
      item.emplace(std::move(items_.front()));
      items_.pop_front();
    }
    space_.notify_one();
    return item;
  }

  void close() {
    {
      std::lock_guard lock(mu_);
      closed_ = true;
    }
    ready_.notify_all();
    space_.notify_all();
  }

  /// No waiting item leaves the queue after this.
  void abort() {
    {
      std::lock_guard lock(mu_);
      aborted_ = true;
    }
    ready_.notify_all();
    space_.notify_all();
  }

  /// Releases the items of an aborted queue: an upstream `pull()` may be waiting for their buffers.
  void release() {
    std::deque<Item> dropped;
    std::lock_guard lock(mu_);
    dropped.swap(items_);
  }

private:
  std::mutex mu_;
  std::condition_variable ready_;
  std::condition_variable space_;
  std::deque<Item> items_;
  bool closed_ = false;
  bool aborted_ = false;
};

template <class Item>
void validate(const std::vector<std::string>& names,
              const std::vector<const std::function<Item(Item)>*>& runs,
              const std::vector<std::vector<Item>>& sequences,
              const PipelineBenchmarkOptions& options) {
  if (names.empty())
    refuse("stages must not be empty");
  std::set<std::string> seen;
  for (std::size_t s = 0; s < names.size(); ++s) {
    if (names[s].empty())
      refuse("stage " + std::to_string(s) + " needs a name");
    if (!seen.insert(names[s]).second)
      refuse("stage name '" + names[s] + "' is used twice");
    if (!*runs[s])
      refuse("stage '" + names[s] + "' has no run function");
  }
  if (sequences.empty())
    refuse("sequences must hold at least one sequence of inputs");
  for (std::size_t i = 0; i < sequences.size(); ++i) {
    if (sequences[i].empty())
      refuse("sequence " + std::to_string(i) + " is empty");
  }
  if (options.num_samples <= 0)
    refuse("num_samples must be > 0");
  if (options.min_duration_ms < 0)
    refuse("min_duration_ms must be >= 0");
  if (options.warmup_samples < 0)
    refuse("warmup_samples must be >= 0");
}

// All stages on the calling thread, one input in flight.
template <class Item>
void latency_pass(const std::vector<const std::function<Item(Item)>*>& runs,
                  const std::vector<std::vector<Item>>& sequences,
                  const PipelineBenchmarkOptions& options, PipelineBenchmarkTimes& times) {
  const std::size_t stage_count = runs.size();
  const auto num_samples = static_cast<std::size_t>(options.num_samples);
  const auto min_duration = std::chrono::milliseconds(options.min_duration_ms);
  times.latency_ms.reserve(num_samples);
  times.stage_ms.assign(stage_count, {});
  for (auto& samples : times.stage_ms)
    samples.reserve(num_samples);
  std::vector<Clock::time_point> stamps(stage_count + 1);
  InputCursor<Item> cursor(sequences);

  if (options.reset)
    options.reset();
  std::int64_t completed = 0;
  auto min_end = Clock::now() + min_duration;
  for (;;) {
    if (cursor.starts_sequence() && completed > 0 && options.reset)
      options.reset();
    {
      Item item = cursor.next();
      stamps[0] = Clock::now();
      for (std::size_t s = 0; s < stage_count; ++s) {
        item = (*runs[s])(std::move(item));
        stamps[s + 1] = Clock::now();
      }
    } // Releasing the result is not timed.
    if (++completed <= options.warmup_samples) {
      if (completed == options.warmup_samples)
        min_end = stamps.back() + min_duration;
      continue;
    }
    times.latency_ms.push_back(elapsed_ms(stamps.front(), stamps.back()));
    for (std::size_t s = 0; s < stage_count; ++s)
      times.stage_ms[s].push_back(elapsed_ms(stamps[s], stamps[s + 1]));
    if (times.latency_ms.size() >= num_samples && stamps.back() >= min_end)
      return;
  }
}

struct NoThreadScope {};

// One thread per stage; the calling thread feeds inputs and runs `reset` and `cancel`.
template <class Item, class ThreadScope>
void throughput_pass(const std::vector<const std::function<Item(Item)>*>& runs,
                     const std::vector<std::vector<Item>>& sequences,
                     const PipelineBenchmarkOptions& options, PipelineBenchmarkTimes& times,
                     TelemetryMonitor monitor = {}) {
  const std::size_t stage_count = runs.size();
  const std::int64_t warmup = options.warmup_samples;
  const auto min_duration = std::chrono::milliseconds(options.min_duration_ms);
  std::vector<Handoff<Item>> handoffs(stage_count);
  internal::TelemetryMonitorAccess::prepare_benchmark(monitor);

  std::mutex mu;
  std::condition_variable progressed;
  std::int64_t completed = 0; // Results of the last stage; guarded by `mu`.
  std::exception_ptr error;   // First failure; guarded by `mu`.
  bool aborted = false;       // The waiting items of a failed pass are released; guarded by `mu`.
  bool drained = false;       // The last stage finished every input; guarded by `mu`.
  std::atomic<bool> failed{false}; // Set with `error`.
  std::atomic<bool> stop{false};   // Feed no more inputs.
  // Written by the last stage thread, or before the first input without warm-up; read after join.
  Clock::time_point window_start;
  Clock::time_point window_end;
  std::int64_t counted = 0;

  const auto fail = [&](std::exception_ptr failure) {
    {
      std::lock_guard lock(mu);
      if (error)
        return; // The first failure does the rest.
      error = std::move(failure);
      failed = true;
      stop = true;
    }
    for (auto& handoff : handoffs)
      handoff.abort();
    for (auto& handoff : handoffs)
      handoff.release();
    {
      std::lock_guard lock(mu);
      aborted = true;
    }
    progressed.notify_all();
  };

  const auto run_stage = [&](std::size_t s) {
    [[maybe_unused]] ThreadScope scope;
    try {
      while (auto item = handoffs[s].take(failed)) {
        Item out = (*runs[s])(std::move(*item));
        item.reset();
        if (!handoffs[s + 1].put(std::move(out)))
          return;
      }
      handoffs[s + 1].close();
    } catch (...) {
      fail(std::current_exception());
    }
  };

  const auto run_last_stage = [&] {
    [[maybe_unused]] ThreadScope scope;
    try {
      const std::size_t s = stage_count - 1;
      std::int64_t done = 0;
      bool window_open = warmup == 0;
      while (auto item = handoffs[s].take(failed)) {
        {
          Item result = (*runs[s])(std::move(*item));
          const auto now = Clock::now();
          if (++done == warmup) {
            window_start = now;
            internal::TelemetryMonitorAccess::arm_benchmark(monitor);
            window_open = true;
          } else if (window_open && done > warmup) {
            ++counted;
            if (counted >= options.num_samples && now - window_start >= min_duration) {
              // Seal first, so that no sample from after the fps window counts.
              internal::TelemetryMonitorAccess::seal_benchmark(monitor);
              window_end = Clock::now();
              window_open = false;
              // Wake the calling thread now, whether it waits before a reset or for room, so that
              // it reads the last samples while this thread releases the result and drains.
              {
                std::lock_guard lock(mu);
                stop = true;
              }
              progressed.notify_one();
              handoffs[0].close();
            }
          }
          item.reset();
        } // The result is released after the window decision and before it counts as completed.
        {
          std::lock_guard lock(mu);
          ++completed;
        }
        progressed.notify_one();
      }
      {
        std::lock_guard lock(mu);
        drained = true;
      }
      progressed.notify_one();
    } catch (...) {
      fail(std::current_exception());
    }
  };

  std::vector<std::thread> threads;
  try {
    threads.reserve(stage_count);
    for (std::size_t s = 0; s + 1 < stage_count; ++s)
      threads.emplace_back(run_stage, s);
    threads.emplace_back(run_last_stage);
    if (options.reset)
      options.reset();
    if (warmup == 0) {
      window_start = Clock::now();
      internal::TelemetryMonitorAccess::arm_benchmark(monitor);
    }
    InputCursor<Item> cursor(sequences);
    std::int64_t fed = 0;
    while (!stop) {
      if (cursor.starts_sequence() && fed > 0 && options.reset) {
        std::unique_lock lock(mu);
        progressed.wait(lock, [&] { return completed == fed || stop; });
        if (stop)
          break;
        lock.unlock();
        options.reset();
      }
      if (!handoffs[0].put(cursor.next()))
        break;
      ++fed;
    }
    // Read the last samples now: Sentinel's cache may drop them during a long drain. The stages
    // keep draining meanwhile, so a stage that waits for a free output buffer does not time out.
    if (!failed)
      times.telemetry = monitor.stop();
  } catch (...) {
    fail(std::current_exception());
  }

  // A stage can still fail on the last inputs, so decide about `cancel` only after the drain. After
  // a failure, wait until every queue is empty and closed to new items. A stage that took its item
  // before the failure may still be running it; `cancel` is there to end that call.
  {
    std::unique_lock lock(mu);
    progressed.wait(lock, [&] { return error ? aborted : drained; });
  }
  if (failed && options.cancel) {
    try {
      options.cancel();
    } catch (...) {
      // The first failure is the one reported.
    }
  }
  for (auto& thread : threads)
    thread.join();
  if (error)
    std::rethrow_exception(error);

  times.throughput_samples = counted;
  times.throughput_duration_ms = elapsed_ms(window_start, window_end);
}

} // namespace pipeline_benchmark_detail

/**
 * @brief `benchmark_pipeline()` over any item type: `Sample` in C++, Python objects in PyNeat.
 *
 * `runs[s]` is stage `s`'s function and `sequences` holds the inputs; `options.sequences` is not
 * read. Copying an `Item` must be safe on the calling thread, and moving and destroying one on
 * any harness thread. Each stage thread holds one `ThreadScope` from start to end.
 */
template <class Item, class ThreadScope = pipeline_benchmark_detail::NoThreadScope>
BenchmarkReport run_pipeline_benchmark(const std::vector<std::string>& names,
                                       const std::vector<const std::function<Item(Item)>*>& runs,
                                       const std::vector<std::vector<Item>>& sequences,
                                       const PipelineBenchmarkOptions& options) {
  pipeline_benchmark_detail::validate(names, runs, sequences, options);
  PipelineBenchmarkTimes times;
  pipeline_benchmark_detail::latency_pass(runs, sequences, options, times);
  pipeline_benchmark_detail::throughput_pass<Item, ThreadScope>(runs, sequences, options, times);
  return build_pipeline_benchmark_report(names, std::move(times), options.num_samples);
}

} // namespace simaai::neat::pipeline_internal
