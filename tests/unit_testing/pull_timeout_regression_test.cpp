#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/runtime/RunCore.h"
#include "support/legacy_input_memory_policy.h"
#include "test_main.h"
#include "test_utils.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

namespace {

using namespace simaai::neat;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

int elapsed_ms(std::chrono::steady_clock::time_point start,
               std::chrono::steady_clock::time_point end) {
  return static_cast<int>(
      std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
}

void require_timeout_window(const char* op_name, int measured_ms, int timeout_ms) {
  const int lower_bound = timeout_ms - 40;
  const int upper_bound = timeout_ms + 700;
  if (measured_ms < lower_bound || measured_ms > upper_bound) {
    std::ostringstream oss;
    oss << op_name << " timeout outside expected window: measured=" << measured_ms
        << "ms, expected=[" << lower_bound << "," << upper_bound << "] for timeout=" << timeout_ms
        << "ms";
    throw std::runtime_error(oss.str());
  }
}

Run build_seedless(Graph& graph, bool delayed) {
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::RGB;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  graph.add(nodes::Input("in", input));
  if (delayed) {
    graph.custom("identity sleep-time=1600000");
  }
  graph.add(nodes::Output("out", OutputOptions::EveryFrame(2)));
  RunOptions options;
  options.output_memory = OutputMemory::Owned;
  options.startup_preflight = false;
  options.input_timeout_ms = 2000;
  return graph.build(options);
}

const std::atomic<bool>& lazy_output_built(const Run& run) {
  const auto core = run_internal::core(run);
  const auto& execution = core->graph_execution();
  const auto node = execution.plan.named_outputs.at("out").node;
  const auto segment = execution.node_to_pipeline.find(node);
  require(!execution.direct_sink_nodes.contains(node) &&
              segment != execution.node_to_pipeline.end(),
          "Test output must use a lazy pipeline segment");
  return execution.pipelines.at(segment->second)->transport.built;
}

void require_graph_timeout(const Run& run, bool named, PullStatus status, const Sample& sample,
                           const PullError& error) {
  require(status == PullStatus::Timeout && sample.empty(), "Expected no sample on graph timeout");
  const char* message = named
                            ? "[runtime.pull] Run::pull(\"out\"): timeout waiting for graph output"
                            : "[runtime.pull] Run::pull: timeout waiting for graph output";
  require(error.code == "runtime.pull" && error.message == message && !error.report,
          "Graph timeout lost its structured diagnostic");
  require(run.running() && run.last_error().empty(), "Graph timeout recorded a terminal error");
}

void expect_empty_pull(Run& run, const char* phase, bool named, int timeout_ms) {
  Sample sample;
  PullError error;
  const auto start = Clock::now();
  const auto status =
      named ? run.pull("out", timeout_ms, sample, &error) : run.pull(timeout_ms, sample, &error);
  const int measured_ms = elapsed_ms(start, Clock::now());
  std::cout << phase << (named ? " named" : " default") << " request_ms=" << timeout_ms
            << " elapsed_ms=" << measured_ms << '\n';
  require_graph_timeout(run, named, status, sample, error);
  require_timeout_window(phase, measured_ms, timeout_ms);
}

void require_next_frame(Run& run, const Tensor& expected, int timeout_ms) {
  Sample output;
  PullError error;
  const auto status = run.pull("out", timeout_ms, output, &error);
  require(status == PullStatus::Ok && error.code.empty() && error.message.empty() && !error.report,
          "Expected one frame after the first push");
  const auto tensors = tensors_from_sample(output);
  require(tensors.size() == 1 &&
              tensors.front().copy_payload_bytes() == expected.copy_payload_bytes(),
          "Pull did not return the original input bytes");
}

// The remaining budget is below 1 ms by the first wait; it is rounded up, not turned into a poll.
void expect_short_pull_waits(Run& run, const char* phase) {
  Sample sample;
  PullError error;
  const auto start = Clock::now();
  const auto status = run.pull("out", 1, sample, &error);
  const auto elapsed = Clock::now() - start;
  std::cout << phase << " request_ms=1 elapsed_us="
            << std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count() << '\n';
  require_graph_timeout(run, true, status, sample, error);
  require(elapsed >= 1ms, std::string(phase) + ": a 1 ms pull returned before its deadline");
}

void remaining_budget_rounds_up() {
  const auto now = Clock::now();
  require(runtime::timeout_ms_until(now + 1ns, now) == 1 &&
              runtime::timeout_ms_until(now + 2ms, now) == 2 &&
              runtime::timeout_ms_until(now + 2ms + 1ns, now) == 3,
          "A positive remainder must round up to whole milliseconds");
  require(runtime::timeout_ms_until(now, now) == 0 &&
              runtime::timeout_ms_until(now - 1ms, now) == 0,
          "A reached deadline must leave no wait");
}

void seedless_pull_respects_timeout() {
  Graph graph;
  auto run = build_seedless(graph, false);
  const auto& built = lazy_output_built(run);
  require(!built.load(std::memory_order_acquire), "Seedless graph output is already built");

  const auto check_empty = [&](const char* phase) {
    expect_empty_pull(run, phase, true, 0);
    expect_empty_pull(run, phase, true, 100);
    expect_empty_pull(run, phase, false, 0);
    expect_empty_pull(run, phase, false, 50);
    expect_short_pull_waits(run, phase);
  };
  check_empty("cold");
  check_empty("cold repeat");
  require(!built.load(std::memory_order_acquire), "Empty pulls built the output segment");

  const Tensor input = make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x44);
  require(run.try_push("in", TensorList{input}), "Seedless graph rejected its first frame");
  require_next_frame(run, input, 1000);
  check_empty("warm");
  run.close();
}

void lazy_build_shares_pull_deadline() {
  Graph graph;
  auto run = build_seedless(graph, true);
  const auto& built = lazy_output_built(run);
  require(!built.load(std::memory_order_acquire), "Delayed graph output is already built");
  const TensorList payload{make_color_tensor(32, 24, ImageSpec::PixelFormat::RGB, 0x93)};
  // Leave about 1200 ms for the build so the frame arrives after the shared deadline
  // but within a restarted queue wait.
  constexpr int timeout_ms = 2000;
  const auto start = Clock::now();
  auto producer = std::async(std::launch::async, [&] {
    std::this_thread::sleep_until(start + 800ms);
    require(run.try_push("in", payload), "Delayed producer could not push its frame");
    require(built.load(std::memory_order_acquire), "Delayed push did not build the output segment");
    return Clock::now();
  });

  Sample sample;
  PullError error;
  const auto pull_start = Clock::now();
  const auto status = run.pull("out", timeout_ms, sample, &error);
  const auto pull_end = Clock::now();
  const auto push_complete = producer.get();
  const int measured_ms = elapsed_ms(pull_start, pull_end);
  const int built_ms = elapsed_ms(pull_start, push_complete);
  std::cout << "delayed request_ms=" << timeout_ms << " elapsed_ms=" << measured_ms
            << " push_complete_ms=" << built_ms << " status=" << static_cast<int>(status) << '\n';
  require(pull_start < push_complete && push_complete < pull_end && built_ms < timeout_ms,
          "Delayed push must complete during the first pull and before its deadline");
  require_graph_timeout(run, true, status, sample, error);
  require_timeout_window("shared build and pull deadline", measured_ms, timeout_ms);
  require_next_frame(run, payload.front(), 5000);
  expect_empty_pull(run, "delayed drained", true, 0);
  run.close();
}

constexpr graph::NodeId kDirectSink = 3;

struct DirectSinkRun {
  std::shared_ptr<runtime::RunCore> core = runtime::RunCore::create_graph_compat();
  std::shared_ptr<runtime::GraphSinkQueue> sink = std::make_shared<runtime::GraphSinkQueue>(
      0, nullptr, runtime::GraphSinkQueue::Delivery::Owned);

  DirectSinkRun() {
    auto& execution = core->graph_execution();
    execution.plan.named_outputs.emplace(
        "out", runtime::Endpoint{runtime::Endpoint::Kind::GraphSink, kDirectSink});
    execution.sinks.emplace(kDirectSink, sink);
  }

  void enqueue(std::int64_t frame_id) const {
    runtime::RuntimeSinkQueueMsg message;
    message.sample.frame_id = frame_id;
    require(sink->push(std::move(message), 0), "Direct sink rejected its frame");
  }

  PullStatus pull(int timeout_ms, Sample& sample, PullError& error) const {
    return core->pull_named_output("out", timeout_ms, sample, &error);
  }

  void require_closed() const {
    for (const int timeout_ms : {0, -1}) {
      Sample sample;
      PullError error;
      require(pull(timeout_ms, sample, error) == PullStatus::Closed,
              "A drained output did not report Closed");
    }
  }

  void require_last_frame(std::int64_t frame_id) const {
    Sample sample;
    PullError error;
    require(pull(0, sample, error) == PullStatus::Ok && sample.frame_id == frame_id,
            "The last queued frame was not returned after the output closed");
    require_closed();
  }
};

// Waits for a queue counter that the pulling thread advances; the bound only stops a hang.
template <class Predicate> void wait_for_queue(Predicate&& reached, const char* what) {
  const auto deadline = Clock::now() + 10s;
  while (!reached()) {
    require(Clock::now() < deadline, what);
    std::this_thread::yield();
  }
}

// Runs before the pulling future joins, so a failed check cannot leave that pull blocked.
template <class Cleanup> struct ScopeExit {
  Cleanup cleanup;
  ~ScopeExit() {
    cleanup();
  }
};

// The last reserved item of a closed queue goes to one waiter; every other waiter sees the end.
void closed_queue_restore_wakes_every_waiter() {
  graph::runtime::BlockingQueue<int> queue;
  require(queue.push(7, 0), "The queue rejected its item");
  int reserved = 0;
  Clock::time_point stamp;
  require(queue.pop_with_restore_reservation(reserved, stamp, 0), "Could not reserve the item");
  queue.close();
  std::atomic<int> started{0};
  const auto wait_for_item = [&] {
    started.fetch_add(1);
    int item = 0;
    const bool popped = queue.pop(item, -1);
    return std::pair{popped, item};
  };
  std::future<std::pair<bool, int>> first;
  std::future<std::pair<bool, int>> second;
  // Runs before the futures join: an outstanding reservation keeps waiters of a closed queue
  // asleep, so it is released before the queue is closed again.
  bool restored = false;
  const ScopeExit wake{[&] {
    if (!restored) {
      (void)queue.release_restore_reservation(stamp);
    }
    queue.close();
  }};
  first = std::async(std::launch::async, wait_for_item);
  second = std::async(std::launch::async, wait_for_item);
  wait_for_queue([&] { return started.load() == 2; }, "The waiters never started");
  std::this_thread::sleep_for(20ms);
  restored = queue.restore_reserved_front(std::move(reserved), stamp);
  require(restored, "A reserved item could not be put back after the queue closed");
  require(first.wait_for(10s) == std::future_status::ready &&
              second.wait_for(10s) == std::future_status::ready,
          "A waiter slept on after the last item of a closed queue was taken");
  const auto [first_popped, first_item] = first.get();
  const auto [second_popped, second_item] = second.get();
  require(first_popped != second_popped && (first_popped ? first_item : second_item) == 7,
          "One waiter must get the item and the other the end of the queue");
}

void close_after_miss_keeps_last_frame() {
  const DirectSinkRun run;
  // The pull checks for errors after an empty pop: holding that lock parks it right there.
  std::unique_lock<std::mutex> errors(run.core->error_mu);
  auto missed = std::async(std::launch::async, [&] {
    Sample sample;
    PullError error;
    const auto status = run.pull(0, sample, error);
    return std::pair{status, error.message};
  });
  const ScopeExit unlock{[&] {
    if (errors.owns_lock()) {
      errors.unlock();
    }
  }};
  wait_for_queue([&] { return run.sink->stats().pop_timeout_count == 1U; },
                 "The pull never missed the empty queue");
  run.enqueue(41);
  run.sink->close();
  errors.unlock();
  const auto [status, message] = missed.get();
  require(status == PullStatus::Timeout &&
              message == "[runtime.pull] Run::pull(\"out\"): timeout waiting for graph output",
          "A pull reported Closed while the last frame was still queued");
  run.require_last_frame(41);
}

// A reservation is a frame another pull of this output is still delivering; it may come back.
void close_keeps_reserved_frame() {
  {
    const DirectSinkRun run;
    run.enqueue(42);
    std::chrono::steady_clock::time_point stamp;
    auto reserved = run.core->graph_pull_msg(kDirectSink, 0, &stamp);
    require(reserved.has_value(), "Could not reserve the queued frame");
    run.sink->close();
    Sample sample;
    PullError error;
    require(run.pull(0, sample, error) == PullStatus::Timeout,
            "A poll reported Closed while a frame was reserved");
    require(run.core->graph_restore_reserved_sink_front(kDirectSink, std::move(*reserved), stamp),
            "A reserved frame could not be put back after the output closed");
    run.require_last_frame(42);
  }

  const DirectSinkRun run;
  run.enqueue(43);
  std::chrono::steady_clock::time_point stamp;
  auto reserved = run.core->graph_pull_msg(kDirectSink, 0, &stamp);
  require(reserved.has_value(), "Could not reserve the queued frame");
  run.sink->close();
  std::atomic<bool> started{false};
  auto waiting = std::async(std::launch::async, [&] {
    Sample sample;
    PullError error;
    started = true;
    const auto status = run.pull(-1, sample, error);
    return std::pair{status, sample.frame_id};
  });
  bool settled = false;
  const ScopeExit settle{[&] {
    if (!settled) {
      (void)run.sink->release_restore_reservation(stamp);
    }
  }};
  // A pull that started before the frame was put back must still deliver it.
  wait_for_queue([&] { return started.load(); }, "The unbounded pull never started");
  std::this_thread::sleep_for(20ms);
  settled = run.core->graph_restore_reserved_sink_front(kDirectSink, std::move(*reserved), stamp);
  require(settled, "A reserved frame could not be put back after the output closed");
  const auto [status, frame_id] = waiting.get();
  require(status == PullStatus::Ok && frame_id == 43,
          "An unbounded pull did not deliver the reserved frame");
  run.require_closed();
}

// A finite pull on a closed output waits for a frame that another pull has reserved. The budget
// is shorter than one retry pause, and the reservation is settled while the pull waits. A board
// under load can settle it after the deadline, which proves nothing, so that attempt is repeated.
template <class Settle, class Check>
void settle_reservation_during_short_pull(Settle&& settle, Check&& check) {
  constexpr auto kBudget = 45ms;
  for (int attempt = 0; attempt < 20; ++attempt) {
    const DirectSinkRun run;
    run.enqueue(44);
    std::chrono::steady_clock::time_point stamp;
    auto reserved = run.core->graph_pull_msg(kDirectSink, 0, &stamp);
    require(reserved.has_value(), "Could not reserve the queued frame");
    run.sink->close();
    std::promise<Clock::time_point> started;
    auto pull_started = started.get_future();
    auto waiting = std::async(std::launch::async, [&] {
      Sample sample;
      PullError error;
      started.set_value(Clock::now());
      const auto status = run.pull(static_cast<int>(kBudget.count()), sample, error);
      return std::pair{status, sample.frame_id};
    });
    const auto deadline = pull_started.get() + kBudget;
    std::this_thread::sleep_for(10ms);
    settle(run, std::move(*reserved), stamp);
    const bool before_deadline = Clock::now() < deadline;
    const auto [status, frame_id] = waiting.get();
    if (before_deadline) {
      check(run, status, frame_id);
      return;
    }
  }
  throw std::runtime_error("The reservation was never settled before the pull's deadline");
}

void close_keeps_reserved_frame_for_short_pull() {
  settle_reservation_during_short_pull(
      [](const DirectSinkRun& run, runtime::RuntimeSinkQueueMsg&& reserved,
         Clock::time_point stamp) {
        require(
            run.core->graph_restore_reserved_sink_front(kDirectSink, std::move(reserved), stamp),
            "A reserved frame could not be put back after the output closed");
      },
      [](const DirectSinkRun& run, PullStatus status, std::int64_t frame_id) {
        require(status == PullStatus::Ok && frame_id == 44,
                "A finite pull missed a frame put back before its deadline");
        run.require_closed();
      });
  settle_reservation_during_short_pull(
      [](const DirectSinkRun& run, runtime::RuntimeSinkQueueMsg&&, Clock::time_point stamp) {
        require(run.sink->release_restore_reservation(stamp),
                "The reservation could not be released");
      },
      [](const DirectSinkRun&, PullStatus status, std::int64_t) {
        require(status == PullStatus::Closed,
                "A finite pull missed the end of an output released before its deadline");
      });
}

// A pull that can deliver its frame gives the reserved slot back before it takes the loan-stall
// lock. With that lock held, a competing unbounded pull on the closed output still sees the end.
void delivering_pull_frees_slot_before_stall_lock() {
  const DirectSinkRun run;
  run.enqueue(45);
  run.sink->close();
  std::unique_lock<std::mutex> stall(run.core->graph_loan_stall_mu);
  const auto pull = [&] {
    Sample sample;
    PullError error;
    const auto status = run.pull(-1, sample, error);
    return std::pair{status, sample.frame_id};
  };
  std::future<std::pair<PullStatus, std::int64_t>> first;
  std::future<std::pair<PullStatus, std::int64_t>> second;
  // Runs before the futures join: the delivering pull finishes once the lock is free.
  const ScopeExit unlock{[&] {
    if (stall.owns_lock()) {
      stall.unlock();
    }
  }};
  first = std::async(std::launch::async, pull);
  second = std::async(std::launch::async, pull);
  const auto deadline = Clock::now() + 10s;
  std::future<std::pair<PullStatus, std::int64_t>>* ended = nullptr;
  std::future<std::pair<PullStatus, std::int64_t>>* delivering = nullptr;
  while (ended == nullptr) {
    require(Clock::now() < deadline,
            "A competing pull slept on while the delivering pull waited for the stall lock");
    if (first.wait_for(1ms) == std::future_status::ready) {
      ended = &first;
      delivering = &second;
    } else if (second.wait_for(1ms) == std::future_status::ready) {
      ended = &second;
      delivering = &first;
    }
  }
  const auto [ended_status, ended_frame] = ended->get();
  require(ended_status == PullStatus::Closed,
          "The pull that did not get the frame must see the end of the output");
  stall.unlock();
  const auto [status, frame_id] = delivering->get();
  require(status == PullStatus::Ok && frame_id == 45,
          "The other pull did not deliver the last frame");
  run.require_closed();
}

} // namespace

RUN_TEST("pull_timeout_regression_test", [] {
  using namespace simaai::neat;

  close_after_miss_keeps_last_frame();
  close_keeps_reserved_frame();
  close_keeps_reserved_frame_for_short_pull();
  delivering_pull_frees_slot_before_stall_lock();
  closed_queue_restore_wakes_every_waiter();
  remaining_budget_rounds_up();
  seedless_pull_respects_timeout();
  lazy_build_shares_pull_deadline();

  Graph graph;
  InputOptions input_opt;
  input_opt.payload_type = simaai::neat::PayloadType::Image;
  input_opt.format = simaai::neat::FormatTag::RGB;
  input_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  input_opt.max_width = 96;
  input_opt.max_height = 96;
  input_opt.max_depth = 3;
  graph.add(nodes::Input(input_opt));
  graph.add(nodes::Output(OutputOptions::Latest()));

  RunOptions run_opt;
  run_opt.queue_depth = 8;

  const Tensor seed = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x33);
  Run run = graph.build(TensorList{seed}, run_opt);

  const int timeout_ms = 120;
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto out = run.pull(timeout_ms);
    const auto t1 = std::chrono::steady_clock::now();
    require(!out.has_value(), "pull() should timeout with no pending output");
    require_timeout_window("pull()", elapsed_ms(t0, t1), timeout_ms);
  }
  {
    const auto t0 = std::chrono::steady_clock::now();
    TensorList out = run.pull_tensors(timeout_ms);
    const auto t1 = std::chrono::steady_clock::now();
    require(out.empty(), "pull_tensors() should timeout with no pending output");
    require_timeout_window("pull_tensors()", elapsed_ms(t0, t1), timeout_ms);
  }

  for (int i = 0; i < 5; ++i) {
    Tensor input =
        make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, static_cast<uint8_t>(0x40 + i));
    const auto t0 = std::chrono::steady_clock::now();
    TensorList outs = run.run(TensorList{input}, 1000);
    const auto t1 = std::chrono::steady_clock::now();

    require(outs.size() == 1, "run(TensorList) returned wrong tensor count");
    require(elapsed_ms(t0, t1) < 1000, "run(TensorList) exceeded timeout");
  }

  run.stop();

  Graph delayed;
  delayed.add(nodes::Input(input_opt));
  delayed.custom("identity sleep-time=500000");
  delayed.add(nodes::Output(OutputOptions::EveryFrame()));
  RunOptions delayed_opt;
  delayed_opt.preset = RunPreset::Realtime;
  delayed_opt.output_memory = OutputMemory::Owned;
  delayed_opt.startup_preflight = false;
  delayed_opt.input_timeout_ms = 100;
  delayed_opt.advanced.sync_num_buffers_override = 1;

  const auto expect_run_timeout = [&](uint8_t value) {
    try {
      (void)delayed.run(TensorList{make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, value)},
                        delayed_opt);
    } catch (const std::exception& error) {
      require_contains(error.what(), "status=Timeout", "Graph::run failed without a pull timeout");
      return;
    }
    throw std::runtime_error("Graph::run returned late output from the preceding timed-out call");
  };
  expect_run_timeout(0x40);
  // Give an uncancelled first output time to arrive before the next input.
  std::this_thread::sleep_for(std::chrono::milliseconds(650));
  expect_run_timeout(0x80);

  // Multi-buffer prefill can return A after earlier waits timed out. Its cache must be gone
  // before B is submitted, whereas a prefill with no timeout must retain its runner.
  auto prefill = delayed.build_seeded_internal(TensorList{seed}, RunMode::Sync, delayed_opt);
  const auto output = session_test::run_sync_prefill_for_test(prefill, seed, 100, 2);
  require(!prefill.running(), "Successful prefill retained unresolved submissions");
  const auto tensors = tensors_from_sample(output);
  require(tensors.size() == 1 && tensors.front().copy_payload_bytes() == seed.copy_payload_bytes(),
          "Successful prefill returned the wrong input");
  const auto next = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x80);
  prefill = delayed.build_seeded_internal(TensorList{next}, RunMode::Sync, delayed_opt);
  const auto recovered = session_test::run_sync_prefill_for_test(prefill, next, 1000, 2);
  require(prefill.running(), "Prefill without timeouts discarded its runner");
  const auto recovered_tensors = tensors_from_sample(recovered);
  require(recovered_tensors.size() == 1 &&
              recovered_tensors.front().copy_payload_bytes() == next.copy_payload_bytes(),
          "Prefill returned the preceding call's output");
  try {
    (void)session_test::run_sync_prefill_for_test(prefill, seed, 100, 2, true);
    throw std::runtime_error("Warmed prefill unexpectedly completed");
  } catch (const std::exception& error) {
    require_contains(error.what(), "prefill stage produced no output", "Expected prefill timeout");
  }
  require(!prefill.running(), "Failed warmed prefill retained its runner");
});
