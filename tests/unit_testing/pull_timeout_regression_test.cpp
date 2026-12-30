#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "model_archive_test_utils.h"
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

struct WaitInterrupted {};

thread_local int checks = 0;

void interrupt_once() {
  if (++checks == 1)
    throw WaitInterrupted{};
}

template <typename Notify, typename Wait>
void require_prompt_wake(const char* name, Notify notify, Wait wait) {
  using namespace std::chrono_literals;
  using Clock = std::chrono::steady_clock;
  checks = 0;
  const simaai::neat::run_internal::WaitInterruptScope interrupt([] { ++checks; });
  Clock::time_point notified;
  std::jthread producer([&] {
    std::this_thread::sleep_for(250ms);
    notified = Clock::now();
    notify();
  });
  wait();
  const auto returned = Clock::now();
  producer.join();
  require(checks > 0, std::string(name) + " never checked for interrupts");
  require(returned >= notified && returned - notified < 100ms,
          std::string(name) + " did not wake on notification");
}

template <typename Call>
void require_interrupted(const char* name, Call&& call,
                         std::chrono::seconds limit = std::chrono::seconds(1)) {
  checks = 0;
  const simaai::neat::run_internal::WaitInterruptScope interrupt(interrupt_once);
  const auto start = std::chrono::steady_clock::now();
  try {
    call();
  } catch (const WaitInterrupted&) {
    simaai::neat::run_internal::check_wait_interrupt();
    require(checks == 1, "another interrupt check ran during unwinding");
    require(std::chrono::steady_clock::now() - start < limit,
            std::string(name) + " was interrupted late");
    return;
  }
  throw std::runtime_error(std::string(name) + " was not interrupted");
}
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
  std::shared_ptr<runtime::GraphSinkQueue> sink;

  explicit DirectSinkRun(
      runtime::GraphSinkQueue::Delivery delivery = runtime::GraphSinkQueue::Delivery::Owned)
      : sink(std::make_shared<runtime::GraphSinkQueue>(0, nullptr, delivery)) {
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
// Only a loan-capable sink reserves the slot; an owned pull takes neither the slot nor the lock.
void delivering_pull_frees_slot_before_stall_lock() {
  const DirectSinkRun run(runtime::GraphSinkQueue::Delivery::PreserveDmaBuf);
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

  require_interrupted("pull()", [&] { (void)run.pull(); });

  for (int i = 0; i < 5; ++i) {
    Tensor input =
        make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, static_cast<uint8_t>(0x40 + i));
    const auto t0 = std::chrono::steady_clock::now();
    TensorList outs = run.run(TensorList{input}, 1000);
    const auto t1 = std::chrono::steady_clock::now();

    require(outs.size() == 1, "run(TensorList) returned wrong tensor count");
    require(elapsed_ms(t0, t1) < 1000, "run(TensorList) exceeded timeout");
  }

  {
    const run_internal::WaitInterruptScope interrupt(
        run_internal::core(run).get(),
        [](void* context, const run_internal::TryFinishPull& finish) {
          auto& pipeline = static_cast<runtime::RunCore*>(context)->pipeline;
          require(!finish(), "an empty linear queue must resume the wait");
          {
            std::lock_guard lock(pipeline.out_mu);
            pipeline.out_queue.emplace_back().frame_id = 42;
          }
          require(finish(), "a ready linear output must finish during the check");
        });
    Sample sample;
    require(run.pull(1500, sample) == PullStatus::Ok && sample.frame_id == 42,
            "linear pull lost the output delivered during the check");
    require(run.pull(0, sample) == PullStatus::Timeout, "linear pull duplicated the output");
  }

  {
    const run_internal::WaitInterruptScope interrupt(
        run_internal::core(run).get(),
        [](void* context, const run_internal::TryFinishPull& finish) {
          auto& pipeline = static_cast<runtime::RunCore*>(context)->pipeline;
          std::this_thread::sleep_for(std::chrono::milliseconds(250));
          {
            std::lock_guard lock(pipeline.out_mu);
            pipeline.out_queue.emplace_back();
          }
          require(!finish(), "an expired linear pull took the late output");
        });
    Sample sample;
    PullError error;
    const auto late = run.pull(350, sample, &error);
    require(late == PullStatus::Timeout, "linear pull exceeded its deadline in a handler");
    require(run.pull(0, sample, &error) == PullStatus::Ok,
            "the next linear pull must recover the late output");
  }

  {
    static thread_local runtime::RunCore* waiting = nullptr;
    waiting = run_internal::core(run).get();
    const run_internal::WaitInterruptScope interrupt(
        nullptr, [](void*, const run_internal::TryFinishPull& finish) {
          PullError failure;
          failure.code = error_codes::kUnexpectedEos;
          failure.message = "unexpected end of stream";
          failure.report.emplace();
          waiting->set_terminal_error(std::move(failure));
          waiting->close();
          require(!finish(), "a closed linear pipeline resumed the pull");
        });
    Sample sample;
    PullError error;
    const auto status = run.pull(1500, sample, &error);
    waiting = nullptr;
    require(status == PullStatus::Error && error.code == error_codes::kUnexpectedEos,
            "a handler closing an empty pipeline must preserve unexpected EOS");
  }

  run.stop();

  // Without an interrupt check, a graph pull waits once for the caller's timeout: an output that
  // arrives mid-wait leaves no timed-out pop on the sink queue.
  {
    Graph named;
    named.add(nodes::Input("image"));
    named.add(nodes::Queue());
    named.add(nodes::Output("out"));
    Run graph_run = named.build(RunOptions{});
    require(graph_run.push("image", TensorList{seed}), "graph push() failed");
    require(graph_run.pull("out", 5000).has_value(),
            "graph pull() missed the first output: " + graph_run.last_error());
    const auto& sinks = run_internal::core(graph_run)->graph_execution().sinks;
    require(sinks.size() == 1U, "graph should have one output sink");
    const auto& sink = *sinks.begin()->second;
    const auto timeouts_before = sink.stats().pop_timeout_count;

    std::thread producer([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(325));
      (void)graph_run.push("image", TensorList{seed});
    });
    const auto out = graph_run.pull("out", 2000);
    producer.join();
    require(out.has_value(), "graph pull() missed the delayed output: " + graph_run.last_error());
    require(sink.stats().pop_timeout_count == timeouts_before,
            "graph pull() split its wait without an interrupt check");

    require_prompt_wake(
        "graph pull()", [&] { (void)graph_run.push("image", TensorList{seed}); },
        [&] { require(graph_run.pull("out", 2000).has_value(), "missed output"); });
    require_interrupted("graph pull()", [&] { (void)graph_run.pull("out"); });

    // A returning signal handler can outlast the remaining timeout.
    static thread_local runtime::GraphSinkQueue* delayed_sink = nullptr;
    delayed_sink = sinks.begin()->second.get();
    const run_internal::WaitInterruptScope interrupt(
        nullptr, [](void*, const run_internal::TryFinishPull& finish) {
          std::this_thread::sleep_for(std::chrono::milliseconds(250));
          delayed_sink->push(runtime::RuntimeSinkQueueMsg{});
          delayed_sink->close();
          require(!finish(), "an expired graph pull took the late output");
        });
    Sample sample;
    PullError error;
    const auto late = graph_run.pull("out", 350, sample, &error);
    delayed_sink = nullptr;
    require(late == PullStatus::Timeout, "the handler exceeded the pull deadline");
    require(graph_run.pull("out", 0, sample, &error) == PullStatus::Ok,
            "an expired pull must leave a late output for the next pull");
    require(graph_run.pull("out", 0, sample, &error) == PullStatus::Closed,
            "the sink must report closure after its final output");
  }

  {
    const auto make_lazy_graph = [] {
      auto core = std::make_shared<runtime::RunCore>();
      core->graph_execution_ = std::make_unique<runtime::ExecutionGraphRuntime>();
      auto& execution = core->graph_execution();
      runtime::Endpoint output;
      output.kind = runtime::Endpoint::Kind::GraphSink;
      output.node = 0;
      execution.plan.default_output = output;
      execution.node_to_pipeline[output.node] = 0;
      execution.pipelines.emplace_back(std::make_unique<runtime::PipelineSegmentRuntime>());
      execution.sinks[output.node] = std::make_shared<runtime::GraphSinkQueue>(
          1, nullptr, runtime::GraphSinkQueue::Delivery::Owned);
      return core;
    };
    // Startup and the output wait share one deadline: startup ends at 250 ms and the output
    // arrives at 450 ms, after a 350 ms pull has expired.
    const auto require_one_deadline = [&](const char* name) {
      auto lazy = make_lazy_graph();
      Sample sample;
      PullError error;
      const auto start = std::chrono::steady_clock::now();
      require(lazy->pull(0, sample, &error) == PullStatus::Timeout &&
                  std::chrono::steady_clock::now() - start < std::chrono::milliseconds(100),
              std::string(name) + ": pull(0) waited for lazy startup");
      require_contains(error.message, "timeout waiting for graph output",
                       std::string(name) + ": unexpected startup timeout");
      std::thread producer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        auto& transport = lazy->graph_execution().pipelines.front()->transport;
        {
          std::lock_guard<std::mutex> lock(transport.mu);
          transport.built.store(true);
        }
        transport.cv.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
        lazy->graph_execution().sinks.at(0)->push(runtime::RuntimeSinkQueueMsg{});
      });
      const auto late = lazy->pull(350, sample, &error);
      producer.join();
      require(late == PullStatus::Timeout,
              std::string(name) + ": lazy startup restarted the pull timeout");
      require(lazy->pull(0, sample, &error) == PullStatus::Ok,
              std::string(name) + ": an expired pull must leave the output for the next pull");
    };
    require_one_deadline("without an interrupt check");
    {
      const run_internal::WaitInterruptScope interrupt([] {});
      require_one_deadline("with a returning interrupt check");
    }

    auto core = make_lazy_graph();
    auto sink = core->graph_execution().sinks.at(0);
    static thread_local runtime::RunCore* waiting = nullptr;
    waiting = core.get();
    Sample sample;
    PullError error;
    {
      const run_internal::WaitInterruptScope interrupt([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        auto& graph = waiting->graph_execution();
        graph.pipelines.front()->transport.built.store(true);
        graph.sinks.at(0)->push(runtime::RuntimeSinkQueueMsg{});
      });
      require(core->pull(350, sample, &error) == PullStatus::Timeout,
              "a returning handler exceeded the lazy build deadline");
      require(core->pull(0, sample, &error) == PullStatus::Ok,
              "the next pull must recover the output queued during startup");
    }
    {
      const run_internal::WaitInterruptScope interrupt(
          sink.get(), [](void* context, const run_internal::TryFinishPull& finish) {
            require(!finish(), "an empty sink must resume the wait");
            runtime::RuntimeSinkQueueMsg msg;
            msg.sample.frame_id = 43;
            static_cast<runtime::GraphSinkQueue*>(context)->push(std::move(msg));
            require(finish(), "a ready graph output must finish during the check");
          });
      require(core->pull(1500, sample, &error) == PullStatus::Ok && sample.frame_id == 43,
              "graph pull lost the output delivered during the check");
      require(sink->size() == 0, "graph pull left the output queued");
    }
    {
      const run_internal::WaitInterruptScope interrupt(
          nullptr, [](void*, const run_internal::TryFinishPull& finish) {
            waiting->graph_execution().sinks.at(0)->push(runtime::RuntimeSinkQueueMsg{});
            waiting->close();
            require(!finish(), "a closed graph took a queued frame");
          });
      require(core->pull(1500, sample, &error) == PullStatus::Closed,
              "a returning handler closed the graph while a frame arrived");
    }
    waiting = nullptr;
  }

  {
    auto core = std::make_shared<runtime::RunCore>();
    core->pipeline.supports_push = true;
    core->pipeline.tensor_input_opt_for_cv.emplace().options = input_opt;
    core->opt.queue_depth = 1;
    const auto sample = sample_from_tensors(TensorList{seed});
    require_interrupted("multi-item push()",
                        [&] { (void)core->push_samples(make_bundle_sample({sample, sample})); });
    require(core->inputs_enqueued == 1 && core->pipeline.in_queue.size() == 1,
            "an interrupted push must keep the first accepted input");
    require_prompt_wake(
        "push()",
        [&] {
          std::lock_guard lock(core->pipeline.in_mu);
          core->pipeline.in_queue.pop_front();
          core->pipeline.in_cv.notify_one();
        },
        [&] { require(core->push_samples(sample), "push failed after queue drained"); });
  }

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
  {
    Graph source;
    source.custom("videotestsrc is-live=true pattern=black", InputRole::Source);
    source.custom("identity drop-probability=1");
    source.add(nodes::Output());
    source.set_tensor_callback([](const Tensor&) { return true; });
    require_interrupted("source Graph::run()", [&] { source.run(); }, std::chrono::seconds(5));
  }

  // Graph::run() waits with a finite timeout; an interrupt must end that wait too.
  RunOptions interrupted_opt = delayed_opt;
  interrupted_opt.input_timeout_ms = 60000;
  // Only a cached runner retries std::exception. A second attempt would miss the one-shot
  // interrupt.
  require(!delayed.run(TensorList{seed}, interrupted_opt).empty(), "failed to warm Graph::run()");
  require_interrupted(
      "Graph::run()", [&] { (void)delayed.run(TensorList{seed}, interrupted_opt); },
      std::chrono::seconds(5));

  // Multi-buffer prefill can return A after earlier waits timed out. Its cache must be gone
  // before B is submitted, whereas a prefill with no timeout must retain its runner.
  auto prefill = delayed.build(TensorList{seed}, delayed_opt);
  const auto output = session_test::run_sync_prefill_for_test(prefill, seed, 100, 2);
  require(!prefill.running(), "Successful prefill retained unresolved submissions");
  const auto tensors = tensors_from_sample(output);
  require(tensors.size() == 1 && tensors.front().copy_payload_bytes() == seed.copy_payload_bytes(),
          "Successful prefill returned the wrong input");
  const auto next = make_color_tensor(64, 48, ImageSpec::PixelFormat::RGB, 0x80);
  prefill = delayed.build(TensorList{next}, delayed_opt);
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
