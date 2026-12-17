#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/RunInternal.h"
#include "model_archive_test_utils.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <chrono>
#include <sstream>
#include <string>
#include <thread>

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

} // namespace

RUN_TEST("pull_timeout_regression_test", [] {
  using namespace simaai::neat;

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
