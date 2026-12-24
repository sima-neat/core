#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "graph_migration/common/phase3_graph_test_utils.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "support/backend_selection.h"
#include "test_utils.h"
#include "pipeline/runtime/RunInternal.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

namespace {

simaai::neat::Graph input_output_graph() {
  simaai::neat::Graph input;
  input.add(simaai::neat::nodes::Input());
  simaai::neat::Graph output;
  output.add(simaai::neat::nodes::Output());
  simaai::neat::Graph app;
  app.connect(input, output);
  return app;
}

simaai::neat::Graph slow_input_output_graph() {
  simaai::neat::Graph input;
  input.add(simaai::neat::nodes::Input());

  simaai::neat::Graph slow_sink;
  slow_sink.custom("identity sleep-time=250000000 ! queue max-size-buffers=1 leaky=no");
  slow_sink.add(simaai::neat::nodes::Output());

  simaai::neat::Graph app;
  app.connect(input, slow_sink);
  return app;
}

} // namespace

RUN_TEST("graph_migration_phase3_lifecycle_backpressure_test", [] {
  {
    auto app = input_output_graph();
    simaai::neat::Run run = app.build();
    simaai::neat::Sample out;
    simaai::neat::PullError err;
    const simaai::neat::PullStatus st = run.pull(10, out, &err);
    require(st == simaai::neat::PullStatus::Timeout,
            "empty connected Graph pull should time out before any push");
    run.stop();
  }

  {
    auto app = input_output_graph();
    simaai::neat::Run run = app.build();
    run.stop();
    bool threw = false;
    bool ok = false;
    try {
      ok = run.push(simaai::neat::Sample{graph_phase3_test::make_tensor_sample(0, "after-stop")});
    } catch (const std::exception& e) {
      threw = true;
      require_contains(std::string(e.what()), "stopped", "push-after-stop diagnostic");
    }
    require(threw || !ok, "push after stop must not succeed");
    run.close();
    run.close();
  }

  {
    auto app = input_output_graph();
    simaai::neat::Run run = app.build();
    auto fut = std::async(std::launch::async, [&run] {
      simaai::neat::Sample out;
      simaai::neat::PullError err;
      return run.pull(5000, out, &err);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    run.stop();
    const auto ready = fut.wait_for(std::chrono::seconds(1));
    require(ready == std::future_status::ready, "pending pull should unblock after stop");
  }

  {
    simaai::neat::RunOptions opt;
    opt.queue_depth = 1;
    opt.overflow_policy = simaai::neat::OverflowPolicy::DropIncoming;
    // The slow branch is a launch fragment, which GStreamer alone carries. On Dataflow the outputs
    // that nobody pulls hold the branch.
    auto app = sima_test::on_dataflow() ? input_output_graph() : slow_input_output_graph();
    simaai::neat::Run run = app.build(opt);
    bool saw_reject = false;
    for (int i = 0; i < 512; ++i) {
      const bool ok = run.try_push(
          simaai::neat::Sample{graph_phase3_test::make_tensor_sample(i, "backpressure")});
      if (!ok) {
        saw_reject = true;
        break;
      }
    }
    const auto stats_after_burst = simaai::neat::run_internal::input_stats(run);
    require(saw_reject || stats_after_burst.dropped_frames > 0 ||
                stats_after_burst.push_failures > 0,
            "rapid non-blocking push burst at queue_depth=1 should reject or record a drop");
    require(run.running(), "try_push backpressure must leave the connected Run active");
    require(run.last_error().empty(), "try_push backpressure must not latch a connected-Run error");

    bool recovered = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::chrono::steady_clock::now() < deadline) {
      // Drain opportunistically when the slow branch has produced output, but
      // do not make output timing part of this admission-lifecycle contract.
      simaai::neat::Sample drained;
      simaai::neat::PullError drain_err;
      (void)run.pull(10, drained, &drain_err);
      if (run.try_push(
              simaai::neat::Sample{graph_phase3_test::make_tensor_sample(1000, "recovered")})) {
        recovered = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(recovered, "connected Run should accept input after transient try_push backpressure");
    run.stop();
  }
});
