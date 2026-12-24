#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "perf_metrics_common.h"
#include "pipeline/Graph.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kInducedTimeoutMs = 1;

simaai::neat::Sample make_sample(int64_t frame_id, uint8_t fill) {
  simaai::neat::Sample sample;
  sample.kind = simaai::neat::SampleKind::Tensor;
  sample.tensor = make_color_tensor(96, 96, simaai::neat::ImageSpec::PixelFormat::RGB, fill);
  sample.frame_id = frame_id;
  sample.stream_id = "runtime_async_run_timeout_recovery_rgb";
  return sample;
}

} // namespace

int main() {
  try {
    using namespace simaai::neat;

    const int iterations = sima_perf::env_int("SIMA_PERF_ITERS", 100);
    Graph graph;

    InputOptions input_opt;
    input_opt.payload_type = PayloadType::Image;
    input_opt.format = FormatTag::RGB;
    input_opt.width = 96;
    input_opt.height = 96;
    input_opt.depth = 3;
    input_opt.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    graph.add(nodes::Input(input_opt));

    graph.custom("identity sleep-time=20000");

    OutputOptions output_opt;
    output_opt.max_buffers = 8;
    output_opt.drop = false;
    output_opt.sync = false;
    graph.add(nodes::Output(output_opt));

    RunOptions run_opt;
    run_opt.overflow_policy = OverflowPolicy::Block;
    run_opt.queue_depth = 8;
    const Sample seed = make_sample(-1, 0x44);
    const auto startup_t0 = sima_perf::Clock::now();
    Run run = graph.build_seeded_internal(Sample{seed}, RunMode::Async, run_opt);
    const auto startup_t1 = sima_perf::Clock::now();

    std::vector<double> retry_latencies_ms;
    retry_latencies_ms.reserve(static_cast<std::size_t>(iterations));
    MeasureOptions measure_opt;
    measure_opt.include_plugin_latency = false;
    measure_opt.include_edge_latency = false;
    measure_opt.include_power = false;
    auto measure_scope = run.start_measurement(measure_opt);

    const auto run_t0 = sima_perf::Clock::now();
    for (int i = 0; i < iterations; ++i) {
      const Sample timed_out_input = make_sample(2 * i, static_cast<uint8_t>(0x40 + (i % 32)));
      try {
        (void)run.run(Sample{timed_out_input}, kInducedTimeoutMs);
        throw std::runtime_error("induced async run unexpectedly returned before timeout");
      } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find("status=Timeout") == std::string::npos) {
          throw;
        }
      }

      const Sample retry_input = make_sample(2 * i + 1, static_cast<uint8_t>(0x60 + (i % 32)));
      const auto t0 = sima_perf::Clock::now();
      const Sample output = run.run(Sample{retry_input}, 5000);
      const auto t1 = sima_perf::Clock::now();
      if (output.empty() || output.front().frame_id != retry_input.frame_id) {
        throw std::runtime_error("async retry returned another call's output");
      }
      retry_latencies_ms.push_back(sima_perf::elapsed_ms(t0, t1));
    }
    const auto run_t1 = sima_perf::Clock::now();
    const MeasureReport report = measure_scope.stop();
    run.stop();

    if (report.counters.outputs_dropped != static_cast<uint64_t>(iterations)) {
      throw std::runtime_error("expected one late output discard per retry");
    }
    sima_perf::PerfMetrics metrics;
    const double total_s = sima_perf::elapsed_seconds(run_t0, run_t1);
    metrics.throughput = total_s > 0.0 ? static_cast<double>(iterations) / total_s : 0.0;
    metrics.p50 = sima_perf::percentile(retry_latencies_ms, 50.0);
    metrics.p95 = sima_perf::percentile(retry_latencies_ms, 95.0);
    metrics.startup = sima_perf::elapsed_ms(startup_t0, startup_t1);
    metrics.rss_peak_kb = sima_perf::rss_peak_kb();
    metrics.input_drop_count = report.counters.inputs_dropped;
    metrics.output_drop_count = report.counters.outputs_dropped;
    sima_perf::emit_metrics_json("runtime_async_run_timeout_recovery_rgb", iterations, metrics,
                                 "async_run_timeout_recovery", nullptr, &report);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "perf_runtime_async_run_timeout_recovery_test exception: " << e.what() << "\n";
    return 1;
  }
}
