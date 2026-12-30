#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "perf_metrics_common.h"
#include "pipeline/Graph.h"
#include "test_utils.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

enum class InputApi { TensorList, Sample };

InputApi parse_api(int argc, char** argv) {
  if (argc != 3 || std::string(argv[1]) != "--api") {
    throw std::runtime_error("usage: perf_runtime_tensor_push_test --api tensor-list|sample");
  }
  const std::string value(argv[2]);
  if (value == "tensor-list") {
    return InputApi::TensorList;
  }
  if (value == "sample") {
    return InputApi::Sample;
  }
  throw std::runtime_error("--api must be tensor-list or sample");
}

} // namespace

int main(int argc, char** argv) {
  try {
    using namespace simaai::neat;

    const InputApi api = parse_api(argc, argv);
    const int iterations = sima_perf::env_int("SIMA_PERF_ITERS", 1000);
    const Tensor tensor =
        Tensor::from_vector(std::vector<float>(256, 0.25F), {1, 16, 16}, TensorMemory::CPU);
    const TensorList tensor_list{tensor};
    Sample sample;
    sample.kind = SampleKind::Tensor;
    sample.tensor = tensor;

    Graph graph;
    InputOptions input_opt;
    input_opt.payload_type = PayloadType::Tensor;
    input_opt.format = FormatTag::FP32;
    graph.add(nodes::Input(input_opt));
    OutputOptions output_opt;
    output_opt.max_buffers = 8;
    output_opt.drop = false;
    output_opt.sync = false;
    graph.add(nodes::Output(output_opt));

    RunOptions run_opt;
    run_opt.overflow_policy = OverflowPolicy::Block;
    run_opt.queue_depth = 8;
    const auto startup_t0 = sima_perf::Clock::now();
    Run run = graph.build(tensor_list, run_opt);
    const auto startup_t1 = sima_perf::Clock::now();

    MeasureOptions measure_opt;
    measure_opt.include_plugin_latency = false;
    measure_opt.include_edge_latency = false;
    measure_opt.include_power = false;
    auto measure_scope = run.start_measurement(measure_opt);

    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<std::size_t>(iterations));
    double push_seconds = 0.0;
    for (int i = 0; i < iterations; ++i) {
      const auto t0 = sima_perf::Clock::now();
      const bool accepted = api == InputApi::TensorList ? run.push(tensor_list) : run.push(sample);
      const auto t1 = sima_perf::Clock::now();
      if (!accepted) {
        throw std::runtime_error("tensor push was rejected");
      }
      const double latency_ms = sima_perf::elapsed_ms(t0, t1);
      latencies_ms.push_back(latency_ms);
      push_seconds += latency_ms / 1000.0;

      if (!run.pull(5000).has_value()) {
        throw std::runtime_error("tensor push output timed out");
      }
    }
    const MeasureReport report = measure_scope.stop();
    run.stop();

    sima_perf::PerfMetrics metrics;
    metrics.throughput = push_seconds > 0.0 ? static_cast<double>(iterations) / push_seconds : 0.0;
    metrics.p50 = sima_perf::percentile(latencies_ms, 50.0);
    metrics.p95 = sima_perf::percentile(latencies_ms, 95.0);
    metrics.startup = sima_perf::elapsed_ms(startup_t0, startup_t1);
    metrics.rss_peak_kb = sima_perf::rss_peak_kb();
    metrics.input_drop_count = report.counters.inputs_dropped;
    metrics.output_drop_count = report.counters.outputs_dropped;

    const std::string scenario_id = api == InputApi::TensorList ? "runtime_tensor_push_tensor_list"
                                                                : "runtime_tensor_push_sample";
    const std::string run_mode =
        api == InputApi::TensorList ? "async_tensor_list_push" : "async_sample_push";
    sima_perf::emit_metrics_json(scenario_id, iterations, metrics, run_mode, nullptr, &report);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "perf_runtime_tensor_push_test exception: " << e.what() << "\n";
    return 1;
  }
}
