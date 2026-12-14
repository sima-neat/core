#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Cast.h"
#include "perf_metrics_common.h"
#include "pipeline/Graph.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;
constexpr std::array<const char*, 4> kInputs = {"feed0", "feed1", "feed2", "feed3"};
constexpr std::array<const char*, 4> kOutputs = {"features0", "features1", "features2",
                                                 "features3"};

Graph make_graph() {
  Graph graph("realtime_shared_device_gate");
  for (std::size_t i = 0; i < kInputs.size(); ++i) {
    InputOptions input;
    input.payload_type = PayloadType::Tensor;
    input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
    input.caps_override = "application/"
                          "vnd.simaai.tensor,format=EVXX_FLOAT32,rank=3,dim0=8,dim1=8,dim2=3,shape="
                          "(string)\"8,8,3\",dtype=EVXX_FLOAT32";
    auto source = nodes::Input(kInputs[i], input);

    CastOptions cast;
    cast.direction = CastDirection::Fp32ToBf16;
    cast.num_buffers = 16;
    cast.element_name = "features_cast" + std::to_string(i);
    auto features = nodes::Cast(cast);

    OutputOptions output = OutputOptions::EveryFrame(4);
    output.placement = OutputPlacement::DSP;
    graph.connect(source, features);
    graph.connect(features, nodes::Output(kOutputs[i], output));
  }
  return graph;
}

Tensor make_input() {
  Tensor tensor = Tensor::from_vector(std::vector<float>(192, 1.5F), {8, 8, 3}, TensorMemory::CPU);
  tensor.layout = TensorLayout::HWC;
  return tensor;
}

Sample make_sample(const Tensor& tensor, std::int64_t frame_id) {
  Sample sample = sample_from_tensors(TensorList{tensor});
  sample.frame_id = frame_id;
  sample.stream_id = "runtime_graph_realtime_gate";
  return sample;
}

void require_device_backed(const Sample& sample) {
  const Tensor* tensor = sample.tensor
                             ? &*sample.tensor
                             : (sample.tensors.empty() ? nullptr : &sample.tensors.front());
  if (!tensor || !tensor->storage || tensor->storage->kind != StorageKind::GstSample ||
      (tensor->device.type == DeviceType::CPU && tensor->storage->device.type == DeviceType::CPU &&
       tensor->storage->sima_segments.empty())) {
    throw std::runtime_error("DSP Cast output did not retain device-backed GstSample storage");
  }
}

void verify_shared_gate(Run& run, const Tensor& input) {
  std::vector<Sample> held;
  held.reserve(kOutputs.size());
  PullError error;
  try {
    for (std::size_t i = 0; i < kInputs.size(); ++i) {
      if (!run.push(kInputs[i], TensorList{input})) {
        throw std::runtime_error("gate probe input was refused: " + run.last_error());
      }
      Sample output;
      if (run.pull(kOutputs[i], 5000, output, &error) != PullStatus::Ok) {
        throw std::runtime_error("gate probe output failed: " + error.message);
      }
      require_device_backed(output);
      held.push_back(std::move(output));
    }

    if (!run.push(kInputs[0], TensorList{input})) {
      throw std::runtime_error("post-window gate probe input was refused: " + run.last_error());
    }
    Sample blocked;
    const auto status = run.pull(kOutputs[0], 1000, blocked, &error);
    if (status != PullStatus::Timeout ||
        run.pull(kOutputs[0], 0, blocked, &error) != PullStatus::Timeout ||
        error.message.find("credit_limit=4") == std::string::npos ||
        error.message.find("in_flight=4") == std::string::npos) {
      throw std::runtime_error("Realtime shared gate did not stall at four loans: " +
                               error.message);
    }

    held[1] = Sample{};
    if (run.pull(kOutputs[0], 5000, blocked, &error) != PullStatus::Ok) {
      throw std::runtime_error("releasing another output's loan did not unblock the gate: " +
                               error.message);
    }
    require_device_backed(blocked);
  } catch (...) {
    held.clear();
    throw;
  }
  held.clear();
}

} // namespace

int main() {
  try {
    const int iterations = sima_perf::env_int("SIMA_PERF_ITERS", 400, 200);
    const auto tensor = make_input();
    Graph graph = make_graph();

    RunOptions options;
    options.preset = RunPreset::Realtime;
    options.output_memory = OutputMemory::ZeroCopy;
    options.overflow_policy = OverflowPolicy::KeepLatest;

    const auto startup_start = sima_perf::Clock::now();
    Run run = graph.build(options);
    const auto startup_end = sima_perf::Clock::now();
    if (run.input_names().size() != kInputs.size() ||
        run.output_names().size() != kOutputs.size()) {
      throw std::runtime_error("scenario requires four named independent Cast outputs");
    }
    verify_shared_gate(run, tensor);

    MeasureOptions measure_options;
    measure_options.include_plugin_latency = false;
    measure_options.include_edge_latency = false;
    measure_options.include_power = false;
    auto measurement = run.start_measurement(measure_options);

    constexpr auto offered_interval = std::chrono::milliseconds(5);
    constexpr auto service_interval = std::chrono::milliseconds(10);
    std::map<std::int64_t, sima_perf::Clock::time_point> offered_at;
    std::vector<sima_perf::Clock::time_point> offer_times;
    offer_times.reserve(static_cast<std::size_t>(iterations));
    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<std::size_t>(iterations));
    std::array<bool, kOutputs.size()> closed{};
    std::int64_t frame_id = 0;
    std::uint64_t offered = 0;
    std::uint64_t delivered = 0;
    const auto started = sima_perf::Clock::now();
    auto next_offer = started;
    auto next_service = started;
    bool inputs_closed = false;

    while (!std::all_of(closed.begin(), closed.end(), [](bool value) { return value; })) {
      const auto now = sima_perf::Clock::now();
      if (now - started > offered_interval * iterations + std::chrono::seconds(15))
        throw std::runtime_error("timed out draining Cast outputs");
      if (!inputs_closed && offered < static_cast<std::uint64_t>(iterations) && now >= next_offer) {
        const std::size_t port = static_cast<std::size_t>(offered % kInputs.size());
        offer_times.push_back(now);
        offered_at.emplace(frame_id, now);
        const bool accepted = run.try_push(kInputs[port], make_sample(tensor, frame_id));
        if (!accepted) {
          offered_at.erase(frame_id);
        }
        ++frame_id;
        ++offered;
        next_offer += offered_interval;
        if (offered == static_cast<std::uint64_t>(iterations)) {
          run.close_input();
          inputs_closed = true;
        }
      }

      if (now >= next_service) {
        bool delivered_sample = false;
        for (std::size_t offset = 0; offset < kOutputs.size(); ++offset) {
          const std::size_t port = (delivered + offset) % kOutputs.size();
          if (closed[port]) {
            continue;
          }
          Sample output;
          PullError error;
          const auto status = run.pull(kOutputs[port], 0, output, &error);
          if (status == PullStatus::Closed) {
            closed[port] = true;
            continue;
          }
          if (status == PullStatus::Error) {
            throw std::runtime_error("measured pull failed: " + error.message);
          }
          if (status != PullStatus::Ok) {
            continue;
          }
          require_device_backed(output);
          const auto pushed = offered_at.find(output.frame_id);
          if (pushed != offered_at.end()) {
            latencies_ms.push_back(sima_perf::elapsed_ms(pushed->second, sima_perf::Clock::now()));
            offered_at.erase(pushed);
          }
          ++delivered;
          delivered_sample = true;
          output = Sample{};
          next_service = sima_perf::Clock::now() + service_interval;
          break;
        }
        if (!delivered_sample) {
          next_service = now + std::chrono::milliseconds(1);
        }
      }
      if (!inputs_closed ||
          !std::all_of(closed.begin(), closed.end(), [](bool value) { return value; })) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    const auto finished = sima_perf::Clock::now();
    const MeasureReport report = measurement.stop();
    run.close();
    const double actual_offered_fps =
        static_cast<double>(offer_times.size() - 1) /
        sima_perf::elapsed_seconds(offer_times.front(), offer_times.back());

    if (offered != static_cast<std::uint64_t>(iterations) || delivered < 100 ||
        latencies_ms.size() != delivered || std::abs(actual_offered_fps - 200.0) > 10.0 ||
        report.counters.inputs_dropped == 0 || report.counters.outputs_dropped != 0 ||
        delivered + report.counters.inputs_dropped != offered) {
      throw std::runtime_error(
          "Realtime service measurement failed: offered fps=" + std::to_string(actual_offered_fps) +
          " delivered=" + std::to_string(delivered) +
          " matched=" + std::to_string(latencies_ms.size()) +
          " input drops=" + std::to_string(report.counters.inputs_dropped) +
          " output drops=" + std::to_string(report.counters.outputs_dropped));
    }

    sima_perf::PerfMetrics metrics;
    const double elapsed = sima_perf::elapsed_seconds(started, finished);
    metrics.throughput = elapsed > 0.0 ? static_cast<double>(delivered) / elapsed : 0.0;
    metrics.p50 = sima_perf::percentile(latencies_ms, 50.0);
    metrics.p95 = sima_perf::percentile(latencies_ms, 95.0);
    metrics.startup = sima_perf::elapsed_ms(startup_start, startup_end);
    metrics.rss_peak_kb = sima_perf::rss_peak_kb();
    metrics.input_drop_count = report.counters.inputs_dropped;
    metrics.output_drop_count = report.counters.outputs_dropped;

    sima_perf::emit_metrics_json("runtime_graph_realtime_gate", iterations, metrics,
                                 "realtime_shared_gate_2x", nullptr, &report);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "perf_runtime_graph_realtime_gate_test exception: " << error.what() << "\n";
    return 1;
  }
}
