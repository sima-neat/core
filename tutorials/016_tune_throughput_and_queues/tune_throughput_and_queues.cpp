// Tune async Graph throughput via RunOptions and MeasureReport.
//
// Usage:
//   tutorial_016_tune_throughput_and_queues [--iters 32] [--queue 4] [--drop block|latest|incoming]

#include "neat.h"

#include <opencv2/core.hpp>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

bool get_arg(int argc, char** argv, const std::string& key, std::string& out) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (key == argv[i]) {
      out = argv[i + 1];
      return true;
    }
  }
  return false;
}

int parse_int_arg(int argc, char** argv, const std::string& key, int def) {
  std::string value;
  if (!get_arg(argc, argv, key, value))
    return def;
  return std::stoi(value);
}

simaai::neat::OverflowPolicy parse_drop_policy(int argc, char** argv) {
  std::string mode;
  if (!get_arg(argc, argv, "--drop", mode))
    return simaai::neat::OverflowPolicy::Block;
  if (mode == "latest")
    return simaai::neat::OverflowPolicy::KeepLatest;
  if (mode == "incoming")
    return simaai::neat::OverflowPolicy::DropIncoming;
  return simaai::neat::OverflowPolicy::Block;
}

} // namespace

int main(int argc, char** argv) {
  try {
    const int iters = parse_int_arg(argc, argv, "--iters", 32);
    const int queue_depth = parse_int_arg(argc, argv, "--queue", 4);

    cv::Mat rgb(120, 160, CV_8UC3, cv::Scalar(70, 20, 200));
    if (!rgb.isContinuous())
      rgb = rgb.clone();

    simaai::neat::Graph graph;
    simaai::neat::InputOptions in;
    in.format = "RGB";
    in.width = rgb.cols;
    in.height = rgb.rows;
    in.depth = rgb.channels();
    in.is_live = true;
    graph.add(simaai::neat::nodes::Input(in));
    graph.add(simaai::neat::nodes::Output());

    // CORE LOGIC
    // RunOptions controls how the async runner buffers and drops frames.
    // STEP configure-run-options
    simaai::neat::RunOptions opt;
    opt.queue_depth = queue_depth;
    opt.overflow_policy = parse_drop_policy(argc, argv);
    opt.output_memory = simaai::neat::OutputMemory::Owned;

    const std::vector<cv::Mat> inputs{rgb};
    auto run = graph.build(inputs, opt);
    // END STEP

    // STEP push-workload
    simaai::neat::MeasureOptions measure_opt;
    measure_opt.title = "tutorial 016 throughput";
    auto scope = run.start_measurement(measure_opt);
    const bool block = opt.overflow_policy == simaai::neat::OverflowPolicy::Block;
    int pulled = 0;
    constexpr int kPullTimeoutMs = 10000;
    for (int i = 0; i < iters; ++i) {
      while (!run.try_push(inputs)) {
        if (!block)
          break;
        // Free downstream space so the input queue can make progress.
        if (!run.pull(kPullTimeoutMs).has_value()) {
          throw std::runtime_error("tutorial 016: pull returned no output within " +
                                   std::to_string(kPullTimeoutMs) + " ms while retrying input " +
                                   std::to_string(i + 1) +
                                   " under Block; check for a stalled or closed pipeline.");
        }
        ++pulled;
      }
    }
    run.close_input();

    // With input closed, pull each remaining output until the output reports Closed.
    for (;;) {
      simaai::neat::Sample sample;
      simaai::neat::PullError error;
      const auto status = run.pull(kPullTimeoutMs, sample, &error);
      if (status == simaai::neat::PullStatus::Closed)
        break;
      if (status == simaai::neat::PullStatus::Timeout) {
        throw std::runtime_error("tutorial 016: pull returned no output within " +
                                 std::to_string(kPullTimeoutMs) +
                                 " ms while draining; check for a stalled pipeline.");
      }
      if (status != simaai::neat::PullStatus::Ok)
        throw std::runtime_error(error.message);
      ++pulled;
    }
    const auto measured = scope.stop();
    if (measured.counters.inputs_enqueued <= 0 || pulled <= 0)
      throw std::runtime_error("throughput run produced no measured inputs/outputs");
    const auto requested = static_cast<std::uint64_t>(iters);
    const auto inputs_enqueued = measured.counters.inputs_enqueued;
    const auto inputs_dropped = measured.counters.inputs_dropped;
    const auto outputs_pulled = static_cast<std::uint64_t>(pulled);
    const auto expected_enqueued = opt.overflow_policy == simaai::neat::OverflowPolicy::DropIncoming
                                       ? outputs_pulled
                                       : requested;
    if (outputs_pulled + inputs_dropped != requested || inputs_enqueued != expected_enqueued ||
        (block && inputs_dropped != 0)) {
      throw std::runtime_error(
          "tutorial 016: expected --iters=" + std::to_string(iters) +
          " frames to be accounted for, got inputs_enqueued=" + std::to_string(inputs_enqueued) +
          ", inputs_dropped=" + std::to_string(inputs_dropped) + ", outputs_pulled=" +
          std::to_string(pulled) + "; check try_push results and drain all outputs.");
    }
    // END STEP
    // END CORE LOGIC

    // STEP read-measurement
    std::cout << "inputs_enqueued=" << measured.counters.inputs_enqueued << "\n";
    std::cout << "inputs_dropped=" << measured.counters.inputs_dropped << "\n";
    std::cout << "outputs_pulled=" << pulled << "\n";
    std::cout << "avg_latency_ms=" << measured.end_to_end.avg_ms << "\n";
    std::cout << "avg_push_us=" << measured.input.avg_push_us << "\n";
    std::cout << "renegotiations=" << measured.input.renegotiations << "\n";
    // END STEP
    std::cout << "[OK] 016_tune_throughput_and_queues\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
