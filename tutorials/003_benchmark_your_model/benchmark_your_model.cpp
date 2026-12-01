// Benchmark a compiled model with deterministic synthetic inputs.
//
// Usage:
//   tutorial_003_benchmark_your_model --model /path/to/model.tar.gz [--samples 100]
//   [--report results/model/yolo_benchmark.yaml] [--include-mla-layer-stats]
//   [--include-mla-stage-stats]

#include "neat.h"

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

bool has_flag(int argc, char** argv, const std::string& key) {
  for (int i = 1; i < argc; ++i) {
    if (key == argv[i])
      return true;
  }
  return false;
}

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

} // namespace

int main(int argc, char** argv) {
  try {
    std::string model_path;
    if (!get_arg(argc, argv, "--model", model_path)) {
      std::cerr << "Usage: tutorial_003_benchmark_your_model --model <path> [--samples <n>] "
                   "[--report <file>] [--include-mla-layer-stats] [--include-mla-stage-stats]\n";
      return 1;
    }
    const int samples = parse_int_arg(argc, argv, "--samples", 100);

    // CORE LOGIC
    // STEP load-model
    simaai::neat::Model model(model_path);
    // END STEP

    // STEP run-benchmark
    simaai::neat::BenchmarkOptions options;
    options.num_samples = samples;
    options.include_mla_layer_stats = has_flag(argc, argv, "--include-mla-layer-stats");
    options.include_mla_stage_stats = has_flag(argc, argv, "--include-mla-stage-stats");
    simaai::neat::BenchmarkReport report = model.benchmark(options);
    if (report.latency_ms <= 0.0 || report.fps <= 0.0)
      throw std::runtime_error("benchmark produced no measured latency/fps");
    // END STEP

    // STEP read-report
    std::cout << "report_latency_ms=" << report.latency_ms << "\n";
    std::cout << "report_fps=" << report.fps << "\n";
    std::cout << "report_avg_power_watts=" << report.avg_power_watts << "\n";
    std::cout << "report_energy_joules=" << report.energy_joules << "\n";
    std::cout << "report_peak_power_watts=" << report.peak_power_watts << "\n";
    std::cout << "report_throughput_duration_ms=" << report.throughput_duration_ms << "\n";
    std::cout << "report_telemetry_status=" << report.telemetry.status << "\n";
    // END STEP
    // STEP read-mla-stats
    if (options.include_mla_layer_stats) {
      std::cout << "mla_layer_stats.status=" << report.mla_layer_stats.status << "\n";
      for (const auto& layer : report.mla_layer_stats.layers) {
        std::cout << "  stage_index=" << layer.stage_index << " name=" << layer.name
                  << " latency_us=" << layer.latency_us << "\n";
      }
    }
    if (options.include_mla_stage_stats) {
      std::cout << "mla_stage_stats.status=" << report.mla_stage_stats.status << "\n";
      for (const auto& stage : report.mla_stage_stats.stages) {
        std::cout << "  stage_index=" << stage.stage_index << " latency_us=" << stage.latency_us
                  << " mla_only_latency_us=" << stage.mla_only_latency_us << "\n";
      }
    }
    // END STEP

    // STEP save-report
    std::string report_path;
    if (get_arg(argc, argv, "--report", report_path)) {
      std::cout << "report_path=" << report.save(report_path).string() << "\n";
    }
    // END STEP
    // END CORE LOGIC

    std::cout << "[OK] 003_benchmark_your_model\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
