#include "pipeline/PipelineBenchmark.h"

#include "pipeline/internal/PipelineBenchmarkEngine.h"
#include "pipeline/runtime/SortedPercentile.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>

namespace simaai::neat {
namespace pipeline_internal {
namespace {

PipelineStageLatency summarize(std::string name, std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  PipelineStageLatency out;
  out.name = std::move(name);
  out.latency_ms =
      std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
  out.latency_p50_ms = sorted_percentile(samples, 0.50);
  out.latency_p95_ms = sorted_percentile(samples, 0.95);
  out.latency_p99_ms = sorted_percentile(samples, 0.99);
  return out;
}

} // namespace

BenchmarkReport build_pipeline_benchmark_report(const std::vector<std::string>& names,
                                                PipelineBenchmarkTimes times, int num_samples) {
  BenchmarkReport report;
  const PipelineStageLatency end_to_end = summarize({}, std::move(times.latency_ms));
  report.latency_ms = end_to_end.latency_ms;
  report.latency_p50_ms = end_to_end.latency_p50_ms;
  report.latency_p95_ms = end_to_end.latency_p95_ms;
  report.latency_p99_ms = end_to_end.latency_p99_ms;
  for (std::size_t s = 0; s < names.size(); ++s)
    report.pipeline_stages.push_back(summarize(names[s], std::move(times.stage_ms[s])));
  // The public field is an int: a window too long for it saturates instead of wrapping.
  report.throughput_samples = static_cast<int>(
      std::min<std::int64_t>(times.throughput_samples, std::numeric_limits<int>::max()));
  report.throughput_duration_ms = times.throughput_duration_ms;
  report.fps =
      static_cast<double>(times.throughput_samples) * 1000.0 / times.throughput_duration_ms;
  if (times.telemetry.power_som_watts.samples > 0) {
    report.avg_power_watts = times.telemetry.power_som_watts.mean;
    report.peak_power_watts = times.telemetry.power_som_watts.maximum;
    report.energy_joules = report.avg_power_watts * static_cast<double>(num_samples) / report.fps;
  }
  report.telemetry = std::move(times.telemetry);
  report.input = "provided";
  return report;
}

} // namespace pipeline_internal

BenchmarkReport benchmark_pipeline(const std::vector<PipelineStage>& stages,
                                   const PipelineBenchmarkOptions& options) {
  std::vector<std::string> names;
  std::vector<const std::function<Sample(Sample)>*> runs;
  for (const auto& stage : stages) {
    names.push_back(stage.name);
    runs.push_back(&stage.run);
  }
  return pipeline_internal::run_pipeline_benchmark<Sample>(names, runs, options.sequences, options);
}

} // namespace simaai::neat
