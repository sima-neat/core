#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "model/Model.h"
#include "nodes/groups/ModelGroups.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "perf_metrics_common.h"
#include "pipeline/Graph.h"

#include "asset_utils.h"
#include "e2e_pipelines/obj_detection/obj_detection_utils.h"

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;

constexpr int kTopK = 100;
constexpr float kScoreThreshold = 0.49F;
constexpr float kNmsIou = 0.5F;

// CI prepares the Model Browser archive and exports SIMA_YOLO_TAR. A missing or unusable archive
// is a harness failure, not a skip, and nothing is downloaded here.
std::string require_yolov8s_archive() {
  const char* value = std::getenv("SIMA_YOLO_TAR");
  if (!value || !*value) {
    throw std::runtime_error(
        "SIMA_YOLO_TAR is not set. Set it to the yolov8s_w8a8_mpk.tar.gz from 'sima-cli models "
        "download --id yolov8s --variant w8a8'.");
  }
  if (!sima_test::is_usable_regular_file(value)) {
    throw std::runtime_error(std::string("SIMA_YOLO_TAR=") + value +
                             " is not a readable, non-empty file");
  }
  return value;
}

// The extras package installs this fixture, so a missing or unreadable copy is a harness failure,
// not a skip, and nothing is downloaded here.
cv::Mat require_people_image() {
  const fs::path path = sima_test::test_shared_asset_path("tests/images/people.jpg");
  cv::Mat image;
  std::string cause;
  if (sima_test::is_usable_regular_file(path)) {
    // imread() returns an empty Mat for most bad files but throws for some, such as a header
    // that claims more pixels than OpenCV accepts.
    try {
      image = cv::imread(path.string(), cv::IMREAD_COLOR);
    } catch (const cv::Exception& error) {
      // OpenCV ends the text with a newline; drop it so the message stays on one line.
      std::string text = error.what();
      text.erase(text.find_last_not_of(" \t\r\n") + 1);
      cause = " (" + text + ")";
    }
  }
  if (image.empty()) {
    throw std::runtime_error("cannot read " + path.string() + cause +
                             "; install the Core test extras that provide tests/images/people.jpg");
  }
  std::cerr << "YOLOv8s input: " << path.string() << " (" << image.cols << "x" << image.rows
            << ")\n";
  return image;
}

simaai::neat::Model::Options make_model_options() {
  simaai::neat::Model::Options options;
  options.preprocess.kind = simaai::neat::InputKind::Image;
  options.preprocess.enable = simaai::neat::AutoFlag::On;
  options.preprocess.normalize.enable = simaai::neat::AutoFlag::On;
  options.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
  options.decode_type = simaai::neat::BoxDecodeType::YoloV8;
  options.score_threshold = kScoreThreshold;
  options.nms_iou_threshold = kNmsIou;
  options.top_k = kTopK;
  options.upstream_name = "decoder";
  return options;
}

struct ComponentIdentity {
  const char* component_id;
  const char* backend;
  const char* phase;
  const char* kernel_name;
};

std::vector<const simaai::neat::MeasurePluginLatencyWithPercentiles*>
select_exact_component_rows(const simaai::neat::MeasureReportWithPluginPercentiles& report,
                            const ComponentIdentity& identity) {
  std::vector<const simaai::neat::MeasurePluginLatencyWithPercentiles*> matches;
  for (const auto& row : report.plugin_latency) {
    const auto& metric = row.metric;
    if (metric.backend == identity.backend && metric.phase == identity.phase &&
        metric.kernel_name == identity.kernel_name && !metric.stage_name.empty() &&
        metric.stage_name == metric.gst_element_name && !metric.plugin_instance_id.empty()) {
      matches.push_back(&row);
    }
  }
  return matches;
}

void validate_component_selection(
    const ComponentIdentity& identity,
    const std::vector<const simaai::neat::MeasurePluginLatencyWithPercentiles*>& rows,
    std::size_t expected_samples) {
  if (rows.empty()) {
    throw std::runtime_error(std::string("PERF_HARNESS_ERROR:HARNESS_COMPONENT_MISSING: ") +
                             identity.component_id);
  }
  if (rows.size() != 1U) {
    throw std::runtime_error(std::string("PERF_HARNESS_ERROR:HARNESS_COMPONENT_AMBIGUOUS: ") +
                             identity.component_id + " matches=" + std::to_string(rows.size()));
  }
  const auto& row = rows.front()->metric;
  const auto& percentiles = rows.front()->percentiles;
  if (!row.reliable) {
    throw std::runtime_error(std::string("PERF_HARNESS_ERROR:HARNESS_COMPONENT_UNRELIABLE: ") +
                             identity.component_id);
  }
  if (row.calls != expected_samples) {
    throw std::runtime_error(std::string("PERF_HARNESS_ERROR:HARNESS_COMPONENT_SAMPLE_COUNT: ") +
                             identity.component_id + " samples=" + std::to_string(row.calls) +
                             " expected=" + std::to_string(expected_samples));
  }
  if (!percentiles.available || !std::isfinite(percentiles.p50_ms) ||
      !std::isfinite(percentiles.p95_ms) || !std::isfinite(percentiles.p99_ms)) {
    throw std::runtime_error(
        std::string("PERF_HARNESS_ERROR:HARNESS_COMPONENT_PERCENTILES_MISSING: ") +
        identity.component_id);
  }
  if (!std::isfinite(row.avg_ms) || !std::isfinite(row.max_ms) || row.avg_ms < 0.0 ||
      row.max_ms < 0.0) {
    throw std::runtime_error(std::string("PERF_HARNESS_ERROR:HARNESS_SCHEMA_INVALID: ") +
                             identity.component_id + " has invalid latency values");
  }
}

} // namespace

int main() {
  try {
    using namespace simaai::neat;

    // The performance harness parses stdout as one JSON document. Route graph/runtime progress
    // messages to stderr until all measurements and validations are complete.
    sima_perf::ScopedStdoutToStderr progress_output;

    const int warmup = sima_perf::env_int("SIMA_YOLOV8S_PERF_WARMUP", 25);
    const int iterations = sima_perf::env_int("SIMA_PERF_ITERS", 1000);
    const std::string archive = require_yolov8s_archive();
    const cv::Mat image = require_people_image();

    Model model(archive, make_model_options());
    Graph graph;
    graph.add(nodes::Input());
    graph.add(nodes::groups::Preprocess(model));
    graph.add(nodes::groups::Infer(model));
    graph.add(nodes::SimaBoxDecode(model, BoxDecodeType::YoloV8, kScoreThreshold, kNmsIou, kTopK));
    graph.add(nodes::Output());

    auto make_sample = [&]() {
      return Sample{Sample::from_image(image, ImageSpec::PixelFormat::BGR, TensorMemory::DSP)};
    };

    const auto startup_t0 = sima_perf::Clock::now();
    Run run = graph.build_seeded_internal(make_sample(), RunMode::Sync);
    const auto startup_t1 = sima_perf::Clock::now();

    for (int i = 0; i < warmup; ++i) {
      const Sample outputs = run.run(make_sample(), 30000);
      if (outputs.empty()) {
        throw std::runtime_error("YOLOv8s performance warmup returned no output");
      }
    }

    MeasureOptions measure_options;
    measure_options.title = "YOLOv8s full graph and BoxDecode";
    measure_options.model = "yolov8s_w8a8";
    measure_options.input = std::to_string(image.cols) + "x" + std::to_string(image.rows) + " BGR";
    measure_options.placement = "CVU + MLA + on-device BoxDecode";
    measure_options.warmup_ms = 0;
    measure_options.timeout_ms = 30000;
    measure_options.include_plugin_latency = true;
    measure_options.include_edge_latency = false;
    measure_options.include_power = false;
    auto measurement = run.start_measurement(measure_options);

    std::vector<double> latencies_ms;
    latencies_ms.reserve(static_cast<std::size_t>(iterations));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    PowerMonitor power_monitor(sima_perf::power_options_from_env());
#pragma GCC diagnostic pop
    power_monitor.start();
    const auto run_t0 = sima_perf::Clock::now();
    for (int i = 0; i < iterations; ++i) {
      const auto t0 = sima_perf::Clock::now();
      const Sample outputs = run.run(make_sample(), 30000);
      const auto t1 = sima_perf::Clock::now();
      if (outputs.empty()) {
        throw std::runtime_error("YOLOv8s performance run returned no output at iteration " +
                                 std::to_string(i));
      }
      latencies_ms.push_back(sima_perf::elapsed_ms(t0, t1));

      // Keep validation outside the per-sample latency, but inside the measured run, so corrupt
      // output cannot produce attractive performance numbers.
      std::vector<std::uint8_t> payload;
      std::string error;
      if (!objdet::extract_bbox_payload(outputs.front(), i, payload, error)) {
        throw std::runtime_error("YOLOv8s performance output validation failed: " + error);
      }
      (void)objdet::parse_boxes_strict(payload, image.cols, image.rows, kTopK, false);
    }
    const auto run_t1 = sima_perf::Clock::now();
    power_monitor.stop();
    const MeasureReportWithPluginPercentiles measured = measurement.stop_with_plugin_percentiles();
    const MeasureReport& report = measured.report;
    run.stop();

    if (report.outputs != static_cast<std::size_t>(iterations) ||
        !report.latency_samples_collected) {
      throw std::runtime_error("YOLOv8s performance measurement did not correlate every output");
    }
    if (report.plugin_latency_status != "collected") {
      for (const auto& warning : report.warnings)
        std::cerr << "YOLOv8s metrics: " << warning << '\n';
      if (!report.metrics_trace_dir.empty())
        std::cerr << "YOLOv8s metrics trace: " << report.metrics_trace_dir << '\n';
      throw std::runtime_error("YOLOv8s BoxDecode plugin latency was not collected (status=" +
                               report.plugin_latency_status + ")");
    }
    // V2 wall envelopes are deliberate new identities, not aliases for legacy
    // synchronous plugin timing. Keep decode-to-wire scheduling and pool waits.
    // Graph construction applies its per-run name transform (for example, `boxdecode_1`) to the
    // element and stage. Select the stable tracepoint identity and then require exactly one row;
    // requiring stage_name == gst_element_name still rejects malformed or cross-node attribution.
    constexpr ComponentIdentity kBackendComponent{
        "boxdecode_backend_wall_v2", "A65", "Run",
        "boxdecode_backend_wall_v2.execution_envelope_wall"};
    constexpr ComponentIdentity kStageComponent{"boxdecode_stage_wall_v2", "A65", "Exec",
                                                "boxdecode_stage_wall_v2"};
    auto backend_rows = select_exact_component_rows(measured, kBackendComponent);
    auto stage_rows = select_exact_component_rows(measured, kStageComponent);
    validate_component_selection(kBackendComponent, backend_rows,
                                 static_cast<std::size_t>(iterations));
    validate_component_selection(kStageComponent, stage_rows, static_cast<std::size_t>(iterations));

    sima_perf::PerfMetrics metrics;
    const double elapsed_s = sima_perf::elapsed_seconds(run_t0, run_t1);
    metrics.throughput = elapsed_s > 0.0 ? static_cast<double>(iterations) / elapsed_s : 0.0;
    metrics.p50 = sima_perf::percentile(latencies_ms, 50.0);
    metrics.p95 = sima_perf::percentile(latencies_ms, 95.0);
    metrics.startup = sima_perf::elapsed_ms(startup_t0, startup_t1);
    metrics.rss_peak_kb = sima_perf::rss_peak_kb();
    metrics.input_drop_count = report.counters.inputs_dropped;
    metrics.output_drop_count = report.counters.outputs_dropped;

    const PowerSummary power = power_monitor.summary();
    const std::vector<sima_perf::ComponentLatencySelection> component_latency = {
        {kBackendComponent.component_id, std::move(backend_rows)},
        {kStageComponent.component_id, std::move(stage_rows)},
    };
    progress_output.restore();
    sima_perf::emit_metrics_json("yolov8s_boxdecode", iterations, metrics, "sync", &power, &report,
                                 &component_latency);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "perf_yolov8s_boxdecode_test exception: " << error.what() << "\n";
    return 1;
  }
}
