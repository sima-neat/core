// The time per node of a Graph (MeasureReport::node_metrics and the run-lifetime report), the same
// graphs and frames on both backends, compared with GStreamer's record
// (support/backend_selection.h): one row per node with the same id, label and kind, as many samples
// as frames, and a time that is near GStreamer's. Rows:
//   linear     Input -> Dequant -> Output, a kernel on the A65: two measurements that overlap, one
//              begun before the first push and stopped after the Run is closed.
//   named      the same with named endpoints; connected: of several Graphs, with a branch.
//   counters   outputs_ready and the averages of the input's statistics, each backend's printed.
//   options    (Dataflow) what a measurement says of the traces that this backend has not.
//   images     Resize -> ColorConvert on the EV74.
//   model      a YOLOv8 detection model, built by itself and connected.
// It needs the EV74 on the Kernels firmware and that model's package (--model-package
// <X_mpk.tar.gz>, SIMA_TEST_BOXDECODE_MODEL_PACKAGE or SIMA_YOLO_TAR). --row=<name> runs one row,
// which asks only for what it uses.

#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "cli_utils.h"
#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "neat/nodes.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphMetrics.h"
#include "pipeline/Run.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;
using Rows = std::vector<GraphNodeMetrics>;
using Names = std::vector<std::string>;

constexpr std::chrono::milliseconds kPull{30000};
constexpr int kFrames = 12;
constexpr int kBefore = 5; // the frames in front of the second measurement

// 1 MB, so that the work is long beside what it takes to hand a message on.
Tensor int8_frame(int frame) {
  std::vector<std::int8_t> values(128U * 128U * 64U);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<std::int8_t>(i * 7U + static_cast<std::size_t>(frame) * 31U);
  }
  Tensor t = Tensor::from_vector(values, {128, 128, 64}, TensorMemory::CPU);
  t.layout = TensorLayout::HWC;
  return t;
}

Tensor image_frame(int frame) {
  std::vector<std::uint8_t> bytes(1280U * 720U * 3U);
  for (std::size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<std::uint8_t>(i * 7U + i / 61U + static_cast<std::size_t>(frame) * 31U);
  }
  Tensor t = Tensor::from_vector(bytes, {720, 1280, 3}, TensorMemory::DSP);
  t.layout = TensorLayout::HWC;
  t.semantic.image = ImageSpec{ImageSpec::PixelFormat::BGR, ""};
  return t;
}

GraphOptions on_cpu() {
  GraphOptions options;
  options.processcvu_requested_run_target = "CPU";
  return options;
}

std::shared_ptr<Node> dequant() {
  DequantOptions options;
  options.q_scale = 20.0;
  options.q_zp = 3;
  return nodes::Dequant(options);
}

InputOptions int8_input() {
  InputOptions in;
  in.payload_type = PayloadType::Tensor;
  in.dtype = TensorDType::Int8;
  in.shape = {128, 128, 64};
  return in;
}

MeasureOptions plain() {
  MeasureOptions options;
  options.include_plugin_latency = false;
  options.include_edge_latency = false;
  options.include_message_latency = false;
  return options;
}

std::string row_text(const GraphNodeMetrics& row) {
  std::string ids;
  for (const std::string& id : row.public_node_ids) {
    ids += id + " ";
  }
  return row.node_id + "|" + ids + "|" + row.kind + "|" + row.label + "|segment " +
         std::to_string(row.pipeline_segment_id);
}

std::string rows_text(const Rows& rows) {
  std::string out;
  for (const GraphNodeMetrics& row : rows) {
    out += row_text(row) + "\n";
  }
  return out;
}

std::string names_text(const Names& names) {
  std::string out;
  for (const std::string& name : names) {
    out += (out.empty() ? "" : ", ") + name;
  }
  return out;
}

// The rows with work, in order: `samples` each, and one element per operator of `works` (per row;
// Dataflow's). `lifetime`: the smallest and the largest time are known, else they are not.
void check_rows(const std::string& at, const Rows& rows, std::uint64_t samples,
                const std::vector<Names>& works, bool lifetime) {
  std::size_t with_work = 0;
  for (const GraphNodeMetrics& row : rows) {
    const NodeLatencySummary& time = row.latency;
    const std::string what = at + " " + row_text(row);
    if (time.samples == 0U) {
      require(time.total_ms == 0.0 && time.avg_ms == 0.0, what + ": a time without a sample");
      require(!sima_test::on_dataflow() || row.element_names.empty(),
              what + ": operators (" + names_text(row.element_names) + ") that did not work");
      continue;
    }
    if (!sima_test::on_dataflow()) {
      continue; // its caps filters and queues have samples too
    }
    require(with_work < works.size() && row.element_names == works[with_work],
            what + ": works " + names_text(row.element_names));
    ++with_work;
    double total = 0.0;
    for (const GraphElementMetrics& element : row.elements) {
      require(element.latency.samples == samples,
              what + ": " + element.name + " has " + std::to_string(element.latency.samples) +
                  " samples of " + std::to_string(samples) + " frames");
      total += element.latency.total_ms;
      require(element.latency.min_max_available == lifetime,
              what + ": " + element.name + "'s smallest and largest time");
      require(!lifetime || (element.latency.min_ms > 0.0 &&
                            element.latency.min_ms <= element.latency.avg_ms * 1.0001 &&
                            element.latency.avg_ms <= element.latency.max_ms * 1.0001),
              what + ": " + element.name + " min <= avg <= max");
    }
    require(time.samples == samples, what + ": " + std::to_string(time.samples) + " samples");
    require(std::abs(time.total_ms - total) < 1e-6 &&
                std::abs(time.avg_ms - total / static_cast<double>(samples)) < 1e-6,
            what + ": the node's time is the sum of its operators'");
  }
  require(!sima_test::on_dataflow() || with_work == works.size(),
          at + ": " + std::to_string(with_work) + " rows with work of " +
              std::to_string(works.size()));
}

// The rows are GStreamer's, and the least time of each row in `timed` (its id) is near
// GStreamer's: both run the same kernel. The least one, since a busy CPU only adds to a time.
void compare(const std::string& at, const Rows& rows, const Names& timed,
             sima_test::Reference& ref) {
  ref.equal(at + ".rows", rows_text(rows));
  for (const std::string& id : timed) {
    const auto row =
        std::find_if(rows.begin(), rows.end(), [&id](const auto& r) { return r.node_id == id; });
    require(row != rows.end() && row->latency.min_max_available && row->latency.min_ms > 0.0,
            at + ": no least time of " + id);
    const double least = row->latency.min_ms;
    const std::string key = at + "." + id + ".min_ms";
    if (ref.comparing()) {
      const double gst = std::stod(ref.recorded(key));
      std::cout << "[" << key << "] GStreamer " << gst << " / Dataflow " << least << "\n";
      require(least > gst / 5.0 && least < gst * 5.0,
              key + ": GStreamer " + std::to_string(gst) + " / Dataflow " + std::to_string(least));
    } else {
      ref.note(key, std::to_string(least));
    }
  }
}

using Turn = std::function<void(int frame)>; // pushes a frame and pulls its result

// Waits until each step has counted `samples` frames since the build (Dataflow): a step counts a
// frame just after it handed the result on.
void settle(const Run& run, std::uint64_t samples) {
  const auto end = std::chrono::steady_clock::now() + kPull;
  while (sima_test::on_dataflow()) {
    std::uint64_t least = UINT64_MAX;
    for (const auto& row : build_graph_metrics_report_run_lifetime(run).node_metrics) {
      for (const auto& element : row.elements) {
        least = std::min(least, element.latency.samples);
      }
    }
    if (least != UINT64_MAX && least >= samples) {
      return;
    }
    require(std::chrono::steady_clock::now() < end,
            std::to_string(least) + " samples of " + std::to_string(samples));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// kFrames frames through `run`, one at a time, in two measurements that overlap; the first one is
// stopped after the Run is closed. `seed`: the frames that the build ran through the graph.
void measured(const std::string& at, Run& run, std::uint64_t seed, const Turn& turn,
              const std::vector<Names>& works, const Names& timed, sima_test::Reference& ref) {
  settle(run, seed);
  MeasureScope whole = run.start_measurement(plain());
  std::optional<MeasureScope> part;
  for (int i = 0; i < kFrames; ++i) {
    if (i == kBefore) {
      settle(run, seed + kBefore);
      part.emplace(run.start_measurement(plain()));
    }
    turn(i);
  }
  settle(run, seed + kFrames);
  const MeasureReport second = part->stop();
  check_rows(at + " part", second.node_metrics, kFrames - kBefore, works, false);
  ref.equal(at + ".rows", rows_text(second.node_metrics));
  const GraphMetricsReport life = build_graph_metrics_report_run_lifetime(run);
  check_rows(at + " lifetime", life.node_metrics, kFrames + seed, works, true);
  compare(at + ".lifetime", life.node_metrics, timed, ref);

  run.close(); // GStreamer's rows go with its pipeline, Dataflow's stay
  const MeasureReport first = whole.stop();
  if (sima_test::on_dataflow()) {
    check_rows(at + " whole", first.node_metrics, kFrames, works, false);
  }
  ref.equal(at + ".aggregation", life.aggregation);
  require(life.latency_semantics ==
              (sima_test::on_dataflow() ? "sum_operator_residency" : "sum_element_residency"),
          at + ": latency_semantics " + life.latency_semantics);
  const nlohmann::json json = nlohmann::json::parse(first.to_json());
  const std::string semantics = json.at("graph_metrics").at("latency_semantics");
  require(semantics == life.latency_semantics + "_delta", at + ": to_json's " + semantics);
}

Turn turns(Run& run, const std::function<Tensor(int)>& frame, const std::string& in = {},
           const Names& outs = {""}) {
  return [&run, frame, in, outs](int i) {
    const TensorList item{frame(i)};
    require(in.empty() ? run.push(item) : run.push(in, item), "push: " + run.last_error());
    for (const std::string& out : outs) {
      require(out.empty() ? run.pull(kPull).ok() : run.pull(out, kPull).ok(),
              "pull " + out + ": " + run.last_error());
    }
  };
}

void linear(sima_test::Reference& ref) {
  Graph g(on_cpu());
  g.add(nodes::Input(int8_input()));
  g.add(dequant());
  g.add(nodes::Output());
  Run run = g.build(TensorList{int8_frame(0)});
  measured("linear", run, 1, turns(run, int8_frame), {{"dequantization"}}, {"n1"}, ref);
}

void named(sima_test::Reference& ref) {
  Graph g(on_cpu());
  g.add(nodes::Input("in", int8_input()));
  g.add(dequant());
  g.add(nodes::Output("out"));
  Run run = g.build();
  measured("named", run, 0, turns(run, int8_frame, "in", {"out"}), {{"dequantization"}}, {}, ref);
}

void connected(sima_test::Reference& ref) {
  Graph source;
  source.add(nodes::Input("in", int8_input()));
  Graph work("values");
  work.add(dequant());
  Graph result;
  result.add(nodes::Output("out"));
  Graph pushed;
  pushed.add(nodes::Output("pushed"));
  Graph app(on_cpu());
  app.connect(source, work);
  app.connect(work, result);
  app.connect(source, pushed);
  Run run = app.build();
  measured("connected", run, 0, turns(run, int8_frame, "in", {"out", "pushed"}),
           {{"dequantization"}}, {"n1"}, ref);
}

// What each backend counts beside the rows, in a Run without a node that works.
void counters(sima_test::Reference& ref) {
  Graph g;
  g.add(nodes::Input(int8_input()));
  g.add(nodes::Output());
  Run run = g.build(TensorList{int8_frame(0)});
  MeasureScope scope = run.start_measurement(plain());
  const Turn turn = turns(run, int8_frame);
  for (int i = 0; i < kFrames; ++i) {
    turn(i);
  }
  const MeasureReport report = scope.stop();
  run.close();
  ref.equal("counters.outputs_ready", std::to_string(report.counters.outputs_ready));
  ref.note("counters.avg_map_us", std::to_string(report.input.avg_map_us));
  ref.note("counters.avg_decode_us", std::to_string(report.input.avg_decode_us));
}

void options() {
  Graph g(on_cpu());
  g.add(nodes::Input(int8_input()));
  g.add(dequant());
  g.add(nodes::Output());
  Run run = g.build(TensorList{int8_frame(0)});
  MeasureOptions all;
  all.include_plugin_latency = true;
  all.include_edge_latency = true;
  all.include_message_latency = true;
  MeasureScope scope = run.start_measurement(all);
  turns(run, int8_frame)(0);
  settle(run, 2U);
  const MeasureReport report = scope.stop();
  run.close();
  require(report.plugin_latency_status == "unavailable" &&
              report.message_latency_status == "unavailable" &&
              report.path_timing.status == "unavailable_on_dataflow" &&
              !report.path_timing.available && !report.path_timing.reason.empty(),
          "options: " + report.plugin_latency_status + ", " + report.message_latency_status + ", " +
              report.path_timing.status);
  require(report.warnings.size() == 3U, "options: a warning for each trace that is not there");
  for (const std::string& warning : report.warnings) {
    require(warning.find("node_metrics") != std::string::npos,
            "options: the warning says what to read: " + warning);
  }
  check_rows("options", report.node_metrics, 1U, {{"dequantization"}}, false);
}

void images(sima_test::Reference& ref) {
  Graph g;
  InputOptions in;
  in.payload_type = PayloadType::Image;
  in.format = FormatTag::BGR;
  g.add(nodes::Input(in));
  ResizeOptions resize;
  resize.width = 640;
  resize.height = 360;
  g.add(nodes::Resize(resize));
  g.add(nodes::ColorConvert({.output_format = ImageFormat::NV12}));
  g.add(nodes::Output());
  Run run = g.build(TensorList{image_frame(0)});
  measured("images", run, 1, turns(run, image_frame), {{"resizing"}, {"color conversion"}},
           {"n1", "n2"}, ref);
}

Model::Options detection() {
  Model::Options o;
  o.preprocess.kind = InputKind::Image;
  o.preprocess.enable = AutoFlag::On;
  o.preprocess.normalize.enable = AutoFlag::On;
  o.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
  o.decode_type = BoxDecodeType::YoloV8;
  o.score_threshold = 0.49F;
  o.nms_iou_threshold = 0.5F;
  o.top_k = 100;
  return o;
}

void model(const std::string& archive, sima_test::Reference& ref) {
  const std::vector<Names> works{
      {"preprocessing"}, {"inference"}, {"box decoding", "result formatting"}};
  Model m(archive, detection());
  {
    Model::Runner runner = m.build(TensorList{image_frame(0)});
    Run& run = internal::ModelAccess::run(runner);
    const Turn turn = [&runner](int i) {
      require(runner.push(TensorList{image_frame(i)}), "model: push");
      require(!runner.pull(static_cast<int>(kPull.count())).empty(), "model: pull");
    };
    measured("model", run, 1, turn, works, {}, ref);
  }
  Graph source;
  InputOptions in;
  in.payload_type = PayloadType::Image;
  in.format = FormatTag::BGR;
  in.width = 1280;
  in.height = 720;
  source.add(nodes::Input("in", in));
  Graph result;
  result.add(nodes::Output("out"));
  Graph app;
  const Graph detector = m.graph();
  app.connect(source, detector);
  app.connect(detector, result);
  Run run = app.build(TensorList{image_frame(0)});
  // The nodes are connected in one line and run together: one row.
  measured("model connected", run, 1, turns(run, image_frame, "in", {"out"}),
           {{"preprocessing", "inference", "box decoding", "result formatting"}}, {}, ref);
}

} // namespace

int main(int argc, char** argv) {
  std::string archive;
  sima_test::get_arg(argc, argv, "--model-package", archive);
  for (const char* name : {"SIMA_TEST_BOXDECODE_MODEL_PACKAGE", "SIMA_YOLO_TAR"}) {
    if (const char* staged = std::getenv(name); archive.empty() && staged) {
      archive = staged;
    }
  }
  const std::string only = sima_test::arg_value(argc, argv, "row");
  if ((only.empty() || only == "model") && (archive.empty() || !std::ifstream(archive))) {
    return skip_test("unit_node_metrics_test needs a YOLOv8 detection model package "
                     "(--model-package <X_mpk.tar.gz>, SIMA_TEST_BOXDECODE_MODEL_PACKAGE or "
                     "SIMA_YOLO_TAR)");
  }
  return sima_test::run_test("unit_node_metrics_test", [&] {
    sima_test::select_backend(argc, argv);
    sima_test::Reference ref = sima_test::Reference::from_args(argc, argv);
    const auto row = [&only](const std::string& name, const std::function<void()>& body) {
      if (only.empty() || only == name) {
        body();
        std::cout << "[row] " << name << " ok\n";
      }
    };
    row("linear", [&] { linear(ref); });
    row("named", [&] { named(ref); });
    row("connected", [&] { connected(ref); });
    row("counters", [&] { counters(ref); });
    if (sima_test::on_dataflow()) {
      row("options", [] { options(); });
    }
    row("images", [&] { images(ref); });
    row("model", [&] { model(archive, ref); });
    if (only.empty() || !sima_test::on_dataflow()) {
      ref.finish();
    }
  });
}
