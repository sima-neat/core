#include "graph_migration/common/phase3_graph_test_utils.h"
#include "nodes/io/Input.h"
#include "nodes/common/Output.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/ExecutionPlan.h"
#include "pipeline/Graph.h"
#include "pipeline/RunExport.h"
#include "test_main.h"
#include "test_utils.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

std::filesystem::path tmp_path(const std::string& name) {
  const char* tmp = std::getenv("TMPDIR");
  return std::filesystem::path(tmp ? tmp : "/tmp") / name;
}

bool array_has_name(const nlohmann::json& arr, const std::string& name) {
  for (const auto& item : arr) {
    if (item.contains("name") && item.at("name").get<std::string>() == name) {
      return true;
    }
  }
  return false;
}

bool public_view_has_edge(const nlohmann::json& arr, const std::string& from,
                          const std::string& to) {
  for (const auto& item : arr) {
    if (item.value("from_endpoint", "") == from && item.value("to_endpoint", "") == to) {
      return true;
    }
  }
  return false;
}

bool public_view_has_node_block(const nlohmann::json& arr, const std::string& endpoint,
                                const std::string& block, const std::string& kind) {
  for (const auto& item : arr) {
    if (item.value("endpoint_name", "") == endpoint && item.contains(block) &&
        item.at(block).value("kind", "") == kind) {
      return true;
    }
  }
  return false;
}

bool edge_array_has_link_contract(const nlohmann::json& arr, const std::string& stream_id,
                                  int max_inflight_per_stream, int max_inflight_total) {
  for (const auto& item : arr) {
    if (item.value("link_stream_id", "") == stream_id &&
        item.value("link_max_inflight_per_stream", -1) == max_inflight_per_stream &&
        item.value("link_max_inflight_total", -1) == max_inflight_total) {
      return true;
    }
  }
  return false;
}

bool edge_array_has_stream_id(const nlohmann::json& arr, const std::string& stream_id) {
  for (const auto& item : arr) {
    if (item.value("link_stream_id", "") == stream_id) {
      return true;
    }
  }
  return false;
}

} // namespace

RUN_TEST("graph_migration_phaseA4_run_export_test", [] {
  using namespace simaai::neat;

  Graph input("image");
  input.add(nodes::Input("image"));
  Graph output("classes");
  output.add(nodes::Output("classes"));

  Graph app("exportable");
  GraphLinkOptions link;
  link.stream_id = "export-stream";
  link.max_inflight_per_stream = 3;
  link.max_inflight_total = 5;
  app.connect(input, output, link);

  Run run = app.build();
  require(run.push("image", TensorList{graph_phase3_test::make_rgb_tensor(16, 16, 0x42)}),
          "named push failed: " + run.last_error());
  TensorList tensors = run.pull_tensors("classes", 5000);
  graph_phase3_test::require_nonempty_tensor_output(tensors, "graph run export preflight pull");

  RunExportOptions opt;
  opt.label = "unit_export";
  opt.metadata.push_back(std::make_pair(std::string("test_name"),
                                        std::string("graph_migration_phaseA4_run_export_test")));

  std::string err;
  const std::string body = run_to_json(run, opt, &err);
  require(err.empty(), "run_to_json error: " + err);
  require(!body.empty(), "run_to_json returned empty body");

  const nlohmann::json json = nlohmann::json::parse(body);
  require(json.at("schema").get<std::string>() == "sima.neat.graph_run",
          "wrong graph run export schema");
  require(json.at("schema_version").get<int>() == 1, "wrong graph run schema version");
  require(json.at("label").get<std::string>() == "unit_export", "wrong export label");
  const std::string unlabeled = run_to_json(run, RunExportOptions{}, &err);
  require(err.empty(), "run_to_json with an empty label failed: " + err);
  const std::string label = nlohmann::json::parse(unlabeled).at("label").get<std::string>();
  require(label == "run", "an empty export label should read run, got " + label);
  require(json.at("graph").at("mode").get<std::string>() == "connected",
          "connected graph should export connected mode");
  require(array_has_name(json.at("graph").at("named_inputs"), "image"),
          "export should list named input image");
  require(array_has_name(json.at("graph").at("named_outputs"), "classes"),
          "export should list named output classes");
  require(json.at("graph").at("edges").size() >= 1U, "export should include runtime edges");
  require(json.at("graph").at("public_view").at("nodes").size() >= 2U,
          "export should include public graph nodes");
  require(public_view_has_node_block(json.at("graph").at("public_view").at("nodes"), "image",
                                     "source", "app_push"),
          "export should annotate public Input as an app_push source");
  require(public_view_has_node_block(json.at("graph").at("public_view").at("nodes"), "classes",
                                     "sink", "appsink"),
          "export should annotate public Output as an appsink sink");
  require(public_view_has_edge(json.at("graph").at("public_view").at("edges"), "image", "classes"),
          "export should include public endpoint edge image -> classes");
  require(edge_array_has_link_contract(json.at("graph").at("public_view").at("edges"),
                                       "export-stream", 3, 5),
          "public export should preserve default-policy stream identity and explicit caps");
  require(json.at("graph").at("lowered_view").at("nodes").size() >= 1U,
          "export should include lowered runtime nodes");
  require(edge_array_has_stream_id(json.at("graph").at("edges"), "export-stream"),
          "lowered export should preserve default-policy stream identity");
  require(json.at("run").at("stats").at("outputs_pulled").get<std::uint64_t>() >= 1U,
          "export should include run output counters");
  require(json.at("run").contains("graph_metrics"), "export should include graph metrics block");
  require(json.at("run").at("graph_metrics").at("measurement_scope").get<std::string>() ==
              "run_lifetime",
          "graph metrics should declare run-lifetime scope");
  require(json.at("run").at("graph_metrics").at("throughput_counting").get<std::string>() ==
              "all_pulled_outputs",
          "graph metrics should declare throughput counting semantics");
  require(json.at("run").at("graph_metrics").at("outputs_pulled").get<std::uint64_t>() >= 1U,
          "graph metrics should include output counter headline");
  require(json.at("run").at("graph_metrics").contains("throughput"),
          "graph metrics should include explicit throughput semantics block");
  require(json.at("run").at("graph_metrics").at("throughput").at("scope").get<std::string>() ==
              "run_lifetime",
          "run-lifetime throughput block should declare run_lifetime scope");
  require(json.at("run")
                  .at("graph_metrics")
                  .at("throughput")
                  .at("numerator_counter")
                  .get<std::string>() == "outputs_pulled",
          "throughput block should declare output-pull numerator");
  require(json.at("run").contains("output_materialization"),
          "export should include output materialization semantics");
  require(json.at("run").at("output_materialization").at("timing_available").get<bool>() == false,
          "output materialization should explicitly mark timing unavailable");
  require(json.at("run").contains("node_metrics"), "export should include node metrics array");
  require(json.at("run").at("node_metrics").is_array(), "node metrics should be an array");
  require(json.at("run").contains("plugin_metrics_unattributed"),
          "export should include unattributed plugin metrics array");
  require(json.at("run").at("plugin_metrics_unattributed").is_array(),
          "unattributed plugin metrics should be an array");
  require(!json.at("run").at("identity").at("uuid").get<std::string>().empty(),
          "export should include run identity uuid");
  require(!json.at("run").at("identity").at("hostname").get<std::string>().empty(),
          "export should include run identity hostname");

  MeasureReport measured;
  measured.elapsed_s = 2.0;
  measured.outputs = 4;
  measured.counters.outputs_pulled = 4;
  measured.counters.inputs_pushed = 4;
  measured.throughput_batches_per_s = 2.0;
  measured.throughput_inferences_per_s = 2.0;
  MeasurePluginLatency plugin;
  plugin.name = "MLA:infer";
  plugin.backend = "MLA";
  plugin.phase = "Run";
  plugin.kernel_name = "infer";
  plugin.stage_name = "n1_neatprocessmla";
  plugin.physical_input_index = 0;
  plugin.output_slot = 1;
  plugin.calls = 4;
  plugin.total_ms = 8.0;
  plugin.avg_ms = 2.0;
  plugin.min_ms = 1.5;
  plugin.max_ms = 2.5;
  measured.plugin_latency.push_back(plugin);

  const std::string measured_body = run_to_json(run, measured, opt, &err);
  require(err.empty(), "measured run_to_json error: " + err);
  const nlohmann::json measured_json = nlohmann::json::parse(measured_body);
  require(measured_json.at("run").at("graph_metrics").at("measurement_scope").get<std::string>() ==
              "measured_window",
          "measured export should mark graph metrics as measured-window");
  require(
      measured_json.at("run").at("graph_metrics").at("throughput").at("scope").get<std::string>() ==
          "measured_window",
      "measured throughput block should declare measured-window scope");
  require(measured_json.at("run")
                  .at("graph_metrics")
                  .at("throughput")
                  .at("logical_batch_size")
                  .get<int>() == 1,
          "measured throughput block should expose default logical batch size");
  require(
      nlohmann::json::parse(measured.to_json()).at("options").at("logical_batch_size").get<int>() ==
          1,
      "a default MeasureReport should hold the effective logical batch size 1 in its options");
  require(measured_json.at("run").contains("graph_e2e_latency_ms"),
          "measured export should include explicit graph E2E latency metric block");
  require(measured_json.at("run").at("graph_e2e_latency_ms").at("unit").get<std::string>() ==
              "milliseconds",
          "graph E2E metric should declare units");
  require(measured_json.at("run")
                  .at("graph_e2e_latency_ms")
                  .at("semantics")
                  .get<std::string>()
                  .find("queue_inclusive") != std::string::npos,
          "graph E2E metric should declare queue-inclusive semantics");
  require(measured_json.at("run").at("graph_e2e_latency_ms").contains("correlation_reliable"),
          "graph E2E metric should report correlation reliability");
  require(measured_json.at("run").at("graph_e2e_latency_ms").contains("survivor_biased"),
          "graph E2E metric should report survivor-bias status");
  require(measured_json.at("run").contains("output_materialization"),
          "measured export should include output materialization semantics");
  require(
      measured_json.at("run").at("output_materialization").contains("copy_map_timing_available"),
      "measured export should state whether copy/map timing is available");
  require(!measured_json.at("run")
               .at("output_materialization")
               .at("copy_map_timing_available")
               .get<bool>(),
          "measured export should not imply output materialization timing is available");
  require(measured_json.at("run").at("output_materialization").contains("claim_status"),
          "measured export should include output materialization claim status");
  const std::filesystem::path measured_path = tmp_path("run_export_measured.neat.graph_run.json");
  std::filesystem::remove(measured_path);
  {
    std::ofstream measured_out(measured_path);
    measured_out << measured_body << "\n";
  }
  require(std::filesystem::exists(measured_path), "measured run_to_json artifact was not written");
  std::ifstream measured_in(measured_path);
  const nlohmann::json measured_saved = nlohmann::json::parse(measured_in);
  require(measured_saved.at("run").contains("graph_e2e_latency_ms"),
          "saved measured export should contain graph E2E latency");
  require(measured_saved.at("run")
                  .at("graph_metrics")
                  .at("throughput")
                  .at("scope")
                  .get<std::string>() == "measured_window",
          "saved measured export should preserve measured-window throughput scope");
  require(measured_saved.at("run").contains("output_materialization"),
          "saved measured export should preserve output materialization semantics");
  require(measured_json.at("run")
                  .at("plugin_metrics_unattributed")
                  .at(0)
                  .at("phase")
                  .get<std::string>() == "Run",
          "measured export should preserve plugin phase");
  require(measured_json.at("run")
                  .at("plugin_metrics_unattributed")
                  .at(0)
                  .at("latency_ms")
                  .at("total_ms")
                  .get<double>() == 8.0,
          "measured export should preserve plugin total latency");
  if (!json.at("run").at("node_metrics").empty() &&
      !json.at("run").at("node_metrics").at(0).at("runtime_node_id").is_null()) {
    MeasureReport direct_measured = measured;
    MeasurePluginLatency direct_plugin;
    direct_plugin.name = "A65:direct";
    direct_plugin.backend = "A65";
    direct_plugin.phase = "Run";
    direct_plugin.kernel_name = "direct";
    direct_plugin.runtime_node_id =
        json.at("run").at("node_metrics").at(0).at("runtime_node_id").get<std::int32_t>();
    if (!json.at("run").at("node_metrics").at(0).at("pipeline_segment_id").is_null()) {
      direct_plugin.pipeline_segment_id =
          json.at("run").at("node_metrics").at(0).at("pipeline_segment_id").get<std::int32_t>();
    }
    direct_plugin.calls = 1;
    direct_plugin.total_ms = 1.0;
    direct_plugin.avg_ms = 1.0;
    direct_plugin.min_ms = 1.0;
    direct_plugin.max_ms = 1.0;
    direct_measured.plugin_latency.insert(direct_measured.plugin_latency.begin(), direct_plugin);
    const nlohmann::json direct_json =
        nlohmann::json::parse(run_to_json(run, direct_measured, opt, &err));
    require(err.empty(), "direct-attributed measured export error: " + err);
    bool saw_direct_nested_plugin = false;
    for (const auto& node_metric : direct_json.at("run").at("node_metrics")) {
      for (const auto& nested : node_metric.value("plugins", nlohmann::json::array())) {
        saw_direct_nested_plugin =
            saw_direct_nested_plugin || nested.value("name", "") == "A65:direct";
      }
    }
    require(saw_direct_nested_plugin,
            "measured export should nest plugin metrics with explicit runtime_node_id");
  }

  require(measured_json.at("run").at("node_metrics").size() ==
              json.at("run").at("node_metrics").size(),
          "empty measured rows should preserve lifetime node metrics");
  MeasureReport with_nodes;
  with_nodes.node_metrics.emplace_back().node_id = "measured_node";
  with_nodes.node_metrics.back().runtime_node_id = 7;
  auto& measured_plugin = with_nodes.plugin_latency.emplace_back();
  measured_plugin.runtime_node_id = 7;
  measured_plugin.name = "A65:measured";
  measured_plugin.calls = 1;
  const auto standalone = nlohmann::json::parse(with_nodes.to_json());
  require(standalone.at("node_metrics").at(0).at("plugins").size() == 1,
          "standalone report should attribute the plugin once");
  const auto with_nodes_json = nlohmann::json::parse(run_to_json(run, with_nodes, opt, &err));
  const auto& rows = with_nodes_json.at("run").at("node_metrics");
  require(rows.at(0).at("plugins").size() == 1,
          "measured run should attribute the plugin once, got " +
              std::to_string(rows.at(0).at("plugins").size()));
  require(rows.size() == 1 && rows.at(0).at("node_id") == "measured_node" &&
              rows.at(0).at("aggregation") == "measured_window",
          "measured rows should replace lifetime node metrics");

  RunExportOptions no_metrics = opt;
  no_metrics.include_metrics = false;
  const auto no_metrics_json = nlohmann::json::parse(run_to_json(run, measured, no_metrics, &err));
  require(no_metrics_json.at("run").at("node_metrics") == nlohmann::json::array(),
          "measured export without lifetime metrics should preserve an empty node array");
  require(run_to_json(Run{}, measured, opt, &err).empty() &&
              err == "run_to_json: Run has no runtime core",
          "measured export should preserve the missing runtime error");

  RunExportOptions wide = opt;
  wide.indent = 1024;
  err.clear();
  const std::string wide_body = run_to_json(run, wide, &err);
  require(err.empty() && !wide_body.empty(), "run_to_json with indent 1024 failed: " + err);
  require(nlohmann::json::parse(wide_body).at("schema") == "sima.neat.graph_run",
          "run_to_json with indent 1024 has the wrong schema");
  const std::string wide_measured = run_to_json(run, measured, wide, &err);
  require(err.empty() && nlohmann::json::parse(wide_measured).at("run").contains("measurement"),
          "measured run_to_json with indent 1024 failed: " + err);
  wide.indent = -1;
  const std::string compact = run_to_json(run, wide, &err);
  require(err.empty() && compact.find('\n') == std::string::npos &&
              nlohmann::json::parse(compact).at("schema") == "sima.neat.graph_run",
          "negative indent should export one line");
  for (int indent : {1025, std::numeric_limits<int>::max()}) {
    wide.indent = indent;
    const std::string expected =
        "[misconfig.option_out_of_range] RunExportOptions.indent " + std::to_string(indent);
    err.clear();
    require(run_to_json(run, wide, &err).empty(), "run_to_json accepted excessive indent");
    require_contains(err, expected, "run_to_json indent error");
    err.clear();
    require(run_to_json(run, measured, wide, &err).empty(),
            "measured run_to_json accepted excessive indent");
    require_contains(err, expected, "measured run_to_json indent error");
  }
  require_neat_error([&] { (void)measured.to_json(1025); }, error_codes::kOptionOutOfRange,
                     "MeasureReport::to_json indent 1025");
  require_neat_error([] { (void)ExecutionPlan{}.to_json(1025); }, error_codes::kOptionOutOfRange,
                     "ExecutionPlan::to_json indent 1025");

  const std::filesystem::path path = tmp_path("run_export.neat.graph_run.json");
  std::filesystem::remove(path);
  require(save_run_json(run, path.string(), opt, &err), "save_run_json failed: " + err);
  require(std::filesystem::exists(path), "save_run_json did not create output file");
  std::ifstream in(path);
  const nlohmann::json saved = nlohmann::json::parse(in);
  require(saved.at("schema").get<std::string>() == "sima.neat.graph_run",
          "saved export schema mismatch");
  run.close();

  Graph auto_input("auto_image");
  auto_input.add(nodes::Input("auto_image"));
  Graph auto_output("auto_classes");
  auto_output.add(nodes::Output("auto_classes"));
  Graph auto_app("auto_exportable");
  auto_app.connect(auto_input, auto_output);

  const std::filesystem::path auto_path = tmp_path("graph_run_auto_export.neat.graph_run.json");
  std::filesystem::remove(auto_path);
  std::filesystem::remove(std::filesystem::path(auto_path.string() + ".tmp"));

  RunOptions build_opt;
  build_opt.run_export.path = auto_path.string();
  build_opt.run_export.label = "auto_export";
  Run auto_run = auto_app.build(build_opt);
  require(std::filesystem::exists(auto_path), "Graph::build auto export did not create JSON");
  std::ifstream auto_in(auto_path);
  const nlohmann::json auto_json = nlohmann::json::parse(auto_in);
  require(auto_json.at("schema").get<std::string>() == "sima.neat.graph_run",
          "auto export schema mismatch");
  require(auto_json.at("label").get<std::string>() == "auto_export", "auto export label mismatch");
  require(array_has_name(auto_json.at("graph").at("named_inputs"), "auto_image"),
          "auto export should list named input auto_image");
  require(array_has_name(auto_json.at("graph").at("named_outputs"), "auto_classes"),
          "auto export should list named output auto_classes");
  require(public_view_has_edge(auto_json.at("graph").at("public_view").at("edges"), "auto_image",
                               "auto_classes"),
          "auto export should include public endpoint edge auto_image -> auto_classes");
  auto_run.close();

  RunOptions no_export_opt;
  no_export_opt.run_export.indent = 1025;
  Run no_export_run = auto_app.build(no_export_opt);
  no_export_run.close();

  auto_in.close();
  std::filesystem::remove(auto_path);
  build_opt.run_export.indent = 1025;
  require_neat_error([&] { (void)auto_app.build(build_opt); }, error_codes::kOptionOutOfRange,
                     "RunOptions.run_export.indent 1025");
  build_opt.graph_run_export = build_opt.run_export;
  build_opt.run_export = {};
  require_neat_error([&] { (void)auto_app.build(build_opt); }, error_codes::kOptionOutOfRange,
                     "RunOptions.graph_run_export.indent 1025");
  require(!std::filesystem::exists(auto_path), "invalid auto export created an output file");

  struct LifetimeGuard {
    std::promise<void> released;
    ~LifetimeGuard() {
      released.set_value();
    }
  };
  auto guard = std::make_shared<LifetimeGuard>();
  auto guard_released = guard->released.get_future();
  {
    Graph invalid_export("invalid_auto_export");
    invalid_export.add(nodes::Input());
    invalid_export.add(nodes::Output());
    const TensorList inputs{graph_phase3_test::make_rgb_tensor(16, 16)};
    require_neat_error([&] { (void)invalid_export.build(inputs, build_opt); },
                       error_codes::kOptionOutOfRange, "RunOptions.graph_run_export.indent 1025");
    invalid_export.set_guard(std::move(guard));
    build_opt.run_export.path = (auto_path / "missing" / "run.json").string();
    bool refused = false;
    try {
      (void)invalid_export.build(inputs, build_opt);
    } catch (const std::runtime_error& error) {
      require_contains(error.what(), "save_run_json: cannot open", "auto export path error");
      refused = true;
    }
    require(refused, "Graph::build must reject an unwritable path");
  }
  require(!std::filesystem::exists(auto_path), "invalid auto export created an output file");
  require(guard_released.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
          "failed auto export did not release its runtime guard");
});
