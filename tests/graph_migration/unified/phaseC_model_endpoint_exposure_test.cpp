#include "graphs/Fragments.h"
#include "model/Model.h"
#include "model_archive_fixture_utils.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core/mat.hpp>

namespace {

sima_test::ModelArchiveFixture make_multi_ingress_model_fixture(const std::string& tag,
                                                                bool named = true) {
  std::string manifest = R"json({
  "name": "phaseC_multi_ingress",
  "model_path": "phaseC_multi_ingress.onnx",
  "model_sdk_version": "2.0.0",
  "sequence": 1,
  "input_nodes": [
    { "name": "image_l",  "type": "buffer", "size": 64 },
    { "name": "image_uv", "type": "buffer", "size": 64 }
  ],
  "plugins": [
    {
      "name": "quantize_l",
      "sequence": 1,
      "processor": "EV74",
      "config_params": {
        "kernel": "quantization_transform",
        "params": {
          "channel_params": [[255.0, -128]],
          "num_bits": 8,
          "rounding": "TONEAREST",
          "input_shapes": [[1, 4, 4, 1]],
          "output_shapes": [[1, 4, 4, 1]],
          "output_data_type": "int8"
        },
        "desired_batch_size": 1,
        "actual_batch_size": 1
      },
      "input_nodes": [
        { "name": "image_l", "size": 64, "logical_shape": [1, 4, 4, 1], "logical_dtype": "FP32" }
      ],
      "output_nodes": [
        { "name": "quantize_l", "type": "buffer", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "quantize_uv",
      "sequence": 2,
      "processor": "EV74",
      "config_params": {
        "kernel": "quantization_transform",
        "params": {
          "channel_params": [[255.0, -128]],
          "num_bits": 8,
          "rounding": "TONEAREST",
          "input_shapes": [[1, 4, 4, 1]],
          "output_shapes": [[1, 4, 4, 1]],
          "output_data_type": "int8"
        },
        "desired_batch_size": 1,
        "actual_batch_size": 1
      },
      "input_nodes": [
        { "name": "image_uv", "size": 64, "logical_shape": [1, 4, 4, 1], "logical_dtype": "FP32" }
      ],
      "output_nodes": [
        { "name": "quantize_uv", "type": "buffer", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "MLA_0_ifm_pack_transform",
      "sequence": 3,
      "processor": "EV74",
      "config_params": {
        "kernel": "pack_transform",
        "params": {
          "input_shapes": [[1, 4, 4, 1], [1, 4, 4, 1]],
          "output_shapes": [[1, 32]]
        },
        "desired_batch_size": 1,
        "actual_batch_size": 1
      },
      "input_nodes": [
        { "name": "quantize_l",  "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" },
        { "name": "quantize_uv", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "output_nodes": [
        { "name": "MLA_0_ifm_pack_transform", "type": "buffer", "size": 32,
          "logical_shape": [1, 32], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "MLA_0",
      "sequence": 4,
      "processor": "MLA",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "number_of_quads_to_user": 1,
        "input_types": [{"scalar": "int8", "shape": [1, 32]}],
        "output_types": [{"scalar": "int8", "shape": [1, 4, 4, 1]}]
      },
      "input_nodes": [
        { "name": "MLA_0_ifm_pack_transform", "size": 32,
          "logical_shape": [1, 32], "logical_dtype": "INT8" }
      ],
      "output_nodes": [
        { "name": "classes", "type": "buffer", "size": 16,
          "logical_shape": [1, 4, 4, 1], "logical_dtype": "INT8" }
      ],
      "type": "sgpProcess",
      "resources": { "executable": "stage0.elf" }
    }
  ]
})json";
  if (!named) {
    auto mpk = nlohmann::json::parse(manifest);
    mpk.erase("name");
    manifest = mpk.dump();
  }
  const auto fixture = sima_test::make_model_archive_fixture(
      tag, {{"etc/phaseC_multi_ingress_mpk.json", std::move(manifest)}}, false);
  // Each packed INT8 input occupies an aligned 16-byte component. Endpoint graph
  // planning requires topology, but this test never executes MLA.
  const auto share = std::filesystem::path(fixture.root_dir) / "share";
  std::filesystem::create_directories(share);
  sima_test::write_topology_elf(share / "stage0.elf", "data.ifm.b0", 32U, "data.ofm.b0", 16U);
  const std::string archive = "tar -czf " + sima_test::model_archive_shell_quote(fixture.tar_path) +
                              " -C " + sima_test::model_archive_shell_quote(fixture.root_dir) +
                              " .";
  require(std::system(archive.c_str()) == 0, "failed to archive endpoint topology fixture");
  return fixture;
}

void require_contains_local(const std::string& haystack, const std::string& needle,
                            const std::string& label) {
  if (haystack.find(needle) == std::string::npos) {
    throw std::runtime_error(label + ": expected '" + needle + "' in:\n" + haystack);
  }
}

std::filesystem::path tmp_path(const std::string& name) {
  const char* tmp = std::getenv("TMPDIR");
  return std::filesystem::path(tmp ? tmp : "/tmp") / name;
}

void require_file_contains(const std::filesystem::path& path, const std::string& needle,
                           const std::string& label) {
  std::ifstream in(path);
  const std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  if (body.find(needle) == std::string::npos) {
    throw std::runtime_error(label + ": missing '" + needle + "' in\n" + body);
  }
}

} // namespace

RUN_TEST("graph_migration_phaseC_model_endpoint_exposure_test", [] {
  using namespace simaai::neat;

  const auto fixture = make_multi_ingress_model_fixture("phaseC_model_endpoint_exposure");
  Model::Options model_opt;
  model_opt.name_suffix = "_phasec";
  model_opt.processcvu.async = false;
  model_opt.async_queue_depth = 3;
  Model model(fixture.tar_path, model_opt);

  // Report all discovery mismatches before the backend and round-trip checks.
  std::ostringstream discovery_errors;
  const auto check_names = [&](const Graph& graph, const std::vector<std::string>& inputs,
                               const std::vector<std::string>& outputs, const char* label) {
    const auto check = [&](const char* side, const std::vector<std::string>& actual,
                           const std::vector<std::string>& expected) {
      if (actual == expected) {
        return;
      }
      discovery_errors << '\n' << label << ' ' << side << ": expected [";
      for (const auto& name : expected) {
        discovery_errors << ' ' << name;
      }
      discovery_errors << " ], got [";
      for (const auto& name : actual) {
        discovery_errors << ' ' << name;
      }
      discovery_errors << " ]";
    };
    check("inputs", graph.inputs(), inputs);
    check("outputs", graph.outputs(), outputs);
  };

  const std::vector<std::string> ingress({"image_l", "image_uv"});
  const std::vector<std::string> egress{"phasec_multi_ingress__phasec"};
  const Graph model_fragment_for_names = model.graph();
  check_names(model_fragment_for_names, ingress, egress, "bare model");

  const auto renamed_path =
      std::filesystem::path(fixture.tar_path).parent_path() / "renamed_phaseC_model.tar.gz";
  std::filesystem::copy_file(fixture.tar_path, renamed_path,
                             std::filesystem::copy_options::overwrite_existing);
  Model renamed(renamed_path.string(), model_opt);
  const auto renamed_route = renamed.graph();
  check_names(renamed_route, ingress, egress, "renamed archive");

  const auto nameless = make_multi_ingress_model_fixture("phaseC_archive_fallback", false);
  Model nameless_model(nameless.tar_path);
  check_names(nameless_model.graph(), ingress, {"phasec_archive_fallback"}, "nameless archive");

  Graph left("left_source");
  left.add(nodes::Input("image_l"));

  Graph right;
  right.add(nodes::Input("image_uv"));

  Graph classes;
  classes.add(nodes::Output("classes"));

  Graph app("model_endpoints");
  app.connect(left, model);
  check_names(app, ingress, egress, "only image_l connected");
  app.connect(right, model);
  app.connect(model, classes);
  check_names(app, ingress, {"classes"}, "both model inputs connected");

  Graph camera;
  camera.add(nodes::Input("camera"));
  camera.add(nodes::Output("image_l"));
  Graph partial;
  partial.connect(camera, model);
  check_names(partial, {"camera", "image_uv"}, egress, "one model input wired through a producer");

  Graph linear;
  linear.add(nodes::Input("image"));
  linear.add(model);
  check_names(linear, {"image"}, egress, "implicit bundled ingress only");
  linear.add(nodes::Output("predictions"));
  check_names(linear, {"image"}, {"predictions"}, "both implicit crossings");

  Graph output_only;
  output_only.add(model);
  output_only.add(nodes::Output("predictions"));
  check_names(output_only, ingress, {"predictions"}, "implicit egress only");

  Model::RouteOptions discovery_opt;
  discovery_opt.buffer_name = "output";
  const Graph route_for_names = model.graph(discovery_opt);
  check_names(route_for_names, ingress, {"output"}, "bare route with buffer name");

  Graph explicit_collision;
  explicit_collision.add(nodes::Input("image_l"));
  explicit_collision.add(route_for_names);
  explicit_collision.add(nodes::Output("output"));
  check_names(explicit_collision, {"image_l"}, {"output"}, "explicit names equal to hints");

  // The consumed "output" hint must not reserve a name before unnamed sinks are numbered.
  Graph generated;
  generated.add(nodes::Input("image"));
  generated.add(route_for_names);
  generated.add(nodes::Output());
  auto auxiliary = nodes::Input("aux");
  generated.connect(auxiliary, nodes::Output());
  generated.connect(auxiliary, nodes::Output("output_2"));
  check_names(generated, {"image", "aux"}, {"output_2", "output", "output_3"},
              "generated outputs with an explicit suffix");

  Graph open_collision;
  open_collision.add(route_for_names);
  open_collision.connect(auxiliary, nodes::Output());
  check_names(open_collision, {"aux", "image_l", "image_uv"}, {"output", "output_2"},
              "open hint still reserves its name");

  for (const bool include_input : {false, true}) {
    for (const bool include_output : {false, true}) {
      discovery_opt.include_input = include_input;
      discovery_opt.include_output = include_output;
      const Graph route_with_boundaries = model.graph(discovery_opt);
      const std::vector<std::string> expected_inputs =
          include_input ? std::vector<std::string>{} : ingress;
      const std::vector<std::string> expected_outputs =
          include_output ? std::vector<std::string>{} : std::vector<std::string>{"output"};
      const std::string label = std::string("route include_input=") +
                                (include_input ? "true" : "false") +
                                " include_output=" + (include_output ? "true" : "false");
      check_names(route_with_boundaries, expected_inputs, expected_outputs, label.c_str());
      const auto path =
          tmp_path(std::string("phaseC_model_covered_") + (include_input ? "1" : "0") +
                   (include_output ? "1" : "0") + ".neat.json");
      route_with_boundaries.save(path.string());
      check_names(Graph::load(path.string()), expected_inputs, expected_outputs,
                  (label + " after load").c_str());

      std::ifstream stream(path);
      auto legacy = nlohmann::json::parse(stream);
      stream.close();
      auto& fragment = legacy.at("model_fragments").at(0);

      // Core 0.6.x saved output options on the node, not on the model route.
      legacy.erase("element_name_prefix");
      legacy.erase("element_name_suffix");
      legacy.erase("model_execution");
      fragment.erase("model_instance");
      fragment.at("route_options").erase("output");
      if (include_input)
        legacy.at("nodes").front().at("input_options").erase("preprocess_meta");
      if (include_output)
        legacy.at("nodes").back().at("output_options").erase("placement");
      std::ofstream(path) << legacy.dump();
      check_names(Graph::load(path.string()), expected_inputs, expected_outputs,
                  (label + " from Core 0.6.x").c_str());

      // Older files can also describe a full route with an empty or absent role.
      fragment["stage_role"] = "";
      std::ofstream(path) << legacy.dump();
      check_names(Graph::load(path.string()), expected_inputs, expected_outputs,
                  (label + " with empty role").c_str());
      fragment.erase("stage_role");
      std::ofstream(path) << legacy.dump();
      check_names(Graph::load(path.string()), expected_inputs, expected_outputs,
                  (label + " without role").c_str());
    }
  }

  const Graph branch = graphs::Branch("image_input", {"model_image", "original_image"});
  Graph inference("inference");
  inference.add(nodes::Input("model_image"));
  inference.add(model);
  inference.add(nodes::Output("bbox"));
  const Graph combine = graphs::Combine({"original_image", "bbox"}, "render_inputs");
  Graph nested;
  nested.connect(branch, inference);
  nested.connect(branch, combine);
  nested.connect(inference, combine);
  check_names(nested, {"image_input"}, {"render_inputs"}, "nested Branch and Combine");

  require(discovery_errors.str().empty(),
          "model endpoint discovery mismatches:" + discovery_errors.str());

  // Two multi-ingress models cannot share a graph's input route processor. Use
  // an independent named sink to check deduplication of an open model name.
  Graph same_name;
  same_name.connect(camera, model_fragment_for_names);
  same_name.connect(nodes::Input("other_camera"), nodes::Output(egress.front()));
  require(same_name.outputs() == egress, "a repeated open output name should be listed once");

  const Graph matching_input = graphs::Combine({egress.front(), "unrelated_input"}, "combined");
  Graph connect_by_name;
  connect_by_name.connect(model_fragment_for_names, matching_input);
  require_contains_local(connect_by_name.describe(),
                         "endpoint " + egress.front() + " -> " + egress.front(),
                         "aggregate name should select a destination among several inputs");

  const std::string public_description = app.describe();
  require_contains_local(public_description, "endpoint image_l -> image_l",
                         "left ingress should resolve by model endpoint name");
  require_contains_local(public_description, "endpoint image_uv -> image_uv",
                         "right ingress should resolve by model endpoint name");

  const std::string backend = app.describe_backend(false);
  require_contains_local(backend, "JoinBundle",
                         "multi-ingress model edges should lower through JoinBundle");
  require_contains_local(backend, "image_l", "backend plan should preserve image_l endpoint");
  require_contains_local(backend, "image_uv", "backend plan should preserve image_uv endpoint");

  const GraphReport report = app.validate();
  require(report.error_code.empty(), "multi-ingress model endpoint validate should pass, got " +
                                         report.error_code + ": " + report.repro_note);

  const std::filesystem::path saved_path = tmp_path("phaseC_model_endpoint_roundtrip.neat.json");
  std::filesystem::remove(saved_path);
  app.save(saved_path.string());
  require_file_contains(saved_path, "\"from_endpoint\":\"image_l\"",
                        "model endpoint save should preserve left endpoint edge");
  require_file_contains(saved_path, "\"from_endpoint\":\"image_uv\"",
                        "model endpoint save should preserve right endpoint edge");
  require_file_contains(saved_path, "\"model_fragments\"",
                        "model endpoint save should preserve model fragment provenance");
  require_file_contains(saved_path, "\"source_path\"",
                        "model endpoint save should preserve model source path");
  require_file_contains(saved_path, "\"model_options\"",
                        "model endpoint save should preserve model construction options");
  require_file_contains(saved_path, "\"route_options\"",
                        "model endpoint save should preserve model route options");
  require_file_contains(saved_path, "\"name_suffix\":\"_phasec\"",
                        "model endpoint save should preserve model name suffix option");
  require_file_contains(saved_path, "\"async_queue_depth\":3",
                        "model endpoint save should preserve model async queue depth option");

  Graph loaded = Graph::load(saved_path.string());
  check_names(loaded, ingress, {"classes"}, "reloaded connected model");
  const std::string loaded_description = loaded.describe();
  require_contains_local(loaded_description, "endpoint image_l -> image_l",
                         "loaded graph should preserve left model endpoint edge");
  require_contains_local(loaded_description, "endpoint image_uv -> image_uv",
                         "loaded graph should preserve right model endpoint edge");
  const GraphReport loaded_report = loaded.validate();
  require(loaded_report.error_code.empty(),
          "loaded graph should rehydrate model ingress provenance, got " +
              loaded_report.error_code + ": " + loaded_report.repro_note);
  const std::filesystem::path resaved_path = tmp_path("phaseC_model_endpoint_resaved.neat.json");
  std::filesystem::remove(resaved_path);
  loaded.save(resaved_path.string());
  require_file_contains(resaved_path, "\"model_options\"",
                        "loaded graph should preserve model options when saved again");
  require_file_contains(resaved_path, "\"name_suffix\":\"_phasec\"",
                        "loaded graph should preserve model option name suffix when resaved");
  require_file_contains(resaved_path, "\"route_options\"",
                        "loaded graph should preserve route options when saved again");

  const auto partial_path = tmp_path("phaseC_model_partial_roundtrip.neat.json");
  partial.save(partial_path.string());
  Graph loaded_partial = Graph::load(partial_path.string());
  check_names(loaded_partial, {"camera", "image_uv"}, egress, "reloaded partial model");
  std::ifstream saved_partial(partial_path);
  auto wrong_port = nlohmann::json::parse(saved_partial);
  saved_partial.close();
  const auto input_edge = std::ranges::find_if(wrong_port["edges"], [](const auto& edge) {
    return edge.value("to_endpoint", "") == "image_l";
  });
  require(input_edge != wrong_port["edges"].end(), "partial graph must connect image_l");
  auto& ingress_edge = *input_edge;
  ingress_edge["to_endpoint"] = "missing_port";
  std::ofstream(partial_path) << wrong_port.dump();
  require_neat_error([&] { (void)Graph::load(partial_path.string()); }, error_codes::kIoParse,
                     "missing_port", "original");
  ingress_edge["to_endpoint"] = "image_l";
  ingress_edge["kind"] = "public_endpont";
  std::ofstream(partial_path) << wrong_port.dump();
  require_neat_error([&] { (void)Graph::load(partial_path.string()); }, error_codes::kIoParse,
                     "public_endpont", "original");

  Graph second_camera;
  second_camera.add(nodes::Input("second_camera"));
  second_camera.add(nodes::Output("image_l"));
  Graph mirror;
  mirror.add(nodes::Output("mirror"));
  Graph fan;
  GraphLinkOptions link;
  link.policy = GraphLinkPolicy::RealtimeLatestByStream;
  link.queue_depth = 4;
  link.stream_id = "main";
  fan.connect(camera, model_fragment_for_names, link);
  link.stream_id = "second";
  fan.connect(second_camera, model_fragment_for_names, link);
  fan.connect(model_fragment_for_names, classes);
  fan.connect(model_fragment_for_names, mirror);
  const auto fan_path = tmp_path("phaseC_model_fan_in_out_roundtrip.neat.json");
  fan.save(fan_path.string());
  const auto read_saved_fan = [&] {
    std::ifstream in(fan_path);
    return nlohmann::json::parse(in);
  };
  auto fan_definition = read_saved_fan();
  Graph::load(fan_path.string()).save(fan_path.string());
  require(read_saved_fan()["edges"] == fan_definition["edges"],
          "model round trip changed realtime fan-in or default output fan-out");
  int ingress_links = 0;
  for (auto& edge : fan_definition["edges"]) {
    if (edge.value("to_endpoint", "") == "image_l") {
      require(edge.at("link_policy") == "realtime_latest_by_stream",
              "both fan-in links should be realtime");
      edge["link_queue_depth"] = "4";
      ++ingress_links;
    }
  }
  require(ingress_links == 2, "fixture must connect two producers to one model input");
  std::ofstream(fan_path) << fan_definition.dump();
  require_neat_error([&] { (void)Graph::load(fan_path.string()); }, error_codes::kIoParse,
                     "link_queue_depth", "original");
  require(discovery_errors.str().empty(), discovery_errors.str());

  Model::RouteOptions route_opt;
  route_opt.name_suffix = "_route";
  route_opt.buffer_name = "route_pool";
  route_opt.processmla.output_pool_buffers = 6;
  route_opt.async_queue_depth = 5;
  Graph left_route;
  left_route.add(nodes::Input("image_l"));
  Graph right_route;
  right_route.add(nodes::Input("image_uv"));
  Graph route = model.graph(route_opt);
  Graph route_classes;
  route_classes.add(nodes::Output("classes"));
  Graph route_app("model_route_options");
  route_app.connect(left_route, route);
  route_app.connect(right_route, route);
  route_app.connect(route, route_classes);

  const std::filesystem::path route_saved_path =
      tmp_path("phaseC_model_route_options_roundtrip.neat.json");
  std::filesystem::remove(route_saved_path);
  route_app.save(route_saved_path.string());
  require_file_contains(route_saved_path, "\"route_options\"",
                        "explicit model Graph save should preserve route options");
  require_file_contains(route_saved_path, "\"name_suffix\":\"_route\"",
                        "explicit model Graph save should preserve route name suffix");
  require_file_contains(route_saved_path, "\"buffer_name\":\"route_pool\"",
                        "explicit model Graph save should preserve route buffer name");
  require_file_contains(route_saved_path, "\"output_pool_buffers\":6",
                        "explicit model Graph save should preserve MLA route options");
  require_file_contains(route_saved_path, "\"async_queue_depth\":5",
                        "explicit model Graph save should preserve route async queue depth");

  Graph loaded_route_app = Graph::load(route_saved_path.string());
  const GraphReport loaded_route_report = loaded_route_app.validate();
  require(loaded_route_report.error_code.empty(),
          "loaded explicit route Graph should rehydrate model route options, got " +
              loaded_route_report.error_code + ": " + loaded_route_report.repro_note);
  const std::filesystem::path route_resaved_path =
      tmp_path("phaseC_model_route_options_resaved.neat.json");
  std::filesystem::remove(route_resaved_path);
  loaded_route_app.save(route_resaved_path.string());
  require_file_contains(route_resaved_path, "\"model_options\"",
                        "loaded explicit route Graph should preserve model options when resaved");
  require_file_contains(route_resaved_path, "\"route_options\"",
                        "loaded explicit route Graph should preserve route options when resaved");
  require_file_contains(
      route_resaved_path, "\"name_suffix\":\"_route\"",
      "loaded explicit route Graph should preserve route name suffix when resaved");
  require_file_contains(
      route_resaved_path, "\"async_queue_depth\":5",
      "loaded explicit route Graph should preserve route async depth when resaved");

  Model::RouteOptions linear_route_opt;
  linear_route_opt.include_input = true;
  linear_route_opt.include_output = true;
  Graph linear_model = model.graph(linear_route_opt);
  linear_model.set_name("linear_model");
  ValidateOptions linear_validate_opt;
  linear_validate_opt.parse_launch = false;
  const cv::Mat real_validate_input = cv::Mat::zeros(1, 128, CV_8UC1);
  const GraphReport linear_report = linear_model.validate(linear_validate_opt, real_validate_input);
  require(linear_report.error_code.empty(),
          "linear model Graph with explicit Input/Output should validate, got " +
              linear_report.error_code + ": " + linear_report.repro_note);
  const std::filesystem::path linear_saved_path = tmp_path("phaseC_add_model_roundtrip.neat.json");
  std::filesystem::remove(linear_saved_path);
  linear_model.save(linear_saved_path.string());
  require_file_contains(linear_saved_path, "\"model_fragments\"",
                        "linear model Graph save should preserve model fragment provenance");
  require_file_contains(linear_saved_path, "\"source_path\"",
                        "linear model Graph save should preserve model source path");
  require_file_contains(linear_saved_path, "\"model_options\"",
                        "linear model Graph save should preserve model construction options");
  Graph loaded_linear_model = Graph::load(linear_saved_path.string());
  const GraphReport loaded_linear_report =
      loaded_linear_model.validate(linear_validate_opt, real_validate_input);
  require(loaded_linear_report.error_code.empty(),
          "loaded linear model Graph should validate, got " + loaded_linear_report.error_code +
              ": " + loaded_linear_report.repro_note);

  // The alias belongs to the graph endpoint, not the generated output stage.
  std::ifstream saved_linear(linear_saved_path);
  auto alias = nlohmann::json::parse(saved_linear);
  saved_linear.close();
  alias["nodes"].back()["endpoint"] = "predictions";
  std::ofstream(linear_saved_path) << alias.dump();
  Graph::load(linear_saved_path.string()).save(linear_saved_path.string());
  require_file_contains(linear_saved_path, "\"endpoint\":\"predictions\"",
                        "model output alias should survive re-save");
  (void)Graph::load(linear_saved_path.string());

  const auto other = sima_test::make_strict_model_archive_fixture("phaseC_different_route", {},
                                                                  true, "yolo_v9c_seg", true);
  alias["model_fragments"][0]["source_path"] = other.tar_path;
  std::ofstream(linear_saved_path) << alias.dump();
  require_neat_error([&] { (void)Graph::load(linear_saved_path.string()); }, error_codes::kIoParse,
                     "model_fragments[0]", "archive does not produce the saved nodes");

  Graph preprocess_fragment = model.preprocess();
  const std::filesystem::path pre_saved_path =
      tmp_path("phaseC_model_preprocess_fragment.neat.json");
  std::filesystem::remove(pre_saved_path);
  preprocess_fragment.save(pre_saved_path.string());
  require_file_contains(pre_saved_path, "\"model_fragments\"",
                        "Model::preprocess Graph save should preserve model fragment provenance");
  require_file_contains(pre_saved_path, "\"stage_role\":\"preprocess\"",
                        "Model::preprocess Graph save should preserve stage role");
  require_file_contains(pre_saved_path, "\"source_path\"",
                        "Model::preprocess Graph save should preserve source path");
  require_file_contains(pre_saved_path, "\"model_options\"",
                        "Model::preprocess Graph save should preserve model options");
  Graph loaded_preprocess_fragment = Graph::load(pre_saved_path.string());
  const std::filesystem::path pre_resaved_path =
      tmp_path("phaseC_model_preprocess_fragment_resaved.neat.json");
  std::filesystem::remove(pre_resaved_path);
  loaded_preprocess_fragment.save(pre_resaved_path.string());
  require_file_contains(pre_resaved_path, "\"stage_role\":\"preprocess\"",
                        "loaded Model::preprocess Graph should preserve stage role when resaved");
  require_file_contains(
      pre_resaved_path, "\"model_options\"",
      "loaded Model::preprocess Graph should preserve model options when resaved");

  Graph infer_fragment = model.fragment(Model::Stage::Inference);
  const std::filesystem::path infer_saved_path =
      tmp_path("phaseC_model_inference_fragment.neat.json");
  std::filesystem::remove(infer_saved_path);
  infer_fragment.save(infer_saved_path.string());
  require_file_contains(infer_saved_path, "\"stage_role\":\"inference\"",
                        "Model::fragment(Inference) save should preserve stage role");
  Graph loaded_infer_fragment = Graph::load(infer_saved_path.string());
  const std::filesystem::path infer_resaved_path =
      tmp_path("phaseC_model_inference_fragment_resaved.neat.json");
  std::filesystem::remove(infer_resaved_path);
  loaded_infer_fragment.save(infer_resaved_path.string());
  require_file_contains(
      infer_resaved_path, "\"stage_role\":\"inference\"",
      "loaded Model::fragment(Inference) should preserve stage role when resaved");

  Graph linked_stages;
  linked_stages.add(preprocess_fragment);
  linked_stages.add(infer_fragment);
  const auto split_path = tmp_path("phaseC_split_stage_mismatch.neat.json");
  linked_stages.save(split_path.string());
  std::ifstream saved_split(split_path);
  const auto split = nlohmann::json::parse(saved_split);
  saved_split.close();
  const auto& stages = split.at("model_fragments");
  require(stages.at(0).at("model_instance") == 0 && stages.at(1).at("model_instance") == 0,
          "linked stage fixture must record a shared invocation");
  auto mismatched_split = split;
  mismatched_split["model_fragments"][1]["model_options"]["name_suffix"] = "_different";
  std::ofstream(split_path) << mismatched_split.dump();
  require_neat_error([&] { (void)Graph::load(split_path.string()); }, error_codes::kIoParse,
                     "model_fragments[1]", "model_options differs from model_fragments[0]");
  mismatched_split = split;
  mismatched_split["model_fragments"][1]["source_path"] = nameless.tar_path;
  std::ofstream(split_path) << mismatched_split.dump();
  require_neat_error([&] { (void)Graph::load(split_path.string()); }, error_codes::kIoParse,
                     "model_fragments[1]", "source_path differs from model_fragments[0]");

  auto legacy = split;
  for (auto& stage : legacy["model_fragments"])
    stage.erase("model_instance");
  std::ofstream(split_path) << legacy.dump();
  Graph::load(split_path.string()).save(split_path.string());
  const auto restored = nlohmann::json::parse(std::ifstream(split_path)).at("model_fragments");
  require(restored.at(0).at("model_instance") == restored.at(1).at("model_instance"),
          "legacy stages with identical recipes should share one model");

  auto opaque = nlohmann::json::parse(std::ifstream(infer_saved_path));
  opaque["nodes"][0] = nlohmann::json({{"kind", "CustomNode"}, {"fragment", "identity"}});
  std::ofstream(infer_saved_path) << opaque.dump();
  require_neat_error([&] { (void)Graph::load(infer_saved_path.string()); }, error_codes::kIoParse,
                     "model_fragments[0]", "kind");

  Graph wrong;
  wrong.add(nodes::Input("wrong"));
  Graph bad_app;
  bool threw = false;
  try {
    bad_app.connect(wrong, model);
  } catch (const std::exception& e) {
    threw = true;
    require_contains(std::string(e.what()), "image_l",
                     "bad model endpoint diagnostic should list image_l");
    require_contains(std::string(e.what()), "image_uv",
                     "bad model endpoint diagnostic should list image_uv");
  }
  require(threw, "wrongly named source should not silently bind to a multi-ingress model");

  Graph renamed_left;
  renamed_left.add(nodes::Input("a_new_name_image_l"));
  Graph renamed_bad_app;
  threw = false;
  try {
    renamed_bad_app.connect(renamed_left, model);
  } catch (const std::exception& e) {
    threw = true;
    require_contains(std::string(e.what()), "image_l",
                     "renamed model endpoint diagnostic should list image_l");
    require_contains(std::string(e.what()), "image_uv",
                     "renamed model endpoint diagnostic should list image_uv");
  }
  require(threw, "renamed source endpoint should not implicitly bind to model input image_l");

  Graph duplicate_left_a;
  duplicate_left_a.add(nodes::Input("image_l"));
  Graph duplicate_left_b;
  duplicate_left_b.add(nodes::Input("image_l"));
  Graph duplicate_app;
  duplicate_app.connect(duplicate_left_a, model);
  threw = false;
  try {
    duplicate_app.connect(duplicate_left_b, model);
  } catch (const std::exception& e) {
    threw = true;
    require_contains(std::string(e.what()), "image_l",
                     "duplicate model input diagnostic should mention endpoint occupancy");
    require_contains(std::string(e.what()), "already connected",
                     "duplicate model input diagnostic should fail at connect-time");
    require_contains(std::string(e.what()), "explicit Combine graph",
                     "duplicate model input diagnostic should guide explicit fan-in");
  }
  require(threw, "same model input endpoint should not accept two direct sources");
});
