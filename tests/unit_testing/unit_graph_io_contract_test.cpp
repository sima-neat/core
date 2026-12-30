#include "model_archive_fixture_utils.h"
#include "model_archive_test_utils.h"
#include "sam_decoder_fixtures.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "nodes/common/Output.h"
#include "nodes/groups/internal/VideoSenderRawIngress.h"
#include "nodes/io/Input.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <cstdlib>
#include <bit>
#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>

namespace {

std::string tmp_json_path(const std::string& name) {
  namespace fs = std::filesystem;
  fs::path dir = fs::temp_directory_path() / "sima_neat_graph_io_contract";
  std::error_code ec;
  fs::create_directories(dir, ec);
  return (dir / name).string();
}

void write_text(const std::string& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  if (!out.is_open()) {
    throw std::runtime_error("failed to open temp file for write: " + path);
  }
  out << text;
}

std::string read_text(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    throw std::runtime_error("failed to open temp file for read: " + path);
  }
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string io_case(const char* id, const std::string& msg) {
  return std::string("SESSION_IO_CASE=") + id + " " + msg;
}

} // namespace

RUN_TEST(
    "unit_graph_io_contract_test", ([] {
      using namespace simaai::neat;

      Graph graph;
      graph.custom("videotestsrc num-buffers=1 pattern=black", InputRole::Source);
      graph.custom("identity name=io_quote_test silent=true");
      graph.custom("appsink name=mysink emit-signals=false sync=false max-buffers=1 drop=true");

      const std::string save_path = tmp_json_path("graph_io_roundtrip.json");
      graph.save(save_path);
      Graph loaded = Graph::load(save_path);

      const std::string original = graph.describe_backend(false);
      const std::string restored = loaded.describe_backend(false);
      require(!original.empty(),
              io_case("roundtrip_non_empty", "saved pipeline should be non-empty"));
      require(original == restored, io_case("roundtrip_match", "save/load backend mismatch"));

      {
        Graph strict_graph;
        strict_graph.add(nodes::groups::internal::VideoSenderRawIngress(
            {.width = 64, .height = 64, .fps = 30, .require_direct = true}));
        const std::string strict_path = tmp_json_path("graph_io_strict_ingress.json");
        strict_graph.save(strict_path);
        const std::string strict_roundtrip_path = tmp_json_path("graph_io_strict_ingress_rt.json");
        Graph::load(strict_path).save(strict_roundtrip_path);
        require_contains(
            read_text(strict_roundtrip_path), "\"require_direct\":true",
            io_case("strict_ingress_roundtrip", "strict encoder ingress must survive save/load"));
      }

      // Core 0.5.0 saved odd encoder dimensions; both load paths must refuse them as io.parse.
      for (const bool with_endpoint : {false, true}) {
        Graph ingress_graph;
        if (with_endpoint)
          ingress_graph.add(nodes::Input("frame"));
        ingress_graph.add(nodes::groups::internal::VideoSenderRawIngress(64, 64, 30));
        const std::string ingress_path = tmp_json_path("graph_io_odd_ingress.json");
        ingress_graph.save(ingress_path);
        const auto saved = nlohmann::json::parse(read_text(ingress_path));
        require(saved.at("version") == (with_endpoint ? 2 : 1), "odd ingress load path");
        const std::size_t index = with_endpoint ? 1 : 0;
        for (const char* key : {"width", "height"}) {
          auto odd = saved;
          odd["nodes"][index]["video_sender_raw_ingress"][key] = 65;
          write_text(ingress_path, odd.dump());
          require_neat_error([&] { (void)Graph::load(ingress_path); }, error_codes::kIoParse,
                             "video_sender_raw_ingress requires paired zero or positive even "
                             "dimensions and positive fps (node_index=" +
                                 std::to_string(index) + ") (path='" + ingress_path + "')");
        }
      }

      Graph input_graph;
      InputOptions input_opt;
      input_opt.payload_type = PayloadType::Image;
      input_opt.format = FormatTag::RGB;
      input_opt.width = 16;
      input_opt.height = 16;
      input_opt.memory_policy = sima_test::legacy_input_policy::Cma;
      const auto input_node = nodes::Input(input_opt);
      OutputOptions output_options = OutputOptions::Latest();
      output_options.placement = OutputPlacement::DSP;
      const auto output_a = nodes::Output("out_a", output_options);
      const auto output_b = nodes::Output("out_b");
      input_graph.connect(input_node, output_a);
      input_graph.connect(input_node, output_b);

      const std::string memory_policy_path = tmp_json_path("graph_io_memory_policy.json");
      input_graph.save(memory_policy_path);
      const std::string saved_memory_policy_json = read_text(memory_policy_path);
      require_contains(saved_memory_policy_json, "\"memory_policy\":1",
                       io_case("memory_policy_saved", "input memory policy should be serialized"));
      require(saved_memory_policy_json.find("\"use_simaai_pool\"") == std::string::npos,
              io_case("deprecated_simaai_pool_omitted",
                      "deprecated input pool flag should not be serialized"));

      require_contains(saved_memory_policy_json, "\"placement\":1",
                       "explicit output placement must be serialized");
      const Graph loaded_input = Graph::load(memory_policy_path);
      const std::string memory_policy_roundtrip_path =
          tmp_json_path("graph_io_memory_policy_roundtrip.json");
      loaded_input.save(memory_policy_roundtrip_path);
      require_contains(
          read_text(memory_policy_roundtrip_path), "\"memory_policy\":1",
          io_case("memory_policy_roundtrip", "input memory policy should survive save/load"));

      require_contains(read_text(memory_policy_roundtrip_path), "\"placement\":1",
                       "explicit output placement must survive graph save/load");
      require_contains(read_text(memory_policy_roundtrip_path), "\"placement\":0",
                       "another output must keep its independent Auto placement");

      const auto reject_bad_placement = [&](const std::string& json) {
        for (const std::string placement :
             {"-1", "2", "1.9", "-0.9", "1e30", "true", "null", "\"1\""}) {
          auto invalid = json;
          const std::string key = "\"placement\":1";
          invalid.replace(invalid.find(key), key.size(), "\"placement\":" + placement);
          const auto path = tmp_json_path("invalid_output_placement.json");
          write_text(path, invalid);
          require_neat_error([&]() { (void)Graph::load(path); }, error_codes::kIoParse,
                             "unknown Output placement", "unknown Output placement");
        }
      };
      reject_bad_placement(saved_memory_policy_json);
      auto missing_placement = saved_memory_policy_json;
      const std::string placement_field = ",\"placement\":1";
      missing_placement.erase(missing_placement.find(placement_field), placement_field.size());
      const auto missing_path = tmp_json_path("graph_io_missing_placement.json");
      write_text(missing_path, missing_placement);
      Graph::load(missing_path).save(memory_policy_roundtrip_path);
      require(read_text(memory_policy_roundtrip_path).find("\"placement\":1") == std::string::npos,
              "missing placement must retain Auto");

      Graph planned_input;
      input_opt.memory_policy = InputMemoryPolicy::Auto;
      planned_input.add_node_for_internal_graph_(nodes::Input(input_opt),
                                                 pipeline_internal::InputMemoryTarget::Dms0);
      planned_input.add(nodes::Output());
      const auto planned_input_path = tmp_json_path("planned_input.json");
      planned_input.save(planned_input_path);
      require_contains(read_text(planned_input_path), "\"memory_policy\":2",
                       "saved planned input must retain the legacy DMS0 value");

      std::string legacy_memory_policy_json = saved_memory_policy_json;
      const std::string memory_policy_key = "\"memory_policy\":1";
      const std::size_t memory_policy_pos = legacy_memory_policy_json.find(memory_policy_key);
      require(memory_policy_pos != std::string::npos,
              io_case("legacy_simaai_pool_fixture", "memory policy fixture key missing"));
      legacy_memory_policy_json.replace(memory_policy_pos, memory_policy_key.size(),
                                        "\"use_simaai_pool\":false");
      const std::string legacy_memory_policy_path =
          tmp_json_path("graph_io_legacy_simaai_pool.json");
      write_text(legacy_memory_policy_path, legacy_memory_policy_json);
      const Graph loaded_legacy_input = Graph::load(legacy_memory_policy_path);
      const std::string legacy_roundtrip_path =
          tmp_json_path("graph_io_legacy_simaai_pool_roundtrip.json");
      loaded_legacy_input.save(legacy_roundtrip_path);
      const std::string legacy_roundtrip_json = read_text(legacy_roundtrip_path);
      require(legacy_roundtrip_json.find("\"preprocess_meta\"") == std::string::npos,
              "an absent input template must stay absent");
      require_contains(legacy_roundtrip_json, "\"memory_policy\":3",
                       io_case("legacy_simaai_pool_memory_policy",
                               "legacy pool flag should convert to SystemMemory policy"));
      require(legacy_roundtrip_json.find("\"use_simaai_pool\"") == std::string::npos,
              io_case("legacy_simaai_pool_not_reserialized",
                      "deprecated input pool flag should not be reserialized"));

      GraphOptions naming;
      naming.element_name_prefix = "camera.";
      naming.element_name_suffix = "2.view";
      Graph stream_source("stream_source", naming);
      InputOptions stream_input;
      stream_input.max_bytes = (std::uint64_t{1} << 53) + 1;
      stream_input.preprocess_meta = PreprocessMetaTemplate{
          .enabled = true,
          .target_width = 320,
          .target_height = 240,
          .resize_mode = "fit",
          .axis_perm = {2, 0, 1},
          .roi_list_enabled = true,
          .rois = {{.batch_index = 1, .x = -4, .y = 3, .width = 32, .height = 24}},
          .roi_input_batch_size = 2,
          .roi_source_width = 640,
          .roi_source_height = 480,
          .roi_source_stride_bytes = 1920,
          .roi_pad_value = 114};
      stream_source.add(nodes::Input("image", stream_input));
      stream_source.custom("identity name=step");
      stream_source.custom("identity name=camera_step");
      stream_source.add(nodes::Output("frame", OutputOptions::EveryFrame(7)));
      const auto original_backend = stream_source.describe_backend(false);
      require_contains(original_backend, "name=camera_step2_view", "raw element name");
      require_contains(original_backend, "name=camera_camera_step2_view", "distinct prefixed name");
      const auto linear_path = tmp_json_path("linear_endpoints.json");
      stream_source.save(linear_path);
      auto saved_input = [&] {
        return nlohmann::json::parse(read_text(linear_path)).at("nodes").at(0).at("input_options");
      };
      const auto original_input = saved_input();
      for (const char* key : {"roi_source_width", "enabled", "axis_perm", "rois"}) {
        auto invalid = nlohmann::json::parse(read_text(linear_path));
        invalid["nodes"][0]["input_options"]["preprocess_meta"][key] = "invalid";
        const auto path = tmp_json_path("invalid_preproc_geometry.json");
        write_text(path, invalid.dump());
        require_neat_error([&] { (void)Graph::load(path); }, error_codes::kIoParse, key);
      }
      auto invalid_roi = nlohmann::json::parse(read_text(linear_path));
      invalid_roi["nodes"][0]["input_options"]["preprocess_meta"]["rois"][0]["width"] = "wide";
      const auto invalid_path = tmp_json_path("invalid_roi_width.json");
      write_text(invalid_path, invalid_roi.dump());
      require_neat_error([&] { (void)Graph::load(invalid_path); }, error_codes::kIoParse,
                         "rois[0].width");
      Graph dormant_graph("dormant_rois");
      InputOptions dormant_input;
      dormant_input.preprocess_meta =
          PreprocessMetaTemplate{.enabled = false, .roi_list_enabled = true, .rois = {{}}};
      dormant_graph.add(nodes::Input("image", dormant_input));
      dormant_graph.add(nodes::Output("frame"));
      const auto dormant_path = tmp_json_path("disabled_preprocessing_rois.json");
      dormant_graph.save(dormant_path);
      auto saved_dormant = nlohmann::json::parse(read_text(dormant_path));
      Graph::load(dormant_path).save(dormant_path);
      require(nlohmann::json::parse(read_text(dormant_path)) == saved_dormant,
              "disabled preprocessing must preserve a dormant default ROI");
      saved_dormant["nodes"][0]["input_options"]["preprocess_meta"]["enabled"] = true;
      write_text(dormant_path, saved_dormant.dump());
      require_neat_error([&] { (void)Graph::load(dormant_path); }, error_codes::kIoParse,
                         "rois[0].width");

      const auto& meta = original_input.at("preprocess_meta");
      require(original_input.at("max_bytes") == stream_input.max_bytes &&
                  meta.at("enabled") == true && meta.at("target_width") == 320 &&
                  meta.at("axis_perm") == std::vector<int>{2, 0, 1} &&
                  meta.at("rois").at(0).at("x") == -4 && meta.at("roi_pad_value") == 114,
              "input queue size and preprocessing template should be serialized");
      auto loaded_source = Graph::load(linear_path);
      require(loaded_source.inputs() == stream_source.inputs() &&
                  loaded_source.outputs() == stream_source.outputs(),
              "linear graph round trip must preserve public endpoints");
      require(loaded_source.describe_backend(false) == original_backend,
              "linear graph round trip must preserve element names and endpoint options");
      loaded_source.save(linear_path);
      require(saved_input() == original_input,
              "input options must survive save/load with full integer precision");
      require(Graph::load(linear_path).describe_backend(false) == original_backend,
              "repeated graph round trips must preserve element names");
      Graph stream_sink("stream_sink");
      stream_sink.add(nodes::Input("frame"));
      stream_sink.add(nodes::Output("classes"));

      Graph stream_app("graph_io_default_link_stream_id");
      GraphLinkOptions stream_link;
      stream_link.stream_id = "persisted-stream-0";
      stream_app.connect(stream_source, stream_sink, stream_link);

      const std::string stream_link_path = tmp_json_path("graph_io_default_link_stream_id.json");
      stream_app.save(stream_link_path);
      const std::string stream_link_json = read_text(stream_link_path);
      require_contains(
          stream_link_json, "\"link_stream_id\":\"persisted-stream-0\"",
          io_case("default_link_stream_id_saved", "default-link stream id should be serialized"));
      require(stream_link_json.find("\"link_policy\"") == std::string::npos,
              io_case("default_link_policy_omitted",
                      "default-link stream id should not require a non-default policy"));

      const Graph loaded_stream_app = Graph::load(stream_link_path);
      const std::string stream_link_roundtrip_path =
          tmp_json_path("graph_io_default_link_stream_id_roundtrip.json");
      loaded_stream_app.save(stream_link_roundtrip_path);
      const std::string stream_link_roundtrip_json = read_text(stream_link_roundtrip_path);
      require_contains(stream_link_roundtrip_json, "\"link_stream_id\":\"persisted-stream-0\"",
                       io_case("default_link_stream_id_roundtrip",
                               "default-link stream id should survive Graph::load/save"));
      require(stream_link_roundtrip_json.find("\"link_policy\"") == std::string::npos,
              io_case("default_link_policy_roundtrip_omitted",
                      "default-link stream id roundtrip should keep default policy implicit"));

      const auto model_fixture =
          sima_test::make_model_archive_fixture("graph_io_superpoint_options",
                                                {{"etc/model_mpk.json",
                                                  R"json({
  "name": "graph_io_superpoint_options",
  "model_sdk_version": "2.0.0",
  "input_nodes": [{"name":"decoder","type":"buffer","size":1}],
  "plugins": [{
    "name": "MLA_0",
    "sequence": 1,
    "processor": "MLA",
    "config_params": {
      "desired_batch_size": 1,
      "actual_batch_size": 1,
      "number_of_quads_to_user": 1,
      "input_types": [{"scalar": "int8", "shape": [1, 1, 1]}],
      "output_types": [{"scalar": "int8", "shape": [1, 1, 1]}]
    },
    "input_nodes": [{"name":"decoder","size":1}],
    "output_nodes": [{"name":"MLA_0","type":"buffer","size":1}],
    "type": "sgpProcess",
    "resources": {"executable":"placeholder.elf"}
  }]
})json"},
                                                 {"etc/pipeline_sequence.json",
                                                  R"json({
  "pipelines": [{"sequence": [{
    "sequence_id": 1,
    "name": "MLA_0",
    "pluginId": "processmla",
    "configPath": "0_process_mla.json",
    "processor": "MLA",
    "kernel": "infer",
    "input": "decoder"
  }]}]
})json"},
                                                 {"etc/0_process_mla.json",
                                                  R"json({
  "node_name":"MLA_0",
  "input_buffers":[{"name":"decoder"}],
  "data_type":["INT8"],
  "output_width":[1],
  "output_height":[1],
  "output_depth":[1]
})json"}},
                                                false);
      // Loading the saved model fragment plans MLA; its topology is not executed here.
      const auto share = std::filesystem::path(model_fixture.root_dir) / "share";
      std::filesystem::create_directories(share);
      sima_test::write_topology_elf(share / "placeholder.elf", "data.ifm.b0", 1U, "data.ofm.b0",
                                    1U);
      const std::string archive =
          "tar -czf " + sima_test::model_archive_shell_quote(model_fixture.tar_path) + " -C " +
          sima_test::model_archive_shell_quote(model_fixture.root_dir) + " .";
      require(std::system(archive.c_str()) == 0,
              io_case("superpoint_fixture_topology", "failed to archive graph topology fixture"));
      Graph superpoint_provenance_graph;
      superpoint_provenance_graph.custom("identity name=superpoint_provenance");
      const std::string superpoint_base_path =
          tmp_json_path("graph_io_superpoint_options_base.json");
      superpoint_provenance_graph.save(superpoint_base_path);
      std::string superpoint_options_json = read_text(superpoint_base_path);
      const std::size_t root_end = superpoint_options_json.rfind('}');
      require(root_end != std::string::npos,
              io_case("superpoint_fixture_root", "saved graph root is missing"));
      const std::string model_fragment =
          ",\n  \"edges\":[],\n  \"model_fragments\":[{\"start\":0,\"end\":1,"
          "\"model_id\":\"superpoint\","
          "\"source_path\":\"" +
          model_fixture.tar_path +
          "\",\"stage_role\":\"route\",\"model_options\":{"
          "\"superpoint\":{\"profile\":2,\"nms_radius\":7,\"border_margin\":3,"
          "\"descriptor_output_dtype\":5,\"output_format\":2},"
          "\"yolox_seg_pose\":{\"pose_classes\":[0,5]}}}]\n";
      superpoint_options_json.insert(root_end, model_fragment);
      const std::string superpoint_options_path = tmp_json_path("graph_io_superpoint_options.json");
      write_text(superpoint_options_path, superpoint_options_json);

      for (const char* target : {"pre_run_target", "post_run_target"}) {
        auto saved = nlohmann::json::parse(superpoint_options_json);
        auto& value = saved["model_fragments"][0]["model_options"]["processcvu"][target];
        const auto path = tmp_json_path("graph_io_bad_processcvu.json");
        value = "EV47";
        write_text(path, saved.dump());
        require_neat_error([&] { (void)Graph::load(path); }, error_codes::kOptionOutOfRange,
                           std::string(target) + ") 'EV47'", "model_fragments[0]");
        value = "AUTO";
        write_text(path, saved.dump());
        (void)Graph::load(path);
      }

      auto nested_placement = superpoint_options_json;
      nested_placement.insert(nested_placement.find("\"stage_role\""),
                              "\"route_options\":{\"output\":{\"placement\":1}},");
      reject_bad_placement(nested_placement);

      // Serialized class IDs cannot be silently dropped or truncated into another gate.
      for (const std::string bad_gate :
           {"[0,0.5]", "[0,\"five\"]", "[0,-1]", "[0,2147483648]", "5"}) {
        std::string malformed = superpoint_options_json;
        const auto gate = malformed.find("\"pose_classes\":[0,5]");
        require(gate != std::string::npos, "pose class fixture is missing");
        malformed.replace(gate, std::string("\"pose_classes\":[0,5]").size(),
                          "\"pose_classes\":" + bad_gate);
        const auto malformed_path = tmp_json_path("graph_io_bad_pose_classes.json");
        write_text(malformed_path, malformed);
        bool refused = false;
        try {
          (void)Graph::load(malformed_path);
        } catch (const std::exception& error) {
          refused = std::string(error.what()).find("pose_classes") != std::string::npos;
        }
        require(refused, "invalid serialized pose class IDs must fail with a field diagnostic");
      }

      const Graph loaded_superpoint_model_graph = Graph::load(superpoint_options_path);
      {
        auto opaque = nlohmann::json::parse(superpoint_options_json);
        opaque["version"] = 2;
        opaque.erase("edges");
        const auto path = tmp_json_path("graph_io_opaque_no_edges.json");
        write_text(path, opaque.dump());
        require_contains(Graph::load(path).describe_backend(false), "superpoint_provenance",
                         "opaque ranges without edges must retain legacy loading");
      }
      const std::string superpoint_options_roundtrip_path =
          tmp_json_path("graph_io_superpoint_options_roundtrip.json");
      loaded_superpoint_model_graph.save(superpoint_options_roundtrip_path);
      const std::string superpoint_options_roundtrip_json =
          read_text(superpoint_options_roundtrip_path);
      require_contains(superpoint_options_roundtrip_json,
                       "\"yolox_seg_pose\":{\"pose_classes\":[0,5]}",
                       "nested YOLOX segmentation/pose settings must survive save/load");
      require_contains(
          superpoint_options_roundtrip_json, "\"superpoint\":{\"profile\":2",
          io_case("superpoint_profile_roundtrip", "SuperPoint profile should survive save/load"));
      require_contains(
          superpoint_options_roundtrip_json, "\"nms_radius\":7",
          io_case("superpoint_nms_roundtrip", "SuperPoint NMS radius should survive save/load"));
      require_contains(superpoint_options_roundtrip_json, "\"border_margin\":3",
                       io_case("superpoint_border_roundtrip",
                               "SuperPoint border margin should survive save/load"));
      require_contains(superpoint_options_roundtrip_json, "\"descriptor_output_dtype\":5",
                       io_case("superpoint_descriptor_dtype_roundtrip",
                               "SuperPoint descriptor dtype should survive save/load"));
      require_contains(superpoint_options_roundtrip_json, "\"output_format\":2",
                       io_case("superpoint_output_format_roundtrip",
                               "SuperPoint output format should survive save/load"));

      // Exercise authored Model options through the actual graph writer and
      // reader. The infer-only provenance does not execute/qualify pixels.
      auto typed_options = nlohmann::json::parse(superpoint_options_json);
      auto& typed_fragment = typed_options["model_fragments"][0];
      typed_fragment["stage_role"] = "infer";
      const float source_factor = 0x1.010102p-8f;
      const float source_step = std::bit_cast<float>(std::uint32_t{0x3c46a60c});
      typed_fragment["model_options"]["preprocess"] = {
          {"input_max_width", 1280},
          {"input_max_height", 720},
          {"resize", {{"interpolation", 4}}},
          {"rescale_factor", source_factor},
          {"quantization_step", source_step},
          {"color_conversion_placement", 1},
          {"floating_conversion", 1},
          {"normalize",
           {{"mean", {0.485f, 0.456f, 0.406f}}, {"stddev", {0.229f, 0.224f, 0.225f}}}}};
      // Zero is a valid enum value, not an omitted selection.
      for (int sampler : {0, 4}) {
        typed_options["model_fragments"][0]["model_options"]["preprocess"]["resize"]
                     ["interpolation"] = sampler;
        const auto typed_path = tmp_json_path("graph_io_typed_resize.json");
        write_text(typed_path, typed_options.dump());
        const auto typed_graph = Graph::load(typed_path);
        const auto typed_roundtrip_path = tmp_json_path("graph_io_typed_resize_roundtrip.json");
        typed_graph.save(typed_roundtrip_path);
        const auto typed_roundtrip = nlohmann::json::parse(read_text(typed_roundtrip_path));
        const auto& restored_preprocess =
            typed_roundtrip["model_fragments"][0]["model_options"]["preprocess"];
        require(restored_preprocess["resize"]["interpolation"] == sampler,
                "typed sampler intent disappeared during graph save/load");
        require(restored_preprocess["rescale_factor"].get<float>() == source_factor &&
                    restored_preprocess["quantization_step"].get<float>() == source_step &&
                    restored_preprocess["normalize"]["mean"][0].get<float>() == 0.485f &&
                    restored_preprocess["normalize"]["stddev"][0].get<float>() == 0.229f,
                "graph save/load changed original FP32 preprocessing coefficients");
        require(restored_preprocess["color_conversion_placement"] == 1 &&
                    restored_preprocess["floating_conversion"] == 1,
                "graph save/load lost preprocessing conversion policies");
      }

      {
        auto options = typed_options;
        auto& model = options["model_fragments"][0]["model_options"];
        model["num_classes"] = 7;
        model["decode_type_option"] = static_cast<int>(BoxDecodeTypeOption::GroupedByRole);
        model["semantic_segmentation"] = {{"enable", false},
                                          {"output_width", 160},
                                          {"output_height", 128},
                                          {"align_corners", true}};
        model["inference_terminal"] = {{"last_stage_index", 0}, {"last_stage_name", ""}};
        const double scale = std::nextafter(0.125, 1.0);
        model["preprocess"] = {{"transforms",
                                {{{"type", static_cast<int>(TransformType::Normalize)},
                                  {"normalize", {{"mean", {0.1f, 0.2f, 0.3f}}}},
                                  {"quantize", {{"scale", scale}}}}}}};
        model["advanced_execution"] = {
            {"inference_output_buffers", 3},
            {"inference_async", false},
            {"internal_queue_depth", 0},
            {"prepared_runner",
             {{"mode", ""}, {"ring_depth", 0}, {"profile", false}, {"dequant_flags", ""}}}};
        const auto path = tmp_json_path("graph_io_optional_model_options.json");
        write_text(path, options.dump());
        Graph::load(path).save(path);
        const auto written = nlohmann::json::parse(read_text(path));
        const auto& restored = written["model_fragments"][0]["model_options"];
        for (const auto* key :
             {"num_classes", "decode_type_option", "semantic_segmentation", "advanced_execution"})
          require(restored.at(key) == model.at(key), std::string("changed model option: ") + key);
        require(restored["inference_terminal"]["last_stage_name"] == "",
                "an explicit empty terminal selector is not an absent selector");
        require(restored["preprocess"]["transforms"][0]["quantize"]["scale"] == scale,
                "round-tripping a transform rounded its FP64 scale");
      }

      {
        const auto fixture = sima_test::make_strict_model_archive_fixture(
            "graph_io_executable_model_route", {}, true, "yolo_v9c_seg", true);
        Model::Options base;
        base.preprocess.kind = InputKind::Tensor;
        base.score_threshold = std::nextafter(0.5f, 1.0f);
        base.advanced_execution.inference_output_buffers = 3;
        base.advanced_execution.inference_async = true;
        base.advanced_execution.internal_queue_depth = 4;
        base.processmla.output_pool_buffers = -1;
        Model model(fixture.tar_path, base);
        Model::RouteOptions route;
        route.include_input = true;
        route.include_output = true;
        route.buffer_name = "frames";
        route.name_suffix = "_instance";
        route.output = OutputOptions::Latest();
        route.output.placement = OutputPlacement::DSP;
        route.advanced_execution.inference_output_buffers = 5;
        route.advanced_execution.inference_async = false;
        route.advanced_execution.internal_queue_depth = 0;
        route.advanced_execution.preprocess_target = "";
        const auto path = tmp_json_path("graph_io_executable_model_route.json");
        model.graph(route).save(path);
        const auto saved = nlohmann::json::parse(read_text(path));
        require(saved["model_fragments"][0]["model_options"]["score_threshold"].get<float>() ==
                    base.score_threshold,
                "writing model settings rounded a threshold");
        require(saved["model_execution"]["inference_output_buffers"] == 5 &&
                    saved["model_execution"]["inference_async"] == false,
                "direct graph must save its own resolved execution settings");
        auto merged = base.advanced_execution;
        merged.overlay(route.advanced_execution);
        require(merged.inference_output_buffers == 5 && merged.inference_async == false &&
                    merged.internal_queue_depth == 0 && merged.preprocess_target == "",
                "a route execution field that is set must replace the model value");
        AdvancedExecutionOptions async_only;
        async_only.inference_async = false;
        merged = base.advanced_execution;
        merged.overlay(async_only);
        require(merged.inference_output_buffers == 3 && merged.inference_async == false &&
                    merged.internal_queue_depth == 4 && !merged.preprocess_target,
                "a route execution field left unset must keep the model value");
        merged = base.advanced_execution;
        merged.overlay(AdvancedExecutionOptions{});
        require(merged.inference_output_buffers == 3 && merged.inference_async == true &&
                    merged.internal_queue_depth == 4 && !merged.preprocess_target,
                "an all-unset route advanced_execution must change nothing");
        Graph wrapper;
        wrapper.add(model.graph(route));
        wrapper.save(path);
        const auto wrapped = nlohmann::json::parse(read_text(path));
        require(!wrapped.contains("model_execution"),
                "a default wrapper must not inherit the child execution settings");
        // A pool size <= 0 selects the runtime default; an older file has no model_instance.
        const auto older_path = tmp_json_path("graph_io_route_without_instance.json");
        for (const int buffers : {-1, 0, 5}) {
          route.advanced_execution.inference_output_buffers = buffers;
          route.processmla.output_pool_buffers = buffers;
          model.graph(route).save(path);
          auto older = nlohmann::json::parse(read_text(path));
          older["model_fragments"][0].erase("model_instance");
          write_text(older_path, older.dump());
          for (const auto& source : {path, older_path}) {
            Graph::load(source).save(path);
            const auto restored = nlohmann::json::parse(read_text(path));
            const auto& fragment = restored["model_fragments"][0];
            require(
                fragment["model_options"]["advanced_execution"]["inference_output_buffers"] == 3 &&
                    fragment["model_options"]["processmla"]["output_pool_buffers"] == -1 &&
                    fragment["route_options"]["advanced_execution"]["inference_output_buffers"] ==
                        buffers &&
                    fragment["route_options"]["processmla"]["output_pool_buffers"] == buffers &&
                    fragment["route_options"]["advanced_execution"]["inference_async"] == false &&
                    fragment["route_options"]["advanced_execution"]["preprocess_target"] == "" &&
                    fragment["route_options"]["advanced_execution"]["internal_queue_depth"] == 0 &&
                    restored["model_execution"]["inference_output_buffers"] == buffers,
                "model, route or owner overrides were merged or lost for output buffer count " +
                    std::to_string(buffers) + " loading " + source);
          }
        }

        using Json = nlohmann::json;
        const auto reject = [&](Json mutated, const char* field) {
          write_text(path, mutated.dump());
          require_neat_error([&] { (void)Graph::load(path); }, error_codes::kIoParse, field,
                             "original");
        };
        auto mutated = saved;
        mutated.erase("edges");
        reject(mutated, "'edges'");
        mutated["model_fragments"][0].erase("model_instance");
        reject(mutated, "'edges'");
        mutated = saved;
        mutated["model_fragments"][0]["model_instance"] = true;
        reject(mutated, "model_instance");
        const auto require_model_failure = [&](const Json& definition, const Model::Options& opt,
                                               const char* code, const char* reason) {
          const auto source = definition["model_fragments"][0]["source_path"].get<std::string>();
          GraphReport upstream;
          try {
            (void)Model(source, opt);
          } catch (const NeatError& error) {
            upstream = error.report();
          }
          require(upstream.error_code == code, "direct Model construction must fail as expected");
          require_contains(upstream.repro_note, reason, "direct Model diagnostic");

          const auto error_path = tmp_json_path("graph_io_error.json?password=fixture-marker");
          write_text(error_path, definition.dump());
          try {
            (void)Graph::load(error_path);
          } catch (const NeatError& error) {
            const auto& report = error.report();
            const auto& note = report.repro_note;
            const std::string prefix = "[" + std::string(code) + "] ";
            require(report.error_code == code, "Graph::load changed the Model error code");
            require_contains(note, "model_fragments[0]", "missing fragment context");
            require_contains(note, tmp_json_path("graph_io_error.json?password=<redacted>"),
                             "missing redacted graph file context");
            require(note.find("fixture-marker") == std::string::npos,
                    "Graph::load exposed an unredacted graph path");
            require_contains(note, "source_path='" + source + "'", "missing model path context");
            require(note.starts_with("Graph::load:") && note.ends_with(": " + upstream.repro_note),
                    "load context must precede the complete Model diagnostic and hint");
            require(note.substr(0, note.size() - upstream.repro_note.size()).find("\nHint: ") ==
                        std::string::npos,
                    "Graph::load added a restoration hint to the Model diagnostic");
            require(note.find(prefix) == std::string::npos && error.what() == prefix + note,
                    "only what() should carry the code prefix, exactly once");
            upstream.repro_note = note;
            require(Json::parse(report.to_json()) == Json::parse(upstream.to_json()),
                    "Graph::load changed the rest of the Model report");
            return;
          }
          require(false, "Graph::load must propagate the Model failure");
        };
        mutated = saved;
        mutated["model_fragments"][0]["source_path"] = fixture.tar_path + ".missing.tar.gz";
        require_model_failure(mutated, base, error_codes::kModelNotFound,
                              "\nHint: Correct the model path");
        mutated["model_fragments"][0].erase("source_path");
        write_text(path, mutated.dump());
        require_neat_error([&] { (void)Graph::load(path); }, error_codes::kIoParse,
                           "model_fragments[0]", "missing source_path");
        mutated["model_fragments"][0]["source_path"] = true;
        write_text(path, mutated.dump());
        require_neat_error([&] { (void)Graph::load(path); }, error_codes::kIoParse,
                           "model_fragments[0]", "source_path requires a string");
        mutated = saved;
        auto incompatible = base;
        incompatible.decode_type = BoxDecodeType::YoloV8;
        mutated["model_fragments"][0]["model_options"]["decode_type"] =
            static_cast<int>(incompatible.decode_type);
        require_model_failure(mutated, incompatible, error_codes::kPipelineShape, "BoxDecode");
        mutated = saved;
        auto& options = mutated["model_fragments"][0]["model_options"];
        options["semantic_segmentation"] = {{"enable", true}, {"output_width", -1}};
        reject(mutated, "set output_width and output_height both positive");
        mutated = saved;
        mutated["model_fragments"][0]["model_options"]["top_k"] = 1.9;
        reject(mutated, "top_k");
        mutated = saved;
        mutated["model_fragments"][0]["model_options"]["score_threshold"] = "0.99";
        reject(mutated, "score_threshold");
        mutated = saved;
        mutated["model_fragments"][0]["start"] = 0.5;
        reject(mutated, "start");
        mutated = saved;
        mutated["model_fragments"].push_back(mutated["model_fragments"][0]);
        reject(mutated, "overlap");
        mutated = saved;
        mutated["model_fragments"][0]["end"] = std::numeric_limits<std::uint64_t>::max();
        reject(mutated, "range");
        mutated = saved;
        mutated["model_fragments"][0]["stage_role"] = false;
        reject(mutated, "stage_role");
        mutated = saved;
        mutated["model_fragments"][0]["stage_role"] = "inference";
        reject(mutated, "stage_role");
        mutated = saved;
        std::swap(mutated["nodes"][1], mutated["nodes"][2]);
        reject(mutated, "kind");
        mutated = saved;
        mutated["edges"][0]["to"] = mutated["nodes"].size();
        reject(mutated, "edge");
        mutated = saved;
        mutated["edges"].push_back(mutated["edges"][0]);
        reject(mutated, "edge");
        // Same edge count and valid vertices, but another connection inside the model.
        mutated = saved;
        require(saved["nodes"].size() >= 3 && saved["edges"].size() >= 2 &&
                    saved["edges"][1] != saved["edges"][0],
                "the saved route needs two different internal edges");
        mutated["edges"][1] = mutated["edges"][0];
        reject(mutated, "model_fragments[0]: the saved internal edges do not match the archive");
        mutated = saved;
        mutated["edges"][0]["link_queue_depth"] = "invalid";
        reject(mutated, "link_queue_depth");
        mutated["edges"][0]["link_queue_depth"] = -1;
        reject(mutated, "link_queue_depth");
        mutated["edges"][0]["link_queue_depth"] = 16;
        reject(mutated, "link_queue_depth");
        mutated = saved;
        const auto outside = mutated["nodes"].size();
        mutated["nodes"].push_back(saved["nodes"][0]);
        mutated["edges"].push_back({{"from", outside}, {"to", 1}, {"kind", "implicit"}});
        reject(mutated, "enters a non-boundary model node");
        mutated = saved;
        mutated["model_fragments"][0]["route_options"]["advanced_execution"]["inference_async"] = 0;
        reject(mutated, "inference_async");
        mutated = saved;
        mutated["model_fragments"][0]["model_options"]["inference_terminal"]["last_stage_index"] =
            -1;
        reject(mutated, "last_stage_index");
        mutated = saved;
        mutated["model_fragments"][0]["model_options"]["preprocess"]["transforms"] = {false};
        reject(mutated, "transforms");
        mutated = saved;
        mutated["model_execution"]["internal_queue_depth"] = -1;
        reject(mutated, "internal_queue_depth");
        const auto refuse_target = [&](const Json& definition, const std::string& context) {
          write_text(path, definition.dump());
          require_neat_error([&] { (void)Graph::load(path); }, error_codes::kOptionOutOfRange,
                             context + " (path='" + path + "'",
                             "'EV47' is not a processcvu run target. Use AUTO, DSP or CPU.");
        };
        mutated = saved;
        mutated["model_execution"]["preprocess_target"] = "EV47";
        refuse_target(mutated, "graph options");
        mutated = saved;
        mutated["model_fragments"][0]["route_options"]["processcvu_requested_run_target"] = "EV47";
        refuse_target(mutated, "model_fragments[0]");
        mutated = saved;
        mutated["model_fragments"][0]["model_options"]["advanced_execution"]["postprocess_target"] =
            "EV47";
        refuse_target(mutated, "model_fragments[0]");
        mutated["model_fragments"][0]["model_options"]["advanced_execution"]["postprocess_target"] =
            "Auto";
        // A newer advanced_execution target overrides the legacy field, which is then not checked.
        mutated["model_fragments"][0]["model_options"]["processcvu"]["post_run_target"] = "EV47";
        mutated["model_execution"]["preprocess_target"] = "";
        write_text(path, mutated.dump());
        (void)Graph::load(path);
        mutated = saved;
        mutated["nodes"][1]["elements"][0] = "different_element";
        mutated["nodes"][1]["label"] = "different_label";
        mutated["nodes"][1]["fragment"] = "not a model contract";
        mutated["nodes"][0]["input_options"]["buffer_name"] = "not_frames";
        mutated["nodes"].back()["output_options"]["drop"] = false;
        write_text(path, mutated.dump());
        Graph::load(path).save(path);
        require(Json::parse(read_text(path))["nodes"] == saved["nodes"],
                "the loader must regenerate model nodes rather than replaying their saved copies");
        for (const bool stale : {true, false}) {
          auto sparse = saved;
          auto& fragment = sparse["model_fragments"][0];
          fragment.erase("stage_role");
          fragment.erase("model_instance");
          if (stale)
            fragment["model_id"] = "retired-extraction-directory";
          else
            fragment.erase("model_id");
          write_text(path, sparse.dump());
          Graph::load(path).save(path);
          const auto restored = Json::parse(read_text(path));
          require(restored["model_fragments"][0]["model_id"] ==
                      (stale ? "retired-extraction-directory" : ""),
                  "saved model_id must remain opaque");
        }

        const char* worker_field = "kernel_runner_a65_workers";
        GraphOptions worker_options;
        worker_options.kernel_runner_a65_workers = 64;
        Graph child(worker_options);
        child.add(model.graph());
        for (const int workers : {1, 4, 64}) {
          worker_options.kernel_runner_a65_workers = workers;
          Graph owner(worker_options);
          owner.add(child);
          owner.save(path);
          const Json expected_execution = {{worker_field, workers}};
          require(Json::parse(read_text(path)).at("model_execution") == expected_execution,
                  "worker-only model_execution must come from the owner, not the child");
          Graph::load(path).save(path);
          require(Json::parse(read_text(path)).at("model_execution") == expected_execution,
                  "loading and re-saving lost the model owner's worker count");
        }

        mutated = saved;
        mutated["model_execution"][worker_field] = 4;
        write_text(path, mutated.dump());
        Graph::load(path).save(path);
        require(Json::parse(read_text(path)).at("model_execution") == mutated["model_execution"],
                "a worker count must coexist with other owner execution options");

        Graph default_owner;
        default_owner.add(child);
        default_owner.save(path);
        const auto default_workers = Json::parse(read_text(path));
        require(!default_workers.contains("model_execution"),
                "a default owner must not persist the child's worker count");
        Graph::load(path).save(path);
        require(!Json::parse(read_text(path)).contains("model_execution"),
                "an absent worker count must reload as the default");

        for (const auto& invalid :
             {Json(0), Json(65), Json(1.5), Json(4.0), Json("4"), Json(true), Json(nullptr),
              Json(std::numeric_limits<std::uint64_t>::max())}) {
          mutated = default_workers;
          mutated["model_execution"][worker_field] = invalid;
          reject(mutated, worker_field);
        }

        Graph plain(worker_options);
        plain.add(nodes::Input("in"));
        plain.add(nodes::Output("out"));
        plain.save(path);
        auto plain_json = Json::parse(read_text(path));
        require(!plain_json.contains("model_execution"), "plain graph save policy changed");
        plain_json["model_execution"][worker_field] = 0;
        write_text(path, plain_json.dump());
        Graph::load(path).save(path);
        require(!Json::parse(read_text(path)).contains("model_execution"),
                "plain graph load policy changed");
        {
          sima_test::ScopedEnvVar target("SIMA_PROCESSCVU_RUN_TARGET", "EV47");
          require_neat_error([&] { (void)Graph::load(path); }, error_codes::kOptionOutOfRange,
                             "graph options (path='" + path + "'",
                             "SIMA_PROCESSCVU_RUN_TARGET 'EV47'");
        }

        const std::string has_original = "keep existing file";
        for (const int invalid : {0, 65}) {
          write_text(path, has_original);
          worker_options.kernel_runner_a65_workers = invalid;
          Graph invalid_owner(worker_options);
          invalid_owner.add(child);
          require_neat_error([&] { invalid_owner.save(path); }, error_codes::kPipelineShape,
                             worker_field, "rebuild");
          require(read_text(path) == has_original, "failed save truncated the existing definition");
        }
      }
      // Saved graphs keep the requested normalize flag, also inside a transform; a missing
      // flag loads as Auto. Only a Model resolves Auto, when it is built.
      for (const int enable : {-1, 0, 2}) {
        auto requested = typed_options;
        auto& preprocess = requested["model_fragments"][0]["model_options"]["preprocess"];
        if (enable >= 0)
          preprocess["normalize"]["enable"] = enable;
        const auto round_trip = [&](const nlohmann::json& graph_json) {
          const auto path = tmp_json_path("graph_io_normalize_enable.json");
          write_text(path, graph_json.dump());
          const auto roundtrip_path = tmp_json_path("graph_io_normalize_enable_roundtrip.json");
          Graph::load(path).save(roundtrip_path);
          return nlohmann::json::parse(
              read_text(roundtrip_path))["model_fragments"][0]["model_options"]["preprocess"];
        };
        const int expected = enable < 0 ? 0 : enable;
        const auto restored = round_trip(requested);
        require(restored["normalize"]["enable"] == expected &&
                    restored["rescale_factor"].get<float>() == source_factor,
                "graph save/load changed the requested normalize flag or fixed factor");
        auto transformed = requested;
        auto& transformed_preprocess =
            transformed["model_fragments"][0]["model_options"]["preprocess"];
        // Fixed image arithmetic cannot be combined with a transforms override.
        for (const char* fixed : {"resize", "rescale_factor", "quantization_step",
                                  "color_conversion_placement", "floating_conversion"})
          transformed_preprocess.erase(fixed);
        transformed_preprocess["transforms"] =
            nlohmann::json::array({{{"type", 3}, {"normalize", preprocess["normalize"]}}});
        require(round_trip(transformed)["transforms"][0]["normalize"]["enable"] == expected,
                "graph save/load changed the requested normalize flag of a transform");
      }
      for (const std::string key : {"rescale_factor", "quantization_step"}) {
        for (const auto& invalid : {nlohmann::json(1e300), nlohmann::json("not-a-number")}) {
          auto malformed = typed_options;
          malformed["model_fragments"][0]["model_options"]["preprocess"][key] = invalid;
          const auto path = tmp_json_path("graph_io_bad_source_coefficient.json");
          write_text(path, malformed.dump());
          bool rejected = false;
          try {
            (void)Graph::load(path);
          } catch (const std::exception& error) {
            rejected = std::string(error.what()).find(key) != std::string::npos;
          }
          require(rejected, "unrepresentable/malformed source coefficient must fail before cast");
        }
      }
      // A value that parses but fails model validation keeps the model's error code; the
      // loader adds the fragment index and the file.
      const auto require_saved_preprocess_error = [&](const char* key, nlohmann::json value,
                                                      const std::string& code,
                                                      const std::string& reason) {
        auto saved = typed_options;
        saved["model_fragments"][0]["model_options"]["preprocess"][key] = std::move(value);
        const auto path = tmp_json_path("graph_io_refused_preprocess_value.json");
        write_text(path, saved.dump());
        bool rejected = false;
        try {
          (void)Graph::load(path);
        } catch (const NeatError& error) {
          const auto& note = error.report().repro_note;
          require(error.report().error_code == code,
                  std::string("wrong saved ") + key + " error code: " + error.what());
          require(error.what() == "[" + code + "] " + note, "wrong saved preprocess message");
          require(note.starts_with("Graph::load: model_fragments[0]"),
                  std::string("missing Graph::load or fragment context: ") + note);
          require_contains(note, reason, "missing saved preprocess failure reason");
          require_contains(note, "(path='" + path + "'", "missing saved file path");
          rejected = true;
        }
        require(rejected, std::string("invalid saved ") + key + " must raise NeatError");
      };
      require_saved_preprocess_error("quantization_step", 0, error_codes::kOptionOutOfRange,
                                     "preprocess.quantization_step must be finite and positive");
      require_saved_preprocess_error(
          "layout_convert", {{"enable", 1}, {"perm", {0, 0, 1}}}, error_codes::kOptionOutOfRange,
          "preprocess.layout_convert.perm must not contain duplicate axis indices");
      require_saved_preprocess_error("layout_convert",
                                     {{"enable", 1}, {"perm", nlohmann::json::array()}},
                                     error_codes::kPipelineShape,
                                     "preprocess.layout_convert.enable=On requires a non-empty "
                                     "preprocess.layout_convert.perm");
      for (const std::string key : {"floating_conversion", "color_conversion_placement"}) {
        for (const auto& invalid : {nlohmann::json(1.5), nlohmann::json(999)}) {
          auto malformed = typed_options;
          malformed["model_fragments"][0]["model_options"]["preprocess"][key] = invalid;
          const auto path = tmp_json_path("graph_io_bad_source_policy.json");
          write_text(path, malformed.dump());
          bool rejected = false;
          try {
            (void)Graph::load(path);
          } catch (const std::exception& error) {
            rejected = std::string(error.what()).find(key) != std::string::npos;
          }
          require(rejected, "invalid saved preprocessing policy must fail instead of truncating");
        }
      }
      for (const auto& bad_sampler :
           {nlohmann::json(1.5), nlohmann::json(999), nlohmann::json("BilinearAntialiased")}) {
        auto malformed = typed_options;
        malformed["model_fragments"][0]["model_options"]["preprocess"]["resize"]["interpolation"] =
            bad_sampler;
        const auto path = tmp_json_path("graph_io_bad_typed_resize.json");
        write_text(path, malformed.dump());
        bool rejected = false;
        try {
          (void)Graph::load(path);
        } catch (const NeatError& error) {
          const auto& report = error.report();
          const auto& note = report.repro_note;
          require(report.error_code == error_codes::kIoParse, "wrong saved resize error code");
          require(error.what() == "[io.parse] " + note, "wrong saved resize error message");
          require(note.starts_with("Graph::load: model_fragments[0]"),
                  "missing model fragment context: " + note);
          require_contains(note,
                           bad_sampler == 999 ? "interpolation has unknown enum value 999"
                                              : "interpolation requires an integer in range",
                           "missing saved interpolation failure reason");
          require_contains(note,
                           "Hint: Restore the original model archive, or rebuild the Graph "
                           "from Model objects and save it again.",
                           "missing saved interpolation recovery hint");
          rejected = true;
        }
        require(rejected, "invalid saved interpolation must raise NeatError");
      }
      {
        auto malformed = typed_options;
        auto& resize = malformed["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        resize = {{"interpolation", 0}, {"scaling_type", "BICUBIC"}};
        const auto path = tmp_json_path("graph_io_conflicting_resize.json");
        write_text(path, malformed.dump());
        require_neat_error([&] { (void)Graph::load(path); }, error_codes::kIoParse, "Graph::load",
                           "interpolation conflicts with legacy scaling_type");
      }
      // Letterbox placement survives save/load; the default Center stays implicit.
      for (int placement : {0, 1}) {
        auto placed = typed_options;
        auto& resize = placed["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        resize = {{"enable", 1}, {"mode", 1}, {"placement", placement}};
        const auto path = tmp_json_path("graph_io_letterbox_placement.json");
        write_text(path, placed.dump());
        const auto roundtrip_path = tmp_json_path("graph_io_letterbox_placement_roundtrip.json");
        Graph::load(path).save(roundtrip_path);
        const auto restored = nlohmann::json::parse(read_text(roundtrip_path));
        const auto& restored_resize =
            restored["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        require(placement == 0 ? !restored_resize.contains("placement")
                               : restored_resize["placement"] == placement,
                "letterbox placement changed during graph save/load");
      }
      for (const auto& bad_placement :
           {nlohmann::json(1.5), nlohmann::json(2), nlohmann::json("TopLeft")}) {
        auto malformed = typed_options;
        malformed["model_fragments"][0]["model_options"]["preprocess"]["resize"]["placement"] =
            bad_placement;
        const auto path = tmp_json_path("graph_io_bad_letterbox_placement.json");
        write_text(path, malformed.dump());
        bool rejected = false;
        try {
          (void)Graph::load(path);
        } catch (const std::exception& error) {
          rejected = std::string(error.what()).find("placement") != std::string::npos;
        }
        require(rejected, "invalid serialized letterbox placement silently changed its meaning");
      }

      for (const auto shorter : {nlohmann::json(nullptr), nlohmann::json(256)}) {
        auto crop = typed_options;
        auto& resize = crop["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        resize["mode"] = 2;
        resize["shorter_side"] = shorter;
        const auto path = tmp_json_path("graph_io_crop.json");
        write_text(path, crop.dump());
        const auto loaded = Graph::load(path);
        const auto roundtrip = tmp_json_path("graph_io_crop_roundtrip.json");
        loaded.save(roundtrip);
        const auto restored = nlohmann::json::parse(read_text(roundtrip));
        const auto& actual =
            restored["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        require(actual["mode"] == 2 && (shorter.is_null() ? !actual.contains("shorter_side")
                                                          : actual["shorter_side"] == shorter),
                "Crop/shorter_side graph round trip changed optional semantics");
      }
      for (const auto& invalid :
           {nlohmann::json(0), nlohmann::json(-1), nlohmann::json(4097), nlohmann::json(1.5),
            nlohmann::json(true), nlohmann::json("256")}) {
        auto malformed = typed_options;
        auto& resize = malformed["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        resize["mode"] = 2;
        resize["shorter_side"] = invalid;
        const auto path = tmp_json_path("graph_io_bad_crop.json");
        write_text(path, malformed.dump());
        bool rejected = false;
        try {
          (void)Graph::load(path);
        } catch (const std::exception& error) {
          rejected = std::string(error.what()).find("shorter_side") != std::string::npos;
        }
        require(rejected, "invalid shorter_side changed meaning during graph load");
      }
      for (const bool stretch : {false, true}) {
        auto crop = typed_options;
        auto& resize = crop["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        resize["mode"] = 2;
        if (stretch) {
          resize["stretch_width"] = 256;
          resize["stretch_height"] = 257;
        }
        const auto path = tmp_json_path("graph_io_stretch_crop.json");
        write_text(path, crop.dump());
        const auto roundtrip = tmp_json_path("graph_io_stretch_crop_roundtrip.json");
        Graph::load(path).save(roundtrip);
        const auto restored = nlohmann::json::parse(read_text(roundtrip));
        const auto& actual =
            restored["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        require(stretch ? actual["stretch_width"] == 256 && actual["stretch_height"] == 257
                        : !actual.contains("stretch_width") && !actual.contains("stretch_height"),
                "stretch crop graph round trip changed its size or default");
      }
      for (const auto& [field, invalid] :
           std::vector<std::pair<const char*, nlohmann::json>>{{"stretch_width", -1},
                                                               {"stretch_width", 1.5},
                                                               {"stretch_height", "256"},
                                                               {"stretch_height", true},
                                                               {"stretch_height", 0}}) {
        auto malformed = typed_options;
        auto& resize = malformed["model_fragments"][0]["model_options"]["preprocess"]["resize"];
        resize["mode"] = 2;
        resize["stretch_width"] = 256;
        resize["stretch_height"] = 256;
        resize[field] = invalid;
        const auto path = tmp_json_path("graph_io_bad_stretch_crop.json");
        write_text(path, malformed.dump());
        bool rejected = false;
        try {
          (void)Graph::load(path);
        } catch (const std::exception& error) {
          rejected = std::string(error.what()).find(field) != std::string::npos;
        }
        require(rejected, "invalid stretch size changed meaning during graph load");
      }
      // A SAM decoder's multimask_output survives save/load; true stays implicit.
      const auto decoder = sima_test::make_model_archive_fixture(
          "graph_io_edgetam_options",
          {{"etc/edgetam_mask_decoder_mpk.json", sam_test::edgetam_decoder_mpk()}});
      for (const bool multimask : {true, false}) {
        auto sam = typed_options;
        sam["model_fragments"][0]["source_path"] = decoder.tar_path;
        auto& model_options = sam["model_fragments"][0]["model_options"];
        model_options = {{"decode_type", static_cast<int>(BoxDecodeType::EdgeTamSeg)}};
        if (!multimask)
          model_options["multimask_output"] = false;
        const auto path = tmp_json_path("graph_io_multimask_output.json");
        write_text(path, sam.dump());
        const auto roundtrip_path = tmp_json_path("graph_io_multimask_output_roundtrip.json");
        Graph::load(path).save(roundtrip_path);
        const auto restored = nlohmann::json::parse(read_text(roundtrip_path));
        const auto& restored_options = restored["model_fragments"][0]["model_options"];
        require(restored_options["decode_type"] == static_cast<int>(BoxDecodeType::EdgeTamSeg) &&
                    (multimask ? !restored_options.contains("multimask_output")
                               : restored_options["multimask_output"] == false),
                "multimask_output changed during graph save/load");
      }
      {
        auto malformed = typed_options;
        malformed["model_fragments"][0]["model_options"]["multimask_output"] = "single";
        const auto path = tmp_json_path("graph_io_bad_multimask_output.json");
        write_text(path, malformed.dump());
        bool rejected = false;
        try {
          (void)Graph::load(path);
        } catch (const std::exception& error) {
          rejected = std::string(error.what()).find("multimask_output") != std::string::npos;
        }
        require(rejected, "a non-boolean multimask_output must be rejected");
      }

      Graph realtime_app("graph_io_realtime_link_options");
      GraphLinkOptions realtime_link;
      realtime_link.policy = GraphLinkPolicy::RealtimeLatestByStream;
      realtime_link.queue_depth = 4;
      realtime_link.max_inflight_per_stream = 4;
      realtime_link.max_inflight_total = 16;
      realtime_link.stream_id = "persisted-realtime-stream";
      realtime_app.connect(stream_source, stream_sink, realtime_link);

      const std::string realtime_link_path = tmp_json_path("graph_io_realtime_link_options.json");
      realtime_app.save(realtime_link_path);
      const std::string realtime_link_json = read_text(realtime_link_path);
      require_contains(
          realtime_link_json, "\"link_policy\":\"realtime_latest_by_stream\"",
          io_case("realtime_link_policy_saved", "realtime link policy should be serialized"));
      require_contains(realtime_link_json, "\"link_queue_depth\":4",
                       io_case("realtime_link_queue_depth_saved",
                               "realtime link queue depth should be serialized"));
      require_contains(
          realtime_link_json, "\"link_max_inflight_per_stream\":4",
          io_case("realtime_link_max_inflight_saved",
                  "realtime per-stream raw-frame inflight limit should be serialized"));
      require_contains(realtime_link_json, "\"link_max_inflight_total\":16",
                       io_case("realtime_link_max_inflight_total_saved",
                               "realtime total raw-frame inflight limit should be serialized"));

      const Graph loaded_realtime_app = Graph::load(realtime_link_path);
      const std::string realtime_roundtrip_path =
          tmp_json_path("graph_io_realtime_link_options_roundtrip.json");
      loaded_realtime_app.save(realtime_roundtrip_path);
      const std::string realtime_roundtrip_json = read_text(realtime_roundtrip_path);
      require_contains(
          realtime_roundtrip_json, "\"link_max_inflight_per_stream\":4",
          io_case("realtime_link_max_inflight_roundtrip",
                  "realtime per-stream raw-frame inflight limit should survive load/save"));
      require_contains(realtime_roundtrip_json, "\"link_max_inflight_total\":16",
                       io_case("realtime_link_max_inflight_total_roundtrip",
                               "realtime total raw-frame inflight limit should survive load/save"));

      std::string removed_every_frame_json = realtime_link_json;
      const std::string latest_policy = "realtime_latest_by_stream";
      const std::size_t policy_pos = removed_every_frame_json.find(latest_policy);
      require(policy_pos != std::string::npos,
              io_case("removed_every_frame_fixture", "realtime policy fixture key missing"));
      removed_every_frame_json.replace(policy_pos, latest_policy.size(),
                                       "realtime_every_frame_by_stream");
      const std::string removed_every_frame_path =
          tmp_json_path("graph_io_removed_every_frame_policy.json");
      write_text(removed_every_frame_path, removed_every_frame_json);
      require_neat_error([&]() { (void)Graph::load(removed_every_frame_path); },
                         error_codes::kIoParse, "unsupported edge link_policy",
                         "realtime_every_frame_by_stream");

      const std::string missing_file = tmp_json_path("graph_io_missing_input.json");
      {
        std::error_code ec;
        std::filesystem::remove(missing_file, ec);
      }
      require_neat_error([&]() { (void)Graph::load(missing_file); }, error_codes::kIoOpen,
                         "io.open", "failed to open file for reading");

      const std::string tmp_dir =
          (std::filesystem::temp_directory_path() / "sima_neat_graph_io_contract").string();
      {
        std::error_code ec;
        std::filesystem::create_directories(tmp_dir, ec);
      }
      require_neat_error([&]() { graph.save(tmp_dir); }, error_codes::kIoOpen, "io.open",
                         "failed to open file for writing");

      const std::string invalid_root = tmp_json_path("graph_io_invalid_root.json");
      write_text(invalid_root, "[]\n");
      require_neat_error([&]() { (void)Graph::load(invalid_root); }, error_codes::kIoParse,
                         "io.parse", "invalid JSON root");

      const std::string missing_nodes = tmp_json_path("graph_io_missing_nodes.json");
      write_text(missing_nodes, "{\"version\":1}\n");
      require_neat_error([&]() { (void)Graph::load(missing_nodes); }, error_codes::kIoParse,
                         "io.parse", "missing required 'nodes' array");

      const std::string invalid_node_entry = tmp_json_path("graph_io_invalid_node_entry.json");
      write_text(invalid_node_entry, "{\"nodes\":[5]}\n");
      require_neat_error([&]() { (void)Graph::load(invalid_node_entry); }, error_codes::kIoParse,
                         "io.parse", "node entry must be object");

      const std::string missing_fragment = tmp_json_path("graph_io_missing_fragment.json");
      write_text(missing_fragment,
                 "{\"nodes\":[{\"kind\":\"Gst\",\"label\":\"x\",\"elements\":[]}]}\n");
      require_neat_error([&]() { (void)Graph::load(missing_fragment); }, error_codes::kIoParse,
                         "io.parse", "node fragment is empty");

      const std::string malformed_json = tmp_json_path("graph_io_malformed.json");
      write_text(malformed_json, "{\"nodes\":[{\"kind\":\"Gst\" \"fragment\":\"identity\"}]}\n");
      require_neat_error([&]() { (void)Graph::load(malformed_json); }, error_codes::kIoParse,
                         "offset=", "near='");
    }));
