#include "model/Model.h"
#include "model/internal/InputPlanner.h"
#include "model/internal/ModelInternal.h"
#include "model/internal/ModelPack.h"
#include "model/internal/RoutePlanner.h"
#include "model_archive_fixture_utils.h"
#include "nodes/sima/Dequant.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/sima/stagesemantics/DequantStageSemantics.h"
#include "support/yolov8_variant_fixture.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

sima_test::ModelArchiveFixture make_bf16_mla_tess_fixture(const std::string& tag) {
  return sima_test::make_strict_model_archive_fixture(tag,
                                                      {
                                                          {"etc/pipeline_sequence.json",
                                                           R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "preproc_0",
        "pluginId": "processcvu",
        "configPath": "0_preproc.json",
        "processor": "CVU",
        "kernel": "preproc",
        "input": "decoder"
      },
      {
        "sequence_id": 2,
        "name": "mla_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "preproc_0"
      }
    ]
  }]
})json"},
                                                          {"etc/0_preproc.json",
                                                           R"json({
  "node_name": "preproc_0",
  "input_width": 1280,
  "input_height": 720,
  "input_img_type": "RGB",
  "output_width": 640,
  "output_height": 640,
  "output_img_type": "RGB",
  "dynamic_input_dims": true
})json"},
                                                          {"etc/0_process_mla.json",
                                                           R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "preproc_0"}],
  "input_format": ["EV81_BFLOAT16"],
  "data_type": ["EV81_BFLOAT16"],
  "input_width": [640],
  "input_height": [640],
  "input_depth": [3],
  "output_width": [80],
  "output_height": [80],
  "output_depth": [6]
})json"},
                                                      },
                                                      true, "yolo_v9c_seg",
                                                      /*include_executable_artifacts=*/true);
}

sima_test::ModelArchiveFixture make_quanttess_post_fixture(const std::string& tag) {
  return sima_test::make_strict_model_archive_fixture(tag,
                                                      {
                                                          {"etc/pipeline_sequence.json",
                                                           R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "quanttess_0",
        "pluginId": "processcvu",
        "configPath": "0_quanttess.json",
        "processor": "CVU",
        "kernel": "quanttess",
        "input": "decoder"
      },
      {
        "sequence_id": 2,
        "name": "mla_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "quanttess_0"
      },
      {
        "sequence_id": 3,
        "name": "detessdequant_0",
        "pluginId": "processcvu",
        "configPath": "0_postproc.json",
        "processor": "CVU",
        "kernel": "detessdequant",
        "input": "mla_0"
      }
    ]
  }]
})json"},
                                                          {"etc/0_preproc.json",
                                                           R"json({
  "node_name": "preproc_0",
  "input_width": 1280,
  "input_height": 720,
  "input_img_type": "RGB",
  "output_width": 640,
  "output_height": 640,
  "output_img_type": "RGB",
  "dynamic_input_dims": true
})json"},
                                                          {"etc/0_quanttess.json",
                                                           R"json({
  "node_name": "quanttess_0",
  "input_width": 640,
  "input_height": 640,
  "input_depth": 3
})json"},
                                                          {"etc/0_process_mla.json",
                                                           R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "quanttess_0"}],
  "input_format": ["EV81_INT8"],
  "data_type": ["EV81_INT8"],
  "input_width": [640],
  "input_height": [640],
  "input_depth": [3],
  "output_width": [80],
  "output_height": [80],
  "output_depth": [6]
})json"},
                                                          {"etc/0_postproc.json",
                                                           R"json({
  "node_name": "detessdequant_0",
  "num_in_tensor": 1,
  "out_data_type": "FP32",
  "input_width": [80],
  "input_height": [80],
  "input_depth": [6]
})json"},
                                                      },
                                                      true, "yolo_v9c_seg",
                                                      /*include_executable_artifacts=*/true);
}

sima_test::ModelArchiveFixture make_quant_no_post_fixture(const std::string& tag) {
  return sima_test::make_strict_model_archive_fixture(tag,
                                                      {
                                                          {"etc/pipeline_sequence.json",
                                                           R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "quanttess_0",
        "pluginId": "processcvu",
        "configPath": "0_quanttess.json",
        "processor": "CVU",
        "kernel": "quanttess",
        "input": "decoder"
      },
      {
        "sequence_id": 2,
        "name": "mla_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "quanttess_0"
      },
      {
        "sequence_id": 3,
        "name": "detessdequant_0",
        "pluginId": "processcvu",
        "configPath": "0_postproc.json",
        "processor": "CVU",
        "kernel": "detessdequant",
        "input": "mla_0"
      }
    ]
  }]
})json"},
                                                          {"etc/0_preproc.json",
                                                           R"json({
  "node_name": "preproc_0",
  "input_width": 1280,
  "input_height": 720,
  "input_img_type": "RGB",
  "output_width": 640,
  "output_height": 640,
  "output_img_type": "RGB",
  "dynamic_input_dims": true
})json"},
                                                          {"etc/0_quanttess.json",
                                                           R"json({
  "node_name": "quanttess_0",
  "input_width": 640,
  "input_height": 640,
  "input_depth": 3
})json"},
                                                          {"etc/0_process_mla.json",
                                                           R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "quanttess_0"}],
  "input_format": ["EV81_INT8"],
  "data_type": ["EV81_INT8"],
  "input_width": [640],
  "input_height": [640],
  "input_depth": [3],
  "output_width": [80],
  "output_height": [80],
  "output_depth": [6]
})json"},
                                                          {"etc/0_postproc.json",
                                                           R"json({
  "node_name": "detessdequant_0",
  "num_in_tensor": 1,
  "out_data_type": "FP32",
  "input_width": [80],
  "input_height": [80],
  "input_depth": [6]
})json"},
                                                      },
                                                      true, "yolo_v9c_seg",
                                                      /*include_executable_artifacts=*/true);
}

sima_test::ModelArchiveFixture make_ambiguous_tess_fixture(const std::string& tag) {
  return sima_test::make_strict_model_archive_fixture(tag,
                                                      {
                                                          {"etc/pipeline_sequence.json",
                                                           R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "preproc_0",
        "pluginId": "processcvu",
        "configPath": "0_preproc.json",
        "processor": "CVU",
        "kernel": "preproc",
        "input": "decoder"
      },
      {
        "sequence_id": 2,
        "name": "mla_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "preproc_0"
      },
      {
        "sequence_id": 3,
        "name": "detessdequant_0",
        "pluginId": "processcvu",
        "configPath": "0_detessdequant.json",
        "processor": "CVU",
        "kernel": "detessdequant",
        "input": "mla_0"
      }
    ]
  }]
})json"},
                                                          {"etc/0_preproc.json",
                                                           R"json({
  "node_name": "preproc_0",
  "input_width": 1280,
  "input_height": 720,
  "input_img_type": "RGB",
  "output_width": 640,
  "output_height": 640,
  "output_img_type": "RGB",
  "dynamic_input_dims": true
})json"},
                                                          {"etc/0_process_mla.json",
                                                           R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "preproc_0"}],
  "input_format": ["EV81_BFLOAT16"],
  "data_type": ["EV81_BFLOAT16"],
  "input_width": [640],
  "input_height": [640],
  "input_depth": [3],
  "output_width": [80],
  "output_height": [80],
  "output_depth": [6]
})json"},
                                                          {"etc/0_detessdequant.json",
                                                           R"json({
  "node_name": "detessdequant_0",
  "num_in_tensor": 1,
  "out_data_type": "FP32",
  "input_width": [80],
  "input_height": [80],
  "input_depth": [6]
})json"},
                                                      },
                                                      true, "yolo_v9c_seg",
                                                      /*include_executable_artifacts=*/true);
}

sima_test::ModelArchiveFixture make_multi_ingress_cast_join_fixture(const std::string& tag) {
  return sima_test::make_model_archive_fixture(tag, {
                                                        {"etc/multi_ingress_cast_join_mpk.json",
                                                         R"json({
  "name": "multi_ingress_cast_join",
  "model_path": "multi_ingress_cast_join.onnx",
  "model_sdk_version": "2.0.0",
  "sequence": 1,
  "input_nodes": [
    { "name": "image_l",  "type": "buffer", "size": 64 },
    { "name": "image_uv", "type": "buffer", "size": 32 }
  ],
  "plugins": [
    {
      "name": "cast_0",
      "sequence": 1,
      "processor": "EV74",
      "config_params": {
        "kernel": "cast_transform",
        "input_shapes": [[1, 4, 4, 1]],
        "input_data_type": ["FP32"],
        "output_shapes": [[1, 4, 4, 1]],
        "data_type": ["BF16"]
      },
      "input_nodes": [
        { "name": "image_l", "size": 64, "logical_shape": [1, 4, 4, 1], "logical_dtype": "FP32" }
      ],
      "output_nodes": [
        { "name": "cast_0", "type": "buffer", "size": 32, "logical_shape": [1, 4, 4, 1], "logical_dtype": "BF16" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "cast_1",
      "sequence": 2,
      "processor": "EV74",
      "config_params": {
        "kernel": "cast_transform",
        "input_shapes": [[1, 2, 4, 1]],
        "input_data_type": ["FP32"],
        "output_shapes": [[1, 2, 4, 1]],
        "data_type": ["BF16"]
      },
      "input_nodes": [
        { "name": "image_uv", "size": 32, "logical_shape": [1, 2, 4, 1], "logical_dtype": "FP32" }
      ],
      "output_nodes": [
        { "name": "cast_1", "type": "buffer", "size": 16, "logical_shape": [1, 2, 4, 1], "logical_dtype": "BF16" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "pack_0",
      "sequence": 3,
      "processor": "EV74",
      "config_params": {
        "kernel": "pack_transform",
        "input_shapes": [[1, 4, 4, 1], [1, 2, 4, 1]],
        "input_data_type": ["BF16", "BF16"],
        "output_shapes": [[1, 48]],
        "data_type": ["BF16"]
      },
      "input_nodes": [
        { "name": "cast_0", "size": 32 },
        { "name": "cast_1", "size": 16 }
      ],
      "output_nodes": [
        { "name": "pack_0", "type": "buffer", "size": 48, "logical_shape": [1, 48], "logical_dtype": "BF16" }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "mla_0",
      "sequence": 4,
      "processor": "MLA",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "number_of_quads_to_user": 1,
        "input_shapes": [[1, 48]],
        "input_data_type": ["BF16"],
        "output_shapes": [[1, 2, 2, 1]],
        "data_type": ["FP32"]
      },
      "input_nodes": [
        { "name": "pack_0", "size": 48, "logical_shape": [1, 48], "logical_dtype": "BF16" }
      ],
      "output_nodes": [
        { "name": "mla_0", "type": "buffer", "size": 16, "logical_shape": [1, 2, 2, 1], "logical_dtype": "FP32" }
      ],
      "type": "sgpProcess",
      "resources": { "executable": "stage0.elf" }
    }
  ]
})json"},
                                                        {"etc/pipeline_sequence.json",
                                                         R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "mla_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "decoder"
      }
    ]
  }]
})json"},
                                                        {"etc/0_process_mla.json",
                                                         R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "pack_0"}],
  "data_type": ["BF16"],
  "output_width": [2],
  "output_height": [2],
  "output_depth": [1]
})json"},
                                                    });
}

enum class SingleMlaPostFixtureKind { None, Cast, Detess, Dequant };

sima_test::ModelArchiveFixture
make_single_mla_public_route_fixture(const std::string& tag,
                                     const SingleMlaPostFixtureKind post_kind) {
  const bool dequant = post_kind == SingleMlaPostFixtureKind::Dequant;
  const bool detess = post_kind == SingleMlaPostFixtureKind::Detess;
  const std::string mla_output_dtype = dequant ? "int8" : "bfloat16";
  const std::string mla_output_shape = detess ? "[1, 16]" : "[1, 2, 2, 4]";
  const int mla_output_size = dequant ? 16 : 32;
  const std::string mla_output_layout = detess ? "tessellated" : "normal";

  std::ostringstream plugins;
  plugins << R"json(
    {
      "name": "MLA_0",
      "sequence": 1,
      "processor": "MLA",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "number_of_quads_to_user": 1,
        "input_types": [{ "scalar": "bfloat16", "shape": [1, 2, 2, 4] }],
        "output_types": [{ "scalar": ")json"
          << mla_output_dtype << R"json(", "shape": )json" << mla_output_shape << R"json( }]
      },
      "input_nodes": [
        { "name": "x", "type": "buffer", "size": 32, "dtype": "bfloat16", "shape": [1, 2, 2, 4] }
      ],
      "output_nodes": [
        { "name": "MLA_0/y", "type": "buffer", "size": )json"
          << mla_output_size << R"json(, "dtype": ")json" << mla_output_dtype
          << R"json(", "shape": )json" << mla_output_shape << R"json(, "layout": ")json"
          << mla_output_layout << R"json(" }
      ],
      "type": "sgpProcess",
      "resources": { "executable": "placeholder.elf" }
    })json";

  switch (post_kind) {
  case SingleMlaPostFixtureKind::None:
    break;
  case SingleMlaPostFixtureKind::Cast:
    plugins << R"json(,
    {
      "name": "cast_0",
      "sequence": 2,
      "processor": "EV74",
      "config_params": {
        "kernel": "cast",
        "params": {
          "input_shapes": [[1, 2, 2, 4]],
          "output_shapes": [[1, 2, 2, 4]],
          "out_dtype": "float32"
        }
      },
      "input_nodes": [
        { "name": "MLA_0/y", "type": "buffer", "size": 32, "dtype": "bfloat16", "shape": [1, 2, 2, 4] }
      ],
      "output_nodes": [
        { "name": "cast_0/y", "type": "buffer", "size": 64, "dtype": "float32", "shape": [1, 2, 2, 4] }
      ],
      "type": "sgpProcess"
    })json";
    break;
  case SingleMlaPostFixtureKind::Detess:
    plugins << R"json(,
    {
      "name": "detess_0",
      "sequence": 2,
      "processor": "EV74",
      "config_params": {
        "kernel": "detessellation_transform",
        "params": {
          "input_shapes": [[1, 16]],
          "output_shapes": [[1, 2, 2, 4]],
          "slice_shape": [1, 16],
          "frame_type": "bfloat16",
          "frame_shape": [1, 2, 2, 4]
        }
      },
      "input_nodes": [
        { "name": "MLA_0/y", "type": "buffer", "size": 32, "dtype": "bfloat16", "shape": [1, 16] }
      ],
      "output_nodes": [
        { "name": "detess_0/y", "type": "buffer", "size": 32, "dtype": "bfloat16", "shape": [1, 2, 2, 4] }
      ],
      "type": "sgpProcess"
    })json";
    break;
  case SingleMlaPostFixtureKind::Dequant:
    plugins << R"json(,
    {
      "name": "dequant_0",
      "sequence": 2,
      "processor": "EV74",
      "config_params": {
        "kernel": "dequantization_transform",
        "params": {
          "channel_params": [[1.0, 0]],
          "input_data_type": "int8",
          "input_shapes": [[1, 2, 2, 4]],
          "output_shapes": [[1, 2, 2, 4]]
        }
      },
      "input_nodes": [
        { "name": "MLA_0/y", "type": "buffer", "size": 16, "dtype": "int8", "shape": [1, 2, 2, 4] }
      ],
      "output_nodes": [
        { "name": "dequant_0/y", "type": "buffer", "size": 64, "dtype": "float32", "shape": [1, 2, 2, 4] }
      ],
      "type": "sgpProcess"
    })json";
    break;
  }

  std::ostringstream mpk;
  mpk << R"json({
  "name": ")json"
      << tag << R"json(",
  "model_path": "single_mla_public_route.onnx",
  "model_sdk_version": "2.1.0",
  "sequence": 1,
  "input_nodes": [
    { "name": "x", "type": "buffer", "size": 32, "dtype": "bfloat16", "shape": [1, 2, 2, 4] }
  ],
  "plugins": [)json"
      << plugins.str() << R"json(
  ]
})json";

  return sima_test::make_model_archive_fixture(
      tag,
      {
          {"etc/single_mla_public_route_mpk.json", mpk.str()},
          {"etc/pipeline_sequence.json",
           R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "MLA_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "x"
      }
    ]
  }]
})json"},
          {"etc/0_process_mla.json",
           R"json({
  "node_name": "MLA_0",
  "input_buffers": [{"name": "x"}],
  "input_format": ["EV81_BFLOAT16"],
  "data_type": ["EV81_BFLOAT16"],
  "input_width": [2],
  "input_height": [2],
  "input_depth": [4],
  "output_width": [2],
  "output_height": [2],
  "output_depth": [4]
})json"},
      },
      true);
}

struct RoutePlannerFixtureResult {
  simaai::neat::internal::RouteCapability capability;
  simaai::neat::internal::SessionRoutePlan route_plan;
};

RoutePlannerFixtureResult route_plan_for_fixture(const sima_test::ModelArchiveFixture& fixture) {
  using namespace simaai::neat;
  using namespace simaai::neat::internal;

  Model::Options opt;
  opt.preprocess.kind = InputKind::Tensor;
  opt.preprocess.enable = AutoFlag::On;
  Model model(fixture.tar_path, opt);
  for (const auto& warning : model.resolved_preprocess_plan().warnings) {
    require(warning.rfind("route: ", 0U) != 0U,
            "route-selection diagnostics must not be promoted to preprocess warnings");
  }

  const auto& pack = ModelAccess::pack(model);
  const PreprocessCapabilities capabilities = inspect_preprocess_capabilities(pack);
  const PreprocessPlannerResult preprocess_plan = plan_preprocess(opt, capabilities);
  RoutePlannerFixtureResult out;
  out.capability = extract_route_capability(pack, preprocess_plan);
  const ModelSemantics semantics = build_model_semantics(pack);
  out.route_plan = build_route_plan(opt, semantics, &out.capability, &pack);
  return out;
}

std::filesystem::path core_root() {
  return sima_test::test_source_root();
}

std::filesystem::path repo_root() {
  return core_root().parent_path();
}

sima_test::ModelArchiveFixture make_packed_post_fixture(const int batch) {
  using nlohmann::json;
  constexpr int head_count = 6;
  const auto tensor = [](const std::string& name, int bytes) {
    return json{{"name", name}, {"size", bytes}};
  };
  json plugins = json::array();
  const auto append = [&](const std::string& name, const std::string& kernel, json inputs,
                          json outputs, json params) {
    plugins.push_back({{"name", name},
                       {"sequence", plugins.size() + 1U},
                       {"processor", "EV74"},
                       {"type", "sgpProcess"},
                       {"config_params",
                        {{"desired_batch_size", batch},
                         {"actual_batch_size", batch},
                         {"kernel", kernel},
                         {"params", params}}},
                       {"input_nodes", inputs},
                       {"output_nodes", outputs}});
  };
  append("quant", "quantization_transform", {tensor("image", batch * 768)},
         {tensor("quant", batch * 192)},
         {{"channel_params", {{2.0, -3}}},
          {"num_bits", 8},
          {"rounding", "TONEAREST"},
          {"output_data_type", "int8"},
          {"input_shapes", {{batch, 4, 16, 3}}},
          {"output_shapes", {{batch, 4, 16, 3}}}});
  plugins.push_back({{"name", "mla"},
                     {"sequence", 2},
                     {"processor", "MLA"},
                     {"type", "sgpProcess"},
                     {"config_params",
                      {{"desired_batch_size", batch},
                       {"actual_batch_size", batch},
                       {"number_of_quads_to_user", 4}}},
                     {"input_nodes", {tensor("quant", batch * 192)}},
                     {"output_nodes", {tensor("packed", batch * head_count * 64)}},
                     {"resources", {{"executable", "packed.elf"}}}});
  json heads = json::array(), types = json::array(), shapes = json::array();
  json dequant_outputs = json::array(), public_outputs = json::array();
  for (int head = 0; head < head_count; ++head) {
    heads.push_back(tensor("head" + std::to_string(head), batch * 64));
    types.push_back("int8");
    shapes.push_back({batch, 2, 2, 16});
    dequant_outputs.push_back(tensor("dequant" + std::to_string(head), batch * 64));
    public_outputs.push_back(tensor("out" + std::to_string(head), batch * 64));
  }
  append("unpack", "unpack_transform", {tensor("packed", batch * head_count * 64)}, heads,
         {{"tensor_types", types},
          {"tensor_shapes", shapes},
          {"input_shapes", {{batch, head_count * 64}}},
          {"output_shapes", shapes}});
  for (int head = 0; head < head_count; ++head) {
    const std::string suffix = std::to_string(head);
    append("slice" + suffix, "slice_transform", {tensor("head" + suffix, batch * 64)},
           {tensor("slice" + suffix, batch * 16)},
           {{"begin", {0, 0, 0, 0}},
            {"end", {batch, 2, 2, 4}},
            {"input_shape", {batch, 2, 2, 16}},
            {"output_shape", {batch, 2, 2, 4}},
            {"input_shapes", {{batch, 2, 2, 16}}},
            {"output_shapes", {{batch, 2, 2, 4}}}});
    append("dequant" + suffix, "dequantization_transform", {tensor("slice" + suffix, batch * 16)},
           {tensor("dequant" + suffix, batch * 64)},
           {{"channel_params", {{4.0 + head, (batch == 1 ? 0 : -7) - head}}},
            {"input_data_type", "int8"},
            {"input_shapes", {{batch, 2, 2, 4}}},
            {"output_shapes", {{batch, 2, 2, 4}}}});
  }
  // The public order is independent of the order in which the MLA heads are processed.
  std::reverse(dequant_outputs.begin(), dequant_outputs.end());
  std::reverse(public_outputs.begin(), public_outputs.end());
  append("publish", "pass_through", dequant_outputs, public_outputs, json::object());
  const json manifest{{"name", "packed_post"},
                      {"model_sdk_version", "3.0.0"},
                      {"input_nodes", {tensor("image", batch * 768)}},
                      {"plugins", plugins}};
  auto fixture = sima_test::make_model_archive_fixture("packed_post_b" + std::to_string(batch),
                                                       {{"etc/packed_mpk.json", manifest.dump()}});
  const auto executable = std::filesystem::path(fixture.root_dir) / "share/packed.elf";
  sima_test::write_topology_elf(executable, batch == 1 ? "data.ifm.b0" : "data.ifm", 192,
                                batch == 1 ? "data.ofm.b0" : "data.ofm", head_count * 64, batch);
  const auto command = "tar -czf " + sima_test::model_archive_shell_quote(fixture.tar_path) +
                       " -C " + sima_test::model_archive_shell_quote(fixture.root_dir) + " .";
  require(std::system(command.c_str()) == 0, "packed post fixture must include its topology ELF");
  return fixture;
}

// Stands in for yolov8n_A_BF16_W_INT8_mpk: both BF16 EV74 builds route six heads through
// DetessCast.
std::filesystem::path bf16_ev74_model_path() {
  static const std::string path =
      sima_test::resolve_yolov8_variant_fixture("yolov8n_A_W_BF16_mpk").tar_path;
  return path;
}

std::filesystem::path int8_ev74_model_path() {
  static const std::string path =
      sima_test::resolve_yolov8_variant_fixture("yolov8n_A_W_int8_mpk").tar_path;
  return path;
}

std::filesystem::path bf16_mlatess_model_path() {
  return core_root() / "tmp" / "yolov8n_drive" / "yolov8n_A_W_BF16_MLATess.tar.gz";
}

std::filesystem::path int8_mlatess_model_path() {
  return core_root() / "tmp" / "yolov8n_drive" / "yolov8n_A_W_INT8_MLATess.tar.gz";
}

std::filesystem::path evo_bf16_mlatess_model_path() {
  return repo_root() / "tmp" / "evo_models" / "evo_testing" / "evo_testing" / "models" /
         "evo50_v2_mlatess_bf16_mpk.tar.gz";
}

std::filesystem::path evo_int8_ev74tess_model_path() {
  return repo_root() / "tmp" / "evo_models" / "evo_testing" / "evo_testing" / "models" /
         "evo50_v2_ev74tess_int8_mpk.tar.gz";
}

} // namespace

RUN_TEST(
    "unit_model_route_planner_test", ([] {
      using namespace simaai::neat;
      using namespace simaai::neat::internal;

      static_assert(std::is_same_v<decltype(std::declval<const Model&>().preprocess()), Graph>);
      static_assert(std::is_same_v<decltype(std::declval<const Model&>().postprocess()), Graph>);

      {
        RouteCapability capability;
        capability.ordered_pre_ops = {
            OrderedRouteOp{.kind = OrderedRouteOp::Kind::Quant, .before_mla = true},
            OrderedRouteOp{.kind = OrderedRouteOp::Kind::Tess, .before_mla = true}};
        ModelSemantics semantics;
        const auto authored = build_route_plan(Model::Options{}, semantics, &capability, nullptr);
        require(authored.pre_chain == std::vector<SessionPreStageOp>{SessionPreStageOp::QuantTess},
                "typed resize regression must start with the authored tensor pre-chain");
        Model::Options options;
        Transform resize;
        resize.type = TransformType::Resize;
        resize.resize.interpolation = ResizeInterpolation::Nearest;
        options.preprocess.transforms.push_back(resize);
        const auto planned = build_route_plan(options, semantics, &capability, nullptr);
        require(planned.use_preproc && planned.pre_adapter == SessionPreAdapterKind::None &&
                    planned.pre_chain ==
                        std::vector<SessionPreStageOp>{SessionPreStageOp::Preproc} &&
                    planned.pipeline_type == PipelineType::Preproc,
                "typed transform sampler must replace rather than retain the tensor pre-chain");
      }

      for (const int batch : {1, 4}) {
        const auto fixture = make_packed_post_fixture(batch);
        Model::Options options;
        options.preprocess.kind = InputKind::Tensor;
        options.processcvu.post_run_target = "A65";
        options.name_suffix = "_dequant_test";
        Model model(fixture.tar_path, options);
        DequantOptions direct_options(model);
        const auto direct = std::dynamic_pointer_cast<Dequant>(nodes::Dequant(direct_options));
        require(direct && direct->options().model_managed && direct->options().num_buffers_locked &&
                    direct->options().num_buffers == 4 && direct->options().num_buffers_model == 4,
                "direct Dequant must lock the normal model buffer count");
        const auto& contract = direct->options().processcvu_compiled_contract;
        require(contract && !direct->options().compiled_contract &&
                    contract->model_execution_source && !contract->physical_command_ids.empty(),
                "direct Dequant must retain the compiled postprocess plan and command identities");
        require(direct_options.element_name.empty() && direct_options.stage_id.empty(),
                "direct Dequant must leave naming to the graph");
        const auto& payload = contract->payload;
        require(payload.has_q_scale && payload.has_q_zp && !payload.q_scale_list.empty() &&
                    !payload.q_zp_list.empty() && !direct_options.q_scale && !direct_options.q_zp &&
                    payload.q_scale == payload.q_scale_list.front() &&
                    payload.q_zp == payload.q_zp_list.front(),
                "grouped Dequant options must not expose the first member as a scalar default");
        const auto& exposed = contract->exposed_view.exposed_logical_outputs;
        require(exposed.size() == 6U && direct_options.q_scale_by_output.size() == exposed.size() &&
                    direct_options.q_zp_by_output.size() == exposed.size(),
                "grouped Dequant options must expose every member by published name");
        for (const auto& output : exposed) {
          const auto index = static_cast<std::size_t>(output.backend_output_index);
          require(direct_options.q_scale_by_output.at(output.logical_name) ==
                          payload.q_scale_list.at(index) &&
                      direct_options.q_zp_by_output.at(output.logical_name) ==
                          payload.q_zp_list.at(index),
                  "grouped Dequant defaults must follow published names, not output position");
        }
        if (batch == 1) {
          require(exposed.front().logical_name == "dequant5" &&
                      exposed.front().backend_output_index != 0,
                  "batch-one fixture must publish in a different order from kernel members");
        }
        const auto require_head_params = [&](const auto& member_payload) {
          require(member_payload.q_scale_list.size() == 6U && member_payload.q_zp_list.size() == 6U,
                  "compiled postprocess must retain all six quantization pairs");
          std::vector<std::pair<double, int>> pairs;
          for (std::size_t member = 0; member < 6U; ++member) {
            pairs.emplace_back(member_payload.q_scale_list[member],
                               member_payload.q_zp_list[member]);
          }
          std::sort(pairs.begin(), pairs.end());
          for (int head = 0; head < 6; ++head) {
            require(pairs[head] == std::pair{4.0 + head, (batch == 1 ? 0 : -7) - head},
                    "compiled pairs must match dequantize members, not ingress quantization");
          }
        };
        require_head_params(payload);

        const auto post = ModelAccess::build_public_postprocess_nodes(model);
        require(post.size() == 1U && post.front()->kind() == "Dequant",
                "packed MLA output must expose unpacked heads through one dequant region");
        const auto routed = std::dynamic_pointer_cast<Dequant>(post.front());
        const auto sync_post = ModelAccess::build_postprocess_nodes(model, true);
        require(sync_post.size() == 1U, "sync route must retain the packed Dequant stage");
        const auto sync = std::dynamic_pointer_cast<Dequant>(sync_post.front());
        require(routed && sync, "normal and sync routes must construct typed Dequant nodes");
        for (const auto* node : {routed.get(), sync.get()}) {
          const auto& opt = node->options();
          const int buffers = node == sync.get() ? 1 : 4;
          require(opt.element_name.ends_with("_dequant_test") && opt.stage_id == opt.element_name &&
                      opt.num_buffers_locked && opt.num_buffers == buffers &&
                      opt.num_buffers_model == buffers && opt.model_managed,
                  "routed Dequant must retain its name and selected pack's locked buffer count");
          const auto& routed_contract = opt.processcvu_compiled_contract;
          require(routed_contract && !opt.compiled_contract &&
                      routed_contract->model_execution_source == contract->model_execution_source &&
                      routed_contract->physical_command_ids == contract->physical_command_ids &&
                      opt.q_scale == direct_options.q_scale && opt.q_zp == direct_options.q_zp &&
                      opt.q_scale_by_output == direct_options.q_scale_by_output &&
                      opt.q_zp_by_output == direct_options.q_zp_by_output &&
                      routed_contract->payload.q_scale_list == payload.q_scale_list &&
                      routed_contract->payload.q_zp_list == payload.q_zp_list,
                  "routed and direct Dequant must bind the same model commands and parameters");
        }

        direct_options.q_scale = 0.5;
        direct_options.q_zp = 123;
        auto direct_nodes = ModelAccess::build_public_inference_nodes(model);
        direct_nodes.push_back(nodes::Dequant(direct_options));
        namespace sima = pipeline_internal::sima;
        sima::ManifestBuildDiagnostics diagnostics;
        const auto compiled = compile_node_contracts(direct_nodes, {}, &diagnostics);
        require(compiled.fully_renderable && diagnostics.errors.empty() && !compiled.stages.empty(),
                "MLA plus direct Dequant must compile a contextual route: " +
                    (diagnostics.errors.empty() ? std::string{} : diagnostics.errors.front()));
        const auto& last = compiled.stages.back();
        require(last.processcvu && !last.dequant &&
                    last.processcvu->payload.graph_family_enum ==
                        sima::ProcessCvuGraphFamily::Dequant,
                "direct model Dequant must use ProcessCVU, not a standalone scalar contract");
        require(last.processcvu->payload.q_scale_list == std::vector<double>(6U, 0.5) &&
                    last.processcvu->payload.q_zp_list == std::vector<int>(6U, 123),
                "a scalar override must reach every compiled Dequant member");
        require(last.processcvu->payload.q_scale == 0.5 && last.processcvu->payload.q_zp == 123,
                "scalar overrides must also update the compiled scalar mirrors");
        const auto& scopes = compiled.model_storage_scopes;
        require(scopes && scopes->scopes.size() == 1U &&
                    scopes->scopes.front().source == contract->model_execution_source,
                "inference and direct Dequant must share one model storage scope");
        const auto& origins = scopes->scopes.front().stages;
        require(origins.size() > 1U &&
                    origins.back().compile_stage_index == compiled.stages.size() - 1U &&
                    origins.back().commands == contract->physical_command_ids,
                "the inference storage scope must retain the direct postprocess commands");

        if (batch == 1) {
          const auto& selected = exposed.front();
          const auto index = static_cast<std::size_t>(selected.backend_output_index);
          const auto& name = selected.logical_name;
          DequantOptions named(model);
          named.q_scale_by_output = {{name, 0.25}};
          // A scale-only override must keep all model zero points.
          auto named_nodes = ModelAccess::build_public_inference_nodes(model);
          named_nodes.push_back(nodes::Dequant(named));
          const auto named_compiled = compile_node_contracts(named_nodes, {}, &diagnostics);
          require(named_compiled.fully_renderable && diagnostics.errors.empty() &&
                      !named_compiled.stages.empty() && named_compiled.stages.back().processcvu,
                  "partial named Dequant overrides must compile");
          const auto& named_contract = *named_compiled.stages.back().processcvu;
          auto expected_scales = payload.q_scale_list;
          expected_scales.at(index) = 0.25;
          require(named_contract.payload.q_scale_list == expected_scales &&
                      named_contract.payload.q_zp_list == payload.q_zp_list &&
                      named_contract.payload.dq_scale_list == payload.dq_scale_list &&
                      named_contract.payload.dq_zp_list == payload.dq_zp_list &&
                      named_contract.payload.q_scale == expected_scales.front() &&
                      named_contract.payload.q_zp == payload.q_zp_list.front(),
                  "only the named kernel member and its scalar mirror may change");
          const auto& named_input = named_contract.runtime_contract.logical_inputs.at(index);
          require(named_input.backend_input_index == selected.backend_output_index &&
                      named_input.quant && named_input.quant->scales == std::vector<double>{0.25} &&
                      named_input.quant->zero_points ==
                          std::vector<std::int64_t>{payload.q_zp_list.at(index)},
                  "runtime quantization metadata must match the changed kernel member");
          require_head_params(payload);
          require_head_params(DequantOptions(model).processcvu_compiled_contract->payload);

          named.q_zp = -128;
          named_nodes.back() = nodes::Dequant(named);
          const auto mixed = compile_node_contracts(named_nodes, {}, &diagnostics);
          require(mixed.fully_renderable && diagnostics.errors.empty() && !mixed.stages.empty() &&
                      mixed.stages.back().processcvu &&
                      mixed.stages.back().processcvu->payload.q_scale_list == expected_scales &&
                      mixed.stages.back().processcvu->payload.q_zp_list ==
                          std::vector<int>(6U, -128),
                  "a named scale and a broadcast zero point must remain independent");
          named.q_zp.reset();

          const auto reject = [](const DequantOptions& invalid, const std::string& expected) {
            require_neat_error([&] { (void)nodes::Dequant(invalid); },
                               "misconfig.option_out_of_range", expected);
          };
          named.q_scale = 0.5;
          reject(named, "conflicting scalar and named q_scale");
          named.q_scale.reset();
          named.q_scale_by_output = {{"unpublished", 0.25}};
          reject(named, "unknown output 'unpublished'");
          reject(named, name.c_str());
          named.q_scale_by_output = {{name, 0.0}};
          reject(named, "finite positive multiplier");
          named.q_scale_by_output = {{name, 1e-100}};
          reject(named, "q_scale value 1e-100 is invalid");
          named.q_scale_by_output = {{name, 3.402824e38}};
          reject(named, "q_scale value 3.402824e+38 is invalid");
          named.q_scale_by_output = {{name, 0.25}};
          named.q_zp_by_output = {{name, 128}};
          reject(named, "INT8 zero point");

          auto ambiguous = std::make_shared<CompiledProcessCvuContract>(*contract);
          auto& names = ambiguous->exposed_view.exposed_logical_outputs;
          names.front().logical_name = names.back().logical_name;
          named.processcvu_compiled_contract = ambiguous;
          named.q_scale_by_output.clear();
          named.q_zp_by_output.clear();
          (void)nodes::Dequant(named);
          named.q_scale = 0.5;
          (void)nodes::Dequant(named);
          named.q_scale_by_output[name] = 0.25;
          reject(named, "distinct published names");

          DequantOptions standalone;
          standalone.q_scale = 0.5;
          standalone.q_zp = 0;
          standalone.q_scale_by_output = {{name, 0.25}};
          reject(standalone, "named quantization requires DequantOptions(Model)");

          // Isolate one admitted member for option compilation; this is not an executable graph.
          // The real single-output model and numerical results are covered by the ResNet test.
          auto single = std::make_shared<CompiledProcessCvuContract>(*contract);
          auto& single_payload = single->payload;
          single_payload.input_tensors.erase(single_payload.input_tensors.begin() + 1,
                                             single_payload.input_tensors.end());
          single_payload.q_scale_list.resize(1);
          single_payload.q_zp_list.resize(1);
          single->runtime_contract.logical_inputs.resize(1);
          auto& single_exposed = single->exposed_view.exposed_logical_outputs;
          std::erase_if(single_exposed,
                        [](const auto& output) { return output.backend_output_index != 0; });
          require(single_exposed.size() == 1U, "the contract must identify its first member");
          single_exposed.front().output_slot = 0;

          DequantOptions single_options;
          single_options.processcvu_compiled_contract = single;
          sima::stagesemantics::initialize_model_dequant_options(single_options);
          const auto scale = payload.q_scale_list.front();
          const auto zero = payload.q_zp_list.front();
          require(single_options.q_scale == scale && single_options.q_zp == zero &&
                      single_options.q_scale_by_output.empty() &&
                      single_options.q_zp_by_output.empty(),
                  "one model output must expose scalar defaults");

          const auto make_node = [](const DequantOptions& params) {
            return std::dynamic_pointer_cast<Dequant>(nodes::Dequant(params));
          };
          const auto check = [](const Dequant& stage, double expected_scale, int expected_zero) {
            CompiledNodeContract node_contract;
            std::string error;
            require(stage.compile_node_contract({}, &node_contract, &error) && error.empty() &&
                        node_contract.processcvu,
                    "single model Dequant must compile: " + error);
            const auto& data = node_contract.processcvu->payload;
            require(data.q_scale_list == std::vector<double>{expected_scale} &&
                        data.q_zp_list == std::vector<int>{expected_zero},
                    "single model Dequant must lower the requested pair");
          };
          const auto original = make_node(single_options);
          single_options.q_scale = 20.0;
          check(*make_node(single_options), 20.0, zero);
          single_options.q_zp = 3;
          check(*make_node(single_options), 20.0, 3);
          single_options.q_scale.reset();
          check(*make_node(single_options), scale, 3);
          single_options.q_zp.reset();
          check(*make_node(single_options), scale, zero);
          check(*original, scale, zero);
          // One output starts with empty maps: a named value is an edit even at the compiled value.
          const auto& single_name = single_exposed.front().logical_name;
          single_options.q_scale = scale * 2;
          single_options.q_scale_by_output = {{single_name, scale}};
          reject(single_options, "conflicting scalar and named q_scale");
          single_options.q_scale_by_output = {{single_name, scale * 2}};
          check(*make_node(single_options), scale * 2, zero);
          single_options.q_scale.reset();
          single_options.q_scale_by_output.clear();
          single_options.q_zp = zero == 3 ? 4 : 3;
          single_options.q_zp_by_output = {{single_name, zero}};
          reject(single_options, "conflicting scalar and named q_zp");
          single_options.q_zp.reset();
          single_options.q_zp_by_output.clear();
        }

        std::string override_error;
        direct_options.num_buffers = 1;
        try {
          (void)nodes::Dequant(direct_options);
        } catch (const std::runtime_error& error) {
          override_error = error.what();
        }
        require_contains(override_error, "Dequant: num_buffers override is not allowed",
                         "direct model Dequant must reject a changed locked buffer count");
        const auto outputs = model.output_specs();
        require(outputs.size() == 6U, "packed postprocess must retain every unpacked head");
        for (const auto& output : outputs) {
          require(output.shape == std::vector<int64_t>({batch, 2, 2, 4}),
                  "packed postprocess must retain each head's shape and compiled batch");
        }
      }

      {
        const auto fixture = make_bf16_mla_tess_fixture("model_route_bf16_mla_tess");
        Model::Options options;
        options.preprocess.enable = AutoFlag::Off;
        Model model(fixture.tar_path, options);

        const auto pre = ModelAccess::build_public_preprocess_nodes(model);
        const auto post = ModelAccess::build_public_postprocess_nodes(model);
        require(!pre.empty(), "strict MPK route should produce preprocess stage");
        require(!post.empty(), "strict MPK route should produce postprocess stage");

        const std::string pre_kind = pre.front() ? pre.front()->kind() : "";
        const std::string post_kind = post.front() ? post.front()->kind() : "";
        require(pre_kind == "QuantTess",
                "preprocess Off must preserve MPK-required Quant/Tess adapters");
        require(post_kind == "DetessDequant",
                "strict MPK route should select DetessDequant postprocess stage");

        const TensorSpec in_spec = model.input_specs().front();
        require(!in_spec.dtypes.empty() && in_spec.dtypes[0] == TensorDType::Float32,
                "preprocess Off must preserve the public FP32 input contract");
      }

      {
        const auto fixture = make_quanttess_post_fixture("model_route_quanttess_post");
        Model model(fixture.tar_path);

        const auto pre = ModelAccess::build_public_preprocess_nodes(model);
        const auto post = ModelAccess::build_public_postprocess_nodes(model);
        require(!pre.empty(), "strict MPK route should keep preprocess stage");
        require(!post.empty(), "strict MPK route should keep postprocess stage");

        const std::string pre_kind = pre.front() ? pre.front()->kind() : "";
        const std::string post_kind = post.front() ? post.front()->kind() : "";
        require(pre_kind == "QuantTess", "strict MPK route should select QuantTess pre stage");
        require(post_kind == "DetessDequant",
                "strict MPK route should keep DetessDequant post stage");
        std::string missing_stage;
        try {
          (void)DequantOptions(model);
        } catch (const std::runtime_error& error) {
          missing_stage = error.what();
        }
        require_contains(missing_stage,
                         "DequantOptions(Model): resolved model route does not contain Dequant.",
                         "a fused-only model does not admit a separate Dequant stage");
        require_contains(missing_stage,
                         "Route summary:", "missing stage must show the resolved route");
      }

      {
        const auto fixture = make_quant_no_post_fixture("model_route_quant_no_post");
        Model model(fixture.tar_path);

        const auto pre = ModelAccess::build_public_preprocess_nodes(model);
        const auto post = ModelAccess::build_public_postprocess_nodes(model);
        require(!pre.empty(), "strict MPK route should keep quant/tess preprocess");
        require(!post.empty(), "strict MPK route should keep strict postprocess stage");

        const std::string pre_kind = pre.front() ? pre.front()->kind() : "";
        require(pre_kind == "QuantTess", "strict MPK route should select QuantTess pre stage");

        const TensorSpec out_spec = model.output_specs().front();
        require(!out_spec.dtypes.empty() && out_spec.dtypes[0] == TensorDType::Float32,
                "strict MPK route output spec should expose Model boundary post dtype");
        std::ostringstream out_shape_msg;
        out_shape_msg << "strict MPK route output spec should expose Model boundary post shape"
                      << " actual=[";
        for (std::size_t i = 0; i < out_spec.shape.size(); ++i) {
          if (i) {
            out_shape_msg << ",";
          }
          out_shape_msg << out_spec.shape[i];
        }
        out_shape_msg << "]";
        require(out_spec.shape == std::vector<int64_t>({1, 80, 80, 64}), out_shape_msg.str());
      }

      {
        const auto fixture = make_ambiguous_tess_fixture("model_route_ambiguous_tess");
        Model model(fixture.tar_path);
        const auto pre = ModelAccess::build_public_preprocess_nodes(model);
        const auto post = ModelAccess::build_public_postprocess_nodes(model);
        require(!pre.empty(), "strict MPK route should keep preprocess stage");
        require(!post.empty(), "strict MPK route should keep postprocess stage");
      }

      {
        const auto legacy = sima_test::make_model_archive_fixture("model_route_legacy_missing_mpk",
                                                                  {
                                                                      {"etc/pipeline_sequence.json",
                                                                       R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "mla_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "decoder"
      }
    ]
  }]
})json"},
                                                                      {"etc/0_process_mla.json",
                                                                       R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "decoder"}]
})json"},
                                                                  });
        bool threw = false;
        try {
          Model legacy_model(legacy.tar_path);
          (void)legacy_model.preprocess();
        } catch (const std::exception& e) {
          threw = true;
          require_contains(std::string(e.what()), "strict MPK contract required",
                           "legacy missing-mpk fixture should fail with strict contract error");
        }
        require(threw, "legacy missing-mpk fixture must fail under strict contract");
      }

      {
        const auto fixture =
            make_multi_ingress_cast_join_fixture("model_route_multi_ingress_cast_join");
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        opt.preprocess.enable = AutoFlag::Off;
        Model model(fixture.tar_path, opt);

        for (const auto& input : model.input_specs()) {
          require(input.dtypes == std::vector<TensorDType>{TensorDType::Float32},
                  "preprocess Off must preserve FP32 inputs to the Cast adapters");
        }

        const auto& pack = ModelAccess::pack(model);
        const PreprocessCapabilities capabilities = inspect_preprocess_capabilities(pack);
        const PreprocessPlannerResult preprocess_plan = plan_preprocess(opt, capabilities);
        const RouteCapability capability = extract_route_capability(pack, preprocess_plan);
        const ModelSemantics semantics = build_model_semantics(pack);
        const SessionRoutePlan route_plan = build_route_plan(opt, semantics, &capability, &pack);

        require(capability.ingress_contracts.size() == 2U,
                "multi-ingress route should preserve ordered ingress contracts");
        require(capability.ingress_contracts[0].branch_ops.size() == 1U,
                "first ingress branch should preserve cast branch op");
        require(capability.ingress_contracts[1].branch_ops.size() == 1U,
                "second ingress branch should preserve cast branch op");
        require(capability.ingress_contracts[0].branch_ops.front().kind ==
                    OrderedRouteOp::Kind::Cast,
                "first ingress branch should classify cast op");
        require(capability.ingress_contracts[1].branch_ops.front().kind ==
                    OrderedRouteOp::Kind::Cast,
                "second ingress branch should classify cast op");
        require(capability.ingress_contracts[0].join_plugin_index.has_value() &&
                    capability.ingress_contracts[1].join_plugin_index.has_value() &&
                    capability.ingress_contracts[0].join_plugin_index ==
                        capability.ingress_contracts[1].join_plugin_index,
                "multi-ingress route should preserve common join plugin");

        require(route_plan.ingress_regions.size() == 2U,
                "multi-ingress route should expose fanout+fanin ingress regions");
        require(route_plan.ingress_contracts.size() == 2U,
                "multi-ingress route plan should preserve both ingress contracts");
        require(route_plan.ingress_contracts[0].branch_ops.size() == 1U,
                "first route-plan ingress branch should remain a single cast op");
        require(route_plan.ingress_contracts[1].branch_ops.size() == 1U,
                "second route-plan ingress branch should remain a single cast op");
        require(route_plan.ingress_contracts[0].branch_ops.front().kind ==
                    OrderedRouteOp::Kind::Cast,
                "first route-plan ingress branch should preserve cast op");
        require(route_plan.ingress_contracts[1].branch_ops.front().kind ==
                    OrderedRouteOp::Kind::Cast,
                "second route-plan ingress branch should preserve cast op");
        require(route_plan.ingress_regions[0].kind == RouteRegionKind::FanoutMap,
                "first ingress region should be branch fanout");
        require(route_plan.ingress_regions[0].op_kind ==
                    pipeline_internal::sima::RouteGraphKernelKind::Cast,
                "first ingress region should preserve cast op family");
        require(route_plan.ingress_regions[1].kind == RouteRegionKind::FaninJoin,
                "second ingress region should preserve explicit fanin join");
        require(route_plan.ingress_regions[1].op_kind ==
                    pipeline_internal::sima::RouteGraphKernelKind::PassThrough,
                "fanin join region should preserve pass-through join kind");
      }

      {
        const auto fixture = make_single_mla_public_route_fixture(
            "model_route_single_mla_public_bf16_no_post", SingleMlaPostFixtureKind::None);
        const auto planned = route_plan_for_fixture(fixture);

        require(planned.capability.ordered_post_ops.empty(),
                "single MLA public BF16 route should not advertise ordered post ops");
        require(!planned.capability.has_external_post,
                "single MLA public BF16 route should not have external post stage");
        require(!planned.capability.has_external_post_cast,
                "single MLA public BF16 route should not have external post cast");
        require(!planned.capability.needs.post_cast,
                "single MLA public BF16 route should not need post cast");
        require(planned.capability.mla_output_bf16,
                "single MLA public BF16 route should still record BF16 MLA output fact");
        require(planned.route_plan.post_chain.empty(),
                "single MLA public BF16 route must not synthesize post chain");
        require(planned.route_plan.post_regions.empty(),
                "single MLA public BF16 route must not synthesize post regions");
        require(!planned.route_plan.include_post_stage,
                "single MLA public BF16 route must remain infer-only on output");
        require(planned.route_plan.selected_post_kind == PostRouteStageKind::None,
                "single MLA public BF16 route should select no post kind");
        require(planned.route_plan.post_adapter == SessionPostAdapterKind::None,
                "single MLA public BF16 route should select no post adapter");
        require(!planned.route_plan.post_cast_bf16_to_fp32,
                "single MLA public BF16 route should not request BF16->FP32 post cast");

        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        opt.preprocess.enable = AutoFlag::On;
        Model model(fixture.tar_path, opt);
        const auto input_specs = model.input_specs();
        require(input_specs.size() == 1U, "single MLA public BF16 route should expose one input");
        require(!input_specs.front().dtypes.empty() &&
                    input_specs.front().dtypes.front() == TensorDType::BFloat16,
                "single MLA public BF16 route should expose BF16 input dtype");
        const auto output_specs = model.output_specs();
        require(output_specs.size() == 1U, "single MLA public BF16 route should expose one output");
        require(!output_specs.front().dtypes.empty() &&
                    output_specs.front().dtypes.front() == TensorDType::BFloat16,
                "single MLA public BF16 route should expose BF16 output dtype without post cast");
      }

      {
        const auto fixture = make_single_mla_public_route_fixture(
            "model_route_single_mla_explicit_cast", SingleMlaPostFixtureKind::Cast);
        const auto planned = route_plan_for_fixture(fixture);

        require(planned.capability.has_external_post_cast,
                "explicit post cast fixture should advertise post cast capability");
        require(planned.route_plan.post_chain.size() == 1U &&
                    planned.route_plan.post_chain.front() == SessionPostStageOp::Cast,
                "explicit post cast fixture should keep cast post chain");
        require(planned.route_plan.post_regions.size() == 1U &&
                    planned.route_plan.post_regions.front().op_kind ==
                        pipeline_internal::sima::RouteGraphKernelKind::Cast,
                "explicit post cast fixture should keep cast post region");
        require(planned.route_plan.include_post_stage,
                "explicit post cast fixture should include post stage");
        require(planned.route_plan.selected_post_kind == PostRouteStageKind::Cast,
                "explicit post cast fixture should select cast post kind");
        require(planned.route_plan.post_cast_bf16_to_fp32,
                "explicit post cast fixture should record BF16->FP32 post cast");
      }

      {
        const auto fixture = make_single_mla_public_route_fixture(
            "model_route_single_mla_explicit_detess", SingleMlaPostFixtureKind::Detess);
        const auto planned = route_plan_for_fixture(fixture);

        require(planned.capability.has_external_detess,
                "explicit detess fixture should advertise detess capability");
        require(planned.route_plan.post_chain.size() == 1U &&
                    planned.route_plan.post_chain.front() == SessionPostStageOp::Detess,
                "explicit detess fixture should keep detess post chain");
        require(planned.route_plan.post_regions.size() == 1U &&
                    planned.route_plan.post_regions.front().op_kind ==
                        pipeline_internal::sima::RouteGraphKernelKind::Detess,
                "explicit detess fixture should keep detess post region");
        require(planned.route_plan.selected_post_kind == PostRouteStageKind::Detess,
                "explicit detess fixture should select detess post kind");
        require(!planned.route_plan.post_cast_bf16_to_fp32,
                "explicit detess fixture should not record BF16->FP32 post cast");
      }

      {
        const auto fixture = make_single_mla_public_route_fixture(
            "model_route_single_mla_explicit_dequant", SingleMlaPostFixtureKind::Dequant);
        const auto planned = route_plan_for_fixture(fixture);

        require(planned.capability.mla_output_quantized,
                "explicit dequant fixture should record quantized MLA output");
        require(planned.capability.has_external_dequant,
                "explicit dequant fixture should advertise dequant capability");
        require(planned.route_plan.post_chain.size() == 1U &&
                    planned.route_plan.post_chain.front() == SessionPostStageOp::Dequantize,
                "explicit dequant fixture should keep dequant post chain");
        require(planned.route_plan.post_regions.size() == 1U &&
                    planned.route_plan.post_regions.front().op_kind ==
                        pipeline_internal::sima::RouteGraphKernelKind::Dequantize,
                "explicit dequant fixture should keep dequant post region");
        require(planned.route_plan.selected_post_kind == PostRouteStageKind::Dequantize,
                "explicit dequant fixture should select dequant post kind");
        require(!planned.route_plan.post_cast_bf16_to_fp32,
                "explicit dequant fixture should not record BF16->FP32 post cast");
      }

      const auto check_real_model_route =
          [](const std::filesystem::path& model_path,
             const std::vector<
                 std::pair<RouteRegionKind, pipeline_internal::sima::RouteGraphKernelKind>>&
                 expected_regions,
             const std::vector<std::size_t>& expected_member_counts,
             const std::vector<SessionPostStageOp>& expected_post_chain) {
            if (!std::filesystem::exists(model_path)) {
              return;
            }

            Model::Options opt;
            opt.preprocess.kind = InputKind::Tensor;
            opt.preprocess.enable = AutoFlag::On;
            Model model(model_path.string(), opt);

            const auto& pack = ModelAccess::pack(model);
            const PreprocessCapabilities capabilities = inspect_preprocess_capabilities(pack);
            const PreprocessPlannerResult preprocess_plan = plan_preprocess(opt, capabilities);
            const RouteCapability capability = extract_route_capability(pack, preprocess_plan);
            const ModelSemantics semantics = build_model_semantics(pack);
            const SessionRoutePlan route_plan =
                build_route_plan(opt, semantics, &capability, &pack);

            require(route_plan.post_regions.size() == expected_regions.size(),
                    "unexpected post region count for " + model_path.filename().string());
            require(route_plan.post_chain.size() == expected_post_chain.size(),
                    "unexpected post chain summary size for " + model_path.filename().string());
            require(route_plan.include_post_stage == !expected_post_chain.empty(),
                    "include_post_stage should follow final post regions for " +
                        model_path.filename().string());

            for (std::size_t i = 0; i < expected_regions.size(); ++i) {
              require(route_plan.post_regions[i].kind == expected_regions[i].first,
                      "unexpected post region kind at index " + std::to_string(i) + " for " +
                          model_path.filename().string());
              require(route_plan.post_regions[i].op_kind == expected_regions[i].second,
                      "unexpected post region kernel at index " + std::to_string(i) + " for " +
                          model_path.filename().string());
              require(route_plan.post_regions[i].member_plugin_indices.size() ==
                          expected_member_counts[i],
                      "unexpected post region member count at index " + std::to_string(i) +
                          " for " + model_path.filename().string());
              require(route_plan.post_chain[i] == expected_post_chain[i],
                      "unexpected post chain summary op at index " + std::to_string(i) + " for " +
                          model_path.filename().string());
            }

            const bool expects_post_cast =
                std::find(expected_post_chain.begin(), expected_post_chain.end(),
                          SessionPostStageOp::Cast) != expected_post_chain.end();
            require(route_plan.post_cast_bf16_to_fp32 == expects_post_cast,
                    "post_cast_bf16_to_fp32 should be derived from final post regions for " +
                        model_path.filename().string());
          };

      check_real_model_route(bf16_ev74_model_path(),
                             {
                                 {RouteRegionKind::FanoutMap,
                                  pipeline_internal::sima::RouteGraphKernelKind::DetessCast},
                             },
                             {6U}, {SessionPostStageOp::DetessCast});

      check_real_model_route(int8_ev74_model_path(),
                             {
                                 {RouteRegionKind::FanoutMap,
                                  pipeline_internal::sima::RouteGraphKernelKind::DetessDequant},
                             },
                             {6U}, {SessionPostStageOp::DetessDequant});

      check_real_model_route(
          bf16_mlatess_model_path(),
          {
              {RouteRegionKind::FanoutMap, pipeline_internal::sima::RouteGraphKernelKind::Cast},
          },
          {6U}, {SessionPostStageOp::Cast});

      check_real_model_route(int8_mlatess_model_path(),
                             {
                                 {RouteRegionKind::FanoutMap,
                                  pipeline_internal::sima::RouteGraphKernelKind::Dequantize},
                             },
                             {6U}, {SessionPostStageOp::Dequantize});

      if (std::filesystem::exists(evo_bf16_mlatess_model_path())) {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        opt.preprocess.enable = AutoFlag::On;
        Model model(evo_bf16_mlatess_model_path().string(), opt);

        const auto& pack = ModelAccess::pack(model);
        const PreprocessCapabilities capabilities = inspect_preprocess_capabilities(pack);
        const PreprocessPlannerResult preprocess_plan = plan_preprocess(opt, capabilities);
        const RouteCapability capability = extract_route_capability(pack, preprocess_plan);
        const ModelSemantics semantics = build_model_semantics(pack);
        const SessionRoutePlan route_plan = build_route_plan(opt, semantics, &capability, &pack);

        const auto graph_chain_it =
            std::find_if(route_plan.diagnostics.begin(), route_plan.diagnostics.end(),
                         [](const std::string& diag) {
                           return diag.find("graph_post_chain_raw=") != std::string::npos;
                         });
        require(graph_chain_it != route_plan.diagnostics.end(),
                "EVO BF16 MLATess route should emit raw graph post-chain diagnostics");
        require_contains(*graph_chain_it, "graph_post_chain_raw=slice,cast",
                         "EVO BF16 MLATess raw graph chain should preserve slice before cast");

        const auto graph_regions_it =
            std::find_if(route_plan.diagnostics.begin(), route_plan.diagnostics.end(),
                         [](const std::string& diag) {
                           return diag.find("graph_post_regions_raw=") != std::string::npos;
                         });
        require(graph_regions_it != route_plan.diagnostics.end(),
                "EVO BF16 MLATess route should emit raw graph post-region diagnostics");
        require_contains(*graph_regions_it, "slice",
                         "EVO BF16 MLATess raw post regions should preserve slice");

        require(route_plan.post_chain.size() == 1U &&
                    route_plan.post_chain.front() == SessionPostStageOp::Cast,
                "EVO BF16 MLATess final materialized post chain should remain cast-only");
        require(route_plan.post_regions.size() == 1U,
                "EVO BF16 MLATess final materialized post regions should exclude slice");
        require(route_plan.post_regions.front().op_kind ==
                    pipeline_internal::sima::RouteGraphKernelKind::Cast,
                "EVO BF16 MLATess final materialized post region should be cast");
        require(std::none_of(route_plan.post_regions.begin(), route_plan.post_regions.end(),
                             [](const RouteRegion& region) {
                               return region.op_kind ==
                                      pipeline_internal::sima::RouteGraphKernelKind::Slice;
                             }),
                "EVO BF16 MLATess final materialized post regions must not include slice");
      }

      if (std::filesystem::exists(evo_int8_ev74tess_model_path())) {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        opt.preprocess.enable = AutoFlag::On;
        Model model(evo_int8_ev74tess_model_path().string(), opt);

        const auto& pack = ModelAccess::pack(model);
        const PreprocessCapabilities capabilities = inspect_preprocess_capabilities(pack);
        const PreprocessPlannerResult preprocess_plan = plan_preprocess(opt, capabilities);
        const RouteCapability capability = extract_route_capability(pack, preprocess_plan);
        const ModelSemantics semantics = build_model_semantics(pack);
        const SessionRoutePlan route_plan = build_route_plan(opt, semantics, &capability, &pack);

        require(route_plan.pre_chain.size() == 1U &&
                    route_plan.pre_chain.front() == SessionPreStageOp::QuantTess,
                "EVO INT8 EV74Tess final pre chain should fuse to QuantTess");
        require(route_plan.ingress_contracts.size() == 1U,
                "EVO INT8 EV74Tess should expose exactly one ingress contract");
        require(route_plan.ingress_contracts.front().branch_ops.size() == 1U,
                "EVO INT8 EV74Tess ingress branch should materialize one fused pre op");
        require(route_plan.ingress_contracts.front().branch_ops.front().kind ==
                    OrderedRouteOp::Kind::QuantTess,
                "EVO INT8 EV74Tess ingress branch should normalize to QuantTess");
        require(route_plan.ingress_regions.size() == 1U &&
                    route_plan.ingress_regions.front().op_kind ==
                        pipeline_internal::sima::RouteGraphKernelKind::QuantTess,
                "EVO INT8 EV74Tess ingress regions should follow the fused QuantTess pre chain");
      }
    }));
