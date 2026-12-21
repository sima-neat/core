#include "model/Model.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "model/internal/ModelInternal.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "pipeline/runtime/RunCore.h"
#include "nodes/common/Output.h"
#include "model_archive_fixture_utils.h"
#include "support/yolov8_variant_fixture.h"
#include "test_main.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;

std::string require_yolov9_tar() {
  // Metadata-only unit coverage: reuse the checked exact modelzoo manifest
  // and existing topology fixture builder; no inference binary is executed.
  static const auto fixture = sima_test::make_strict_model_archive_fixture(
      "unit_model_input_spec_contract_test", {}, true, "yolo_v9c_seg", true);
  return fixture.tar_path;
}

sima_test::ModelArchiveFixture make_cast_ingress_fixture(const std::vector<int64_t>& shape,
                                                         int64_t batch = 1) {
  auto mpk = nlohmann::json::parse(R"json({
  "name": "cast_ingress", "model_path": "cast.onnx", "model_sdk_version": "3.0.0",
  "input_nodes": [{"name": "input", "type": "buffer", "size": 192}],
  "plugins": [
    {"name": "cast_0", "processor": "EV74", "sequence": 1, "type": "sgpProcess",
     "config_params": {"kernel": "cast_transform", "params": {
       "in_dtype": "float32", "out_dtype": "bfloat16",
       "input_shapes": [[1,4,4,3]], "output_shapes": [[1,4,4,3]]}},
     "input_nodes": [{"name": "input", "size": 192}],
     "output_nodes": [{"name": "cast_0", "type": "buffer", "size": 96}]},
    {"name": "MLA_0", "processor": "MLA", "sequence": 2, "type": "sgpProcess",
     "config_params": {"desired_batch_size": 1, "actual_batch_size": 1},
     "input_nodes": [{"name": "cast_0", "size": 96}],
     "output_nodes": [{"name": "MLA_0", "type": "buffer", "size": 32}],
     "resources": {"executable": "model.elf"}},
    {"name": "cast_1", "processor": "EV74", "sequence": 3, "type": "sgpProcess",
     "config_params": {"kernel": "cast_transform", "params": {
       "in_dtype": "bfloat16", "out_dtype": "float32",
       "input_shapes": [[1,16]], "output_shapes": [[1,16]]}},
     "input_nodes": [{"name": "MLA_0", "size": 32}],
     "output_nodes": [{"name": "output", "type": "buffer", "size": 64}]}
  ]
})json");
  int64_t elements = 1;
  for (const auto dim : shape)
    elements *= dim;
  auto& plugins = mpk["plugins"];
  plugins[0]["config_params"]["params"]["input_shapes"] = {shape};
  plugins[0]["config_params"]["params"]["output_shapes"] = {shape};
  for (auto& plugin : plugins) {
    plugin["config_params"]["desired_batch_size"] = batch;
    plugin["config_params"]["actual_batch_size"] = batch;
  }
  plugins[1]["config_params"]["number_of_quads_to_user"] = 4;
  plugins[2]["config_params"]["params"]["input_shapes"] = {{batch, 16}};
  plugins[2]["config_params"]["params"]["output_shapes"] = {{batch, 16}};
  mpk["input_nodes"][0]["size"] = elements * 4;
  plugins[0]["input_nodes"][0]["size"] = elements * 4;
  plugins[0]["output_nodes"][0]["size"] = elements * 2;
  plugins[1]["input_nodes"][0]["size"] = elements * 2;
  plugins[1]["output_nodes"][0]["size"] = batch * 16 * 2;
  plugins[2]["input_nodes"][0]["size"] = batch * 16 * 2;
  plugins[2]["output_nodes"][0]["size"] = batch * 16 * 4;
  return sima_test::make_model_archive_fixture(
      "model_input_cast_rank" + std::to_string(shape.size()) + "_batch" + std::to_string(batch),
      {{"etc/cast_mpk.json", mpk.dump()}});
}

void check_tensor_shape_metadata() {
  const std::vector<std::pair<std::vector<int64_t>, int>> cases = {
      {{4, 4, 3}, 1}, {{1, 4, 4, 3}, 1},     {{2, 4, 4, 3}, 2},
      {{2, 24}, 2},   {{1, 3, 2, 4, 16}, 1}, {{2, 3, 2, 4, 16}, 2}};
  for (const auto& [shape, batch] : cases) {
    const auto fixture = make_cast_ingress_fixture(shape, batch);
    Model::Options options;
    options.preprocess.kind = InputKind::Tensor;
    Model model(fixture.tar_path, options);
    const auto specs = model.input_specs();
    require(specs.size() == 1U && specs[0].shape == shape &&
                specs[0].rank == static_cast<int>(shape.size()),
            "tensor input metadata must retain the authored rank, including batch one");
    require(model.compiled_batch_size() == batch,
            "compiled batch must come from MLA metadata, not tensor dimensions");
    if (shape.size() == 3U || shape.size() == 4U) {
      const std::vector<int64_t> hwc_shape{4, 4, 3};
      InputGeometry hwc;
      hwc.shape = hwc_shape;
      hwc.layout = TensorLayout::HWC;
      require(input_geometry_matches_logical_shape(hwc, specs[0].shape, TensorLayout::HWC) ==
                  (batch == 1),
              "HWC shorthand must remain valid only for a batch-one tensor contract");
    }
    if (shape.size() == 5U) {
      const auto& mpk = *internal::ModelAccess::pack(model).mpk_contract();
      require(mpk.plugins.front().input_tensors.front().logical_shape == shape,
              "5D Cast boundary must retain the authored shape for caps negotiation");
    }
  }
}

void check_model_input_projection() {
  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  Model model(require_yolov9_tar(), options);
  Graph graph;
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  graph.add(nodes::Input(input));
  graph.add(model);
  graph.add(nodes::Output());
  const auto plan = runtime::compile_public_graph(graph, RunOptions{}, std::nullopt);
  const auto shape = plan.pipeline_segments.front().stream_options.model_input_shape;
  require(shape == std::vector<int64_t>({640, 640, 3}),
          "direct Model ingress must select its batch-one wire contract");
  auto tensor = Tensor::from_vector(std::vector<float>(640 * 640 * 3, 1.0F), {1, 640, 640, 3},
                                    TensorMemory::CPU);
  for (const auto axes :
       {std::vector<TensorAxisSemantic>{},
        std::vector<TensorAxisSemantic>(4, TensorAxisSemantic::Unknown),
        std::vector<TensorAxisSemantic>{TensorAxisSemantic::N, TensorAxisSemantic::H,
                                        TensorAxisSemantic::W, TensorAxisSemantic::C}}) {
    tensor.axis_semantics = axes;
    auto spec = describe_tensor_spec_or_throw(tensor, input, "Model projection");
    project_model_input_spec(spec, shape);
    require(spec.shape == shape && spec.required_bytes_actual == 640U * 640U * 3U * sizeof(float),
            "Model projection must accept equivalent batch-one tensor annotations");
    require(tensor.shape == std::vector<int64_t>({1, 640, 640, 3}) && tensor.axis_semantics == axes,
            "Model projection must leave caller metadata untouched");
  }
  for (const auto& invalid_shape :
       {std::vector<int64_t>{1, 3, 4, 4}, {2, 4, 4, 3}, {1, 1, 4, 4, 3}}) {
    tensor.shape = invalid_shape;
    tensor.axis_semantics.clear();
    tensor.strides_bytes.clear();
    tensor.storage = make_cpu_owned_storage(tensor.dense_bytes_tight());
    auto spec = describe_tensor_spec_or_throw(tensor, input, "unmatched projection");
    project_model_input_spec(spec, shape);
    require(spec.shape == invalid_shape,
            "Model projection must not reinterpret wrong shapes, batch two or rank five");
  }
  const auto cast_fixture = make_cast_ingress_fixture({1, 4, 4, 3});
  sima_test::write_topology_elf(std::filesystem::path(cast_fixture.root_dir) / "share/model.elf",
                                "data.ifm.b0", 96, "data.ofm.b0", 32);
  const std::string archive = "tar -czf " +
                              sima_test::model_archive_shell_quote(cast_fixture.tar_path) + " -C " +
                              sima_test::model_archive_shell_quote(cast_fixture.root_dir) + " .";
  require(std::system(archive.c_str()) == 0, "failed to archive Cast metadata fixture");
  Model cast_model(cast_fixture.tar_path, options);
  Graph cast;
  cast.add(nodes::Input(input));
  cast.add(cast_model.preprocess());
  cast.add(nodes::Output());
  const auto cast_plan = runtime::compile_public_graph(cast, RunOptions{}, std::nullopt);
  require(cast_plan.pipeline_segments.front().stream_options.model_input_shape ==
              std::vector<int64_t>({4, 4, 3}),
          "Model Cast must select its checked shape even when the MPK omits a layout token");

  Graph custom;
  custom.add(nodes::Input(input));
  custom.custom("identity");
  custom.add(model);
  custom.add(nodes::Output());
  const auto custom_plan = runtime::compile_public_graph(custom, RunOptions{}, std::nullopt);
  require(custom_plan.pipeline_segments.front().stream_options.model_input_shape.empty(),
          "a custom consumer before a Model must preserve generic input rank");
  Graph fanout;
  auto source = nodes::Input("features", input);
  fanout.connect(source, model);
  fanout.connect(source, nodes::Output("copy"));
  const auto fanout_plan = runtime::compile_public_graph(fanout, RunOptions{}, std::nullopt);
  for (const auto& segment : fanout_plan.pipeline_segments)
    require(segment.stream_options.model_input_shape.empty(),
            "fanout must not infer an application shape from one Model consumer");
}

void check_model_projection_keeps_tensor_views() {
  InputOptions input;
  input.payload_type = PayloadType::Tensor;
  for (const auto layout : {TensorLayout::HWC, TensorLayout::CHW}) {
    const std::vector<int64_t> wire_shape =
        layout == TensorLayout::HWC ? std::vector<int64_t>{2, 3, 4} : std::vector<int64_t>{4, 2, 3};
    Tensor tensor;
    tensor.dtype = TensorDType::Float32;
    tensor.shape = {1, wire_shape[0], wire_shape[1], wire_shape[2]};
    tensor.strides_bytes = {4096, 64, 16, 4};
    tensor.byte_offset = 16;
    tensor.storage = make_cpu_owned_storage(512);
    const auto original = tensor;
    auto seed = describe_tensor_spec_or_throw(tensor, input, "unknown model seed");
    const auto view_bytes = seed.tensor_view_bytes_actual;
    const auto required_bytes = seed.required_bytes_actual;
    project_model_input_spec(seed, wire_shape);
    require(seed.shape == wire_shape, "batch-one model seed must select its checked wire shape");
    for (const bool explicit_batch : {false, true}) {
      tensor.layout = layout;
      tensor.axis_semantics = std::vector<TensorAxisSemantic>(4, TensorAxisSemantic::Unknown);
      if (explicit_batch)
        tensor.axis_semantics =
            layout == TensorLayout::HWC
                ? std::vector<TensorAxisSemantic>{TensorAxisSemantic::N, TensorAxisSemantic::H,
                                                  TensorAxisSemantic::W, TensorAxisSemantic::C}
                : std::vector<TensorAxisSemantic>{TensorAxisSemantic::N, TensorAxisSemantic::C,
                                                  TensorAxisSemantic::H, TensorAxisSemantic::W};
      auto pushed = describe_tensor_spec_or_throw(tensor, input, "annotated model push");
      project_model_input_spec(pushed, wire_shape);
      require(pushed.caps_key == seed.caps_key && pushed.tensor_view_bytes_actual == view_bytes &&
                  pushed.required_bytes_actual == required_bytes,
              "seed and push must share caps without changing the original view extent");
      require(tensor.shape == original.shape && tensor.strides_bytes == original.strides_bytes &&
                  tensor.byte_offset == original.byte_offset && tensor.storage == original.storage,
              "model wire projection must not reshape, compact or replace a padded ROI");
    }
    tensor.shape = wire_shape;
    tensor.strides_bytes.erase(tensor.strides_bytes.begin());
    tensor.axis_semantics.clear();
    tensor.layout = TensorLayout::Unknown;
    auto shorthand = describe_tensor_spec_or_throw(tensor, input, "legacy model shorthand");
    project_model_input_spec(shorthand, wire_shape);
    require(shorthand.caps_key == seed.caps_key,
            "legacy rank-three and authored rank-four seeds must retain the same wire contract");
  }
}

void check_ingress_memory_policy() {
  const auto cast_fixture = make_cast_ingress_fixture({1, 4, 4, 3});
  Model::Options invalid;
  invalid.preprocess.kind = InputKind::Tensor;
  invalid.advanced_execution.preprocess_target = "EV47";
  require_neat_error([&] { (void)Model(cast_fixture.tar_path, invalid).input_specs(); },
                     error_codes::kOptionOutOfRange, "advanced_execution.preprocess_target",
                     "EV47");
  for (const auto& path : {cast_fixture.tar_path, require_yolov9_tar()}) {
    for (const auto* target : {"AUTO", "EV74", "A65"}) {
      const auto expected = std::string(target) == "A65" ? sima_test::legacy_input_policy::Dms0
                                                         : sima_test::legacy_input_policy::Cma;
      for (const bool advanced : {false, true}) {
        Model::Options options;
        options.preprocess.kind = InputKind::Tensor;
        if (advanced)
          options.advanced_execution.preprocess_target = target;
        else
          options.processcvu.pre_run_target = target;
        Model model(path, options);
        require(model.input_appsrc_options(true).memory_policy == expected,
                "ingress memory must follow the selected Cast/Quant executor");
        require(model.input_appsrc_options_list(true).front().memory_policy == expected,
                "ordered ingress memory must follow the selected executor");
      }
    }
  }
}

sima_test::ModelArchiveFixture make_evo_style_multi_ingress_fixture(const std::string& tag) {
  return sima_test::make_model_archive_fixture(tag, {
                                                        {"etc/evo_style_multi_ingress_mpk.json",
                                                         R"json({
  "name": "evo_style_multi_ingress",
  "model_path": "evo_style_multi_ingress.onnx",
  "model_sdk_version": "2.0.0",
  "sequence": 1,
  "input_nodes": [
    { "name": "image_l",  "type": "buffer", "size": 64 },
    { "name": "image_uv", "type": "buffer", "size": 64 }
  ],
  "plugins": [
    {
      "name": "quantize_0",
      "sequence": 1,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "quantization_transform",
        "params": {
          "channel_params": [[255.0, -128]],
          "num_bits": 8,
          "rounding": "TONEAREST",
          "input_shapes": [[1, 4, 4, 1]],
          "output_shapes": [[1, 4, 4, 1]],
          "output_data_type": "int8"
        }
      },
      "input_nodes": [
        { "name": "image_l", "size": 64 }
      ],
      "output_nodes": [
        { "name": "quantize_0", "type": "buffer", "size": 16 }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "quantize_1",
      "sequence": 2,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "quantization_transform",
        "params": {
          "channel_params": [[255.0, -128]],
          "num_bits": 8,
          "rounding": "TONEAREST",
          "input_shapes": [[1, 2, 8, 1]],
          "output_shapes": [[1, 2, 8, 1]],
          "output_data_type": "int8"
        }
      },
      "input_nodes": [
        { "name": "image_uv", "size": 64 }
      ],
      "output_nodes": [
        { "name": "quantize_1", "type": "buffer", "size": 16 }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "MLA_0_ifm_pack_transform",
      "sequence": 3,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "pack_transform",
        "params": {
          "input_shapes": [[1, 4, 4, 1], [1, 2, 8, 1]],
          "output_shapes": [[1, 32]]
        }
      },
      "input_nodes": [
        { "name": "quantize_0", "size": 16 },
        { "name": "quantize_1", "size": 16 }
      ],
      "output_nodes": [
        { "name": "MLA_0_ifm_pack_transform", "type": "buffer", "size": 32 }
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
        "number_of_quads_to_user": 1
      },
      "input_nodes": [
        { "name": "MLA_0_ifm_pack_transform", "size": 32 }
      ],
      "output_nodes": [
        { "name": "MLA_0", "type": "buffer", "size": 32 }
      ],
      "type": "sgpProcess",
      "resources": { "executable": "stage0.elf" }
    },
    {
      "name": "MLA_0_ofm_unpack_transform",
      "sequence": 5,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "unpack_transform",
        "params": {
          "tensor_types": ["int8", "int8"],
          "tensor_shapes": [[1, 4, 4, 1], [1, 2, 8, 1]],
          "input_shapes": [[1, 32]],
          "output_shapes": [[1, 4, 4, 1], [1, 2, 8, 1]]
        }
      },
      "input_nodes": [
        { "name": "MLA_0", "size": 32 }
      ],
      "output_nodes": [
        { "name": "MLA_0_ofm_unpack_transform_0", "type": "buffer", "size": 16 },
        { "name": "MLA_0_ofm_unpack_transform_1", "type": "buffer", "size": 16 }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "dequantize_0",
      "sequence": 6,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "dequantization_transform",
        "params": {
          "channel_params": [[1.0, -128]],
          "input_data_type": "int8",
          "input_shapes": [[1, 4, 4, 1]],
          "output_shapes": [[1, 4, 4, 1]]
        }
      },
      "input_nodes": [
        { "name": "MLA_0_ofm_unpack_transform_0", "size": 16 }
      ],
      "output_nodes": [
        { "name": "dequantize_0/output_l", "type": "buffer", "size": 64 }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "dequantize_1",
      "sequence": 7,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "dequantization_transform",
        "params": {
          "channel_params": [[1.0, -128]],
          "input_data_type": "int8",
          "input_shapes": [[1, 2, 8, 1]],
          "output_shapes": [[1, 2, 8, 1]]
        }
      },
      "input_nodes": [
        { "name": "MLA_0_ofm_unpack_transform_1", "size": 16 }
      ],
      "output_nodes": [
        { "name": "dequantize_1/output_uv", "type": "buffer", "size": 64 }
      ],
      "type": "sgpProcess"
    },
    {
      "name": "PassThrough",
      "sequence": 8,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "pass_through",
        "params": {}
      },
      "input_nodes": [
        { "name": "dequantize_0/output_l", "size": 64 },
        { "name": "dequantize_1/output_uv", "size": 64 }
      ],
      "output_nodes": [
        { "name": "pass_through_out_0", "type": "buffer", "size": 64 },
        { "name": "pass_through_out_1", "type": "buffer", "size": 64 }
      ],
      "type": "sgpProcess"
    }
  ]
})json"},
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
        "input": "decoder"
      }
    ]
  }]
})json"},
                                                        {"etc/0_process_mla.json",
                                                         R"json({
  "node_name": "MLA_0",
  "input_buffers": [{"name": "MLA_0_ifm_pack_transform"}],
  "data_type": ["INT8"],
  "output_width": [24],
  "output_height": [1],
  "output_depth": [1]
})json"},
                                                    });
}

void check_atomic_sample_attributes(const Model& model,
                                    const pipeline_internal::InputRouteProcessorPtr& route) {
  Sample input;
  input.kind = SampleKind::TensorSet;
  for (const auto& spec : model.input_specs()) {
    auto tensor = Tensor::from_vector(std::vector<float>(16), spec.shape, TensorMemory::CPU);
    tensor.layout = TensorLayout::HWC;
    input.tensors.push_back(std::move(tensor));
  }
  input.attributes[std::string("bad\0key", 7)] = "value";

  auto core = runtime::RunCore::create_graph_compat();
  core->graph_execution_.reset();
  core->pipeline.supports_push = true;
  core->pipeline.input_route_processor = route;
  require_neat_error([&] { route->seed_samples(input, "Model::build"); },
                     error_codes::kSampleAttributes);
  for (const bool block : {true, false}) {
    require_neat_error([&] { core->push_samples(input, block); }, error_codes::kSampleAttributes,
                       R"(sample attribute key "bad\u0000key" contains a NUL byte)");
  }
  require(core->pipeline.in_queue.empty(), "invalid TensorSet must not enter the input queue");
  input.attributes = {{"valid-key", "value"}};
  require(core->push_samples(input, true) && core->pipeline.in_queue.size() == 1,
          "corrected TensorSet must enter the input queue");
  core->close();
}

Sample batch_of(Sample item) {
  Sample batch;
  batch.push_back(std::move(item));
  return batch;
}

Tensor make_filled_tensor(const std::vector<int64_t>& shape, std::uint8_t fill) {
  int64_t elements = 1;
  for (const auto dim : shape)
    elements *= dim;
  auto tensor = Tensor::from_vector(std::vector<float>(static_cast<std::size_t>(elements)), shape,
                                    TensorMemory::CPU);
  tensor.layout = TensorLayout::HWC;
  Mapping map = tensor.storage->map(MapMode::Write);
  require(map.data != nullptr, "input tensor storage map failed");
  std::memset(map.data, fill, static_cast<std::size_t>(elements) * sizeof(float));
  return tensor;
}

std::pair<std::string, std::string> neat_error_of(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const NeatError& error) {
    return {error.report().error_code, error.what()};
  }
  throw std::runtime_error("expected NeatError but no exception was thrown");
}

// Seed (build), process (Run::run) and push all admit the same inputs; a refused input
// leaves the queue empty.
struct RouteEntryPoints {
  pipeline_internal::InputRouteProcessorPtr route;
  decltype(runtime::RunCore::create_graph_compat()) core;

  explicit RouteEntryPoints(pipeline_internal::InputRouteProcessorPtr r)
      : route(std::move(r)), core(runtime::RunCore::create_graph_compat()) {
    core->graph_execution_.reset();
    core->pipeline.supports_push = true;
    core->pipeline.input_route_processor = route;
  }
  ~RouteEntryPoints() {
    core->close();
  }

  void refused(const Sample& input, const std::string& code, const std::string& what) const {
    require_neat_error([&] { route->seed_samples(input, "Model::build"); }, code, what);
    require_neat_error([&] { route->process_samples(input, "Run::run"); }, code, what);
    for (const bool block : {true, false})
      require_neat_error([&] { core->push_samples(input, block); }, code, what);
    require(core->pipeline.in_queue.empty(), "a refused input must not enter the input queue");
  }
};

// A batch of one Bundle with one field per model input is the same input as the fields passed
// as separate items, at build and at run (#1907).
void check_bundle_item_matches_items(Model& model,
                                     const pipeline_internal::InputRouteProcessorPtr& route,
                                     const std::vector<std::string>& names) {
  const auto specs = model.input_specs();
  require(specs.size() == 2U && names.size() == 2U,
          "Bundle item test requires the two-input route");
  const std::uint8_t fills[] = {0x11, 0x22};
  const Sample a = make_tensor_sample(names[0], make_filled_tensor(specs[0].shape, fills[0]));
  const Sample c = make_tensor_sample(names[1], make_filled_tensor(specs[1].shape, fills[1]));
  Sample items;
  items.push_back(a);
  items.push_back(c);
  const Sample bundled = batch_of(make_bundle_sample({a, c}));
  const RouteEntryPoints entry(route);

  // Build and run map the Bundle's fields exactly as the separate items.
  const Sample expected = route->seed_samples(items, "Model::build");
  for (const auto& [form, out] :
       {std::pair{"seed", route->seed_samples(bundled, "Model::build")},
        std::pair{"process", route->process_samples(bundled, "Run::run")}}) {
    const auto got = tensors_from_sample(out);
    const auto want = tensors_from_sample(expected);
    require(got.size() == 2U && want.size() == 2U,
            std::string(form) + ": Bundle item must give one tensor per input");
    for (std::size_t i = 0; i < 2U; ++i) {
      const auto got_bytes = got[i].copy_dense_bytes_tight();
      const auto want_bytes = want[i].copy_dense_bytes_tight();
      require(!got_bytes.empty() && !want_bytes.empty(),
              std::string(form) + ": Bundle field " + std::to_string(i) + " has no bytes");
      require(got[i].shape == want[i].shape && got_bytes.front() == fills[i] &&
                  want_bytes.front() == fills[i] &&
                  got[i].route.logical_index == want[i].route.logical_index &&
                  got[i].route.route_slot == want[i].route.route_slot &&
                  got[i].route.name == want[i].route.name &&
                  got[i].route.segment_name == want[i].route.segment_name &&
                  got[i].route.backend_name == want[i].route.backend_name,
              std::string(form) + ": Bundle field " + std::to_string(i) +
                  " must map as the same separate item");
    }
  }

  // The Bundle's own attributes are checked, as for an atomic TensorSet item.
  Sample bad_attr = bundled;
  bad_attr.fields.front().attributes[std::string("bad\0key", 7)] = "value";
  entry.refused(bad_attr, error_codes::kSampleAttributes, "contains a NUL byte");

  // Only one Bundle level is the input list; a field holding the whole list is refused. Every
  // entry point already refused the nested Bundle; Graph::run used to admit the wrapped
  // TensorSet and now refuses it as the other entry points do.
  runtime::FragmentBoundaryHints hints;
  Graph g = internal::ModelAccess::build_graph_fragment(
      model, {.include_input = true, .include_output = true}, &hints);
  const Sample nested = batch_of(make_bundle_sample({make_bundle_sample({a, c})}));
  entry.refused(nested, error_codes::kInputShape, ", got 1");
  require_neat_error([&] { (void)g.run(nested); }, error_codes::kInputShape, ", got 1");
  Sample atomic;
  atomic.kind = SampleKind::TensorSet;
  atomic.tensors = {a.tensors.front(), c.tensors.front()};
  const Sample wrapped_atomic = batch_of(make_bundle_sample({atomic}));
  entry.refused(wrapped_atomic, error_codes::kInputShape, ", got 1");
  require_neat_error([&] { (void)g.run(wrapped_atomic); }, error_codes::kInputShape, ", got 1");

  // A field or item holding two tensors is refused, not sent as its first tensor.
  Sample pair;
  pair.kind = SampleKind::TensorSet;
  pair.tensors = {a.tensors.front(), make_filled_tensor(specs[0].shape, 0x33)};
  Sample pair_items;
  pair_items.push_back(pair);
  pair_items.push_back(c);
  const std::string two =
      "input '" + names[0] + "': ingress requires one tensor per logical input, got 2 tensors";
  for (const Sample& input : {batch_of(make_bundle_sample({pair, c})), pair_items}) {
    entry.refused(input, error_codes::kInputShape, two);
    require_neat_error([&] { (void)g.run(input); }, error_codes::kInputShape, two);
    require_neat_error([&] { (void)model.build(input); }, error_codes::kInputShape, two);
  }

  // A Bundle with the wrong field count is refused with its field count.
  const Sample three = batch_of(make_bundle_sample({a, c, a}));
  const Sample one = batch_of(make_bundle_sample({a}));
  for (const auto& [input, what] : {std::pair{&three, ", got 3"}, std::pair{&one, ", got 1"}}) {
    require_neat_error([&] { route->seed_samples(*input, "Model::build"); },
                       error_codes::kInputShape, what);
    require_neat_error([&] { route->process_samples(*input, "Run::run"); },
                       error_codes::kInputShape, what);
  }

  // A bad field is refused by Model::build and Graph::run exactly as the same item.
  // A smaller width fits the input capacity, so only the model's logical shape refuses it.
  auto bad_shape = specs[1].shape;
  require(bad_shape.size() == 4U, "two-input fixture input must be four-dimensional");
  bad_shape[2] /= 2;
  const Sample c_bad = make_tensor_sample(names[1], make_filled_tensor(bad_shape, fills[1]));
  Sample items_bad;
  items_bad.push_back(a);
  items_bad.push_back(c_bad);
  const Sample bundled_bad = batch_of(make_bundle_sample({a, c_bad}));
  for (const auto& [label, call] :
       {std::pair<const char*, std::function<void(const Sample&)>>{
            "Model::build", [&](const Sample& input) { (void)model.build(input); }},
        std::pair<const char*, std::function<void(const Sample&)>>{
            "Graph::run", [&](const Sample& input) { (void)g.run(input); }}}) {
    const auto want = neat_error_of([&] { call(items_bad); });
    const auto got = neat_error_of([&] { call(bundled_bad); });
    require(want.first == error_codes::kInputShape &&
                want.second.find("input '" + names[1] + "': ingress[1]") != std::string::npos,
            std::string(label) + ": the second item must be refused by its shape: " + want.second);
    require(got == want, std::string(label) + ": Bundle field refused differently: " + got.second +
                             " vs " + want.second);
  }

  // Graph::run seeds from the caller's batch, so the Bundle's attributes are checked
  // before its fields.
  Sample bad_attr_bad = bundled_bad;
  bad_attr_bad.fields.front().attributes[std::string("bad\0key", 7)] = "value";
  require_neat_error([&] { (void)g.run(bad_attr_bad); }, error_codes::kSampleAttributes);
  require_neat_error([&] { (void)model.build(bad_attr_bad); }, error_codes::kSampleAttributes);
}

sima_test::ModelArchiveFixture make_single_mla_input_fixture() {
  auto fixture = sima_test::make_model_archive_fixture("model_single_mla_input",
                                                       {{"etc/single_mla_input_mpk.json",
                                                         R"json({
  "name": "single_mla_input", "model_path": "single_mla_input.onnx", "model_sdk_version": "2.1.0",
  "sequence": 1,
  "input_nodes": [
    {"name": "x", "type": "buffer", "size": 32, "dtype": "bfloat16", "shape": [1, 2, 2, 4]}
  ],
  "plugins": [{
    "name": "MLA_0", "sequence": 1, "processor": "MLA", "type": "sgpProcess",
    "config_params": {
      "desired_batch_size": 1, "actual_batch_size": 1, "number_of_quads_to_user": 1,
      "input_types": [{"scalar": "bfloat16", "shape": [1, 2, 2, 4]}],
      "output_types": [{"scalar": "bfloat16", "shape": [1, 2, 2, 4]}]
    },
    "input_nodes": [
      {"name": "x", "type": "buffer", "size": 32, "dtype": "bfloat16", "shape": [1, 2, 2, 4]}
    ],
    "output_nodes": [
      {"name": "MLA_0/y", "type": "buffer", "size": 32, "dtype": "bfloat16",
       "shape": [1, 2, 2, 4], "layout": "normal"}
    ],
    "resources": {"executable": "model.elf"}
  }]
})json"},
                                                        {"etc/pipeline_sequence.json",
                                                         R"json({
  "pipelines": [{"sequence": [{
    "sequence_id": 1, "name": "MLA_0", "pluginId": "processmla",
    "configPath": "0_process_mla.json", "processor": "MLA", "kernel": "infer", "input": "x"
  }]}]
})json"},
                                                        {"etc/0_process_mla.json",
                                                         R"json({
  "node_name": "MLA_0", "input_buffers": [{"name": "x"}],
  "input_format": ["EV81_BFLOAT16"], "data_type": ["EV81_BFLOAT16"],
  "input_width": [2], "input_height": [2], "input_depth": [4],
  "output_width": [2], "output_height": [2], "output_depth": [4]
})json"}});
  sima_test::write_topology_elf(std::filesystem::path(fixture.root_dir) / "share/model.elf",
                                "data.ifm.b0", 32U, "data.ofm.b0", 32U);
  const std::string archive = "tar -czf " + sima_test::model_archive_shell_quote(fixture.tar_path) +
                              " -C " + sima_test::model_archive_shell_quote(fixture.root_dir) +
                              " .";
  require(std::system(archive.c_str()) == 0, "failed to archive single MLA input fixture");
  return fixture;
}

Sample make_bf16_sample(const std::string& name, const std::vector<int64_t>& shape) {
  int64_t elements = 1;
  for (const auto dim : shape)
    elements *= dim;
  auto tensor =
      Tensor::from_vector(std::vector<std::uint16_t>(static_cast<std::size_t>(elements), 0x3f80U),
                          shape, TensorMemory::CPU);
  tensor.dtype = TensorDType::BFloat16;
  tensor.layout = TensorLayout::HWC;
  return make_tensor_sample(name, std::move(tensor));
}

// On a single-input direct route a one-field Bundle is that field, exactly as for several
// inputs: same checks, the field's own identity, and a wrong field count is refused.
void check_single_input_bundle_item() {
  const auto fixture = make_single_mla_input_fixture();
  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  Model model(fixture.tar_path, options);
  runtime::FragmentBoundaryHints hints;
  (void)internal::ModelAccess::build_graph_fragment(
      model, {.include_input = true, .include_output = true}, &hints);
  require(hints.input_route_processor && !hints.bundled_fan_in,
          "single-input test requires the direct MLA route");
  const auto& route = hints.input_route_processor;
  const auto specs = model.input_specs();
  require(specs.size() == 1U, "single-input fixture must declare exactly one input");
  const auto& spec = specs.front();

  Sample field = make_bf16_sample("x", spec.shape);
  field.frame_id = 9;
  field.pts_ns = 900;
  field.stream_id = "field";
  Sample outer = make_bundle_sample({field});
  outer.frame_id = 7;
  outer.pts_ns = 700;
  outer.stream_id = "outer";
  const Sample bundled = batch_of(outer);

  // The field's frame id, timestamp and stream id reach the model.
  const Sample expected = route->seed_samples(field, "Model::build");
  require(expected.frame_id == 9 && expected.pts_ns == 900 && expected.stream_id == "field",
          "the separate item must keep its identity");
  RouteEntryPoints entry(route);
  require(entry.core->push_samples(bundled, true) && entry.core->pipeline.in_queue.size() == 1U,
          "a valid one-field Bundle must enter the input queue");
  const Sample seeded = route->seed_samples(bundled, "Model::build");
  const Sample processed = route->process_samples(bundled, "Run::run");
  for (const Sample* out : std::initializer_list<const Sample*>{
           &seeded, &processed, &entry.core->pipeline.in_queue.front().msg}) {
    require(out->frame_id == expected.frame_id && out->pts_ns == expected.pts_ns &&
                out->stream_id == expected.stream_id,
            "a one-field Bundle must send its field's identity, not the Bundle's");
  }
  entry.core->pipeline.in_queue.clear();

  // The field's shape is checked as the same separate item. A batch of two matches the
  // input's width, height and depth but not its logical shape.
  const Sample field_bad = make_bf16_sample("x", {2, 2, 2, 4});
  const std::string shape_error =
      "ingress[0] does not match canonical logical_shape [1,2,2,4], got [2,2,2,4]";
  require_neat_error([&] { route->seed_samples(field_bad, "Model::build"); },
                     error_codes::kInputShape, shape_error);
  entry.refused(batch_of(make_bundle_sample({field_bad})), error_codes::kInputShape, shape_error);

  // A single-input route takes one field, not the first of two.
  entry.refused(batch_of(make_bundle_sample({field, field})), error_codes::kInputShape, ", got 2");

  // A field or item holding two tensors is refused, not sent as its first tensor.
  Sample pair = field;
  pair.tensors.push_back(field.tensors.front());
  for (const Sample& input : {batch_of(make_bundle_sample({pair})), batch_of(pair)})
    entry.refused(input, error_codes::kInputShape,
                  "input 'x': ingress requires one tensor per logical input, got 2 tensors");

  // The Bundle's own attributes are checked.
  Sample bad_attr = bundled;
  bad_attr.fields.front().attributes[std::string("bad\0key", 7)] = "value";
  entry.refused(bad_attr, error_codes::kSampleAttributes, "contains a NUL byte");
}

void check_multi_ingress_wire_projection() {
  for (const bool reverse_public_order : {false, true}) {
    const auto fixture = make_evo_style_multi_ingress_fixture(
        reverse_public_order ? "model_wire_reversed_inputs" : "model_wire_ordered_inputs");
    const auto manifest_path =
        std::filesystem::path(fixture.root_dir) / "etc/evo_style_multi_ingress_mpk.json";
    if (reverse_public_order) {
      auto manifest = nlohmann::json::parse(std::ifstream(manifest_path));
      std::swap(manifest["input_nodes"][0], manifest["input_nodes"][1]);
      sima_test::write_text_file(manifest_path, manifest.dump());
    }
    sima_test::write_topology_elf(std::filesystem::path(fixture.root_dir) / "share/stage0.elf",
                                  "data.ifm.b0", 32U, "data.ofm.b0", 32U);
    const std::string archive = "tar -czf " +
                                sima_test::model_archive_shell_quote(fixture.tar_path) + " -C " +
                                sima_test::model_archive_shell_quote(fixture.root_dir) + " .";
    require(std::system(archive.c_str()) == 0, "failed to archive multi-ingress wire fixture");
    Model::Options options;
    options.preprocess.kind = InputKind::Tensor;
    Model model(fixture.tar_path, options);
    const std::vector<int64_t> wire_shape{reverse_public_order ? 2 : 4,
                                          reverse_public_order ? 8 : 4, 1};
    const auto authored = model.input_specs().front().shape;
    require(authored == std::vector<int64_t>({1, wire_shape[0], wire_shape[1], wire_shape[2]}),
            "wire projection must not alter authored input_specs or public input order");
    runtime::FragmentBoundaryHints hints;
    auto fragment = internal::ModelAccess::build_graph_fragment(
        model, {.include_input = true, .include_output = true}, &hints);
    require(hints.bundled_fan_in && hints.input_route_processor,
            "multi-input wire test requires the real bundled Model route");
    check_atomic_sample_attributes(model, hints.input_route_processor);
    std::vector<std::string> input_names;
    const auto manifest = nlohmann::json::parse(std::ifstream(manifest_path));
    for (const auto& node : manifest["input_nodes"])
      input_names.push_back(node["name"].get<std::string>());
    check_bundle_item_matches_items(model, hints.input_route_processor, input_names);
    const auto nodes = internal::ModelAccess::build_public_preprocess_nodes(model);
    require(!nodes.empty() &&
                hints.input_route_processor->model_input_shape(nodes.front()) == wire_shape,
            "bundled wire shape must follow public slot zero, not internal execution order");
    const auto plan = runtime::compile_public_graph(fragment, RunOptions{}, std::nullopt);
    require(plan.pipeline_segments.front().stream_options.model_input_shape == wire_shape,
            "unseeded Model graph must retain its bundled wire projection");

    InputOptions input;
    input.payload_type = PayloadType::Tensor;

    Graph custom;
    custom.add(nodes::Input(input));
    custom.custom("identity");
    custom.add(model);
    custom.add(nodes::Output());
    const auto custom_plan = runtime::compile_public_graph(custom, RunOptions{}, std::nullopt);
    require(custom_plan.pipeline_segments.front().stream_options.model_input_shape.empty(),
            "custom stages before a bundled Model must preserve generic input rank");

    Graph left;
    left.add(nodes::Input("image_l", input));
    Graph right;
    right.add(nodes::Input("image_uv", input));
    Graph separate;
    separate.connect(left, model);
    separate.connect(right, model);
    separate.connect(model, nodes::Output());
    const auto separate_plan = runtime::compile_public_graph(separate, RunOptions{}, std::nullopt);
    std::size_t public_sources = 0;
    bool projected = false;
    for (const auto& segment : separate_plan.pipeline_segments) {
      projected |= segment.stream_options.model_input_shape == wire_shape;
      if (segment.boundary.direct_graph_source) {
        ++public_sources;
        require(segment.stream_options.model_input_shape.empty(),
                "separate public inputs must not inherit the joined representative tensor shape");
      }
    }
    require(projected, "connected lazy Model preparation must retain its bundled wire projection");
    require(public_sources == 2U,
            "split input regression must exercise both public source segments");
  }
}

Tensor make_route_tensor(int logical_index, int physical_index, int route_slot, int memory_index,
                         std::size_t bytes, std::uint8_t fill, const std::string& name,
                         const std::string& backend_name, const std::string& segment_name) {
  Tensor tensor;
  tensor.dtype = TensorDType::Float32;
  tensor.layout = TensorLayout::HW;
  tensor.shape = {static_cast<std::int64_t>(bytes / sizeof(float)), 1};
  tensor.strides_bytes = {static_cast<std::int64_t>(sizeof(float)),
                          static_cast<std::int64_t>(sizeof(float))};
  tensor.storage = make_cpu_owned_storage(bytes);
  tensor.byte_offset = 0;
  tensor.route.logical_index = logical_index;
  tensor.route.physical_index = physical_index;
  tensor.route.route_slot = route_slot;
  tensor.route.memory_index = memory_index;
  tensor.route.name = name;
  tensor.route.backend_name = backend_name;
  tensor.route.segment_name = segment_name;

  Mapping map = tensor.storage->map(MapMode::Write);
  require(map.data != nullptr && map.size_bytes >= bytes, "route tensor storage map failed");
  std::memset(map.data, fill, bytes);
  return tensor;
}

void check_synthetic_image_inputs() {
  // This exercises the production seed builder directly for every planar and packed
  // public Model preprocessing format, including NV16.
  for (const auto* format : {"NV12", "NV16", "I420", "RGB", "BGR", "GRAY8"}) {
    InputOptions options;
    options.payload_type = PayloadType::Image;
    options.format = format;
    options.width = 8;
    options.height = 6;
    const auto tensor = internal::ModelAccess::make_dummy_input(options);
    const bool nv16 = std::string(format) == "NV16";
    const bool nv12 = std::string(format) == "NV12";
    const bool i420 = std::string(format) == "I420";
    const bool planar = nv16 || nv12 || i420;
    const bool gray = std::string(format) == "GRAY8";
    const std::size_t bytes = nv16 ? 96U : (nv12 || i420) ? 72U : gray ? 48U : 144U;
    require(tensor.storage && tensor.storage->size_bytes == bytes,
            std::string(format) + " synthetic input byte count");
    require(tensor.device.type == DeviceType::CPU && tensor.read_only &&
                tensor.dtype == TensorDType::UInt8,
            "synthetic image ownership/type changed");
    require(tensor.shape ==
                (planar || gray ? std::vector<int64_t>{6, 8} : std::vector<int64_t>{6, 8, 3}),
            std::string(format) + " synthetic image shape");
    std::string error;
    require(tensor.validate(&error), std::string(format) + " synthetic input: " + error);
    if (nv12 || nv16) {
      require(tensor.planes.size() == 2 && tensor.planes[0].role == PlaneRole::Y &&
                  tensor.planes[1].role == PlaneRole::UV &&
                  tensor.planes[0].shape == std::vector<int64_t>{6, 8} &&
                  tensor.planes[1].shape == std::vector<int64_t>{nv16 ? 6 : 3, 8} &&
                  tensor.planes[0].strides_bytes == std::vector<int64_t>{8, 1} &&
                  tensor.planes[1].strides_bytes == std::vector<int64_t>{8, 1} &&
                  tensor.planes[0].byte_offset == 0 && tensor.planes[1].byte_offset == 48,
              std::string(format) + " synthetic Y/UV geometry");
    }
  }
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = FormatTag::NV16;
  options.max_width = 8;
  options.max_height = 5;
  const auto odd_height = internal::ModelAccess::make_dummy_input(options);
  std::string error;
  require(odd_height.validate(&error), "odd-height NV16 synthetic input: " + error);
  require(odd_height.storage->size_bytes == 80 &&
              odd_height.axis_semantics ==
                  std::vector<TensorAxisSemantic>{TensorAxisSemantic::H, TensorAxisSemantic::W} &&
              odd_height.semantic.image &&
              odd_height.semantic.image->format == ImageSpec::PixelFormat::NV16,
          "NV16 synthetic semantics or fallback capacity changed");
  const auto spec = describe_tensor_spec_or_throw(odd_height, options, "NV16 synthetic input");
  require(spec.format == "NV16" && spec.width == 8 && spec.height == 5 && spec.planes.size() == 2 &&
              spec.planes[0].height == 5 && spec.planes[1].height == 5 &&
              spec.planes[1].offset_bytes == 40,
          "NV16 synthetic ingress description lost full-height UV");
  options.max_width = 7;
  const auto odd_width = internal::ModelAccess::make_dummy_input(options);
  require(!odd_width.validate(&error), "odd-width NV16 synthetic input must remain invalid");

  options.payload_type = PayloadType::Tensor;
  options.format = FormatTag::FP32;
  options.max_width = 8;
  options.max_depth = 3;
  const auto dense = internal::ModelAccess::make_dummy_input(options);
  require(dense.dtype == TensorDType::Float32 && dense.planes.empty() &&
              dense.shape == std::vector<int64_t>{5, 8, 3} &&
              dense.storage->size_bytes == 5U * 8U * 3U * sizeof(float),
          "tensor-mode synthetic input changed");
}

void check_synthetic_tensor_contract_shapes() {
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.format = FormatTag::FP32;
  options.width = 192;
  options.height = 1;
  options.depth = 144;
  internal::IngressTensorContract contract;
  contract.valid = true;
  contract.ingress_index = 0;
  contract.media_type = "application/vnd.simaai.tensor";
  contract.height = 1;
  contract.width = 192;
  contract.depth = 144;
  for (const auto& shape :
       {std::vector<int64_t>{2, 1, 1, 192, 144}, {2, 1, 192, 144}, {1, 1, 192, 144}}) {
    contract.rank = static_cast<int>(shape.size());
    contract.logical_shape = shape;
    const auto tensor = internal::ModelAccess::make_dummy_input(options, &contract);
    std::string error;
    require(tensor.validate(&error), "synthetic tensor input: " + error);
    require(
        tensor.dtype == TensorDType::Float32 && tensor.planes.empty() && tensor.shape == shape &&
            tensor.storage->size_bytes == std::size_t(shape.front()) * 192U * 144U * sizeof(float),
        "synthetic tensor must retain every canonical axis and its full storage");
    require(tensor.layout == (shape.size() == 4U ? TensorLayout::HWC : TensorLayout::Unknown),
            "synthetic tensor layout must match its canonical rank");
    const auto geometry =
        describe_tensor_geometry_or_throw(tensor, options, "synthetic tensor input");
    require(input_geometry_matches_logical_shape(geometry, shape, TensorLayout::Unknown),
            "synthetic tensor must satisfy canonical input geometry");
    if (shape.size() == 4U && shape.front() == 1) {
      auto submitted = tensor;
      submitted.shape.erase(submitted.shape.begin());
      submitted.strides_bytes.erase(submitted.strides_bytes.begin());
      submitted.axis_semantics.clear();
      const auto seed_spec = describe_tensor_spec_or_throw(tensor, options, "seed");
      const auto input_spec = describe_tensor_spec_or_throw(submitted, options, "HWC input");
      require(seed_spec.shape == input_spec.shape && seed_spec.layout == input_spec.layout,
              "unseeded build and batch-one HWC input must have identical runtime specs");
      auto unspecified = tensor;
      unspecified.layout = TensorLayout::Unknown;
      const auto unspecified_spec =
          describe_tensor_spec_or_throw(unspecified, options, "unspecified NHWC input");
      require(unspecified_spec.shape == shape &&
                  unspecified_spec.required_bytes_actual == seed_spec.required_bytes_actual,
              "generic unspecified tensors must retain their full rank and extent");
      require(unspecified.shape == shape && unspecified.storage == tensor.storage,
              "wire normalization must not reshape or copy the caller's tensor");
      unspecified.axis_semantics = {TensorAxisSemantic::N, TensorAxisSemantic::H,
                                    TensorAxisSemantic::W, TensorAxisSemantic::C};
      require(describe_tensor_spec_or_throw(unspecified, options, "explicit batch axis").shape ==
                  shape,
              "an explicit batch axis must remain in the wire contract");
    }
  }
}

} // namespace

RUN_TEST(
    "unit_model_input_spec_contract_test", ([] {
      using namespace simaai::neat;
      check_synthetic_image_inputs();
      check_synthetic_tensor_contract_shapes();
      check_ingress_memory_policy();
      check_tensor_shape_metadata();
      check_model_input_projection();
      check_model_projection_keeps_tensor_views();
      check_multi_ingress_wire_projection();
      check_single_input_bundle_item();

      {
        const std::string tar = require_yolov9_tar();
        Model model(tar);
        const std::vector<TensorSpec> specs = model.input_specs();
        require(specs.size() == 1U, "Model::input_specs should expose one yolov9 input");
        const TensorSpec& spec = specs.front();

        require(spec.rank == 4, "Model::input_specs must retain the authored yolov9 batch axis");
        require(spec.shape == std::vector<int64_t>({1, 640, 640, 3}),
                "Model::input_specs should expose yolov9 Model boundary tensor ingress shape");
        require(!spec.dtypes.empty() && spec.dtypes[0] == TensorDType::Float32,
                "Model::input_specs should expose yolov9 Model boundary ingress dtype");
        require(!spec.image_format.has_value(),
                "Tensor ingress Model::input_specs should not expose image_format");
      }

      {
        Model::Options options;
        options.preprocess.kind = InputKind::Image;
        Model model(require_yolov9_tar(), options);
        const auto specs = model.input_specs();
        require(specs.size() == 1U && specs[0].rank == 3 &&
                    specs[0].shape == std::vector<int64_t>({-1, -1, 3}) &&
                    specs[0].image_format.has_value(),
                "image preprocessing must retain its dynamic HWC input contract");
      }

      {
        Model model(sima_test::resolve_yolov8_variant_fixture("yolov8n_A_W_BF16_mpk").tar_path);
        const std::vector<TensorSpec> specs = model.input_specs();
        require(!specs.empty(), "BF16 model input_specs should not be empty");
        const TensorSpec& spec = specs.front();
        require(!spec.dtypes.empty() && spec.dtypes[0] == TensorDType::Float32,
                "BF16 cast ingress must expose Float32 Model boundary input_specs");
      }

      {
        const auto legacy = sima_test::make_model_archive_fixture(
            "model_input_spec_legacy_missing_mpk", {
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
          (void)legacy_model.input_specs();
        } catch (const std::exception& e) {
          threw = true;
          require_contains(std::string(e.what()), "strict MPK contract required",
                           "legacy missing-mpk fixture should fail with strict contract error");
        }
        require(threw, "legacy missing-mpk fixture must fail under strict contract");
      }

      {
        const auto fixture = make_evo_style_multi_ingress_fixture("model_input_spec_multi_ingress");
        Model model(fixture.tar_path);

        const auto specs = model.input_specs();
        require(specs.size() == 2U,
                "Model::input_specs should expose both ordered ingress tensors");
        require(specs[0].shape == std::vector<int64_t>({1, 4, 4, 1}),
                "first ingress spec should expose image_l geometry");
        require(specs[1].shape == std::vector<int64_t>({1, 2, 8, 1}),
                "second ingress spec should expose image_uv geometry");
        require(!specs[0].dtypes.empty() && specs[0].dtypes[0] == TensorDType::Float32,
                "multi-ingress input_specs should preserve ingress dtype");

        const auto appsrc_opts = model.input_appsrc_options_list(true);
        require(appsrc_opts.size() == 2U,
                "Model::input_appsrc_options_list should expose one option per ingress");
        require(appsrc_opts[0].buffer_name == "image_l",
                "first multi-ingress appsrc option should preserve ingress tensor name");
        require(appsrc_opts[1].buffer_name == "image_uv",
                "second multi-ingress appsrc option should preserve ingress tensor name");

        bool singular_opt_threw = false;
        try {
          (void)model.input_appsrc_options(true);
        } catch (const std::exception& e) {
          singular_opt_threw = true;
          require_contains(
              std::string(e.what()), "plural ingress API",
              "singular input_appsrc_options should fail clearly for multi-ingress models");
        }
        require(singular_opt_threw,
                "singular input_appsrc_options must reject multi-ingress models");

        Tensor image_l;
        image_l.dtype = TensorDType::Float32;
        image_l.layout = TensorLayout::HWC;
        image_l.shape = {4, 4, 1};
        image_l.strides_bytes = {16, 4, 4};
        image_l.storage = make_cpu_owned_storage(64);

        bool bad_count_threw = false;
        try {
          (void)model.build(TensorList{image_l});
        } catch (const std::exception& e) {
          bad_count_threw = true;
          require_contains(std::string(e.what()), "expected exactly 2 ingress tensor inputs",
                           "multi-ingress build should enforce exact tensor input count");
        }
        require(bad_count_threw, "multi-ingress build must reject wrong tensor input count");
      }

      {
        Tensor global_branch_tensor =
            make_route_tensor(1, 4, 1, 9, 64U, 0x5A, "image_uv", "cast_1", "cast_1");
        const auto original_storage = global_branch_tensor.storage;
        const auto original_shape = global_branch_tensor.shape;
        const auto original_strides = global_branch_tensor.strides_bytes;

        const Tensor localized = internal::remap_tensor_to_consumer_identity(
            std::move(global_branch_tensor), internal::IngressConsumerTensorIdentity{
                                                 .logical_index = 0,
                                                 .physical_index = 0,
                                                 .route_slot = 0,
                                             });

        require(localized.storage == original_storage,
                "branch-local remap must preserve storage ownership");
        require(localized.shape == original_shape, "branch-local remap must preserve tensor shape");
        require(localized.strides_bytes == original_strides,
                "branch-local remap must preserve tensor strides");
        require(localized.route.logical_index == 0,
                "branch-local remap must relabel logical index to consumer-local zero");
        require(localized.route.physical_index == 0,
                "branch-local remap must relabel physical index to consumer-local zero");
        require(localized.route.route_slot == 0,
                "branch-local remap must relabel route slot to consumer-local zero");
        require(localized.route.memory_index == 9,
                "branch-local remap must preserve storage memory index");
        require(localized.route.name == "image_uv",
                "branch-local remap must not rewrite logical tensor name");
        require(localized.route.backend_name == "cast_1",
                "branch-local remap must not rewrite backend tensor name");
        require(localized.route.segment_name == "cast_1",
                "branch-local remap must not rewrite segment name");
      }

      {
        Tensor first = make_route_tensor(0, 0, 0, 0, 64U, 0x11, "image_l", "cast_0", "cast_0");
        Tensor second = make_route_tensor(1, 0, 1, 0, 32U, 0x22, "image_uv", "cast_1", "cast_1");
        const std::size_t first_bytes = first.dense_bytes_tight();
        const std::size_t second_bytes = second.dense_bytes_tight();
        const std::vector<internal::IngressConsumerTensorIdentity> consumer_identities = {
            {.logical_index = 0, .physical_index = 0, .route_slot = 0, .memory_index = 0},
            {.logical_index = 1, .physical_index = 1, .route_slot = 1, .memory_index = 0},
        };

        const TensorList joined = internal::materialize_joined_ingress_tensors(
            TensorList{first, second}, consumer_identities, "MLA_0",
            "unit_model_input_spec_contract_test");

        require(joined.size() == 2U, "joined-ingress materialization must preserve tensor count");
        require(joined[0].storage != nullptr && joined[0].storage == joined[1].storage,
                "joined-ingress materialization must compact tensors into one shared storage");
        require(joined[0].byte_offset == 0, "first joined tensor must start at byte offset zero");
        require(joined[1].byte_offset == static_cast<std::int64_t>(first_bytes),
                "second joined tensor must follow the first tensor payload");
        require(joined[0].route.logical_index == 0 && joined[0].route.physical_index == 0 &&
                    joined[0].route.route_slot == 0 && joined[0].route.memory_index == 0,
                "first joined tensor must preserve consumer-visible input identity");
        require(joined[1].route.logical_index == 1 && joined[1].route.physical_index == 1 &&
                    joined[1].route.route_slot == 1 && joined[1].route.memory_index == 0,
                "second joined tensor must preserve distinct consumer-visible input identity");
        require(joined[0].route.segment_name == "MLA_0" && joined[1].route.segment_name == "MLA_0",
                "joined-ingress materialization must stamp the shared join segment");
        require(joined[0].route.backend_name == "cast_0" &&
                    joined[1].route.backend_name == "cast_1",
                "joined-ingress materialization must preserve backend names");

        Mapping map = joined[0].storage->map(MapMode::Read);
        require(map.data != nullptr &&
                    map.size_bytes >= static_cast<std::size_t>(first_bytes + second_bytes),
                "joined-ingress shared storage map failed");
        const auto* bytes = static_cast<const std::uint8_t*>(map.data);
        require(bytes[0] == 0x11,
                "joined-ingress materialization must copy the first tensor payload");
        require(bytes[first_bytes] == 0x22,
                "joined-ingress materialization must copy the second tensor payload");
      }

      {
        Tensor first = make_route_tensor(0, 0, 0, 0, 64U, 0x33, "image_l", "cast_0", "cast_0");
        Tensor second = make_route_tensor(0, 0, 0, 0, 32U, 0x44, "image_uv", "cast_1", "cast_1");
        const std::size_t first_bytes = first.dense_bytes_tight();
        const std::vector<internal::IngressConsumerTensorIdentity> consumer_identities = {
            {.logical_index = 0, .physical_index = 0, .route_slot = 0, .memory_index = 0},
            {.logical_index = 1, .physical_index = 0, .route_slot = 1, .memory_index = 0},
        };

        const TensorList joined = internal::materialize_joined_ingress_tensors(
            TensorList{first, second}, consumer_identities, "MLA_0_ifm_pack_transform",
            "unit_model_input_spec_contract_test");

        require(joined.size() == 2U, "joined-ingress materialization must preserve tensor count "
                                     "for shared-physical contracts");
        require(joined[0].storage != nullptr && joined[0].storage == joined[1].storage,
                "joined-ingress materialization must still compact shared-physical inputs into one "
                "storage");
        require(joined[0].route.logical_index == 0 && joined[0].route.physical_index == 0 &&
                    joined[0].route.route_slot == 0 && joined[0].route.memory_index == 0,
                "shared-physical joined ingress must preserve the first consumer input identity");
        require(joined[1].route.logical_index == 1 && joined[1].route.physical_index == 0 &&
                    joined[1].route.route_slot == 1 && joined[1].route.memory_index == 0,
                "shared-physical joined ingress must preserve the second consumer input identity");
        require(joined[1].byte_offset == static_cast<std::int64_t>(first_bytes),
                "shared-physical joined ingress must still compact payloads sequentially");
        require(joined[0].route.segment_name == "MLA_0_ifm_pack_transform" &&
                    joined[1].route.segment_name == "MLA_0_ifm_pack_transform",
                "shared-physical joined ingress must stamp the shared consumer segment");
      }
    }));
