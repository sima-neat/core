#include <simaai/scheduler/client/frame_layout.h>
#include "builder/NextCpuPolicy.h"
#include "model/Model.h"
#ifdef SIMA_NEAT_INTERNAL
#include "model/internal/ModelInternal.h"
#endif
#include "model_archive_fixture_utils.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/groups/ModelGroups.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/Quant.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/sima/CompiledProcessCvuContractQuery.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#ifdef SIMA_NEAT_INTERNAL
#include "pipeline/internal/sima/PreprocFrameAdapter.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include <gstsimaaitensorbuffer_meta.h>
#endif
#include "graph/Compiler.h"
#include "graph/nodes/PipelineNode.h"
#include "graph_test_utils.h"
#include "gst/GstInit.h"
#include "gst/SimaPluginStaticManifestAbi.h"
#include "support/cold_contract_gst_init.h"
#include "test_main.h"
#include "test_utils.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gst/gst.h>
#include <unistd.h>

namespace {

std::size_t count_occurrences(const std::string& text, const std::string& needle) {
  std::size_t count = 0;
  for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) {
    ++count;
  }
  return count;
}

void require_not_contains(const std::string& haystack, const std::string& needle,
                          const std::string& msg) {
  if (haystack.find(needle) != std::string::npos) {
    throw std::runtime_error(msg + " (found unexpected: " + needle + ")");
  }
}

void set_model_managed_preproc_max_input_shape(simaai::neat::PreprocOptions* opt,
                                               std::vector<int> shape) {
  if (!opt) {
    return;
  }
#ifdef SIMA_NEAT_INTERNAL
  auto lineage = std::make_shared<simaai::neat::internal::ModelLineageBinding>();
  lineage->preproc_max_input_shape = std::move(shape);
  opt->model_lineage = std::move(lineage);
#else
  (void)shape;
#endif
}

// Redirects stderr to a temporary file until finish() or the end of the scope.
class StderrCapture {
public:
  StderrCapture() {
    stream_ = std::tmpfile();
    require(stream_ != nullptr, "could not open the stderr capture");
    std::fflush(stderr);
    saved_ = dup(STDERR_FILENO);
    require(saved_ >= 0 && dup2(fileno(stream_), STDERR_FILENO) >= 0, "could not capture stderr");
  }
  StderrCapture(const StderrCapture&) = delete;
  StderrCapture& operator=(const StderrCapture&) = delete;
  ~StderrCapture() {
    if (saved_ >= 0) {
      std::fflush(stderr);
      dup2(saved_, STDERR_FILENO);
      close(saved_);
    }
    if (stream_)
      std::fclose(stream_);
  }
  // What has arrived so far; the capture goes on. pread keeps the offset that stderr shares with
  // the file, so later writes still append.
  std::string text() const {
    std::fflush(stderr);
    std::string log;
    char chunk[4096];
    ssize_t count = 0;
    while ((count = pread(fileno(stream_), chunk, sizeof(chunk), off_t(log.size()))) > 0)
      log.append(chunk, std::size_t(count));
    require(count == 0, "could not read the stderr capture");
    return log;
  }
  std::string finish() {
    std::fflush(stderr);
    require(dup2(saved_, STDERR_FILENO) >= 0, "could not restore stderr");
    close(saved_);
    saved_ = -1;
    std::rewind(stream_);
    std::string log;
    char chunk[4096];
    while (const auto count = std::fread(chunk, 1U, sizeof(chunk), stream_))
      log.append(chunk, count);
    return log;
  }

private:
  std::FILE* stream_ = nullptr;
  int saved_ = -1;
};

std::vector<int> model_managed_preproc_max_input_shape(const simaai::neat::PreprocOptions& opt) {
#ifdef SIMA_NEAT_INTERNAL
  if (opt.model_lineage) {
    return opt.model_lineage->preproc_max_input_shape;
  }
#else
  (void)opt;
#endif
  return {};
}

// The MLA input canvas is canvas x canvas x channels (640 x 640 x 3 unless a test needs
// another size); a non-zero canvas_height makes it canvas wide and canvas_height high.
sima_test::ModelArchiveFixture
make_preproc_fixture(const std::string& tag, int canvas = 640,
                     const nlohmann::json& input_range = nlohmann::json::array({0.0, 1.0}),
                     bool mpk_image_preproc = false, int channels = 3,
                     const nlohmann::json& mpk_preproc_params = nullptr, int canvas_height = 0) {
  const auto fixture = sima_test::make_model_archive_fixture(tag,
                                                             {
                                                                 {"etc/test_model_mpk.json",
                                                                  R"json({
  "name": "preproc_contract_model",
  "model_path": "preproc_contract_model.onnx",
  "model_sdk_version": "2.0.0",
  "sequence": 1,
  "input_nodes": [
    {
      "name": "images",
      "type": "buffer",
      "size": 4915200,
      "input_range": [0.0, 1.0],
      "logical_shape": [1, 640, 640, 3],
      "logical_dtype": "FP32"
    }
  ],
  "plugins": [
    {
      "name": "cast_0",
      "sequence": 1,
      "processor": "EV74",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "kernel": "cast_transform",
        "params": {
          "out_dtype": "bfloat16",
          "input_shapes": [[1, 640, 640, 3]],
          "output_shapes": [[1, 640, 640, 3]]
        }
      },
      "input_nodes": [{"name": "images", "size": 4915200}],
      "output_nodes": [{
        "name": "cast_0",
        "type": "buffer",
        "size": 2457600,
        "logical_shape": [1, 640, 640, 3],
        "logical_dtype": "BF16"
      }],
      "type": "sgpProcess",
      "resources": {"executable": "kernel_name_tbd"}
    },
    {
      "name": "mla_0",
      "sequence": 2,
      "processor": "MLA",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "number_of_quads_to_user": 4,
        "input_types": [{"scalar": "bfloat16", "shape": [1, 640, 640, 3]}],
        "output_types": [{"scalar": "bfloat16", "shape": [1, 80, 80, 6]}]
      },
      "input_nodes": [{
        "name": "cast_0",
        "size": 2457600,
        "logical_shape": [1, 640, 640, 3],
        "logical_dtype": "BF16"
      }],
      "output_nodes": [{
        "name": "mla_0",
        "type": "buffer",
        "size": 76800,
        "logical_shape": [1, 80, 80, 6],
        "logical_dtype": "BF16"
      }],
      "type": "sgpProcess",
      "resources": {"executable": "stage0.elf"}
    }
  ]
})json"},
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
  "graph_name": "preproc",
  "input_width": 1280,
  "input_height": 720,
  "input_img_type": "RGB",
  "output_width": 640,
  "output_height": 640,
  "output_img_type": "RGB",
  "normalize": true,
  "channel_mean": [0.0, 0.0, 0.0],
  "channel_stddev": [1.0, 1.0, 1.0],
  "output_dtype": "BF16",
  "tessellate": false
})json"},
                                                                 {"etc/0_process_mla.json",
                                                                  R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "preproc_0"}],
  "data_type": ["EV81_BFLOAT16"],
  "output_width": [80],
  "output_height": [80],
  "output_depth": [6]
})json"},
                                                             },
                                                             false);
  // Another canvas or channel count rescales the 640x640x3 shapes and their FP32/BF16 byte
  // sizes.
  const int height = canvas_height > 0 ? canvas_height : canvas;
  const std::size_t frame_pixels = static_cast<std::size_t>(canvas) * height;
  const bool resized = canvas != 640 || height != 640 || channels != 3;
  for (const char* name : {"etc/test_model_mpk.json", "etc/0_preproc.json"}) {
    if (!resized)
      continue;
    const auto path = std::filesystem::path(fixture.root_dir) / name;
    std::ifstream in(path);
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    in.close();
    const std::string c = std::to_string(channels);
    std::vector<std::pair<std::string, std::string>> sizes;
    if (height == canvas) {
      sizes = {{"640, 3]", std::to_string(canvas) + ", " + c + "]"},
               {"4915200", std::to_string(frame_pixels * 4 * channels)},
               {"2457600", std::to_string(frame_pixels * 2 * channels)},
               {"640", std::to_string(canvas)}};
    } else {
      sizes = {
          {"640, 640, 3]", std::to_string(height) + ", " + std::to_string(canvas) + ", " + c + "]"},
          {"\"output_width\": 640", "\"output_width\": " + std::to_string(canvas)},
          {"\"output_height\": 640", "\"output_height\": " + std::to_string(height)},
          {"4915200", std::to_string(frame_pixels * 4 * channels)},
          {"2457600", std::to_string(frame_pixels * 2 * channels)}};
    }
    for (const auto& [from, to] : sizes)
      for (auto at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size()))
        text.replace(at, from.size(), to);
    std::ofstream(path, std::ios::trunc) << text;
  }
  const auto mpk_path = std::filesystem::path(fixture.root_dir) / "etc/test_model_mpk.json";
  std::ifstream mpk_input(mpk_path);
  auto manifest = nlohmann::json::parse(mpk_input);
  mpk_input.close();
  if (input_range.is_null()) {
    manifest["input_nodes"][0].erase("input_range");
  } else {
    manifest["input_nodes"][0]["input_range"] = input_range;
  }
  if (mpk_image_preproc) {
    // This historical token is only for route-plan inspection. Executable-contract
    // tests keep Cast -> MLA and let Model add its supported image preprocessing.
    manifest["plugins"][0]["config_params"]["kernel"] = "preproc";
    if (mpk_preproc_params.is_object())
      manifest["plugins"][0]["config_params"]["params"].update(mpk_preproc_params);
  }
  std::ofstream(mpk_path, std::ios::trunc) << manifest.dump();
  // Image preprocessing comes from Model::Options; the MPK describes its tensor target.
  // Planning needs the declared MLA topology, not an executable MLA program.
  const auto share = std::filesystem::path(fixture.root_dir) / "share";
  std::filesystem::create_directories(share);
  sima_test::write_topology_elf(share / "stage0.elf", "data.ifm.b0",
                                static_cast<std::uint64_t>(frame_pixels) * 2U * channels,
                                "data.ofm.b0", 76800U);
  const std::string archive = "tar -czf " + sima_test::model_archive_shell_quote(fixture.tar_path) +
                              " -C " + sima_test::model_archive_shell_quote(fixture.root_dir) +
                              " .";
  require(std::system(archive.c_str()) == 0, "failed to archive Preproc topology fixture");
  return fixture;
}

sima_test::ModelArchiveFixture make_infer_only_fixture(const std::string& tag) {
  return sima_test::make_model_archive_fixture(tag,
                                               {
                                                   {"etc/test_model_mpk.json",
                                                    R"json({
  "name": "infer_only_contract_model",
  "model_path": "infer_only_contract_model.onnx",
  "model_sdk_version": "2.0.0",
  "sequence": 1,
  "input_nodes": [
    {
      "name": "images",
      "type": "buffer",
      "size": 9830400,
      "input_range": [0.0, 1.0],
      "logical_shape": [1, 1280, 1280, 3],
      "logical_dtype": "BF16"
    }
  ],
  "plugins": [
    {
      "name": "mla_0",
      "sequence": 1,
      "processor": "MLA",
      "config_params": {
        "desired_batch_size": 1,
        "actual_batch_size": 1,
        "number_of_quads_to_user": 4,
        "input_shapes": [[1, 1280, 1280, 3]],
        "input_data_type": ["BF16"],
        "output_shapes": [[1, 80, 80, 6]],
        "data_type": ["BF16"]
      },
      "input_nodes": [{
        "name": "images",
        "size": 9830400,
        "logical_shape": [1, 1280, 1280, 3],
        "logical_dtype": "BF16"
      }],
      "output_nodes": [{
        "name": "mla_0",
        "type": "buffer",
        "size": 76800,
        "logical_shape": [1, 80, 80, 6],
        "logical_dtype": "BF16"
      }],
      "type": "sgpProcess",
      "resources": {"executable": "stage0.elf"}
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
  "input_buffers": [{"name": "decoder"}],
  "data_type": ["EV81_BFLOAT16"],
  "output_width": [80],
  "output_height": [80],
  "output_depth": [6]
})json"},
                                               },
                                               true);
}

simaai::neat::OutputSpec make_rgb_input_spec(int width, int height) {
  simaai::neat::OutputSpec spec;
  spec.media_type = "video/x-raw";
  spec.format = "BGR";
  spec.width = width;
  spec.height = height;
  spec.depth = 3;
  spec.layout = "HWC";
  spec.dtype = "UInt8";
  spec.memory = "SystemMemory";
  return spec;
}

std::vector<int> shape3(int h, int w, int c) {
  std::vector<int> out;
  out.push_back(h);
  out.push_back(w);
  out.push_back(c);
  return out;
}

simaai::neat::Tensor make_cpu_rgb_tensor(int width, int height) {
  simaai::neat::Tensor t;
  t.dtype = simaai::neat::TensorDType::UInt8;
  t.layout = simaai::neat::TensorLayout::HWC;
  t.shape = {height, width, 3};
  t.device = {simaai::neat::DeviceType::CPU, 0};
  t.storage = simaai::neat::make_cpu_owned_storage(static_cast<std::size_t>(width) * height * 3);
  t.semantic.image = simaai::neat::ImageSpec{simaai::neat::ImageSpec::PixelFormat::RGB, ""};
  return t;
}

simaai::neat::Model::Options image_options_with_capacity(int width, int height) {
  simaai::neat::Model::Options options;
  options.preprocess.kind = simaai::neat::InputKind::Image;
  options.preprocess.input_max_width = width;
  options.preprocess.input_max_height = height;
  options.preprocess.input_max_depth = 3;
  return options;
}

sima_test::ModelArchiveFixture make_wide_fixture(const std::string& tag) {
  return make_preproc_fixture(tag, 640, nlohmann::json::array({0.0, 1.0}), false, 3, nullptr, 480);
}

simaai::neat::Model::Options auto_preset_options(int width, int height) {
  auto options = image_options_with_capacity(width, height);
  options.preprocess.kind = simaai::neat::InputKind::Auto;
  options.preprocess.preset = simaai::neat::NormalizePreset::ImageNet;
  return options;
}

simaai::neat::Graph input_model_output_graph(const simaai::neat::Model& model) {
  simaai::neat::Graph graph;
  graph.add(simaai::neat::nodes::Input());
  graph.add(model);
  graph.add(simaai::neat::nodes::Output());
  return graph;
}

// The non-square fixture is 640 wide and 480 high, so a swapped axis cannot pass.
void check_inferred_resize_targets_model_input() {
  using namespace simaai::neat;
  const auto fixture = make_wide_fixture("image_route_inferred_resize");
  Model model(fixture.tar_path, image_options_with_capacity(700, 577));
  const auto plan = model.resolved_preprocess_plan();
  const auto& resize = plan.effective.resize;
  require(resize.enable == AutoFlag::On, "image route under resize Auto must resolve resize On");
  require(plan.enabled && plan.graph_family != PreprocessGraphFamily::Disabled,
          "image route under resize Auto must not report preprocessing as disabled");
  require(resize.mode == ResizeMode::Letterbox && resize.placement == LetterboxPlacement::Center,
          "inferred resize must be a centered letterbox");
  require(resize.pad_value == 0, "inferred letterbox must pad with 0");
  require(resize.width == 640 && resize.height == 480,
          "inferred resize must target the model input width and height");
  require(!plan.explicit_knobs.resize, "inferred resize must not be reported as explicit");
  require(model.preprocess_requirements().has_preproc_stage,
          "image route with an inferred resize must report a Preproc stage");

  const PreprocOptions stage(model);
  require(stage.pad_value == resize.pad_value, "Preproc stage pad must match the resolved plan");
  require(stage.output_width() == 640 && stage.output_height() == 480,
          "Preproc stage must output the model input size");

  // Under Auto the capacity stays the configured input_max.
  const auto appsrc = model.input_appsrc_options(false);
  require(appsrc.max_width == 700 && appsrc.max_height == 577,
          "resize Auto must keep the configured input capacity");
}

// Any image route fits frames, so Auto declares the same letterbox without an explicit kind.
void check_auto_kind_with_preset_declares_fit() {
  using namespace simaai::neat;
  const auto fixture = make_wide_fixture("image_route_auto_preset");
  Model model(fixture.tar_path, auto_preset_options(700, 577));
  const auto plan = model.resolved_preprocess_plan();
  const auto& resize = plan.effective.resize;
  require(resize.enable == AutoFlag::On, "kind Auto with a preset must resolve resize On");
  require(resize.pad_value == 0, "kind Auto with a preset must declare a pad of 0");
  require(resize.width == 640 && resize.height == 480,
          "kind Auto with a preset must target the model input");
  require(PreprocOptions(model).pad_value == 0, "Preproc stage must pad with 0");
}

// A seeded build sizes the Preproc envelope to the seed, not to the declared capacity.
void check_inferred_fit_keeps_seed_envelope() {
  using namespace simaai::neat;
  const auto fixture = make_wide_fixture("image_route_seed_envelope");
  Model model(fixture.tar_path, image_options_with_capacity(700, 577));
  InputOptions seed;
  seed.payload_type = PayloadType::Image;
  seed.format = FormatTag::RGB;
  seed.width = 320;
  seed.height = 240;
  seed.depth = 3;
  const auto nodes = internal::ModelAccess::build_preprocess_nodes_for_input(model, seed, false);
  std::shared_ptr<Preproc> preproc;
  for (const auto& node : nodes)
    if (!preproc)
      preproc = std::dynamic_pointer_cast<Preproc>(node);
  require(preproc != nullptr, "seeded model route must contain Preproc");
  require(preproc->options().input_width() == 320 && preproc->options().input_height() == 240,
          "an inferred fit keeps the seed-sized envelope, got " +
              std::to_string(preproc->options().input_width()) + "x" +
              std::to_string(preproc->options().input_height()));
}

void check_user_pad_is_kept() {
  using namespace simaai::neat;
  const auto fixture = make_wide_fixture("image_route_user_pad");
  for (const int pad : {50, 0}) {
    auto options = image_options_with_capacity(700, 577);
    options.preprocess.resize.pad_value = pad;
    Model model(fixture.tar_path, options);
    const auto plan = model.resolved_preprocess_plan();
    require(plan.effective.resize.pad_value == pad, "plan must keep the configured pad");
    require(PreprocOptions(model).pad_value == pad, "Preproc stage must use the configured pad");
  }
}

void check_image_route_declares_inferred_resize() {
  check_inferred_resize_targets_model_input();
  check_auto_kind_with_preset_declares_fit();
  check_inferred_fit_keeps_seed_envelope();
  check_user_pad_is_kept();
}

simaai::neat::Model::Options resize_off_options() {
  auto options = image_options_with_capacity(700, 577);
  options.preprocess.resize.enable = simaai::neat::AutoFlag::Off;
  return options;
}

// Resize Off restricts the frame size, not the configured capacity.
void check_resize_off_keeps_capacity(const simaai::neat::Model& model) {
  const auto appsrc = model.input_appsrc_options(false);
  require(appsrc.max_width == 700 && appsrc.max_height == 577,
          "resize Off must keep the configured input capacity, got " +
              std::to_string(appsrc.max_width) + "x" + std::to_string(appsrc.max_height));
}

void check_seeded_build_refuses_other_sizes(simaai::neat::Model& model) {
  using namespace simaai::neat;
  for (const auto& size : {std::pair<int, int>{700, 577}, std::pair<int, int>{320, 240}}) {
    require_neat_error(
        [&] { (void)model.build(TensorList{make_cpu_rgb_tensor(size.first, size.second)}); },
        "misconfig.input_shape", "640x480");
  }
}

// The Model's own Preproc refuses a seed of another size. With a stage between the Input and
// the Model nothing else could: the Input contract then carries no frame size.
void check_graph_seed_under_resize_off(const simaai::neat::Model& model) {
  using namespace simaai::neat;
  sima_test::initialize_cold_contract_gstreamer();
  for (const bool node_before_model : {false, true}) {
    Graph graph;
    graph.add(nodes::Input());
    if (node_before_model)
      graph.add(nodes::Queue());
    graph.add(model);
    graph.add(nodes::Output());
    for (const auto& size : {std::pair<int, int>{700, 577}, std::pair<int, int>{320, 240}}) {
      require_neat_error(
          [&] { (void)graph.build(TensorList{make_cpu_rgb_tensor(size.first, size.second)}); },
          "misconfig.input_shape", "640x480");
    }
  }
}

std::shared_ptr<simaai::neat::Preproc> model_preproc(const simaai::neat::Model& model) {
  using namespace simaai::neat;
  InputOptions seed;
  seed.payload_type = PayloadType::Image;
  seed.format = FormatTag::RGB;
  seed.width = 640;
  seed.height = 480;
  seed.depth = 3;
  for (const auto& node :
       internal::ModelAccess::build_preprocess_nodes_for_input(model, seed, false))
    if (auto preproc = std::dynamic_pointer_cast<Preproc>(node))
      return preproc;
  throw std::runtime_error("model route must contain Preproc");
}

// A camera, RTSP or file source configures the Model's Preproc from its caps; no Input is there
// to check the frame, so the stage itself refuses a size other than the model input.
void check_preproc_boundary_under_resize_off(const simaai::neat::Model& model) {
  using namespace simaai::neat;
  const auto preproc = model_preproc(model);
  InputContract caps;
  caps.media_type = "video/x-raw";
  caps.format = "RGB";
  caps.depth = 3;
  std::string err;
  for (const auto& size : {std::pair<int, int>{1280, 720}, std::pair<int, int>{320, 240}}) {
    caps.width = size.first;
    caps.height = size.second;
    require_neat_error([&] { preproc->apply_input_contract(caps, &err); }, "misconfig.input_shape",
                       "640x480");
  }
  caps.width = 640;
  caps.height = 480;
  preproc->apply_input_contract(caps, &err);
  require(err.empty(), "a model-sized frame must configure the Preproc: " + err);
}

void check_push_under_resize_off(const simaai::neat::Model& model) {
  using namespace simaai::neat;
  const auto graph = input_model_output_graph(model);
  const auto plan = runtime::compile_public_graph(graph, {});
  const auto& stream = plan.pipeline_segments.at(plan.default_input->segment).stream_options;
  const auto push = [&](int width, int height) {
    validate_public_input(make_cpu_rgb_tensor(width, height), InputOptions{}, stream, "Run::push");
  };
  require_neat_error([&] { push(320, 240); }, "misconfig.input_shape", "640x480");
  require_neat_error([&] { push(700, 577); }, "misconfig.input_shape", "640x480");
  push(640, 480);
}

void check_resize_off_on_other_image_routes(const std::string& tar_path) {
  using namespace simaai::neat;
  auto options = auto_preset_options(700, 577);
  options.preprocess.resize.enable = AutoFlag::Off;
  Model auto_off(tar_path, options);
  check_seeded_build_refuses_other_sizes(auto_off);

  options = image_options_with_capacity(700, 577);
  Transform off;
  off.type = TransformType::Resize;
  off.resize.enable = AutoFlag::Off;
  options.preprocess.transforms.push_back(off);
  Model transforms_off(tar_path, options);
  check_seeded_build_refuses_other_sizes(transforms_off);

  // In a disabled preprocess plan resize Auto resolves Off; that is not an explicit Off.
  options = image_options_with_capacity(700, 577);
  options.preprocess.enable = AutoFlag::Off;
  Model disabled(tar_path, options);
  InputContract caps;
  caps.media_type = "video/x-raw";
  caps.format = "RGB";
  caps.width = 320;
  caps.height = 240;
  caps.depth = 3;
  std::string err;
  model_preproc(disabled)->apply_input_contract(caps, &err);
  require(err.empty(), "resize that only resolved Off must not restrict the frame size: " + err);
}

// An explicit Off must not leave room for frames that would be fitted silently.
void check_explicit_resize_off_refuses_other_sizes() {
  using namespace simaai::neat;
  const auto fixture = make_wide_fixture("image_route_resize_off");
  Model model(fixture.tar_path, resize_off_options());
  check_resize_off_keeps_capacity(model);
  check_seeded_build_refuses_other_sizes(model);
  check_graph_seed_under_resize_off(model);
  check_preproc_boundary_under_resize_off(model);
  check_push_under_resize_off(model);
  check_resize_off_on_other_image_routes(fixture.tar_path);
}

// Behaviour that must stay as it is around the inferred resize.
void check_resize_inference_leaves_other_routes_alone() {
  using namespace simaai::neat;
  const auto fixture = make_preproc_fixture("image_route_resize_guards");

  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  require(Model(fixture.tar_path, options).resolved_preprocess_plan().effective.resize.enable ==
              AutoFlag::Off,
          "tensor route must not infer a resize");

  options = {};
  require(Model(fixture.tar_path, options).resolved_preprocess_plan().effective.resize.enable ==
              AutoFlag::Off,
          "default kind must not infer a resize");

  // A pack whose own route starts with the image Preproc needs no option to be an image route.
  const auto pack_route =
      make_preproc_fixture("image_route_pack_owned", 640, nlohmann::json::array({0.0, 1.0}), true);
  const auto pack_resize =
      Model(pack_route.tar_path, Model::Options{}).resolved_preprocess_plan().effective.resize;
  require(pack_resize.enable == AutoFlag::On && pack_resize.pad_value == 0 &&
              pack_resize.width == 640 && pack_resize.height == 640,
          "a pack-owned image route must declare its fit with default options");
  options = image_options_with_capacity(700, 577);
  options.preprocess.resize.enable = AutoFlag::On;
  Model enabled(fixture.tar_path, options);
  require(enabled.resolved_preprocess_plan().effective.resize.pad_value == 114,
          "explicit resize On must keep the default pad");
  require(enabled.input_appsrc_options(false).max_width == 700,
          "explicit resize On must keep the configured capacity");
}

// The only use of the deprecated helpers: their names must still select the legacy values.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
std::string legacy_next_cpu_name(const char* value) {
  return simaai::neat::next_cpu_domain_name(simaai::neat::next_cpu_domain_from_string(value));
}
#pragma GCC diagnostic pop

// Two Preproc branches, one with its input in SystemMemory and one in SimaAI, into one input.
void compile_shared_input(const char* next_cpu) {
  using namespace simaai::neat;
  graph::Graph g;
  const auto merge = g.add(sima_test::make_stage_passthrough("merge", 0));
  for (const char* memory : {"SystemMemory", "SimaAI"}) {
    const auto src = g.add(sima_test::make_stage_source(std::string("src_") + memory,
                                                        OutputSpec{.media_type = "video/x-raw",
                                                                   .format = "RGB",
                                                                   .width = 16,
                                                                   .height = 16,
                                                                   .depth = 3,
                                                                   .memory = memory,
                                                                   .dtype = "UInt8"}));
    PreprocOptions opt;
    if (next_cpu)
      opt.next_cpu = next_cpu;
    opt.tessellate = false;
    opt.output_dtype = "UINT8";
    const auto branch =
        g.add(std::make_shared<graph::nodes::PipelineNode>(std::make_shared<Preproc>(opt)));
    g.connect(src, branch, "out", "in");
    g.connect(branch, merge, "out", "in");
  }
  (void)graph::Compiler{}.compile(g);
}

} // namespace

RUN_TEST(
    "unit_preproc_contract_rules_test", ([] {
      using namespace simaai::neat;

      {
        const auto fixture = make_preproc_fixture("deprecated_preprocess_options");
        Model::Options options;
        auto& p = options.preprocess;
        p.kind = InputKind::Image;
        p.layout_convert.enable = AutoFlag::Off;
        p.quantize.enable = AutoFlag::Off;
        p.tessellate.enable = AutoFlag::Off;
        Transform transform;
        transform.type = TransformType::Normalize;
        transform.normalize.enable = AutoFlag::On;
        p.transforms = {transform};
        StderrCapture capture;
        for (int load = 0; load < 2; ++load) {
          Model model(fixture.tar_path, options);
          require(model.resolved_preprocess_plan().effective.normalize.enable == AutoFlag::On,
                  "a Normalize transform must remain effective");
        }
        const auto log = capture.finish();
        for (const std::string field : {"layout_convert", "quantize", "tessellate", "transforms"}) {
          require(count_occurrences(log, "Model preprocess." + field + " is deprecated") == 1,
                  field + " must warn once across repeated loads: " + log);
        }
        require_not_contains(log, "normalize.enable is deprecated",
                             "normalize.enable is supported");
      }

      // next_cpu is deprecated: unset writes no key and reports the input's memory. A legacy
      // value keeps its old key and memory, and warns once per process.
      {
        StderrCapture capture;
        const std::string warning = "PreprocOptions::next_cpu is deprecated";
        require(PreprocOptions{}.next_cpu.empty(), "PreprocOptions.next_cpu must default to unset");

        OutputSpec input;
        input.media_type = "video/x-raw";
        input.format = "RGB";
        input.dtype = "UInt8";
        input.width = 16;
        input.height = 16;
        input.depth = 3;

        const auto check_next_cpu = [&](const char* target, const char* wire,
                                        const std::string& input_memory, const char* memory) {
          PreprocOptions opt;
          if (target)
            opt.next_cpu = target;
          opt.tessellate = false;
          opt.output_dtype = "UINT8";
          const Preproc node(opt);
          input.memory = input_memory;
          const auto output = node.output_spec(input);
          const auto* config = node.config_json();
          const std::string label = std::string("Preproc next_cpu=") +
                                    (target ? target : "<unset>") + " input=" + input_memory;
          require(config && (wire ? config->value("next_cpu", "") == wire
                                  : !config->contains("next_cpu")),
                  label + " changed the next_cpu key");
          require(output.memory == memory, label + " changed output memory");
        };
        const std::string input_memories[] = {"SystemMemory", "", "SimaAI"};
        for (const auto& memory : input_memories) {
          check_next_cpu(nullptr, nullptr, memory, memory.empty() ? "SimaAI" : memory.c_str());
        }
        const auto fixture = make_preproc_fixture("next_cpu_model_route");
        Model::Options image;
        image.preprocess.kind = InputKind::Image;
        image.preprocess.enable = AutoFlag::On;
        const PreprocOptions model_options(Model(fixture.tar_path, image));
        require(model_options.next_cpu.empty(), "a model route must leave next_cpu unset");
        const Preproc model_node(model_options);
        // Unset, branches whose inputs are in different memory report different memory, so
        // they cannot share an input; "APU" on every branch is what the docs advise.
        require(sima_test::throws_with([] { compile_shared_input(nullptr); },
                                       "input spec mismatch for port 'in' (memory)"),
                "unset next_cpu must keep reporting each branch's input memory");
        require(count_occurrences(capture.text(), warning) == 0, "unset next_cpu must not warn");

        check_next_cpu("CVU", "CVU", "SimaAI", "SimaAI");
        require(count_occurrences(capture.text(), warning) == 1,
                "any set next_cpu, not only APU, must warn");
        for (const auto& memory : input_memories) {
          const char* inherited = memory.empty() ? "SimaAI" : memory.c_str();
          check_next_cpu("APU", "APU", memory, "SystemMemory");
          check_next_cpu(legacy_next_cpu_name("APU").c_str(), "APU", memory, "SystemMemory");
          check_next_cpu("apu", "APU", memory, "SystemMemory");
          check_next_cpu("CVU", "CVU", memory, inherited);
          check_next_cpu(legacy_next_cpu_name("CVU").c_str(), "CVU", memory, inherited);
          check_next_cpu("MLA", "MLA", memory, inherited);
        }
        compile_shared_input("APU");
        require(count_occurrences(capture.text(), warning) == 1,
                "a set next_cpu must warn exactly once per process");
      }

#ifdef SIMA_NEAT_INTERNAL
      {
        const auto fixture = make_preproc_fixture("infer_options_normalize");
        nodes::groups::InferOptions opt;
        opt.input_format = PreprocessColorFormat::RGB;
        const auto normalizes = [&] {
          const auto graph = nodes::groups::preprocessing(fixture.tar_path, opt);
          const auto plan = runtime::compile_public_graph(graph, {});
          for (const auto& segment : plan.pipeline_segments) {
            for (const auto& node : segment.nodes) {
              if (const auto* preproc = dynamic_cast<const Preproc*>(node.get()))
                return preproc->options().normalize;
            }
          }
          throw std::runtime_error("RGB preprocessing must include a Preproc node");
        };
        require(!normalizes(), "InferOptions normalize=false must preserve raw pixels");
        opt.normalize = true;
        require(normalizes(), "InferOptions normalize=true must enable normalization");
        opt.normalize = false;
        opt.mean = {0.5f};
        require(normalizes(), "InferOptions mean alone must enable normalization");
        opt.mean.clear();
        opt.stddev = {0.25f};
        require(normalizes(), "InferOptions stddev alone must enable normalization");
      }
#endif

      // The model route sets its own buffers and queues; the InferOptions fields that asked
      // for them are ignored and named in a warning on each call that changes them.
      {
        const auto fixture = make_preproc_fixture("ignored_infer_options");
        const std::string warning = "ignores deprecated InferOptions fields: ";
        {
          StderrCapture capture;
          (void)nodes::groups::preprocessing(fixture.tar_path, nodes::groups::InferOptions{});
          (void)nodes::groups::infer(fixture.tar_path, nodes::groups::InferOptions{});
          require(count_occurrences(capture.text(), warning) == 0,
                  "default InferOptions must not warn");
        }
        const char* const fields[] = {"preproc_next_cpu",  "num_buffers_cvu",   "num_buffers_mla",
                                      "queue_max_buffers", "queue_max_time_ns", "queue_leaky",
                                      "sync_mode"};
        {
          nodes::groups::InferOptions one;
          one.queue_max_buffers = 3;
          StderrCapture capture;
          (void)nodes::groups::infer(fixture.tar_path, one);
          const std::string log = capture.text();
          require(count_occurrences(log, warning) == 1, "one changed field must warn:\n" + log);
          for (const char* field : fields) {
            const std::size_t expected = std::strcmp(field, "queue_max_buffers") == 0 ? 1U : 0U;
            require(count_occurrences(log, field) == expected,
                    std::string("the warning must name only the changed field, not ") + field +
                        ":\n" + log);
          }
        }
        nodes::groups::InferOptions ignored;
        ignored.preproc_next_cpu = "APU";
        ignored.num_buffers_cvu = 2;
        ignored.num_buffers_mla = 2;
        ignored.queue_max_buffers = 3;
        ignored.queue_max_time_ns = 1000;
        ignored.queue_leaky = "downstream";
        ignored.sync_mode = true;
        StderrCapture capture;
        (void)nodes::groups::preprocessing(fixture.tar_path, ignored);
        (void)nodes::groups::infer(fixture.tar_path, ignored);
        const std::string log = capture.text();
        require(count_occurrences(log, warning) == 2,
                "each InferOptions call with ignored fields must warn once:\n" + log);
        for (const char* field : fields) {
          require(count_occurrences(log, field) == 2,
                  std::string("the InferOptions warning must name ") + field + ":\n" + log);
        }
        require_contains(log, "[WARN] nodes::groups::preprocessing: " + warning,
                         "the warning must name its API");
        require_contains(log, "[WARN] nodes::groups::infer: " + warning,
                         "the warning must name its API");
      }

      // On a selected image route, normalize Auto resolves On with mean 0 and stddev 1. Neither
      // calibration extrema nor the package's preproc fields choose the recipe.
      {
        const auto check = [](const sima_test::ModelArchiveFixture& fixture,
                              const Model::Options& options, bool normalize,
                              const std::string& label) {
          Model model(fixture.tar_path, options);
          const auto plan = model.resolved_preprocess_plan();
          require(plan.effective.normalize.enable == (normalize ? AutoFlag::On : AutoFlag::Off),
                  label + ": unexpected effective normalization");
          for (const auto& warning : plan.warnings)
            require_not_contains(warning, "preprocess.normalize=Auto resolved",
                                 label + ": the image default is not an advisory");
          return plan;
        };
        const auto require_identity = [](const ResolvedPreprocessPlan& plan,
                                         const std::string& label) {
          require(plan.effective.normalize.mean == std::array{0.0f, 0.0f, 0.0f} &&
                      plan.effective.normalize.stddev == std::array{1.0f, 1.0f, 1.0f},
                  label + ": default statistics must be mean 0 and stddev 1");
        };
        const nlohmann::json ranges[] = {
            nlohmann::json::array({0.0, 1.0}), nlohmann::json::array({0.2, 0.8}),
            nlohmann::json::array({-1.0, 1.0}), nlohmann::json::array({0.0, 255.0}), nullptr};
        for (const auto& range : ranges) {
          const auto fixture = make_preproc_fixture("normalize_observed_range", 640, range, true);
          const std::string label = "MPK image route " + range.dump();
          const auto plan = check(fixture, {}, true, label);
          require(plan.requested.normalize.enable == AutoFlag::Auto,
                  label + ": the public Auto option must be preserved");
          require(plan.enabled && plan.resolved_kind == InputKind::Image &&
                      plan.graph_family == PreprocessGraphFamily::Preproc,
                  label + ": the image default must enable the Preproc stage");
          require_identity(plan, label);
        }

        // The package's preproc fields describe a kernel configuration, not a training recipe.
        const nlohmann::json package_fields[] = {
            nlohmann::json::object({{"normalize", false}}),
            nlohmann::json::object({{"normalize", true},
                                    {"channel_mean", {0.485, 0.456, 0.406}},
                                    {"channel_stddev", {0.229, 0.224, 0.225}}}),
            nlohmann::json::object({{"normalize", false},
                                    {"channel_mean", {0.5, 0.5, 0.5}},
                                    {"channel_stddev", {0.5, 0.5, 0.5}}}),
            nlohmann::json::object({{"channel_mean", {0.1, 0.2, 0.3}}})};
        for (const auto& fields : package_fields) {
          const auto fixture = make_preproc_fixture(
              "normalize_package_fields", 640, nlohmann::json::array({0.0, 1.0}), true, 3, fields);
          const std::string label = "package fields " + fields.dump();
          require_identity(check(fixture, {}, true, label), label);
          Model::Options off;
          off.preprocess.normalize.enable = AutoFlag::Off;
          check(fixture, off, false, label + " explicit Off");
          Model::Options stats;
          stats.preprocess.normalize.mean = {0.2f, 0.3f, 0.4f};
          stats.preprocess.normalize.stddev = {0.6f, 0.7f, 0.8f};
          stats.preprocess.normalize.has_explicit_stats = true;
          const auto stats_plan = check(fixture, stats, true, label + " user statistics");
          require(stats_plan.effective.normalize.mean == stats.preprocess.normalize.mean &&
                      stats_plan.effective.normalize.stddev == stats.preprocess.normalize.stddev,
                  label + ": user statistics must win over the package fields");
        }

        const auto fixture = make_preproc_fixture("normalize_explicit_policy", 640,
                                                  nlohmann::json::array({0.2, 0.8}));
        Model::Options image;
        image.preprocess.kind = InputKind::Image;
        image.preprocess.enable = AutoFlag::On;
        require_identity(check(fixture, image, true, "explicit image route"),
                         "explicit image route");
        {
          const PreprocOptions opt(Model(fixture.tar_path, image));
          require(opt.normalize && opt.channel_mean == std::vector<float>{0.0f, 0.0f, 0.0f} &&
                      opt.channel_stddev == std::vector<float>{1.0f, 1.0f, 1.0f},
                  "model-managed Preproc must scale pixels by 1/255 for normalize Auto");
          require(!opt.rescale_factor.has_value(),
                  "ordinary image preprocessing must not gain a fixed rescale factor");
        }
        // This route's Preproc stage casts to BF16 without quantizing or tessellating, so
        // image or tensor requests for either are refused instead of advertised.
        for (const auto kind : {InputKind::Image, InputKind::Tensor}) {
          for (const bool tess : {false, true}) {
            auto unsupported = image;
            unsupported.preprocess.kind = kind;
            (tess ? unsupported.preprocess.tessellate.enable
                  : unsupported.preprocess.quantize.enable) = AutoFlag::On;
            const std::string label = std::string(kind == InputKind::Image ? "image " : "tensor ") +
                                      (tess ? "tessellate" : "quantize") + " On";
            bool refused = false;
            try {
              Model model(fixture.tar_path, unsupported);
            } catch (const std::exception& e) {
              refused = true;
              require_contains(e.what(),
                               kind == InputKind::Tensor
                                   ? std::string("unavailable")
                                   : std::string("does not support requested op '") +
                                         (tess ? "tessellate'" : "quantize'"),
                               label + ": the refusal must name the missing operation");
            }
            require(refused, label + ": a route without that operation must refuse it");
          }
        }
        {
          // The raw-model hint appears only when planner diagnostics are requested.
          auto verbose = image;
          verbose.verbose.planner = true;
          StderrCapture capture;
          { Model model(fixture.tar_path, verbose); }
          const std::string log = capture.finish();
          require_contains(log, "preprocess.normalize=Auto resolved On for image input",
                           "planner diagnostics must report the image default");
          require_contains(log, "set preprocess.normalize.enable=Off",
                           "planner diagnostics must name the raw-pixel setting");
          StderrCapture quiet;
          { Model model(fixture.tar_path, image); }
          require_not_contains(quiet.finish(), "preprocess.normalize=Auto resolved",
                               "ordinary construction must not print the image default");
          // An authored fixed factor sets the scale, so the hint does not offer Off.
          verbose.preprocess.rescale_factor = 1.0f;
          StderrCapture fixed;
          { Model model(fixture.tar_path, verbose); }
          const std::string fixed_log = fixed.finish();
          require_contains(fixed_log, "preprocess.rescale_factor sets the pixel scale",
                           "planner diagnostics must name the authored fixed factor");
          require_not_contains(fixed_log, "set preprocess.normalize.enable=Off",
                               "normalize Off does not undo an authored fixed factor");
        }

#ifdef SIMA_NEAT_INTERNAL
        // Ordinary YUYV (with its explicit color) and NV12 stages lower and publish the default.
        {
          using Adapter = pipeline_internal::sima::kernel_lowering::PreprocFrameAdapter;
          ImageColorOptions color;
          color.matrix = ImageColorMatrix::Bt709;
          color.range = ImageYuvRange::Limited;
          for (const auto format : {PreprocessColorFormat::YUYV, PreprocessColorFormat::NV12}) {
            const std::string label = format == PreprocessColorFormat::YUYV ? "YUYV" : "NV12";
            auto yuv = image;
            yuv.preprocess.color_convert.input_format = format;
            yuv.preprocess.input_max_width = 640;
            yuv.preprocess.input_max_height = 480;
            const PreprocOptions opt(Model(fixture.tar_path, yuv));
            require(opt.normalize && !opt.rescale_factor && opt.compiled_contract != nullptr,
                    label + ": model-managed Preproc must normalize without a fixed factor");
            auto policy = opt.compiled_contract->payload;
            if (policy.resolved_exec_backend.empty())
              policy.resolved_exec_backend = "EVXX";
            if (format == PreprocessColorFormat::YUYV)
              policy.input_color = color;
            require(policy.normalize == 1 && !policy.rescale_factor &&
                        policy.channel_mean == std::vector<double>{0.0, 0.0, 0.0} &&
                        policy.channel_stddev == std::vector<double>{1.0, 1.0, 1.0},
                    label + ": the stage payload must carry the identity default");
            const auto checked = Adapter::check_policy(policy);
            require(std::holds_alternative<std::shared_ptr<const Adapter::CheckedPolicy>>(checked),
                    label + ": the frame adapter rejected the stage");
            const auto frozen = Adapter::checked_initial_preprocess_facts(
                std::get<std::shared_ptr<const Adapter::CheckedPolicy>>(checked));
            require(std::holds_alternative<::simaai::gst::TensorBufferPreprocessFactsOwner>(frozen),
                    label + ": no initial preprocess facts");
            const auto* facts = ::simaai::gst::tensor_buffer_preprocess_facts(
                std::get<::simaai::gst::TensorBufferPreprocessFactsOwner>(frozen));
            require(facts != nullptr && facts->normalize,
                    label + ": the stage must publish normalized output");
          }
        }
#endif

        auto options = image;
        options.preprocess.normalize.enable = AutoFlag::Off;
        check(fixture, options, false, "explicit Off");
        require(!PreprocOptions(Model(fixture.tar_path, options)).normalize,
                "explicit Off must keep model-managed Preproc unnormalized");
        options.preprocess.normalize.enable = AutoFlag::On;
        options.preprocess.normalize.mean = {0.1f, 0.2f, 0.3f};
        options.preprocess.normalize.stddev = {0.4f, 0.5f, 0.6f};
        const auto explicit_plan = check(fixture, options, true, "explicit On");
        require(explicit_plan.effective.normalize.mean == options.preprocess.normalize.mean &&
                    explicit_plan.effective.normalize.stddev == options.preprocess.normalize.stddev,
                "explicit On must preserve the authored statistics");
        options.preprocess.normalize.enable = AutoFlag::Auto;
        options.preprocess.normalize.has_explicit_stats = true;
        check(fixture, options, true, "Auto with explicit statistics");

        for (const auto preset : {NormalizePreset::ImageNet, NormalizePreset::COCO_YOLO}) {
          options = image;
          options.preprocess.preset = preset;
          check(fixture, options, true, "preset normalization");
        }

        // The effective transform list owns intent, including an Auto-only list
        // whose image route is selected from the MPK with InputKind::Auto.
        const auto transform_fixture = make_preproc_fixture(
            "normalize_transform_route", 640, nlohmann::json::array({0.2, 0.8}), true);
        options = {};
        options.preprocess.normalize.enable = AutoFlag::Off;
        Transform transform;
        transform.type = TransformType::Normalize;
        options.preprocess.transforms = {transform};
        require_identity(check(transform_fixture, options, true, "transform Auto over simple Off"),
                         "transform Auto");
        {
          // Transforms replace the simple settings, so the hint names the Normalize transform.
          auto verbose = options;
          verbose.verbose.planner = true;
          StderrCapture capture;
          { Model model(transform_fixture.tar_path, verbose); }
          const std::string log = capture.finish();
          require_contains(log, "set enable=Off on a Normalize transform",
                           "planner diagnostics must name the transform setting");
          require_not_contains(log, "set preprocess.normalize.enable=Off",
                               "the simple setting is ignored when transforms override it");
        }
        options.preprocess.transforms[0].normalize.enable = AutoFlag::Off;
        check(transform_fixture, options, false, "transform Off");
        options.preprocess.transforms[0].normalize.enable = AutoFlag::On;
        check(transform_fixture, options, true, "transform On");
        options.preprocess.transforms[0].normalize.enable = AutoFlag::Auto;
        options.preprocess.transforms[0].normalize.has_explicit_stats = true;
        check(transform_fixture, options, true, "transform statistics");

        const auto tensor_fixture = make_preproc_fixture("normalize_tensor_route");
        options = {};
        options.preprocess.kind = InputKind::Tensor;
        check(tensor_fixture, options, false, "tensor route");
        options.preprocess.enable = AutoFlag::Off;
        check(make_infer_only_fixture("normalize_preprocessing_disabled"), options, false,
              "preprocessing disabled");
      }

      {
        const auto fixture = make_infer_only_fixture("preproc_contract_missing");
        Model::Options model_opt;
        model_opt.preprocess.enable = AutoFlag::Off;
        model_opt.preprocess.kind = InputKind::Tensor;
        Model model(fixture.tar_path, model_opt);

        bool threw = false;
        try {
          (void)PreprocOptions(model);
        } catch (const std::exception& e) {
          threw = true;
          require_contains(std::string(e.what()), "does not contain Preproc",
                           "Preproc(Model) should fail when route omits Preproc");
          require_contains(
              std::string(e.what()), "Pass preprocess options to Model",
              "Preproc(Model) failure should explain how to enable model-managed Preproc");
        }
        require(threw, "Preproc(Model) must hard fail when route has no Preproc stage");

        threw = false;
        try {
          (void)QuantOptions(model);
        } catch (const std::exception& e) {
          threw = true;
          require_contains(std::string(e.what()), "does not contain Quant",
                           "Quant(Model) should fail when route omits Quant stage");
        }
        require(threw, "Quant(Model) must hard fail when route has no Quant stage");
      }

      {
        const auto fixture = make_preproc_fixture("preproc_unsupported_dtype");
        Model::Options model_opt;
        model_opt.preprocess.kind = InputKind::Image;
        model_opt.preprocess.enable = AutoFlag::On;
        model_opt.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
        Model model(fixture.tar_path, model_opt);
        PreprocOptions managed(model);
        require(nodes::Preproc(managed) != nullptr, "model's output dtype must remain accepted");
        managed.output_dtype = "INT9";
        require_neat_error(
            [&] { (void)nodes::Preproc(managed); }, error_codes::kPipelineShape,
            "[misconfig.pipeline_shape] Preproc: unsupported output_dtype token 'INT9'",
            "Preproc: unsupported output_dtype token 'INT9'");

        PreprocOptions standalone;
        standalone.input_img_type = "RGB";
        standalone.output_dtype = "INT9";
        standalone.tessellate = false;
        standalone.set_input_shape({48, 64, 3});
        standalone.set_output_shape({640, 640, 3});
        standalone.scaled_width = standalone.scaled_height = 640;
        Graph graph;
        graph.add(nodes::Input("in"));
        graph.add(nodes::Preproc(standalone));
        graph.add(nodes::Output("out"));
        cv::Mat image(48, 64, CV_8UC3, cv::Scalar(20, 40, 60));
        require_neat_error([&] { (void)graph.build(std::vector<cv::Mat>{image}); },
                           error_codes::kPipelineShape, "INT9");
      }

      {
        const auto fixture = make_preproc_fixture("preproc_contract_present");
        Model::Options model_opt;
        model_opt.preprocess.kind = InputKind::Image;
        model_opt.preprocess.enable = AutoFlag::On;
        model_opt.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
        Model model(fixture.tar_path, model_opt);

        const auto requirements = model.preprocess_requirements();
        require(requirements.has_preproc_stage,
                "Model::preprocess_requirements should report model-managed Preproc");
        require(!requirements.output_format.empty(),
                "Model::preprocess_requirements should expose preproc output format");

        PreprocOptions opt(model);
        require(opt.model_managed_contract,
                "PreprocOptions(Model) should mark the contract as model-managed");
        require(opt.input_width() > 0 && opt.input_height() > 0,
                "PreprocOptions(Model) should expose model-managed input shape");
        require(!opt.input_img_type.empty(),
                "PreprocOptions(Model) should expose model-managed input format");
        require(opt.output_width() > 0 && opt.output_height() > 0,
                "PreprocOptions(Model) should expose model-managed output shape");
        require(!opt.output_dtype.empty(),
                "PreprocOptions(Model) should expose model-managed output dtype");
        require(opt.normalize,
                "PreprocOptions(Model) should derive normalize from the resolved preprocess plan");
#ifdef SIMA_NEAT_INTERNAL
        require(opt.compiled_contract != nullptr,
                "model must retain its admitted preproc contract");
        const auto admitted = opt.compiled_contract;
        const auto original_source = admitted->runtime_contract.physical_inputs.front().size_bytes;
        const auto original_output = admitted->payload.output_tensors.front().descriptor();
        const auto original_logical = admitted->runtime_contract.logical_outputs.front();
        const auto slot_bytes = admitted->runtime_contract.physical_outputs.front().size_bytes;
        bool source_count_threw = false;
        try {
          (void)pipeline_internal::sima::specialize_preproc_roi_contract(*admitted, 51, 48, 64, 3,
                                                                         1);
        } catch (const std::invalid_argument&) {
          source_count_threw = true;
        }
        require(source_count_threw, "ROI source batch must respect the firmware's 50-image limit");
        gst_init_once();
        for (const int capacity : {1, 2, 3}) {
          auto inherited = *admitted;
          inherited.runtime_contract.allocation_policy =
              simaai::scheduler::client::AllocationPolicy::PreferDmsThenCma;
          auto invocation = pipeline_internal::sima::specialize_preproc_roi_contract(
              inherited, 2, 48, 64, 3, capacity);
          require(
              invocation.payload.batch_size == capacity &&
                  invocation.payload.input_shapes.front() == std::vector<int>({48, 64, 3}) &&
                  invocation.payload.input_tensors.front().descriptor().shape.sizes[0] == 2 &&
                  invocation.payload.input_tensors.front().descriptor().shape.axis_semantics[0] ==
                      SIMA_EV_AXIS_N,
              "ROI source N must be independent of output R and public HWC options");
          require(invocation.runtime_contract.physical_inputs.front().size_bytes == 18432U &&
                      invocation.runtime_contract.logical_inputs.front().size_bytes == 18432U &&
                      invocation.runtime_contract.input_bindings.front().src_physical_size_bytes ==
                          18432U,
                  "ROI source descriptor and binding must cover both source frames");
          require(std::memcmp(&invocation.payload.output_tensors.front().descriptor(),
                              &original_output, sizeof(original_output)) == 0,
                  "ROI specialization must preserve every one-member output descriptor byte");
          require(invocation.runtime_contract.physical_outputs.front().size_bytes ==
                          slot_bytes * capacity &&
                      invocation.runtime_contract.logical_outputs.front().size_bytes ==
                          original_logical.size_bytes * capacity &&
                      invocation.runtime_contract.logical_outputs.front().logical_name ==
                          original_logical.logical_name &&
                      invocation.runtime_contract.logical_outputs.front().backend_name ==
                          original_logical.backend_name &&
                      invocation.payload.q_scale == admitted->payload.q_scale &&
                      invocation.payload.q_zp == admitted->payload.q_zp,
                  "ROI carrier batching must preserve exact slot span, identities and qparams");
          require(!invocation.physical_command_role && !invocation.payload.dmabuf_plan_contract &&
                      !invocation.runtime_contract.allocation_policy,
                  "ROI invocation must obtain its own storage after executor resolution");
          auto roi_opt = opt;
          roi_opt.batch_size = capacity;
          roi_opt.compiled_contract =
              std::make_shared<const CompiledProcessCvuContract>(std::move(invocation));
          pipeline_internal::sima::ManifestBuildDiagnostics roi_diagnostics;
          const auto roi_compiled =
              compile_node_contracts(std::vector<std::shared_ptr<Node>>{nodes::Preproc(roi_opt)},
                                     ContractCompileInput{}, &roi_diagnostics);
          auto roi_manifest = render_manifest_from_compiled_contracts(
              roi_compiled, ContractCompileInput{}, &roi_diagnostics);
          require(
              roi_diagnostics.errors.empty() && roi_manifest && roi_manifest->stages.size() == 1U,
              "specialized immutable preproc must compile/render without options reconstruction");
          namespace ps = pipeline_internal::sima;
          const auto prepared = ps::prepare_kernel_stage_recipes(&*roi_manifest, {}, {}, {}, {});
          require(!prepared, prepared ? prepared->message : "");
          ps::finalize_pipeline_storage(*roi_manifest);
          require(!ps::finalize_stage_publications(&*roi_manifest), "ROI publication finalization");
          const auto& layout = roi_manifest->stages.front().frame_layout;
          namespace c = simaai::scheduler::client;
          require(layout && layout->ownership == c::FrameOwnership::Allocate &&
                      layout->allocations.size() == 1 &&
                      layout->allocations.front().policy == c::AllocationPolicy::RequireCma &&
                      layout->allocations.front().size_bytes >= slot_bytes * capacity &&
                      layout->outputs.size() == 1 &&
                      layout->outputs.front().span.byte_offset == 0 &&
                      layout->outputs.front().span.size_bytes == slot_bytes * capacity,
                  "ROI final layout must own CMA and preserve exact batched output capacity");
        }
        require(admitted == opt.compiled_contract &&
                    admitted->runtime_contract.physical_inputs.front().size_bytes ==
                        original_source &&
                    admitted->runtime_contract.logical_outputs.front().shape ==
                        original_logical.shape &&
                    std::memcmp(&admitted->payload.output_tensors.front().descriptor(),
                                &original_output, sizeof(original_output)) == 0,
                "ROI invocation must not mutate the shared model contract");

        // Explicit batch layouts do not reinterpret unqualified volume descriptors.
        std::uint8_t axes[SIMA_EV_MAX_RANK]{};
        pipeline_internal::sima::tensorsemantics::fill_axis_semantics_from_shape_layout(
            std::vector<int>{2, 48, 64, 3}, "NHWC", axes);
        require(axes[0] == SIMA_EV_AXIS_N, "explicit NHWC must preserve source N=2");
        pipeline_internal::sima::tensorsemantics::fill_axis_semantics_from_shape_layout(
            std::vector<int>{2, 48, 64, 3}, "HWC", axes);
        require(axes[0] == SIMA_EV_AXIS_D, "unqualified HWC volume inference must not change");

        const auto model_max_shape = model_managed_preproc_max_input_shape(opt);
        require(PreprocOptions::shape_dim(model_max_shape, 1) >= opt.input_width() &&
                    PreprocOptions::shape_dim(model_max_shape, 0) >= opt.input_height(),
                "PreprocOptions(Model) should preserve internal modelpack max input capacity");

        Preproc capacity_node(opt);
        InputContract oversized_contract;
        oversized_contract.media_type = "video/x-raw";
        oversized_contract.format = opt.input_img_type;
        oversized_contract.width = PreprocOptions::shape_dim(model_max_shape, 1) + 1;
        oversized_contract.height = opt.input_height();
        oversized_contract.depth = opt.input_channels();
        bool capacity_threw = false;
        try {
          capacity_node.apply_input_contract(oversized_contract, nullptr);
        } catch (const std::exception& e) {
          capacity_threw = true;
          require_contains(
              std::string(e.what()), "exceeds max_input_width",
              "PreprocOptions(Model) capacity violation should mention max_input_width");
        }
        require(capacity_threw,
                "PreprocOptions(Model) must reject inputs above modelpack capacity");
#endif

        Preproc node(opt);
        const std::string frag = node.backend_fragment(0);
        require_not_contains(
            frag, "config=", "model-managed Preproc fragment must not emit a legacy config path");
      }

      {
        const auto fixture = make_preproc_fixture("preproc_dynamic_capacity_rebind");
        Model::Options model_opt;
        model_opt.preprocess.kind = InputKind::Image;
        model_opt.preprocess.enable = AutoFlag::On;
        model_opt.preprocess.input_max_width = 1920;
        model_opt.preprocess.input_max_height = 1080;
        model_opt.preprocess.input_max_depth = 3;
        model_opt.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
        model_opt.preprocess.resize.mode = ResizeMode::Letterbox;
        model_opt.preprocess.resize.interpolation = ResizeInterpolation::Bilinear;
        Model model(fixture.tar_path, model_opt);

        PreprocOptions opt(model);
        require(opt.input_width() == 1920 && opt.input_height() == 1080 &&
                    opt.input_channels() == 3,
                "model-managed Preproc must project the configured capacity into its static input "
                "shape before a smaller seed is bound");
#ifdef SIMA_NEAT_INTERNAL
        const auto initial_max_shape = model_managed_preproc_max_input_shape(opt);
        require(PreprocOptions::shape_dim(initial_max_shape, 1) == 1920 &&
                    PreprocOptions::shape_dim(initial_max_shape, 0) == 1080 &&
                    PreprocOptions::shape_channels(initial_max_shape) == 3,
                "model-managed Preproc must retain the configured capacity in model lineage");
#endif

        auto node = std::make_shared<Preproc>(opt);
        InputContract seed_contract;
        seed_contract.media_type = "video/x-raw";
        seed_contract.format = "RGB";
        seed_contract.width = 1280;
        seed_contract.height = 720;
        seed_contract.depth = 3;
        node->apply_input_contract(seed_contract, nullptr);
        require(node->options().input_width() == 1280 && node->options().input_height() == 720,
                "model-managed Preproc must bind the smaller seed as actual geometry");

        pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
        const std::vector<std::shared_ptr<Node>> nodes{node};
        const auto compiled = compile_node_contracts(nodes, ContractCompileInput{}, &diagnostics);
        require(diagnostics.errors.empty() && compiled.fully_renderable &&
                    compiled.stages.size() == 1U && compiled.stages.front().processcvu.has_value(),
                "model-managed Preproc capacity contract must compile without diagnostics");
        const auto& processcvu = *compiled.stages.front().processcvu;
        require(processcvu.payload.input_shapes.size() == 1U &&
                    processcvu.payload.input_shapes.front() == std::vector<int>({1080, 1920, 3}),
                "compiled Preproc payload must retain capacity after a smaller seed is bound");
        require(
            processcvu.runtime_contract.logical_inputs.size() == 1U &&
                processcvu.runtime_contract.logical_inputs.front().shape ==
                    std::vector<std::int64_t>({1080, 1920, 3}),
            "compiled Preproc logical input must retain capacity after a smaller seed is bound");

        auto manifest =
            render_manifest_from_compiled_contracts(compiled, ContractCompileInput{}, &diagnostics);
        require(diagnostics.errors.empty() && manifest.has_value() && manifest->stages.size() == 1U,
                "model-managed Preproc capacity contract must render without diagnostics");
        const auto& rendered_stage = manifest->stages.front();
        require(rendered_stage.logical_inputs.size() == 1U &&
                    rendered_stage.logical_inputs.front().shape ==
                        std::vector<std::int64_t>({1080, 1920, 3}) &&
                    rendered_stage.processcvu.input_shapes.size() == 1U &&
                    rendered_stage.processcvu.input_shapes.front() ==
                        std::vector<int>({1080, 1920, 3}),
                "rendered Preproc static contract must expose the full dynamic input capacity");
        require(rendered_stage.processcvu.dmabuf_plan_contract ==
                        processcvu.payload.dmabuf_plan_contract &&
                    rendered_stage.processcvu.graph_name == "preproc" &&
                    rendered_stage.input_bindings.size() == 1U &&
                    rendered_stage.physical_inputs.size() == 1U &&
                    rendered_stage.physical_inputs.front().size_bytes > 0U &&
                    rendered_stage.logical_outputs.size() == 1U &&
                    rendered_stage.physical_outputs.size() == 1U &&
                    rendered_stage.logical_outputs.front().backend_output_index >= 0 &&
                    rendered_stage.logical_outputs.front().physical_index ==
                        rendered_stage.physical_outputs.front().physical_index,
                "rendering must preserve inherited Preproc facts without creating final storage");
        const auto& input_binding = rendered_stage.input_bindings.front();
        const auto& physical_input = rendered_stage.physical_inputs.front();
        const auto& logical_input = rendered_stage.logical_inputs.front();
        // This node consumes an external image, not a model-stage output. Its sole
        // DMA-BUF still has explicit selectors; only the producer-stage identity is absent.
        require(
            input_binding.src_stage_id.empty() && input_binding.src_stage_index < 0 &&
                input_binding.sink_pad_index == 0 && input_binding.local_logical_input_index == 0 &&
                input_binding.src_logical_output_index == 0 && input_binding.src_output_slot == 0 &&
                input_binding.src_physical_output_index == 0 &&
                input_binding.src_physical_byte_offset == 0 &&
                input_binding.src_physical_size_bytes == physical_input.size_bytes &&
                input_binding.source_segment_name == physical_input.segment_name &&
                physical_input.physical_index == 0 && physical_input.allocator_index == 0 &&
                physical_input.source_physical_index == 0 &&
                physical_input.source_byte_offset == 0 && logical_input.logical_index == 0 &&
                logical_input.backend_input_index == 0 && logical_input.physical_index == 0 &&
                logical_input.byte_offset == 0,
            "model-managed Preproc must bind the sole external DMA-BUF without a producer stage");
        namespace ps = pipeline_internal::sima;
        const auto prepared = ps::prepare_kernel_stage_recipes(&*manifest, {}, {}, {}, {});
        require(!prepared, prepared ? prepared->field + ": " + prepared->message : "");
        ps::finalize_pipeline_storage(*manifest);
        require(!ps::finalize_stage_publications(&*manifest), "Preproc publication finalization");
        const auto& finalized_stage = manifest->stages.front();
        const auto& layout = finalized_stage.frame_layout;
        namespace c = simaai::scheduler::client;
        require(layout && layout->ownership == c::FrameOwnership::Allocate &&
                    layout->allocations.size() == 1U &&
                    layout->allocations.front().policy == c::AllocationPolicy::RequireCma &&
                    (layout->allocations.front().required_device_access & c::kAccessEv74) != 0U &&
                    layout->outputs.size() == 1U,
                "checked Preproc must receive one CMA allocation for its selected output");
        const auto& span = layout->outputs.front().span;
        require(span.allocation_index == 0U && span.size_bytes > 0U &&
                    span.byte_offset <= layout->allocations.front().size_bytes &&
                    span.size_bytes <= layout->allocations.front().size_bytes - span.byte_offset,
                "final Preproc carrier must fit its allocation");
        for (const auto& output : finalized_stage.physical_outputs)
          require(output.required_alignment_bytes > 0U && output.source_byte_offset >= 0 &&
                      static_cast<std::uint64_t>(output.source_byte_offset) %
                              output.required_alignment_bytes ==
                          0U,
                  "final Preproc carrier must satisfy its checked alignment");

        InputContract capacity_contract = seed_contract;
        capacity_contract.width = 1920;
        capacity_contract.height = 1080;
        node->apply_input_contract(capacity_contract, nullptr);
        require(node->options().input_width() == 1920 && node->options().input_height() == 1080,
                "model-managed Preproc must accept a later contract up to its configured capacity");
#ifdef SIMA_NEAT_INTERNAL
        const auto rebound_max_shape = model_managed_preproc_max_input_shape(node->options());
        require(PreprocOptions::shape_dim(rebound_max_shape, 1) == 1920 &&
                    PreprocOptions::shape_dim(rebound_max_shape, 0) == 1080,
                "runtime contract rebinding must not shrink the model-managed capacity");
#endif
      }

      // A single-channel model, as MNIST was: GRAY8 ingress with depth 1 must reach the MLA as
      // one channel instead of being converted to RGB. Planning only, no MLA run.
      {
        const auto fixture = make_preproc_fixture("preproc_gray8_single_channel", 28,
                                                  nlohmann::json::array({0.0, 1.0}), false, 1);
        Model::Options model_opt;
        model_opt.preprocess.kind = InputKind::Image;
        model_opt.preprocess.enable = AutoFlag::On;
        model_opt.preprocess.input_max_depth = 1;
        model_opt.preprocess.color_convert.input_format = PreprocessColorFormat::GRAY8;
        model_opt.preprocess.normalize.mean = {0.1307f, 0.1307f, 0.1307f};
        model_opt.preprocess.normalize.stddev = {0.3081f, 0.3081f, 0.3081f};
        model_opt.preprocess.normalize.has_explicit_stats = true;
        Model model(fixture.tar_path, model_opt);

        const auto requirements = model.preprocess_requirements();
        require(requirements.has_preproc_stage && requirements.output_format == "GRAY8",
                "single-channel GRAY8 Preproc must publish GRAY8, got " +
                    requirements.output_format);

        PreprocOptions opt(model);
        require(opt.input_channels() == 1,
                "single-channel GRAY8 Preproc must take one input channel, got " +
                    std::to_string(opt.input_channels()));
        require(opt.output_img_type == "GRAY8",
                "single-channel GRAY8 Preproc must not convert to RGB, got " + opt.output_img_type);

        pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
        const std::vector<std::shared_ptr<Node>> nodes{std::make_shared<Preproc>(opt)};
        const auto compiled = compile_node_contracts(nodes, ContractCompileInput{}, &diagnostics);
        require(diagnostics.errors.empty() && compiled.fully_renderable &&
                    compiled.stages.size() == 1U && compiled.stages.front().processcvu.has_value(),
                "single-channel GRAY8 Preproc contract must compile without diagnostics");
        const auto& input_shapes = compiled.stages.front().processcvu->payload.input_shapes;
        require(input_shapes.size() == 1U && input_shapes.front().size() == 3U &&
                    input_shapes.front().back() == 1,
                "compiled single-channel GRAY8 Preproc input must have one channel");
        const auto& output_shapes = compiled.stages.front().processcvu->payload.output_shapes;
        std::string output_shape_text;
        for (const auto& shape : output_shapes) {
          output_shape_text += "[";
          for (const int dim : shape)
            output_shape_text += std::to_string(dim) + ",";
          output_shape_text += "]";
        }
        require(output_shapes.size() == 1U && !output_shapes.front().empty() &&
                    output_shapes.front().back() == 1,
                "compiled single-channel GRAY8 Preproc output must have one channel, got " +
                    output_shape_text);
      }

#ifdef SIMA_NEAT_INTERNAL
      {
        const auto fixture = make_preproc_fixture("preproc_default_capacity_seed_rebind");
        Model::Options model_opt;
        model_opt.preprocess.kind = InputKind::Image;
        model_opt.preprocess.enable = AutoFlag::On;
        model_opt.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
        model_opt.preprocess.resize.mode = ResizeMode::Letterbox;
        model_opt.preprocess.resize.interpolation = ResizeInterpolation::Bilinear;
        Model model(fixture.tar_path, model_opt);

        InputOptions seed;
        seed.payload_type = PayloadType::Image;
        seed.format = FormatTag::RGB;
        seed.width = 1280;
        seed.height = 720;
        seed.depth = 3;
        const auto seeded_nodes =
            internal::ModelAccess::build_preprocess_nodes_for_input(model, seed, false);
        std::shared_ptr<Preproc> seeded_preproc;
        for (const auto& candidate : seeded_nodes) {
          seeded_preproc = std::dynamic_pointer_cast<Preproc>(candidate);
          if (seeded_preproc) {
            break;
          }
        }
        require(seeded_preproc != nullptr, "seeded model route must contain Preproc");
        require(seeded_preproc->options().input_width() == 1920 &&
                    seeded_preproc->options().input_height() == 1080,
                "seeded model Preproc must size its static shape from the default input capacity");

        InputContract seed_contract;
        seed_contract.media_type = "video/x-raw";
        seed_contract.format = "RGB";
        seed_contract.width = 1280;
        seed_contract.height = 720;
        seed_contract.depth = 3;
        seeded_preproc->apply_input_contract(seed_contract, nullptr);
        require(seeded_preproc->options().input_width() == 1280 &&
                    seeded_preproc->options().input_height() == 720,
                "seeded model Preproc must bind the seed as actual frame geometry");

        const auto seeded_max_shape =
            model_managed_preproc_max_input_shape(seeded_preproc->options());
        require(PreprocOptions::shape_dim(seeded_max_shape, 1) == 1920 &&
                    PreprocOptions::shape_dim(seeded_max_shape, 0) == 1080,
                "a 720p seed must retain the documented default 1920x1080 input capacity");

        pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
        const auto compiled =
            compile_node_contracts(std::vector<std::shared_ptr<Node>>{seeded_preproc},
                                   ContractCompileInput{}, &diagnostics);
        require(diagnostics.errors.empty() && compiled.fully_renderable &&
                    compiled.stages.size() == 1U &&
                    compiled.stages.front().processcvu.has_value() &&
                    compiled.stages.front().processcvu->payload.input_shapes.size() == 1U &&
                    compiled.stages.front().processcvu->payload.input_shapes.front() ==
                        std::vector<int>({1080, 1920, 3}),
                "seeded Preproc must compile its static envelope at the default input capacity");

        InputContract later_contract;
        later_contract.media_type = "video/x-raw";
        later_contract.format = "RGB";
        later_contract.width = 1920;
        later_contract.height = 1080;
        later_contract.depth = 3;
        seeded_preproc->apply_input_contract(later_contract, nullptr);
        require(seeded_preproc->options().input_width() == 1920 &&
                    seeded_preproc->options().input_height() == 1080,
                "a default-capacity model seeded at 720p must admit a later 1080p frame");
      }
#endif

      {
        PreprocOptions opt;
        opt.model_managed_contract = true;
        opt.set_input_shape({720, 1280, 3});
        opt.input_img_type = "RGB";
        opt.set_output_shape({640, 640, 3});
        opt.scaled_width = 640;
        opt.scaled_height = 640;
        opt.output_img_type = "RGB";
        opt.output_dtype = "EVXX_BFLOAT16";
        opt.normalize = true;
        opt.tessellate = false;

        Preproc node(opt);
        InputContract contract;
        contract.media_type = "video/x-raw";
        contract.format = "BGR";
        contract.width = 1280;
        contract.height = 720;
        contract.depth = 3;
        node.apply_input_contract(contract, nullptr);

        require(
            node.options().input_img_type == "RGB",
            "model-managed Preproc must preserve resolved input format over upstream heuristics");
        require(node.options().input_width() == 1280 && node.options().input_height() == 720,
                "model-managed Preproc must bind actual input dimensions from upstream contract");
        const auto* cfg = node.config_json();
        require(cfg != nullptr && cfg->contains("input_img_type") &&
                    (*cfg)["input_img_type"].get<std::string>() == "RGB",
                "model-managed Preproc config must preserve resolved input_img_type");
      }

      {
        PreprocOptions opt;
        opt.model_managed_contract = true;
        opt.set_input_shape({1080, 1920, 3});
        set_model_managed_preproc_max_input_shape(&opt, shape3(1080, 1920, 3));
        opt.input_img_type = "RGB";
        opt.set_output_shape({640, 640, 3});
        opt.scaled_width = 640;
        opt.scaled_height = 640;
        opt.output_img_type = "RGB";
        opt.output_dtype = "EVXX_BFLOAT16";
        opt.normalize = true;
        opt.tessellate = false;

        Preproc node(opt);
        InputContract contract;
        contract.media_type = "video/x-raw";
        contract.format = "RGB";
        contract.width = 256;
        contract.height = 256;
        contract.depth = 3;
        node.apply_input_contract(contract, nullptr);

        require(node.options().input_width() == 256 && node.options().input_height() == 256,
                "model-managed Preproc must treat upstream contract as actual geometry");
        const auto max_shape = model_managed_preproc_max_input_shape(node.options());
        require(PreprocOptions::shape_dim(max_shape, 1) == 1920 &&
                    PreprocOptions::shape_dim(max_shape, 0) == 1080,
                "model-managed Preproc must preserve internal max input shape as capacity");
      }

      {
        PreprocOptions opt;
        opt.model_managed_contract = true;
        opt.set_input_shape({1080, 1920, 3});
        set_model_managed_preproc_max_input_shape(&opt, shape3(1080, 1920, 3));
        opt.input_img_type = "RGB";
        opt.set_output_shape({640, 640, 3});
        opt.scaled_width = 640;
        opt.scaled_height = 640;
        opt.output_img_type = "RGB";
        opt.output_dtype = "EVXX_BFLOAT16";
        opt.normalize = true;
        opt.tessellate = false;

        Preproc node(opt);
        InputContract contract;
        contract.media_type = "video/x-raw";
        contract.format = "RGB";
        contract.width = 2048;
        contract.height = 1080;
        contract.depth = 3;
        bool threw = false;
        try {
          node.apply_input_contract(contract, nullptr);
        } catch (const std::exception& e) {
          threw = true;
          require_contains(std::string(e.what()), "exceeds max_input_width",
                           "capacity violation should mention max_input_width");
        }
        require(threw, "model-managed Preproc must reject actual geometry beyond capacity");
      }

      {
        PreprocOptions opt;
        opt.set_input_shape({17, 13});
        opt.input_img_type = "RGB";
        opt.set_output_shape({640, 640});
        opt.output_img_type = "RGB";
        opt.output_dtype = "INT16";
        opt.tessellate = false;

        Preproc node(opt);
        const OutputSpec out = node.output_spec(make_rgb_input_spec(1920, 1080));
        const std::string frag = node.backend_fragment(0);
        require(out.width == 640 && out.height == 640,
                "standalone Preproc should preserve explicit output size");
        require(node.options().input_width() == 1920 && node.options().input_height() == 1080,
                "standalone Preproc must derive input width/height from actual upstream input");
        require(node.options().input_img_type == "BGR",
                "standalone Preproc must derive input format from actual upstream input");
        require_contains(frag, "neatkernelrunner name=", "Preproc must use Runtime by default");
        require_not_contains(frag,
                             "num-buffers=", "runner does not accept legacy buffer properties");
        require_not_contains(
            frag, "stage-id=", "Preproc identity travels through the typed Runtime context");
        require_not_contains(
            frag, "config=", "standalone Preproc fragment must not emit a legacy config path");
      }

      {
        PreprocOptions opt;
        opt.set_output_shape({640, 640});
        opt.output_img_type = "RGB";
        opt.output_dtype = "INT16";
        opt.tessellate = true;

        Preproc node(opt);
        bool threw = false;
        try {
          (void)node.output_spec(make_rgb_input_spec(1280, 720));
        } catch (const std::exception& e) {
          threw = true;
          require_contains(std::string(e.what()), "slice_shape",
                           "standalone tess Preproc must hard fail without explicit tile geometry");
        }
        require(threw,
                "standalone tessellated Preproc must hard fail when tile geometry is missing");
      }

      {
        PreprocOptions opt;
        opt.set_output_shape({640, 640});
        opt.output_img_type = "RGB";
        opt.output_dtype = "INT16";
        opt.tessellate = false;
        opt.set_slice_shape({32, 128, 3});

        Preproc node(opt);
        const OutputSpec out = node.output_spec(make_rgb_input_spec(1280, 720));
        require(
            out.width == 640 && out.height == 640,
            "standalone Preproc should still produce a valid output contract when tessellate=false "
            "and tile geometry is provided");
      }

      {
        PreprocOptions opt;
        opt.set_output_shape({640, 640});
        opt.output_img_type = "RGB";
        opt.output_dtype = "INT8";
        opt.tessellate = false;

        Preproc node(opt);
        const OutputSpec out = node.output_spec(make_rgb_input_spec(1280, 720));
        require(out.width == 640 && out.height == 640,
                "standalone quantized Preproc should still produce a valid output contract without "
                "explicit quant params");
      }

      {
        PreprocOptions opt;
        opt.set_output_shape({640, 640});
        opt.output_img_type = "RGB";
        opt.output_dtype = "INT16";
        opt.tessellate = false;
        opt.q_scale = 0.25;
        opt.q_zp = -7;

        Preproc node(opt);
        (void)node.output_spec(make_rgb_input_spec(1280, 720));
      }

      {
        PreprocOptions opt;
        opt.set_output_shape({640, 640});
        opt.output_img_type = "RGB";
        opt.output_dtype = "INT8";
        opt.tessellate = false;
        opt.q_scale = 0.5;
        opt.q_zp = -9;

        Preproc node(opt);
        InputContract contract;
        contract.media_type = "video/x-raw";
        contract.format = "BGR";
        contract.width = 1280;
        contract.height = 720;
        contract.depth = 3;
        node.apply_input_contract(contract, nullptr);

        const auto* cfg = node.config_json();
        require(cfg != nullptr,
                "standalone quantized Preproc should materialize config from input contract");
        require((*cfg).value("q_scale", 0.0) == 0.5,
                "standalone Preproc should serialize explicit q_scale");
        require((*cfg).value("q_zp", 0) == -9, "standalone Preproc should serialize explicit q_zp");
      }

      // An existing positional ResizeSpec initializer keeps its meaning; placement is appended.
      {
        const ResizeSpec legacy{AutoFlag::Auto, 0, 0, ResizeMode::Letterbox, 116};
        require(legacy.pad_value == 116 && legacy.placement == LetterboxPlacement::Center &&
                    !legacy.interpolation && !legacy.shorter_side,
                "positional ResizeSpec initializer changed meaning");
      }

      // ResizeSpec placement reaches the frame adapter through the model route:
      // a 1280x720 source on the 640x640 canvas lands at the origin only for TopLeft.
      {
        const auto fixture = make_preproc_fixture("preproc_letterbox_placement");
        for (const auto placement : {LetterboxPlacement::Center, LetterboxPlacement::TopLeft}) {
          Model::Options model_opt;
          model_opt.preprocess.kind = InputKind::Image;
          model_opt.preprocess.enable = AutoFlag::On;
          model_opt.preprocess.input_max_width = 1280;
          model_opt.preprocess.input_max_height = 720;
          model_opt.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
          model_opt.preprocess.resize.mode = ResizeMode::Letterbox;
          model_opt.preprocess.resize.pad_value = 116;
          model_opt.preprocess.resize.placement = placement;
          Model model(fixture.tar_path, model_opt);
          PreprocOptions opt(model);
          const bool top_left = placement == LetterboxPlacement::TopLeft;
          require(opt.aspect_ratio && opt.padding_type == (top_left ? "TOPLEFT" : "CENTER") &&
                      opt.pad_value == 116,
                  "model letterbox placement did not reach PreprocOptions");
#ifdef SIMA_NEAT_INTERNAL
          require(opt.compiled_contract != nullptr &&
                      opt.compiled_contract->payload.padding_type == opt.padding_type,
                  "admitted Preproc contract lost the letterbox placement");
          using Adapter = pipeline_internal::sima::kernel_lowering::PreprocFrameAdapter;
          auto policy = opt.compiled_contract->payload;
          if (policy.resolved_exec_backend.empty())
            policy.resolved_exec_backend = "EVXX";
          auto checked = Adapter::check_policy(policy);
          require(std::holds_alternative<std::shared_ptr<const Adapter::CheckedPolicy>>(checked),
                  "frame adapter rejected the model letterbox placement");
          auto frozen = Adapter::checked_initial_preprocess_facts(
              std::get<std::shared_ptr<const Adapter::CheckedPolicy>>(std::move(checked)));
          require(std::holds_alternative<::simaai::gst::TensorBufferPreprocessFactsOwner>(frozen),
                  "frame adapter could not publish initial letterbox facts");
          const auto* facts = ::simaai::gst::tensor_buffer_preprocess_facts(
              std::get<::simaai::gst::TensorBufferPreprocessFactsOwner>(frozen));
          require(facts && facts->original_width == 1280 && facts->original_height == 720 &&
                      facts->placed[2] == 640 && facts->placed[3] == 360 && facts->placed[0] == 0 &&
                      facts->placed[1] == (top_left ? 0 : 140) && facts->affine[0] == 2.0 &&
                      facts->affine[4] == 2.0 && facts->affine[2] == 0.0 &&
                      facts->affine[5] == (top_left ? 0.0 : -280.0),
                  "letterbox placement published the wrong rectangle or affine");
#endif
        }
      }

      // A Model's top-left letterbox rounds the shorter side to the nearest pixel, as Segment
      // Anything and its BoxDecode crop do: int(side * 1024 / longest + 0.5) in double. A
      // centered letterbox keeps the legacy upward rounding (683.2 becomes 684).
      {
        const auto fixture = make_preproc_fixture("preproc_letterbox_rounding", 1024);
        struct Case {
          int width, height;
          LetterboxPlacement placement;
          std::int64_t scaled_width, scaled_height, pad_left, pad_top, pad_right, pad_bottom;
        };
        constexpr auto top_left = LetterboxPlacement::TopLeft;
        constexpr auto center = LetterboxPlacement::Center;
        for (const auto& c : std::vector<Case>{{640, 427, top_left, 1024, 683, 0, 0, 0, 341},
                                               {427, 640, top_left, 683, 1024, 0, 0, 341, 0},
                                               {1280, 720, top_left, 1024, 576, 0, 0, 0, 448},
                                               {1001, 667, top_left, 1024, 682, 0, 0, 0, 342},
                                               {667, 1001, top_left, 682, 1024, 0, 0, 342, 0},
                                               {1920, 1081, top_left, 1024, 577, 0, 0, 0, 447},
                                               {640, 427, center, 1024, 684, 0, 170, 0, 170},
                                               {427, 640, center, 684, 1024, 170, 0, 170, 0},
                                               {1001, 667, center, 1024, 683, 0, 170, 0, 171}}) {
          Model::Options model_opt;
          model_opt.preprocess.kind = InputKind::Image;
          model_opt.preprocess.enable = AutoFlag::On;
          model_opt.preprocess.input_max_width = c.width;
          model_opt.preprocess.input_max_height = c.height;
          model_opt.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
          model_opt.preprocess.resize.mode = ResizeMode::Letterbox;
          model_opt.preprocess.resize.pad_value = 116;
          model_opt.preprocess.resize.placement = c.placement;
          Model model(fixture.tar_path, model_opt);
          PreprocOptions opt(model);
          const std::string label = std::to_string(c.width) + "x" + std::to_string(c.height) +
                                    (c.placement == top_left ? " top-left" : " centered");
          require(opt.padding_type == (c.placement == top_left ? "TOPLEFT" : "CENTER"),
                  label + ": model letterbox placement did not reach PreprocOptions");
#ifdef SIMA_NEAT_INTERNAL
          require(opt.compiled_contract != nullptr &&
                      opt.compiled_contract->payload.letterbox_nearest_extent ==
                          (c.placement == top_left),
                  label + ": only the Model's top-left letterbox rounds to the nearest pixel");
          using Adapter = pipeline_internal::sima::kernel_lowering::PreprocFrameAdapter;
          auto policy = opt.compiled_contract->payload;
          if (policy.resolved_exec_backend.empty())
            policy.resolved_exec_backend = "EVXX";
          auto checked = Adapter::check_policy(policy);
          require(std::holds_alternative<std::shared_ptr<const Adapter::CheckedPolicy>>(checked),
                  label + ": frame adapter rejected the model letterbox");
          auto frozen = Adapter::checked_initial_preprocess_facts(
              std::get<std::shared_ptr<const Adapter::CheckedPolicy>>(std::move(checked)));
          require(std::holds_alternative<::simaai::gst::TensorBufferPreprocessFactsOwner>(frozen),
                  label + ": frame adapter could not publish initial letterbox facts");
          const auto* facts = ::simaai::gst::tensor_buffer_preprocess_facts(
              std::get<::simaai::gst::TensorBufferPreprocessFactsOwner>(frozen));
          require(facts != nullptr && facts->original_width == c.width &&
                      facts->original_height == c.height && facts->resized_width == 1024 &&
                      facts->resized_height == 1024,
                  label + ": letterbox facts lost the source or canvas size");
          const auto pad_right = facts->resized_width - facts->placed[0] - facts->placed[2];
          const auto pad_bottom = facts->resized_height - facts->placed[1] - facts->placed[3];
          require(facts->placed[0] == c.pad_left && facts->placed[1] == c.pad_top &&
                      facts->placed[2] == c.scaled_width && facts->placed[3] == c.scaled_height &&
                      pad_right == c.pad_right && pad_bottom == c.pad_bottom,
                  label + ": letterbox published " + std::to_string(facts->placed[2]) + "x" +
                      std::to_string(facts->placed[3]) + " at (" +
                      std::to_string(facts->placed[0]) + ", " + std::to_string(facts->placed[1]) +
                      "), expected " + std::to_string(c.scaled_width) + "x" +
                      std::to_string(c.scaled_height) + " at (" + std::to_string(c.pad_left) +
                      ", " + std::to_string(c.pad_top) + ")");
          require(facts->affine[0] == double(c.width) / double(c.scaled_width) &&
                      facts->affine[4] == double(c.height) / double(c.scaled_height) &&
                      facts->affine[2] == -double(c.pad_left) * facts->affine[0] &&
                      facts->affine[5] == -double(c.pad_top) * facts->affine[4],
                  label + ": letterbox affine does not map the placed image to the source");
#endif
        }
      }

      check_image_route_declares_inferred_resize();
      check_explicit_resize_off_refuses_other_sizes();
      check_resize_inference_leaves_other_routes_alone();
    }));
