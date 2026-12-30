#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/sima/Preproc.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/sima/static_contract/DmabufPlanContractProjection.h"
#include "pipeline/internal/sima/static_contract/MpkDecoder.h"
#include "pipeline/internal/sima/stagesemantics/ProcessCvuStageSemantics.h"

#include "support/mixed_input_model_fixture.h"
#include "test_main.h"
#include "test_utils.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace neat = simaai::neat;
namespace codes = simaai::neat::error_codes;
namespace sc = simaai::neat::pipeline_internal::sima::static_contract;
namespace sima = simaai::neat::pipeline_internal::sima;

namespace {

const std::vector<sima_test::QuantizedInput> kInputs{
    {"image", {1, 4, 4, 3}, 0.5, 3},
    {"aux_a", {1, 4, 4, 1}, 0.25, -7},
    {"aux_b", {1, 4, 4, 1}, 0.125, 1},
};

sc::ModelExecutionPlan decode_packed_fixture() {
  sima::MlaElfIoTopology topology;
  topology.valid = true;
  topology.monolithic_ifm = true;
  topology.monolithic_ofm = true;
  topology.monolithic_ifm_extent_bytes = 80U;
  topology.monolithic_ofm_extent_bytes = 16U;
  topology.source_path = "synthetic.elf";
  auto decoded =
      sc::MpkDecoder{}.decode_json(sima_test::quantized_inputs_manifest(kInputs), topology);
  require(static_cast<bool>(decoded),
          "synthetic mixed-input fixture must decode: " +
              (decoded.error ? decoded.error->json_path + ": " + decoded.error->detail : ""));
  return std::move(*decoded.plan);
}

sc::ValueId model_input(const sc::ModelExecutionPlan& plan, const std::string& name) {
  for (const auto id : plan.model_inputs()) {
    if (const auto* value = plan.value(id); value && value->name == name)
      return id;
  }
  throw std::runtime_error("fixture has no model input '" + name + "'");
}

std::vector<sc::PhysicalCommandId> cvu_commands(const sc::PhysicalExecutionPlan& physical) {
  std::vector<sc::PhysicalCommandId> out;
  for (const auto& command : physical.commands) {
    if (command.engine == sc::PhysicalEngine::Cvu)
      out.push_back(command.id);
  }
  return out;
}

simaai::neat::PreprocOptions image_preproc_options() {
  simaai::neat::PreprocOptions options;
  options.model_managed_contract = true;
  options.input_shape = {4, 4, 3};
  options.output_shape = {4, 4, 3};
  options.scaled_height = 4;
  options.scaled_width = 4;
  options.input_img_type = "RGB";
  options.output_img_type = "RGB";
  options.output_dtype = "INT8";
  options.q_scale = 0.5;
  options.q_zp = 3;
  options.tessellate = false;
  options.single_output_handoff = true;
  return options;
}

void test_default_lowering_fuses_the_inputs() {
  const auto plan = decode_packed_fixture();
  std::string error;
  const auto fused = sc::PhysicalExecutionLowerer::lower(plan, &error);
  require(fused.has_value(), "fixture lowers: " + error);
  const auto cvu = cvu_commands(*fused);
  require(cvu.size() == 1U && fused->commands[cvu.front()].members.size() == 3U,
          "the three quantize transforms must share one fused command by default");
  require(!sc::resolve_model_managed_preproc_ingress_commands(plan, *fused, &error,
                                                              model_input(plan, "image")),
          "a fused member must not be absorbed by a per-input preprocessor");
}

void test_isolated_image_input() {
  const auto plan = decode_packed_fixture();
  const auto image = model_input(plan, "image");
  std::string error;
  const std::vector<sc::ValueId> isolated{image};
  const auto physical = sc::PhysicalExecutionLowerer::lower(plan, &error, isolated);
  require(physical.has_value(), "fixture lowers with an isolated input: " + error);
  const auto cvu = cvu_commands(*physical);
  require(cvu.size() == 2U, "the isolated image must get its own command");
  const auto& first = physical->commands[cvu[0]];
  const auto& second = physical->commands[cvu[1]];
  require(first.cohort_id != second.cohort_id, "the two commands must be separate cohorts");
  const auto& image_command = first.members.size() == 1U ? first : second;
  const auto& remainder = first.members.size() == 1U ? second : first;
  require(image_command.members.size() == 1U &&
              image_command.members.front().outer_inputs == std::vector<sc::ValueId>{image},
          "the image command must hold only the image member");
  require(remainder.members.size() == 2U &&
              remainder.members[0].outer_inputs.front() == model_input(plan, "aux_a") &&
              remainder.members[1].outer_inputs.front() == model_input(plan, "aux_b"),
          "the remainder command must hold the other members in their order");

  sc::ValueId target = 0U;
  const auto absorbed =
      sc::resolve_model_managed_preproc_ingress_commands(plan, *physical, &error, image, &target);
  require(absorbed && *absorbed == std::vector<sc::PhysicalCommandId>{image_command.id},
          "the per-input preprocessor must absorb only the image command: " + error);
  require(plan.value(target) && plan.value(target)->name == "quantize_image",
          "the absorbed prefix must end at the image's quantized value");

  auto contract = sima::stagesemantics::build_processcvu_compiled_contract_from_options(
      image_preproc_options());
  std::vector<sc::PhysicalCommandId> projected;
  require(sc::project_model_managed_preproc_contract(plan, *physical, &contract, &projected, &error,
                                                     image),
          "the image preprocessor contract must project: " + error);
  require(projected == std::vector<sc::PhysicalCommandId>{image_command.id} &&
              contract.runtime_contract.logical_outputs.size() == 1U &&
              contract.runtime_contract.logical_outputs.front().segment_name == "quantize_image",
          "the image preprocessor must hand off the image's MLA-ready value");

  auto mismatched = image_preproc_options();
  mismatched.q_scale = 0.25;
  auto wrong = sima::stagesemantics::build_processcvu_compiled_contract_from_options(mismatched);
  require(!sc::project_model_managed_preproc_contract(plan, *physical, &wrong, &projected, &error,
                                                      image),
          "a quantization that differs from the image member must be refused");

  const std::vector<sc::PhysicalCommandId> remainder_ids{remainder.id};
  const auto remainder_contract =
      sc::build_dmabuf_plan_processcvu_command_contract(plan, *physical, remainder_ids, &error);
  require(remainder_contract.has_value(), "the remainder command must compile: " + error);
  require(remainder_contract->payload.num_in_tensor == 2 &&
              remainder_contract->runtime_contract.physical_inputs.size() == 2U,
          "the remainder contract must bind the two remaining inputs");
  const auto fused = sc::PhysicalExecutionLowerer::lower(plan, &error);
  const auto fused_ids = cvu_commands(*fused);
  const auto fused_contract =
      sc::build_dmabuf_plan_processcvu_command_contract(plan, *fused, fused_ids, &error);
  require(fused_contract.has_value(), "the fused command must compile: " + error);
  for (std::size_t lane = 0; lane < 2U; ++lane) {
    const auto& subset = remainder_contract->runtime_contract.physical_inputs[lane];
    const auto& whole = fused_contract->runtime_contract.physical_inputs[lane + 1U];
    require(subset.source_physical_index == whole.source_physical_index &&
                subset.source_byte_offset == whole.source_byte_offset &&
                subset.size_bytes == whole.size_bytes,
            "remainder inputs must keep the fused command's physical index and span");
    const auto& subset_out = remainder_contract->runtime_contract.physical_outputs[lane];
    const auto& whole_out = fused_contract->runtime_contract.physical_outputs[lane + 1U];
    require(subset_out.size_bytes == whole_out.size_bytes &&
                subset_out.segment_name == whole_out.segment_name,
            "remainder outputs must keep the fused command's output spans");
  }
}

const sima_test::ModelArchiveFixture& archive() {
  static const auto fixture = sima_test::quantized_inputs_archive("per_input_preprocess", kInputs);
  return fixture;
}

neat::PreprocessOptions image_entry() {
  neat::PreprocessOptions entry;
  entry.resize.enable = neat::AutoFlag::On;
  return entry;
}

neat::Model::Options image_options() {
  neat::Model::Options options;
  options.preprocess_by_input["image"] = image_entry();
  return options;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void test_option_errors() {
  const auto refused = [](neat::Model::Options options, const char* code, const char* fragment) {
    require_neat_error([&] { neat::Model model(archive().tar_path, options); }, code, fragment);
  };
  auto unknown = image_options();
  unknown.preprocess_by_input["picture"] = image_entry();
  refused(unknown, codes::kOptionOutOfRange,
          "unknown input 'picture' in preprocess_by_input; use one of 'image', 'aux_a', 'aux_b'");
  auto tensor = image_options();
  tensor.preprocess_by_input["image"].kind = neat::InputKind::Tensor;
  refused(tensor, codes::kOptionOutOfRange, "preprocess_by_input['image'] sets kind = Tensor");
  auto quantize = image_options();
  quantize.preprocess_by_input["image"].quantize.enable = neat::AutoFlag::On;
  refused(quantize, codes::kOptionOutOfRange, "preprocess_by_input['image'] sets quantize");
  auto both = image_options();
  both.preprocess.resize.enable = neat::AutoFlag::On;
  refused(both, codes::kOptionOutOfRange,
          "set image preprocessing in preprocess or in preprocess_by_input, not both");
}

void test_model_errors() {
  const auto refused = [](const std::string& path, const std::vector<std::string>& images,
                          const char* fragment,
                          neat::BoxDecodeType decode = neat::BoxDecodeType::Unspecified) {
    neat::Model::Options options;
    options.decode_type = decode;
    for (const auto& name : images)
      options.preprocess_by_input[name] = image_entry();
    require_neat_error([&] { neat::Model model(path, options); }, codes::kPipelineShape, fragment);
  };
  using Layout = sima_test::MlaInputLayout;
  const auto layout = [](const char* tag, const std::vector<sima_test::QuantizedInput>& inputs,
                         Layout kind) {
    return sima_test::quantized_inputs_layout_archive(tag, inputs, kind).tar_path;
  };
  refused(sima_test::detector_with_tensor_input("per_input_two_boxes").tar_path,
          {"images", "aux_a"}, "BoxDecode maps boxes with one image's geometry",
          neat::BoxDecodeType::YoloV8Seg);
  const sima_test::QuantizedInput tokens{"tokens", {1, 4, 8}, 0.25, 0};
  refused(layout("per_input_tokens", {kInputs[0], tokens}, Layout::Separate), {"tokens"},
          "input 'tokens' cannot take image preprocessing: its shape [1,4,8]");
  refused(layout("per_input_direct", kInputs, Layout::LastDirect), {"aux_b"},
          "the model does not prepare it with a cast, quantize or tessellate step of its own");
  refused(layout("per_input_last_direct", kInputs, Layout::LastDirect), {"image"},
          "does not support how this model passes input 'aux_b' to the MLA");
  // The messages name an input as Graph::inputs() does.
  refused(layout("per_input_direct_name",
                 {kInputs[0], {"left_", {1, 4, 4, 1}, 4.0, 0}, {"left", {1, 4, 4, 1}, 4.0, 0}},
                 Layout::LastDirect),
          {"image"}, "does not support how this model passes input 'left_1' to the MLA");
  refused(layout("per_input_partly_packed", kInputs, Layout::LastSeparate), {"image"},
          "does not support how this model passes input");
  refused(layout("per_input_two_casts", kInputs, Layout::LastBf16), {"image"},
          "needs one common conversion for the inputs that it does not list");
  // A packed MLA input has no padding between its parts.
  const sima_test::QuantizedInput narrow{"narrow", {1, 5, 1, 1}, 2.0, 3};
  refused(sima_test::quantized_inputs_archive("per_input_narrow", {kInputs[0], narrow}).tar_path,
          {"image"}, "requires exact unpadded component spans");
}

void test_mixed_model_surface() {
  neat::Model model(archive().tar_path, image_options());
  const auto specs = model.input_specs();
  require(specs.size() == 3U, "a mixed model must report one spec per input");
  require(specs[0].dtypes == std::vector<neat::TensorDType>{neat::TensorDType::UInt8} &&
              specs[0].shape == std::vector<std::int64_t>{-1, -1, 3},
          "the listed input must take an RGB image of any size");
  require(specs[1].shape != std::vector<std::int64_t>{-1, -1, 3},
          "an input that is not listed must keep its tensor spec");
  require_neat_error([&] { (void)model.preprocess(); }, codes::kPipelineShape, "push the inputs");
  require_neat_error([&] { (void)model.build(std::vector<cv::Mat>{cv::Mat()}); },
                     codes::kInputShape, "pass a TensorList");

  // Model::graph() builds one Preproc branch for the image and one for the other inputs.
  neat::Graph graph = model.graph();
  neat::Graph fed;
  neat::InputOptions source;
  source.payload_type = neat::PayloadType::Image;
  fed.add(neat::nodes::Input(source));
  fed.add(graph);
  require_neat_error([&] { (void)fed.build(); }, codes::kPipelineShape,
                     "another node cannot feed them");

  neat::Graph branched;
  branched.connect(graph, neat::nodes::Output("first"));
  branched.connect(graph, neat::nodes::Output("second"));
  require_neat_error([&] { (void)branched.build(); }, codes::kPipelineShape,
                     "cannot be part of a Graph with branches");

  // A 4x4x1 input can take a grayscale image too; aux_b stays a tensor.
  auto two_images = image_options();
  two_images.preprocess_by_input["aux_a"] = image_entry();
  neat::Model gray(archive().tar_path, two_images);
  const auto gray_specs = gray.input_specs();
  require(gray_specs.size() == 3U && gray_specs[1].shape == std::vector<std::int64_t>{-1, -1} &&
              gray_specs[2].shape != std::vector<std::int64_t>{-1, -1},
          "a listed one-channel input must take a grayscale image of any size");
}

void test_defaults_and_json_round_trip() {
  const auto dir = std::filesystem::path(sima_test::make_fixture_temp_dir("per_input_json"));
  neat::Model plain(archive().tar_path);
  plain.graph().save((dir / "plain.json").string());
  require(read_file(dir / "plain.json").find("preprocess_by_input") == std::string::npos,
          "an empty preprocess_by_input must not appear in the saved Graph");

  neat::Model mixed(archive().tar_path, image_options());
  mixed.graph().save((dir / "mixed.json").string());
  const std::string saved = read_file(dir / "mixed.json");
  require(saved.find("\"preprocess_by_input\":{\"image\":{") != std::string::npos,
          "the saved Graph must carry preprocess_by_input");
  neat::Graph::load((dir / "mixed.json").string()).save((dir / "reloaded.json").string());
  require(read_file(dir / "reloaded.json") == saved,
          "preprocess_by_input must survive a save/load round trip");
}

// The option takes the names of Graph::inputs(), which can differ from the ones in the archive.
void test_public_input_names() {
  const auto made = sima_test::quantized_inputs_archive(
      "per_input_names",
      {{"left_", {1, 4, 4, 3}, 0.5, 3}, {"left", {1, 4, 4, 1}, 0.25, -7}, {"Aux", {1, 16}, 2, 0}});
  const auto names = neat::Model(made.tar_path).graph().inputs();
  require(names == std::vector<std::string>{"left", "left_1", "aux"},
          "the fixture needs names that differ from the archive");
  for (std::size_t listed = 0; listed < 2U; ++listed) {
    neat::Model::Options options;
    options.preprocess_by_input[names[listed]] = image_entry();
    const neat::Model model(made.tar_path, options);
    for (std::size_t i = 0; i < 2U; ++i) {
      const auto shape = model.input_specs()[i].shape;
      require((shape.front() == -1) == (i == listed),
              names[listed] + " must select input " + std::to_string(listed));
    }
    const auto dir = std::filesystem::path(sima_test::make_fixture_temp_dir("per_input_names"));
    model.graph().save((dir / "a.json").string());
    const std::string saved = read_file(dir / "a.json");
    require(saved.find("\"preprocess_by_input\":{\"" + names[listed] + "\":{") != std::string::npos,
            "the saved Graph must keep the public name");
    neat::Graph::load((dir / "a.json").string()).save((dir / "b.json").string());
    require(read_file(dir / "b.json") == saved, "a public name must survive a round trip");
  }
  neat::Model::Options unknown;
  unknown.preprocess_by_input["left_"] = image_entry();
  require_neat_error([&] { neat::Model model(made.tar_path, unknown); }, codes::kOptionOutOfRange,
                     "unknown input 'left_' in preprocess_by_input; use one of 'left', 'left_1', "
                     "'aux'");

  const auto single =
      sima_test::quantized_inputs_archive("per_input_one_name", {{"Image", {1, 4, 4, 3}, 0.5, 3}});
  const neat::Model one(single.tar_path, image_options());
  require(one.graph().inputs() == std::vector<std::string>{"image"},
          "one input is named as in Graph::inputs() too");
}

void test_single_input_entry_matches_preprocess() {
  // On a one-input model an entry for that input is the same as Model::Options::preprocess.
  const auto made = sima_test::quantized_inputs_archive("per_input_single", {kInputs.front()});
  neat::Model::Options by_input = image_options();
  neat::Model::Options shared;
  shared.preprocess = image_entry();
  neat::Model a(made.tar_path, by_input);
  neat::Model b(made.tar_path, shared);
  require(a.backend_fragment(neat::Model::Stage::Full) ==
              b.backend_fragment(neat::Model::Stage::Full),
          "a single-input entry must build the same route as preprocess");
}

} // namespace

RUN_TEST("unit_model_per_input_preprocess_test", ([] {
           test_default_lowering_fuses_the_inputs();
           test_isolated_image_input();
           test_option_errors();
           test_model_errors();
           test_mixed_model_surface();
           test_defaults_and_json_round_trip();
           test_public_input_names();
           test_single_input_entry_matches_preprocess();
         }));
