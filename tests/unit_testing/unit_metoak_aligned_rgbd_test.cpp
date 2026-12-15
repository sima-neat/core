#include <neat.h>
#include "pipeline/internal/contract/CompiledNodeContract.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/sima/CanonicalKernelLowering.h"
#include "pipeline/internal/sima/ContractRender.h"
#include "pipeline/internal/sima/StageMemoryPolicy.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <array>
#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace n = simaai::neat;
namespace si = n::pipeline_internal::sima;
namespace client = simaai::scheduler::client;

namespace {
struct Geometry {
  int isp_width, isp_height, width, disp_height, out_height;
};
n::MetoakAlignedRgbdOptions options_for(const Geometry& g) {
  n::MetoakAlignedRgbdOptions options;
  options.isp_width = g.isp_width;
  options.isp_height = g.isp_height;
  options.width = g.width;
  options.disp_height = g.disp_height;
  options.out_height = g.out_height;
  return options;
}
void check_contract(const Geometry& g) {
  auto options = options_for(g);
  options.num_buffers = 4;
  n::MetoakAlignedRgbd node(options);
  require(n::nodes::MetoakAlignedRgbd(options)->kind() == "MetoakAlignedRgbd", "public factory");
  require(node.element_names(2) == std::vector<std::string>{"n2_metoak_aligned_rgbd"},
          "stable name");
  require(options.summary().find("graph_id=") == std::string::npos, "no legacy dispatch ID");
  const auto definition = node.contract_definition();
  require(definition.inputs.size() == 4 && definition.outputs.size() == 4, "fixed arity");
  require(definition.inputs[0].port_id == "isp_src" &&
              definition.inputs[2].port_id == "params_src" &&
              definition.inputs[3].port_id == "state_src" &&
              definition.outputs[1].port_id == "depth_dst" &&
              definition.outputs[3].port_id == "state_dst",
          "canonical names");

  n::ContractCompileInput input;
  n::CompiledNodeContract compiled;
  std::string error;
  require(node.compile_node_contract(input, &compiled, &error), error);
  require(compiled.native_execution_capacity == 4U, "explicit buffer depth");
  require(compiled.processcvu.has_value(), "compiled semantic contract");
  const auto& runtime = compiled.processcvu->runtime_contract;
  const std::array<std::string, 4> in_types{"UINT8", "UINT16", "UINT8", "UINT8"};
  const std::array<std::string, 4> out_types{"UINT8", "UINT16", "FP32", "UINT8"};
  require(runtime.logical_inputs.size() == 4 && runtime.logical_outputs.size() == 4,
          "all ports retained");
  for (std::size_t i = 0; i < in_types.size(); ++i)
    require(runtime.logical_inputs[i].dtype == in_types[i], "heterogeneous input dtype");
  for (std::size_t i = 0; i < out_types.size(); ++i)
    require(runtime.logical_outputs[i].dtype == out_types[i], "heterogeneous output dtype");
  require(compiled.processcvu->exposed_view.primary_output_name == "depth_dst",
          "depth is primary, not exclusive");

  n::InputOptions source;
  source.payload_type = n::PayloadType::Tensor;
  source.memory_policy = sima_test::legacy_input_policy::Cma;
  source.width = source.max_width = g.isp_width;
  source.height = source.max_height = g.isp_height;
  const std::vector<std::shared_ptr<n::Node>> nodes{
      n::nodes::Input(source), n::nodes::MetoakAlignedRgbd(options), n::nodes::Output()};
  si::ManifestBuildDiagnostics diagnostics;
  const auto contracts = n::compile_node_contracts(nodes, input, &diagnostics);
  require(contracts.fully_renderable && contracts.stages.size() == 1 && diagnostics.errors.empty(),
          "Input/MetoakAlignedRgbd/Output contract compilation");
  auto manifest = n::render_manifest_from_compiled_contracts(contracts, input, &diagnostics);
  require(manifest.has_value() && diagnostics.errors.empty(), "manifest render");
  auto failure = si::prepare_kernel_stage_recipes(&*manifest, {}, {}, {}, {});
  require(!failure, failure ? failure->field + ": " + failure->message : "recipe");
  si::finalize_pipeline_storage(*manifest);
  failure = si::finalize_stage_publications(&*manifest);
  require(!failure, failure ? failure->field + ": " + failure->message : "publication");
  const auto& stage = manifest->stages.front();
  require(stage.frame_layout && stage.tensor_publication && stage.native_kernel,
          "finalized typed stage");
  require(stage.frame_layout->inputs.size() == 4, "all public input views are bound");
  for (std::size_t i = 0; i < stage.frame_layout->inputs.size(); ++i) {
    const auto& route = stage.frame_layout->inputs[i];
    const auto* binding = std::get_if<client::PhysicalBinding>(&route.source);
    require(
        binding && binding->pad == 0 && binding->binding_index == i && binding->byte_offset == 0 &&
            route.view_offset == 0 && binding->size_bytes == runtime.logical_inputs[i].size_bytes,
        "public tensor offsets must come from each frame's binding table, not allocation starts");
  }
  const auto& member = stage.native_kernel->members.front();
  require(member.inputs.size() == 4 && member.outputs.size() == 4, "typed member arity");
  auto inspection = client::inspect_kernel(member.executable);
  require(std::holds_alternative<client::KernelInspection>(inspection), "kernel inspection");
  const auto& checked = std::get<client::KernelInspection>(inspection);
  require(checked.inputs()[1].dtype == client::DType::UInt16 &&
              checked.outputs()[1].dtype == client::DType::UInt16,
          "unsigned numerical authority");
  require(checked.inputs()[0].shape == std::vector<std::int64_t>{g.isp_height, g.isp_width, 2} &&
              checked.inputs()[2].shape == std::vector<std::int64_t>{208} &&
              checked.inputs()[3].shape ==
                  std::vector<std::int64_t>{std::int64_t{3} * g.disp_height * g.width} &&
              checked.outputs()[2].shape == std::vector<std::int64_t>{g.out_height, g.width, 3} &&
              checked.outputs()[3].shape == checked.inputs()[3].shape,
          "raw frame, parameter block, state and output ranks");
  require(stage.logical_outputs.size() == 4,
          "color, XYZ and the temporal state must not disappear behind primary depth");

  auto bad = stage;
  bad.processcvu.input_tensors[1] =
      si::AuthoredTensorDescriptor(bad.processcvu.input_tensors[1].descriptor(), "INT16");
  require(std::holds_alternative<client::Error>(si::kernel_lowering::check_visual_stage(bad)),
          "signed disparity must be rejected, not reinterpreted");
  bad = stage;
  bad.processcvu.resolved_exec_backend = "A65";
  require(std::holds_alternative<client::Error>(si::kernel_lowering::check_visual_stage(bad)),
          "no CPU fallback");
  bad = stage;
  bad.processcvu.batch_size = 2;
  require(std::holds_alternative<client::Error>(si::kernel_lowering::check_visual_stage(bad)),
          "batch one");
}
bool rejected(const n::MetoakAlignedRgbdOptions& options) {
  try {
    (void)n::MetoakAlignedRgbd(options).contract_definition();
  } catch (const std::runtime_error&) {
    return true;
  }
  return false;
}
void invalid_options() {
  const Geometry valid{36, 20, 18, 10, 14};
  require(!rejected(options_for(valid)), "valid geometry");
  for (const auto& g : std::array<Geometry, 10>{{{0, 20, 18, 10, 14},
                                                 {35, 20, 18, 10, 14},
                                                 {4098, 20, 18, 10, 14},
                                                 {36, 7, 18, 10, 14},
                                                 {36, 1537, 18, 10, 14},
                                                 {36, 20, 7, 10, 14},
                                                 {36, 20, 642, 10, 14},
                                                 {36, 20, 18, 7, 14},
                                                 {36, 20, 18, 10, 7},
                                                 {36, 20, 18, 10, 1537}}})
    require(rejected(options_for(g)), "invalid geometry rejected before device use");
  auto renamed = options_for(valid);
  renamed.params_name = "other";
  require(rejected(renamed), "preserve canonical-name contract");
  auto negative = options_for(valid);
  negative.num_buffers = -1;
  require(rejected(negative), "negative execution depth");
}
void parameter_layout() {
  // The parameter tensor is the kernel's frame-parameter layout, byte for byte.
  static_assert(sizeof(n::MetoakAlignedRgbdParams) == 208);
  static_assert(offsetof(n::MetoakAlignedRgbdParams, depth_cx) == 20);
  static_assert(offsetof(n::MetoakAlignedRgbdParams, color_align_zoom) == 52);
  static_assert(offsetof(n::MetoakAlignedRgbdParams, isp_pixel_order) == 64);
  static_assert(offsetof(n::MetoakAlignedRgbdParams, temporal_reset) == 196);
  const n::MetoakAlignedRgbdParams defaults;
  require(defaults.version == 1 && defaults.size_bytes == 208 && defaults.disparity_scale == 32 &&
              defaults.depth_pad_top_rows == -1 && defaults.color_r[0] == 1 &&
              defaults.color_r[4] == 1 && defaults.color_r[8] == 1 && !defaults.reserved[0] &&
              !defaults.reserved[1],
          "parameter defaults");
  require(defaults.bf_mm == 0 && defaults.isp_eye_width == 0,
          "calibration has no default and must be filled");
}
} // namespace
int main() {
  try {
    parameter_layout();
    invalid_options();
    for (const auto& g : std::array<Geometry, 5>{{{16, 8, 8, 8, 8},
                                                  {36, 20, 18, 10, 14},
                                                  {64, 40, 32, 24, 16},
                                                  {1280, 480, 640, 360, 480},
                                                  {4096, 1536, 640, 1536, 1536}}})
      check_contract(g);
    std::cout << "PASS MetoakAlignedRgbd API, typed contracts, publication and negative "
                 "controls\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
