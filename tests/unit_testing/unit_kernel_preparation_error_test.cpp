// A kernel that Scheduler refuses while a node contract is compiled reaches the user with
// its own cause: a device or firmware failure is not a mistake in the stage contract.
#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "model_archive_fixture_utils.h"
#include "nodes/io/Input.h"
#include "nodes/common/Output.h"
#include "nodes/sima/ImageTransform.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "nodes/sima/SimaVoxelize.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/contract/KernelPreparationError.h"
#include "support/bevfusion_kernel_reference.h"
#include "support/mixed_input_model_fixture.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>
#include <simaai/scheduler/client/kernel.h>

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace simaai::neat;
namespace client = simaai::scheduler::client;

// The answer to every EV74 request while it is set, and the one that replaces it after
// the first request.
std::optional<client::Error> refusal;
std::optional<client::Error> next_refusal;
} // namespace

// This definition comes before the one of the Scheduler library, so no EV74 is needed.
namespace simaai::scheduler::client {
Result<KernelExecutable> check_kernel(const KernelRequest& request) {
  if (refusal && request.target == Hardware::EV74) {
    const auto answer = *refusal;
    if (next_refusal)
      refusal = std::exchange(next_refusal, std::nullopt);
    return answer;
  }
  using Check = Result<KernelExecutable> (*)(const KernelRequest&);
  static const auto next = reinterpret_cast<Check>(
      dlsym(RTLD_NEXT, "_ZN6simaai9scheduler6client12check_kernelERKNS1_13KernelRequestE"));
  require(next != nullptr, "Scheduler does not export check_kernel");
  return next(request);
}
} // namespace simaai::scheduler::client

namespace sima_test {
ModelArchiveFixture efficientsam3_fixture(const std::string& tag) {
  std::ifstream seed(test_model_archive_fixture_root_path() / "strict-seeds" /
                     "efficientsam3_mpk.json");
  const std::string mpk((std::istreambuf_iterator<char>(seed)), std::istreambuf_iterator<char>());
  require(!mpk.empty(), "EfficientSAM3 strict seed must be installed");
  auto fixture =
      make_model_archive_fixture(tag, {{"etc/efficientsam3_image_model_mpk.json", mpk}}, false);
  write_mpk_topology_elfs(fixture.root_dir, mpk);
  const std::string archive = "tar -czf " + model_archive_shell_quote(fixture.tar_path) + " -C " +
                              model_archive_shell_quote(fixture.root_dir) + " .";
  require(std::system(archive.c_str()) == 0, "failed to archive the EfficientSAM3 fixture");
  return fixture;
}
} // namespace sima_test

namespace {

client::Error error(client::ErrorCode code, const char* field, const char* message,
                    const char* rule = "") {
  client::Error result{code, field, message};
  result.phase = client::ErrorPhase::ImplementationAdmission;
  result.rule_id = rule;
  return result;
}

const auto kFirmware = error(client::ErrorCode::ExecutionFailed, "capability",
                             "the EV74 firmware has preproc version 8, this library needs 9");
// How Runner reports one operation of another version: only the rule tells it from a
// request that no target supports.
const auto kOperation =
    error(client::ErrorCode::UnsupportedTarget, "preproc.version",
          "unsupported operation semantic revision", "ev74.packet_schema.operation_unavailable");
const auto kNoAccess =
    error(client::ErrorCode::ExecutionFailed, "device",
          "cannot open CVU driver: no access; source=rtsp://user:device-secret@host/path");
const auto kNoHeap =
    error(client::ErrorCode::ExecutionFailed, "allocation", "CMA DMA allocation failed");
const auto kNoAnswer = error(client::ErrorCode::RetirementUnknown, "recovery",
                             "the EV74 did not answer the layout request");
const auto kInvalid =
    error(client::ErrorCode::InvalidRequest, "outputs[0].shape", "the output is too large");
const auto kUnsupported =
    error(client::ErrorCode::UnsupportedImplementation, "inputs[0].dtype", "no FP64 input");

std::string neat_error(const std::function<void()>& call, const char* code,
                       const std::string& name) {
  try {
    call();
  } catch (const NeatError& failure) {
    const std::string text = failure.what();
    require(failure.report().error_code == code, name + ": wrong code: " + text);
    return text;
  } catch (const std::exception& failure) {
    throw std::runtime_error(name + ": not a NeatError: " + failure.what());
  }
  throw std::runtime_error(name + ": the refused kernel was accepted");
}

void require_absent(const std::string& text, const char* part, const std::string& name) {
  require(text.find(part) == std::string::npos, name + ": unexpected '" + part + "' in: " + text);
}

// `legacy` is the text that the node itself gives to the contract compiler.
void require_presentation(const std::function<void()>& call, const std::string& legacy,
                          const std::string& name) {
  constexpr const char* contract_advice = "correct the reported stage contract";

  for (const auto& mismatch : {kFirmware, kOperation}) {
    refusal = mismatch;
    const auto text =
        neat_error(call, error_codes::kKernelUnsupported, name + " " + mismatch.field);
    require_contains(text, "The EV74 firmware does not match the Neat Library", name);
    require_contains(text, "install the complete Core bundle", name);
    require_contains(text, "Reason: " + mismatch.field + ": " + mismatch.message, name);
    require_absent(text, contract_advice, name);
  }

  refusal = kNoAccess;
  auto text = neat_error(call, error_codes::kAcceleratorExecutionFailed, name + " device");
  require_contains(text, "Reason: device: cannot open CVU driver: no access", name);
  require_absent(text, "device-secret", name);
  require_absent(text, contract_advice, name);

  for (const auto& failure : {kNoHeap, kNoAnswer}) {
    refusal = failure;
    text = neat_error(call, error_codes::kAcceleratorExecutionFailed, name + " " + failure.field);
    require_contains(text, "Reason: " + failure.field + ": " + failure.message, name);
    require_absent(text, contract_advice, name);
  }

  for (const auto& mistake : {kInvalid, kUnsupported}) {
    refusal = mistake;
    text = neat_error(call, error_codes::kPipelineShape, name + " request");
    require_contains(text, legacy + mistake.field + ": " + mistake.message, name);
    require_contains(text, contract_advice, name);
  }
  refusal.reset();
}

Graph graph_of(std::shared_ptr<Node> node) {
  Graph graph;
  graph.add(nodes::Input());
  graph.add(std::move(node));
  graph.add(nodes::Output());
  return graph;
}

void graph_builds() {
  const cv::Mat image(48, 64, CV_8UC3, cv::Scalar(1, 2, 3));

  PreprocOptions preproc;
  preproc.set_input_shape({48, 64, 3});
  preproc.input_img_type = preproc.output_img_type = "RGB";
  preproc.set_output_shape({32, 32, 3});
  preproc.scaled_width = preproc.scaled_height = 32;
  preproc.output_dtype = "EVXX_INT8";
  preproc.set_slice_shape({32, 32, 3});
  preproc.q_scale = 0.25;
  preproc.q_zp = 7;
  preproc.tessellate = true;
  preproc.single_output_handoff = true;
  require_presentation(
      [&] { (void)graph_of(nodes::Preproc(preproc)).build(std::vector<cv::Mat>{image}); },
      "processcvu Preproc storage: ", "Preproc");

  // A fused graph collects the errors of its branches; the first cause is kept.
  refusal = kFirmware;
  next_refusal = kInvalid;
  const auto fused = session_test::compile_fused_realtime_contracts_for_test(
      {nodes::Output()}, {{nodes::Preproc(preproc)}, {nodes::Preproc(preproc)}}, {}, {});
  refusal.reset();
  const auto& cause = fused.manifest_diagnostics.preparation_error;
  require(cause && cause->field == "capability", "a fused branch lost its structured error");
  const auto& errors = fused.manifest_diagnostics.errors;
  require(std::any_of(
              errors.begin(), errors.end(),
              [](const auto& text) { return text.find(kInvalid.message) != std::string::npos; }),
          "the second fused branch did not fail with its own error");

  // The same rule for the nodes of one graph.
  std::optional<client::Error> kept;
  ContractCompileInput input;
  input.preparation_error = &kept;
  for (const auto& failure : {kNoHeap, kInvalid})
    internal::keep_kernel_preparation_error(internal::KernelPreparationError("node", failure),
                                            input);
  require(kept && kept->field == "allocation", "a later node replaced the first kernel error");

  ResizeOptions resize;
  resize.width = 32;
  resize.height = 24;
  require_presentation(
      [&] { (void)graph_of(nodes::Resize(resize)).build(std::vector<cv::Mat>{image}); },
      "Image transform ", "Resize");

  const auto cloud = bevfusion_test::reference::voxelize_case();
  auto options = cloud.options;
  options.target = SimaKernelTarget::DSP;
  const auto count = static_cast<std::int64_t>(cloud.points.size() / 4);
  const TensorList points{
      Tensor::from_vector(cloud.points, {count, 4}, TensorMemory::CPU),
      Tensor::from_vector(std::vector<std::int32_t>{cloud.point_count}, {1}, TensorMemory::CPU)};
  require_presentation(
      [&] { (void)graph_of(std::make_shared<SimaVoxelize>(options)).build(points); },
      "voxelize admission failed: ", "SimaVoxelize");
}

// A Model checks its Preproc when the stage options are made, before a graph exists. A Crop
// also makes BoxDecode check the Preproc in front of it.
void model_builds() {
  const auto fixture = sima_test::make_strict_model_archive_fixture(
      "kernel_preparation_error", {}, true, "yolo_v9c_seg", /*include_topology_artifacts=*/true);
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.resize.enable = AutoFlag::On;
  options.preprocess.resize.width = options.preprocess.resize.height = 640;
  options.preprocess.resize.mode = ResizeMode::Crop;
  options.decode_type = BoxDecodeType::YoloV8Seg;
  const Model model(fixture.tar_path, options);

  refusal = kFirmware;
  auto text = neat_error([&] { (void)PreprocOptions(model); }, error_codes::kKernelUnsupported,
                         "Model firmware");
  require_contains(text, "The EV74 firmware does not match the Neat Library", "Model");
  refusal = kInvalid;
  try {
    (void)PreprocOptions(model);
    throw std::runtime_error("Model: the refused request was accepted");
  } catch (const std::invalid_argument& failure) {
    require(std::string(failure.what()) ==
                "processcvu Preproc storage: outputs[0].shape: the output is too large",
            std::string("Model: the text of a wrong request changed: ") + failure.what());
  }
  refusal.reset();

  const auto require_kept_cause = [](const std::vector<std::shared_ptr<Node>>& nodes,
                                     const ContractCompileInput& input, const std::string& name) {
    pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
    refusal = kFirmware;
    (void)compile_node_contracts(nodes, input, &diagnostics);
    refusal.reset();
    require(diagnostics.errors.size() == 1U &&
                diagnostics.errors[0].find("SimaBoxDecode: upstream preprocessing: the EV74") !=
                    std::string::npos,
            name + ": BoxDecode did not check the Preproc in front of it");
    require(diagnostics.preparation_error && diagnostics.preparation_error->field == "capability",
            name + ": the contract compiler lost the structured error");
  };
  auto nodes = internal::ModelAccess::build_public_route_nodes(model, {});
  auto input = model.input_appsrc_options(false);
  input.width = 1280;
  input.height = 720;
  input.format = FormatTag::RGB;
  nodes.insert(nodes.begin(), nodes::Input(input));
  require_kept_cause(nodes, {}, "SimaBoxDecode");

  const auto sam = sima_test::efficientsam3_fixture("kernel_preparation_error_sam");
  Model::Options sam_options;
  sam_options.preprocess.kind = InputKind::Tensor;
  sam_options.preprocess.enable = AutoFlag::Off;
  sam_options.decode_type = BoxDecodeType::EfficientSam3;
  sam_options.top_k = 5;
  sam_options.score_threshold = 0.5f;
  const Model sam_model(sam.tar_path, sam_options);
  nodes = internal::ModelAccess::build_public_inference_nodes(sam_model);
  nodes.push_back(nodes::SimaBoxDecode(sam_model, BoxDecodeType::EfficientSam3, 0.5, 0.0, 5));
  const PreprocOptions upstream(model);
  ContractCompileInput context;
  context.upstream_preprocess = upstream.compiled_contract.get();
  Sample sample;
  sample.kind = SampleKind::TensorSet;
  sample.tensors = {
      Tensor::from_vector(std::vector<float>(1008 * 1008 * 3), {1, 1008, 1008, 3},
                          TensorMemory::CPU),
      Tensor::from_vector(std::vector<float>(17 * 256), {1, 17, 256}, TensorMemory::CPU)};
  context.ingress.ingress_sample = sample;
  require_kept_cause(nodes, context, "Segment Anything");
}

// preprocess_by_input makes one Preproc per listed input.
void per_input_model_builds() {
  const auto fixture = sima_test::detector_with_tensor_input("kernel_preparation_error_per_input");
  Model::Options options;
  options.preprocess_by_input["images"].resize.enable = AutoFlag::On;
  refusal = kFirmware;
  const auto text = neat_error([&] { Model(fixture.tar_path, options); },
                               error_codes::kKernelUnsupported, "per-input Model firmware");
  refusal.reset();
  require_contains(text, "install the complete Core bundle", "per-input Model");
}

} // namespace

RUN_TEST("unit_kernel_preparation_error_test", ([] {
           graph_builds();
           model_builds();
           per_input_model_builds();
         }));
