#include "nodes/sima/Preproc.h"
#include "nodes/sima/internal/ImageTransformPolicy.h"
#include "pipeline/internal/contract/CompiledNodeContract.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/sima/PreprocFrameAdapter.h"
#include "test_main.h"

#include <simaai/scheduler/testing/probe.h>

#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

// A Preproc step reaches the kernel from the step alone: each of its fields changes the prepared
// request, no legacy option does, and this release refuses the steps it cannot run.
namespace {
using namespace simaai::neat;
using internal::PreprocStep;
namespace core = pipeline_internal::sima;
namespace lower = core::kernel_lowering;
namespace rt = simaai::scheduler::client;
namespace probe = simaai::scheduler::testing;

constexpr int kInputHeight = 12, kInputWidth = 16;

template <class T> T take(rt::Result<T> result, const std::string& what) {
  if (auto* e = std::get_if<rt::Error>(&result))
    throw std::runtime_error(what + ": " + e->field + ": " + e->message);
  return std::get<T>(std::move(result));
}

// A crop placed with padding on the left and top, normalized to BF16.
PreprocStep identity_step() {
  PreprocStep step;
  step.sampler = PreprocStep::Sampler::Identity;
  step.source = {3, 2, 8, 6};
  step.destination = {2, 3, 8, 6};
  step.height = 9;
  step.width = 10;
  step.mean = std::array{0.5F, 0.5F, 0.5F};
  step.divisor = std::array{0.5F, 0.5F, 0.5F};
  return step;
}

// The resize-with-padding case of LeRobot's cameras: the whole frame, FP32 bilinear.
PreprocStep bilinear_step() {
  auto step = identity_step();
  step.sampler = PreprocStep::Sampler::BilinearFp32;
  step.source = {0, 0, kInputWidth, kInputHeight};
  step.rescale_divisor = 255.0F;
  return step;
}

OutputSpec rgb_input() {
  OutputSpec spec;
  spec.media_type = "video/x-raw";
  spec.format = "RGB";
  spec.dtype = "UInt8";
  spec.width = kInputWidth;
  spec.height = kInputHeight;
  spec.depth = 3;
  return spec;
}

// The payload a Graph prepares for a step node on an RGB input.
core::ProcessCvuStagePayload step_payload(const PreprocStep& step) {
  auto node = internal::preproc_step_node(step, "step");
  auto* preproc = dynamic_cast<Preproc*>(node.get());
  require(preproc != nullptr, "a step node must be a Preproc node");
  const auto out = preproc->output_spec(rgb_input());
  require(out.width == step.width && out.height == step.height,
          "a step node must publish the step's canvas");
  require(out.dtype == (step.output == PreprocStep::Output::BFloat16 ? "BFloat16" : "UInt8"),
          "a step node must publish the step's output type");
  CompiledNodeContract compiled;
  std::string error;
  require(preproc->compile_node_contract({}, &compiled, &error), "step compilation: " + error);
  return compiled.processcvu->payload;
}

class StepProbe : public probe::AdapterProbe {
public:
  explicit StepProbe(std::shared_ptr<lower::PreprocFrameAdapter> adapter)
      : probe::AdapterProbe(adapter, adapter->initial_executable()) {}
};

// The control packet the kernel receives for one frame of `payload`.
probe::Packet packet(const core::ProcessCvuStagePayload& payload) {
  auto adapter = take(lower::PreprocFrameAdapter::check(
                          std::make_shared<const core::ProcessCvuStagePayload>(payload)),
                      "check");
  auto stage = std::make_shared<StepProbe>(adapter);
  auto capture = std::make_shared<probe::Capture>();
  capture->maximum_abi = std::numeric_limits<std::uint32_t>::max();
  probe::Options options;
  options.capture = capture;
  if (auto e = stage->prepare(std::move(options)))
    throw std::runtime_error("prepare: " + e->field + ": " + e->message);
  auto* input = gst_buffer_new_allocate(nullptr, kInputHeight * kInputWidth * 3, nullptr);
  auto* meta = gst_structure_new_empty("step");
  probe::Binding binding;
  if (auto e = stage->bind(input, probe::Storage{}, binding, meta))
    throw std::runtime_error("bind: " + e->field + ": " + e->message);
  const auto bytes = binding.operation->output_requirements(0).storage_bytes;
  binding.outputs.push_back({std::make_shared<probe::Owner>(bytes, 0x200000), 0, bytes});
  auto done =
      stage->session().executor(0)->submit(*binding.operation, binding.inputs, binding.outputs);
  if (auto e = done.wait())
    throw std::runtime_error("submit: " + e->field + ": " + e->message);
  gst_structure_free(meta);
  gst_buffer_unref(input);
  require(!capture->packet.empty(), "no Preproc packet captured");
  return capture->packet;
}

// Each field changes the request the kernel receives.
template <class Change>
void differs(const PreprocStep& base_step, const char* field, Change change) {
  auto step = base_step;
  change(step);
  require(packet(step_payload(step)).payload != packet(step_payload(base_step)).payload,
          std::string("the step's ") + field + " does not reach the kernel");
}

void each_field_reaches_the_kernel() {
  const auto base = identity_step();
  differs(base, "source", [](PreprocStep& s) { s.source = {0, 0, 8, 6}; });
  differs(base, "destination", [](PreprocStep& s) { s.destination = {0, 0, 8, 6}; });
  differs(base, "padding", [](PreprocStep& s) { s.padding = {1, 2, 3}; });
  differs(base, "mean", [](PreprocStep& s) { s.mean = std::array{0.25F, 0.5F, 0.5F}; });
  differs(base, "divisor", [](PreprocStep& s) { s.divisor = std::array{0.5F, 0.25F, 0.5F}; });
}

// The FP32 sampler and the rescale divisor need the Preproc kernel of this release's Kernels.
void exact_resize_reaches_the_kernel() {
  const auto base = bilinear_step();
  differs(base, "sampler", [](PreprocStep& s) {
    s.sampler = PreprocStep::Sampler::Identity;
    s.source = {3, 2, 8, 6};
  });
  differs(base, "rescale_divisor", [](PreprocStep& s) { s.rescale_divisor = 127.0F; });
  differs(base, "destination", [](PreprocStep& s) { s.destination = {0, 0, 10, 9}; });
}

void legacy_options_do_not_reach_a_step() {
  const auto payload = step_payload(identity_step());
  const auto expected = packet(payload);
  auto legacy = payload;
  legacy.scaling_type = "NEAREST";
  legacy.padding_type = "BOTTOMRIGHT";
  legacy.pad_value = 7;
  legacy.aspect_ratio = 1;
  legacy.normalize = 1;
  legacy.channel_mean = {0.1F, 0.2F, 0.3F};
  legacy.channel_stddev = {0.4F, 0.5F, 0.6F};
  legacy.rescale_factor = 0.5F;
  legacy.floating_conversion = PreprocFloatingConversion::Legacy;
  require(packet(legacy).payload == expected.payload,
          "a legacy Preproc option changed a step's request");
}

void refusals() {
  const auto refused = [](PreprocStep step, const std::string& reason) {
    const auto found = internal::unsupported_preproc_step(step, kInputHeight, kInputWidth);
    require(found.has_value(), "a step this release cannot run was accepted: " + reason);
    require_contains(*found, reason, "unexpected refusal");
    auto payload = step_payload(identity_step());
    auto policy = *payload.image_transform;
    policy.step = step;
    payload.image_transform = std::make_shared<const internal::ImageTransformPolicy>(policy);
    const auto checked = lower::PreprocFrameAdapter::check_policy(payload);
    require(std::holds_alternative<rt::Error>(checked) &&
                std::get<rt::Error>(checked).message.find(reason) != std::string::npos,
            "the adapter ran a step this release cannot run: " + reason);
  };
  require(!internal::unsupported_preproc_step(identity_step(), kInputHeight, kInputWidth),
          "a supported step was refused");
  auto step = identity_step();
  step.sampler = PreprocStep::Sampler::AreaOpenCv;
  refused(step, "the area_opencv sampler is not available through Preproc in this Neat release");
  step = identity_step();
  step.sampler = PreprocStep::Sampler::BicubicAntialiasedQ15;
  refused(step, "the bicubic_antialiased_q15 sampler is not available");
  step = identity_step();
  step.sampler = PreprocStep::Sampler::BicubicAntialiasedQ22;
  refused(step, "the bicubic_antialiased_q22 sampler is not available");
  step = identity_step();
  step.output = PreprocStep::Output::UInt8;
  refused(step, "UInt8 step output is not available through Preproc in this Neat release");
  step = identity_step();
  step.patches = PreprocStep::Patches{16, 2, 2, PreprocStep::PatchOrder::ChannelMajor};
  refused(step, "patch-ordered output is not available through Preproc in this Neat release");
  step = identity_step();
  step.source = {-2, 0, kInputWidth + 4, kInputHeight};
  refused(step, "a source rectangle reaching outside its 16 x 12 input is not available");
}

void mode_and_step_agree() {
  auto payload = step_payload(identity_step());
  auto policy = *payload.image_transform;
  policy.step.reset();
  payload.image_transform = std::make_shared<const internal::ImageTransformPolicy>(policy);
  require(std::holds_alternative<rt::Error>(lower::PreprocFrameAdapter::check_policy(payload)),
          "the Step mode without a step was accepted");
  policy = *step_payload(identity_step()).image_transform;
  policy.mode = internal::ImageTransformMode::Normalization;
  payload.image_transform = std::make_shared<const internal::ImageTransformPolicy>(policy);
  require(std::holds_alternative<rt::Error>(lower::PreprocFrameAdapter::check_policy(payload)),
          "a step under another mode was accepted");
}

} // namespace

RUN_TEST("unit_preproc_step_lowering_test", ([] {
           gst_init(nullptr, nullptr);
           refusals();
           mode_and_step_agree();
           each_field_reaches_the_kernel();
           legacy_options_do_not_reach_a_step();
           exact_resize_reaches_the_kernel();
         }));
