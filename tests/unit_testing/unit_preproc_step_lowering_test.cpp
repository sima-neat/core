#include "nodes/sima/Preproc.h"
#include "nodes/sima/internal/ImageTransformPolicy.h"
#include "pipeline/internal/contract/CompiledNodeContract.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "pipeline/internal/sima/PreprocFrameAdapter.h"
#include "test_main.h"

#include <gst/video/video.h>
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

// An exact sampler writing a patch table: an 8 x 8 canvas of 2 x 2 patches, merged 2 x 2, two
// frames, channel-major: [16, 24].
PreprocStep patch_step(PreprocStep::Sampler sampler) {
  PreprocStep step;
  step.sampler = sampler;
  step.source = {0, 0, kInputWidth, kInputHeight};
  step.destination = {0, 0, 8, 8};
  step.height = 8;
  step.width = 8;
  step.mean = std::array{127.5F, 127.5F, 127.5F};
  step.divisor = std::array{127.5F, 127.5F, 127.5F};
  step.patches = PreprocStep::Patches{2, 2, 2, PreprocStep::PatchOrder::ChannelMajor};
  return step;
}

OutputSpec rgb_input(int height = kInputHeight, int width = kInputWidth) {
  OutputSpec spec;
  spec.media_type = "video/x-raw";
  spec.format = "RGB";
  spec.dtype = "UInt8";
  spec.width = width;
  spec.height = height;
  spec.depth = 3;
  return spec;
}

// The payload a Graph prepares for a step node on an RGB input.
core::ProcessCvuStagePayload step_payload(const PreprocStep& step, int height = kInputHeight,
                                          int width = kInputWidth) {
  auto node = internal::preproc_step_node(step, "step");
  auto* preproc = dynamic_cast<Preproc*>(node.get());
  require(preproc != nullptr, "a step node must be a Preproc node");
  const auto out = preproc->output_spec(rgb_input(height, width));
  const auto shape = internal::preproc_step_output_shape(step);
  require(out.width == shape[1] && out.height == shape[0],
          "a step node must publish the step's canvas or patch table");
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

// The control packet the kernel receives for one frame of `payload`. The frame is what the chain
// delivers: dense rows of width * 3 bytes with a GstVideoMeta stating that pitch (a pushed image
// and a step's UInt8 output carry one). `input_bytes` receives the span the kernel reads.
probe::Packet packet(const core::ProcessCvuStagePayload& payload, int height = kInputHeight,
                     int width = kInputWidth, std::size_t* output_bytes = nullptr,
                     std::size_t* input_bytes = nullptr) {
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
  const auto frame_bytes = std::size_t(height) * width * 3;
  auto* input = gst_buffer_new_allocate(nullptr, frame_bytes, nullptr);
  gsize offsets[GST_VIDEO_MAX_PLANES] = {0};
  gint strides[GST_VIDEO_MAX_PLANES] = {width * 3};
  require(gst_buffer_add_video_meta_full(input, GST_VIDEO_FRAME_FLAG_NONE, GST_VIDEO_FORMAT_RGB,
                                         guint(width), guint(height), 1, offsets, strides),
          "the frame's video meta");
  auto* meta = gst_structure_new_empty("step");
  probe::Binding binding;
  if (auto e = stage->bind(input, probe::Storage{}, binding, meta))
    throw std::runtime_error("bind: " + e->field + ": " + e->message);
  const auto bytes = binding.operation->output_requirements(0).storage_bytes;
  if (output_bytes)
    *output_bytes = bytes;
  if (input_bytes)
    *input_bytes = binding.inputs.empty() ? 0 : binding.inputs.front().length_bytes;
  // Above the probe's input owner (1 MiB) and any frame these cases use.
  binding.outputs.push_back({std::make_shared<probe::Owner>(bytes, 0x10000000), 0, bytes});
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
  const auto accepted = [](PreprocStep step, const char* what) {
    require(!internal::unsupported_preproc_step(step, kInputHeight, kInputWidth),
            std::string("Core refused a step it can state: ") + what);
  };
  accepted(identity_step(), "identity");
  auto step = identity_step();
  step.sampler = PreprocStep::Sampler::AreaOpenCv;
  step.output = PreprocStep::Output::UInt8;
  accepted(step, "UInt8 output");
  step.source = {-2, 0, kInputWidth + 4, kInputHeight};
  accepted(step, "a source reaching outside the input");
  step = patch_step(PreprocStep::Sampler::BicubicAntialiasedQ15);
  accepted(step, "patches");
  // What Core cannot state: a UInt8 patch table, and patches that do not tile the canvas.
  step.output = PreprocStep::Output::UInt8;
  refused(step, "UInt8 patch-ordered output is not available through Preproc in this Neat release");
  step = patch_step(PreprocStep::Sampler::BicubicAntialiasedQ15);
  step.patches->size = 3;
  refused(step, "patches of 3 x 3 (2 frames) that do not tile a 8 x 8 canvas are not available");
  step.patches->size = 0;
  refused(step, "patches of 0 x 0 (2 frames) that do not tile a 8 x 8 canvas are not available");
  step.patches->size = 2;
  step.patches->temporal = 0;
  refused(step, "patches of 2 x 2 (0 frames) that do not tile a 8 x 8 canvas are not available");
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

// The compiled contract of a step node on an RGB input of `height` x `width`.
CompiledNodeContract compiled_step(const PreprocStep& step, int height, int width) {
  auto node = internal::preproc_step_node(step, "step");
  auto* preproc = dynamic_cast<Preproc*>(node.get());
  (void)preproc->output_spec(rgb_input(height, width));
  CompiledNodeContract compiled;
  std::string error;
  require(preproc->compile_node_contract({}, &compiled, &error), "step compilation: " + error);
  return compiled;
}

// A patch step publishes the rank-2 table [patches, values per patch] in BF16, densely: the node's
// output and the compiled contract agree on its shape and bytes.
void patch_table_is_the_output() {
  struct Case {
    PreprocStep::Patches patches;
    int rows, values;
  };
  for (const auto& c : {Case{{2, 2, 2, PreprocStep::PatchOrder::ChannelMajor}, 16, 24},
                        Case{{4, 1, 1, PreprocStep::PatchOrder::PixelMajor}, 4, 48}}) {
    auto step = patch_step(PreprocStep::Sampler::BicubicAntialiasedQ15);
    step.patches = c.patches;
    const auto bytes = std::size_t(c.rows) * std::size_t(c.values) * 2U;
    auto node = internal::preproc_step_node(step, "step");
    const auto out = dynamic_cast<Preproc&>(*node).output_spec(rgb_input());
    require(out.height == c.rows && out.width == c.values && out.depth == 1 &&
                out.dtype == "BFloat16" && out.layout == "HW" && out.byte_size == bytes,
            "a patch step's node does not publish its table");
    const auto compiled = compiled_step(step, kInputHeight, kInputWidth);
    const auto& payload = compiled.processcvu->payload;
    require(payload.output_shapes.size() == 1 &&
                payload.output_shapes[0] == std::vector<int>{c.rows, c.values},
            "a patch step's payload does not carry its table");
    const auto& logical = compiled.processcvu->runtime_contract.logical_outputs;
    require(logical.size() == 1 && logical[0].size_bytes == bytes &&
                logical[0].shape == std::vector<std::int64_t>{c.rows, c.values},
            "a patch step's compiled contract does not carry its table");
  }
}

void patch_fields_reach_the_kernel() {
  const auto base = patch_step(PreprocStep::Sampler::BicubicAntialiasedQ15);
  std::size_t bytes = 0;
  (void)packet(step_payload(base), kInputHeight, kInputWidth, &bytes);
  require(bytes == 16U * 24U * 2U, "the kernel's patch table differs from the published one");
  differs(base, "patch size", [](PreprocStep& s) {
    s.patches->size = 4;
    s.patches->merge = 1;
  });
  differs(base, "patch merge", [](PreprocStep& s) { s.patches->merge = 1; });
  differs(base, "patch temporal", [](PreprocStep& s) { s.patches->temporal = 1; });
  auto single = base;
  single.patches->temporal = 1;
  differs(single, "patch order",
          [](PreprocStep& s) { s.patches->order = PreprocStep::PatchOrder::PixelMajor; });
}

// The exact samplers, UInt8 output, and a source reaching outside the input, which reaches the
// kernel as a one-record source list whose outside pixels read the padding.
void exact_samplers_reach_the_kernel() {
  PreprocStep base;
  base.sampler = PreprocStep::Sampler::AreaOpenCv;
  base.source = {0, 0, kInputWidth, kInputHeight};
  base.destination = {0, 0, 8, 6};
  base.height = 6;
  base.width = 8;
  base.output = PreprocStep::Output::UInt8;
  (void)packet(step_payload(base));
  differs(base, "sampler", [](PreprocStep& s) {
    s.sampler = PreprocStep::Sampler::BicubicAntialiasedQ15;
    s.output = PreprocStep::Output::BFloat16;
  });
  auto q15 = base;
  q15.sampler = PreprocStep::Sampler::BicubicAntialiasedQ15;
  q15.output = PreprocStep::Output::BFloat16;
  differs(q15, "sampler",
          [](PreprocStep& s) { s.sampler = PreprocStep::Sampler::BicubicAntialiasedQ22; });
  differs(base, "output", [](PreprocStep& s) { s.output = PreprocStep::Output::BFloat16; });
  auto outside = base;
  outside.source = {0, -2, kInputWidth, kInputWidth};
  differs(outside, "padding outside the input", [](PreprocStep& s) { s.padding = {1, 2, 3}; });
  differs(outside, "source outside the input", [](PreprocStep& s) { s.source[1] = -3; });
}

// GR00T's recipes at their packages' sizes (policy_contract.json): N1.7, 480 x 640 frames, three
// steps; N1.6, 256 x 256 frames, two steps; and a letterboxed 480 x 640 first step, whose source
// reaches 80 rows above and below the frame. The last step's kernel output is the encoder input.
// N1.7's middle images are 341 and 340 pixels wide: rows of 1023 and 1020 bytes. Each step reads
// dense rows, and a step reads exactly the bytes the step before it writes. First steps on cameras
// whose rows are odd or not a multiple of 4 bytes (333 x 250 and 1023 x 577) read dense rows too.
void gr00t_chains_reach_the_kernel() {
  const auto area = [](std::array<std::int32_t, 4> source, int height, int width) {
    PreprocStep step;
    step.sampler = PreprocStep::Sampler::AreaOpenCv;
    step.source = source;
    step.destination = {0, 0, width, height};
    step.height = height;
    step.width = width;
    step.output = PreprocStep::Output::UInt8;
    return step;
  };
  const auto encoder = [](PreprocStep::Sampler sampler, int input, int height, int width,
                          PreprocStep::Patches patches) {
    PreprocStep step;
    step.sampler = sampler;
    step.source = {0, 0, input, 256};
    step.destination = {0, 0, width, height};
    step.height = height;
    step.width = width;
    step.mean = std::array{127.5F, 127.5F, 127.5F};
    step.divisor = std::array{127.5F, 127.5F, 127.5F};
    step.patches = patches;
    return step;
  };
  struct Chain {
    const char* name;
    int height, width;
    std::vector<PreprocStep> steps;
    std::size_t bytes;
  };
  const std::vector<Chain> chains{
      {"GR00T N1.7",
       480,
       640,
       {area({0, 0, 640, 480}, 256, 341), area({9, 6, 323, 243}, 256, 340),
        encoder(PreprocStep::Sampler::BicubicAntialiasedQ15, 340, 256, 352,
                {16, 2, 2, PreprocStep::PatchOrder::ChannelMajor})},
       352U * 1536U * 2U},
      {"GR00T N1.6",
       256,
       256,
       {area({6, 6, 243, 243}, 256, 256),
        encoder(PreprocStep::Sampler::BicubicAntialiasedQ22, 256, 252, 252,
                {14, 1, 1, PreprocStep::PatchOrder::PixelMajor})},
       324U * 588U * 2U},
      {"letterboxed 480 x 640", 480, 640, {area({0, -80, 640, 640}, 256, 256)}, 256U * 256U * 3U},
      {"333 x 250 camera", 333, 250, {area({0, 0, 250, 333}, 256, 192)}, 256U * 192U * 3U},
      {"1023 x 577 camera", 1023, 577, {area({0, 0, 577, 1023}, 256, 144)}, 256U * 144U * 3U},
  };
  for (const auto& chain : chains) {
    int height = chain.height, width = chain.width;
    std::size_t bytes = 0, read = 0;
    for (const auto& step : chain.steps) {
      require(!internal::unsupported_preproc_step(step, height, width),
              std::string(chain.name) + ": Core refused a step");
      const auto written = bytes;
      (void)packet(step_payload(step, height, width), height, width, &bytes, &read);
      const auto dense = std::size_t(height) * width * 3;
      require(read == dense, std::string(chain.name) + ": a " + std::to_string(height) + " x " +
                                 std::to_string(width) + " step reads " + std::to_string(read) +
                                 " bytes, not its dense frame's " + std::to_string(dense));
      require(written == 0 || written == read,
              std::string(chain.name) + ": a step reads " + std::to_string(read) +
                  " bytes; the step before it writes " + std::to_string(written));
      height = step.height;
      width = step.width;
    }
    require(bytes == chain.bytes, std::string(chain.name) + ": the last step writes " +
                                      std::to_string(bytes) + " bytes, not " +
                                      std::to_string(chain.bytes));
  }
}

} // namespace

RUN_TEST("unit_preproc_step_lowering_test", ([] {
           gst_init(nullptr, nullptr);
           refusals();
           mode_and_step_agree();
           each_field_reaches_the_kernel();
           legacy_options_do_not_reach_a_step();
           exact_resize_reaches_the_kernel();
           patch_table_is_the_output();
           // Kernels 7a0ef2ae or later, and a Runner context that admits the exact samplers'
           // tables: exact samplers, source lists and patch tables reach the kernel.
           exact_samplers_reach_the_kernel();
           patch_fields_reach_the_kernel();
           gr00t_chains_reach_the_kernel();
         }));
