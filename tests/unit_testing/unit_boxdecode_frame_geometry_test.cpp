// boxdecode_geometry_for_frames against the per-frame resolver whose code it shares
// (BoxDecodeGeometry.h): for a set of frame facts and of stage geometries, one buffer that carries
// the facts through the resolver, and the same facts through the function, give the same answer:
// the same refusal with the same text, the stage's cold kernel, or a variant. For a variant the
// function's request is one the Kernels package checks, and its values prepare the variant.
// No device: the A65 kernel is prepared, never run.

#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/sima/BoxDecodeGeometry.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include <simaai/scheduler/testing/probe.h>

#include <gstsimaaitensorbuffer_meta.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace k = simaai::scheduler::client;
namespace probe = simaai::scheduler::testing;
namespace core = simaai::neat::pipeline_internal::sima;

struct BufferFree {
  void operator()(GstBuffer* p) const {
    if (p)
      gst_buffer_unref(p);
  }
};
using Buffer = std::unique_ptr<GstBuffer, BufferFree>;

void require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}
template <class T> T take(k::Result<T> result) {
  if (const auto* error = std::get_if<k::Error>(&result))
    throw std::runtime_error(error->field + ": " + error->message);
  return std::get<T>(std::move(result));
}

// A decode whose "image_geometry" variant takes an optional axis-aligned transform: the request
// states the cold seed, a 640x640 image and, when the stage has one, the seed's transform.
core::KernelStageRecipe::Request request(const std::optional<std::array<float, 4>>& transform) {
  std::vector<k::TensorSpec> inputs;
  k::ParameterRecords heads;
  for (int side : {80, 40, 20}) {
    const auto port = inputs.size();
    for (int channels : {4, 3, 32, 3})
      inputs.push_back({{side, side, channels}, k::DType::BFloat16});
    heads.push_back({{"boxes_input", port},
                     {"scores_input", port + 1},
                     {"auxiliary_input", port + 2},
                     {"keypoints_input", port + 3}});
  }
  inputs.push_back({{160, 160, 32}, k::DType::BFloat16});
  std::vector<k::TensorSpec> outputs{
      {{4, 4}, k::DType::Int32}, {{4}, k::DType::Float32},         {{4}, k::DType::Int32},
      {{1}, k::DType::Int32},    {{4, 160, 160}, k::DType::UInt8}, {{4, 1, 3}, k::DType::Float32}};
  std::vector<k::Parameter> parameters{{"profile", "yolox_seg_pose_v1"},
                                       {"task", "segmentation_pose"},
                                       {"heads", std::move(heads)},
                                       {"model_input_size", k::ParameterArray{640, 640}},
                                       {"original_image_size", k::ParameterArray{640, 640}},
                                       {"num_classes", 2},
                                       {"max_detections", 4},
                                       {"detection_threshold", .5f},
                                       {"score_activation", "sigmoid"},
                                       {"mask_basis_input", 12},
                                       {"keypoints", 1}};
  if (transform) {
    const auto& t = *transform;
    parameters.push_back({"model_to_original", k::ParameterArray{t[0], t[1], t[2], t[3]}});
  }
  return {"boxdecode", std::move(inputs), std::move(outputs), std::move(parameters)};
}

simaai::gst::TensorBufferPublicationOwner publication() {
  using namespace simaai::gst;
  TensorBufferPublishContract contract;
  contract.stage_key = "frame-geometry-fixture";
  contract.physical_outputs.push_back({0, 4, "arena"});
  TensorBufferPublishLogicalOutput tensor;
  tensor.logical_index = tensor.physical_index = tensor.memory_index = 0;
  tensor.backend_output_index = tensor.route_slot = 0;
  tensor.logical_name = tensor.backend_name = "output";
  tensor.segment_name = "arena";
  tensor.size_bytes = 4;
  tensor.dtype = SIMA_TENSOR_SET_DTYPE_UINT8_V1;
  tensor.layout = SIMA_TENSOR_SET_LAYOUT_HW_V1;
  tensor.shape = {2, 2};
  tensor.stride_bytes = {2, 1};
  contract.logical_outputs.push_back(std::move(tensor));
  TensorBufferPreparedMetaTemplate prepared;
  std::string error;
  require(tensor_buffer_prepare_meta_template_from_contract(contract, &prepared, &error),
          "publication preparation failed");
  auto result = tensor_buffer_freeze_publication(prepared, &error);
  require(bool(result), "publication freeze failed");
  return result;
}

// One frame's facts, as the image preproc publishes them.
struct Facts {
  const char* name;
  int width = 640, height = 640, resized_width = 640, resized_height = 640;
  const char* resize = "letterbox";
  std::array<double, 6> affine{2., 0., 10., 0., 2., -10.};
  bool roi_list = false;
  bool none = false; ///< a buffer without facts
  // The scaled image on the canvas and the source rectangle (unset: the whole canvas and the whole
  // image); a single ROI; an ROI list's slots and valid ROIs.
  std::optional<std::array<std::int64_t, 4>> placed, primary;
  bool has_roi = false;
  std::int64_t capacity = 1;
  std::uint64_t valid = 1;
};

// `f` as compact preprocess facts.
simaai::gst::TensorBufferPreprocessFacts compact_of(const Facts& f) {
  simaai::gst::TensorBufferPreprocessFacts facts;
  facts.original_width = f.width;
  facts.original_height = f.height;
  facts.resized_width = f.resized_width;
  facts.resized_height = f.resized_height;
  facts.primary = f.primary.value_or(std::array<std::int64_t, 4>{0, 0, f.width, f.height});
  facts.placed =
      f.placed.value_or(std::array<std::int64_t, 4>{0, 0, f.resized_width, f.resized_height});
  facts.affine = f.affine;
  facts.source_stride = static_cast<std::int64_t>(f.width) * 3;
  facts.resize_mode = f.resize;
  facts.color_in = facts.color_out = "RGB";
  facts.has_roi = f.has_roi;
  if (f.roi_list) {
    facts.roi_list = true;
    facts.input_batch = 1;
    facts.capacity = f.capacity;
    facts.counts = {1, f.valid, 1 - f.valid, 0};
    for (std::uint64_t i = 0; i < f.valid; ++i) {
      facts.roi_batch_indices.push_back(0);
      facts.roi_rects.insert(facts.roi_rects.end(), {0, 0, f.width, f.height});
      facts.roi_affines.insert(facts.roi_affines.end(), f.affine.begin(), f.affine.end());
    }
  }
  return facts;
}

// A buffer that carries `f` as compact frame metadata (none: a bare buffer). Null when the facts
// are ones no stage can publish (the publication refuses them).
Buffer buffer_of(const Facts& f) {
  Buffer buffer(gst_buffer_new_allocate(nullptr, 4, nullptr));
  if (f.none)
    return buffer;
  std::string error;
  require(simaai::gst::tensor_buffer_attach_publication(buffer.get(), publication(), &error),
          "attach publication failed");
  simaai::gst::TensorBufferFrameMetadata frame;
  const simaai::gst::TensorBufferPreprocessFacts facts = compact_of(f);
  frame.preprocess = simaai::gst::tensor_buffer_freeze_preprocess_facts(facts, &error);
  if (!frame.preprocess)
    return nullptr;
  require(simaai::gst::tensor_buffer_attach_frame_metadata(buffer.get(), std::move(frame), &error),
          "facts attach failed");
  return buffer;
}

// A stage geometry: the resolver's options and its two flags.
struct Stage {
  const char* name;
  core::BoxDecodeGeometryOptions options;
  bool size_from_frame, resize_required;
};

// One frame through both: the buffer the resolver reads (null: not publishable, left out) and the
// compact facts the function reads (unset: none).
struct Frame {
  std::string name;
  Buffer buffer;
  std::optional<simaai::gst::TensorBufferPreprocessFacts> facts;
};

std::size_t compare_frames(const Stage& stage, const std::vector<Frame>& frames) {
  probe::OperationProbe executor;
  const core::KernelStageRecipe::Request cold = request(stage.options.model_to_original);
  const auto checked = take(k::check_kernel(
      {cold.operation, k::Target::A65, cold.inputs, cold.outputs, cold.parameters}));
  require(!executor.prepare(checked), "A65 preparation failed");
  const auto base = executor.operation();
  core::KernelStageRecipe recipe;
  recipe.members.resize(1);
  recipe.members.front().executable = checked;
  recipe.boxdecode_program.emplace();
  recipe.boxdecode_program->request = cold;
  core::attach_boxdecode_geometry_resolver(recipe, 0, stage.options, stage.size_from_frame,
                                           stage.resize_required);
  require(recipe.resolver_factories.size() == 1, std::string(stage.name) + ": one resolver");
  auto resolve = recipe.resolver_factories.front().instantiate();
  const auto variant = take(k::bind_kernel_variant(checked, "image_geometry"));
  // The variant the stage binds: each frame's affine and size, or none (a full-frame stage).
  const std::string_view binds = stage.options.complete_geometry ? "image_geometry" : "";
  std::size_t refused = 0;
  for (const Frame& frame : frames) {
    const std::string at = std::string(stage.name) + ", " + frame.name + ": ";
    const Buffer& buffer = frame.buffer;
    if (!buffer) {
      std::cout << "  " << at << "not publishable, left out\n";
      continue;
    }
    const std::array<GstBuffer*, 1> buffers{buffer.get()};
    const auto resolved = resolve(executor.preparer(), buffers);
    const auto selected =
        core::boxdecode_geometry_for_frames(recipe, frame.facts ? &*frame.facts : nullptr);
    const auto* resolver_error = std::get_if<k::Error>(&resolved);
    const auto* function_error = std::get_if<k::Error>(&selected);
    require(bool(resolver_error) == bool(function_error),
            at + "the resolver " +
                (resolver_error ? "refuses (" + resolver_error->message + ")"
                                : std::string("accepts")) +
                ", the function " +
                (function_error ? "refuses (" + function_error->message + ")"
                                : std::string("accepts")));
    if (resolver_error) {
      require(resolver_error->message == function_error->message,
              at + "the resolver says '" + resolver_error->message + "', the function '" +
                  function_error->message + "'");
      ++refused;
      std::cout << "  " << at << "refused: " << function_error->message << "\n";
      continue;
    }
    const auto& operation = std::get<k::PreparedSelection>(resolved);
    const auto& geometry = std::get<core::BoxDecodeFrameGeometry>(selected);
    require((operation == base) == geometry.cold,
            at + "the resolver selects " + (operation == base ? "the cold kernel" : "a variant") +
                ", the function says " + (geometry.cold ? "the cold kernel" : "a variant"));
    require(geometry.variant == binds, at + "the stage binds '" + std::string(binds) + "'");
    if (binds.empty()) {
      require(geometry.cold, at + "a stage that binds no variant runs its cold kernel");
      std::cout << "  " << at << "the cold kernel\n";
      continue;
    }
    // The request with the frame's values is one the Kernels package checks, and the values
    // prepare the variant on the cold kernel's resources.
    (void)take(k::check_kernel({geometry.request.operation, k::Target::A65, geometry.request.inputs,
                                geometry.request.outputs, geometry.request.parameters}));
    std::array<std::optional<k::ParameterValue>, 2> values{
        k::ParameterValue{k::ParameterArray{geometry.image_size[0], geometry.image_size[1]}}, {}};
    if (geometry.model_to_original) {
      const auto& t = *geometry.model_to_original;
      values[1] = k::ParameterArray{t[0], t[1], t[2], t[3]};
    }
    const auto prepared = take(executor.preparer().prepare(variant, {{}, {}, {values.data(), 2U}}));
    require(k::same_kernel_contract_resources(prepared.executable(), checked),
            at + "the function's values prepare the variant on the cold kernel's resources");
    std::cout << "  " << at << (geometry.cold ? "the cold kernel" : "a variant") << " for "
              << geometry.image_size[0] << "x" << geometry.image_size[1] << "\n";
  }
  return refused;
}

std::size_t compare(const Stage& stage, const std::vector<Facts>& cases) {
  std::vector<Frame> frames;
  for (const Facts& f : cases)
    frames.push_back(
        {f.name, buffer_of(f),
         f.none ? std::nullopt
                : std::optional<simaai::gst::TensorBufferPreprocessFacts>(compact_of(f))});
  return compare_frames(stage, frames);
}

// A seed tensor's Semantic::preprocess: on the resolver's side the buffer GStreamer's push writes
// for it (write_simaai_preprocess_meta, GstSimaMeta), on the function's the facts Dataflow reads
// for it (compact_facts_from_preprocess).
std::size_t compare_seeds(
    const Stage& stage,
    const std::vector<std::pair<const char*, simaai::neat::PreprocessRuntimeMeta>>& seeds) {
  std::vector<Frame> frames;
  for (const auto& [name, meta] : seeds) {
    Buffer buffer(gst_buffer_new_allocate(nullptr, 4, nullptr));
    require(simaai::neat::write_simaai_preprocess_meta(buffer.get(), meta),
            std::string(name) + ": GstSimaMeta write failed");
    frames.push_back({std::string("seed ") + name, std::move(buffer),
                      simaai::neat::compact_facts_from_preprocess(meta)});
  }
  return compare_frames(stage, frames);
}

} // namespace

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  try {
    // The seed rows write GstSimaMeta onto a plain buffer (compare_seeds). In a pipeline the SiMa
    // plugins register that custom meta; this process loads none, so it registers it itself.
    const gchar* tags[] = {nullptr};
    if (!gst_meta_get_info("GstSimaMeta"))
      require(gst_meta_register_custom("GstSimaMeta", tags, nullptr, nullptr, nullptr),
              "GstSimaMeta registration failed");
    using simaai::neat::ResizeMode;
    const double inf = std::numeric_limits<double>::infinity();
    const std::vector<Facts> cases{
        {.name = "the seed's geometry"},
        {.name = "another offset", .affine = {2., 0., 12., 0., 2., -10.}},
        {.name = "another image size", .width = 1280, .height = 720},
        {.name = "unequal scales", .affine = {2., 0., 10., 0., 3., -10.}},
        {.name = "no facts", .none = true},
        {.name = "an ROI list", .roi_list = true},
        {.name = "a shear", .affine = {2., .1, 10., 0., 2., -10.}},
        {.name = "a negative scale", .affine = {-2., 0., 10., 0., 2., -10.}},
        {.name = "an infinite scale", .affine = {inf, 0., 10., 0., 2., -10.}},
        {.name = "another canvas", .resized_width = 320},
        {.name = "another resize mode", .resize = "stretch"},
        {.name = "an image size out of range", .width = 2000000},
        // Develop's #1509 rules: an affine the frame does not publish, an identity that the
        // placement confirms or not, a letterbox, and frames of part of the source image.
        {.name = "no affine published", .affine = {0., 0., 0., 0., 0., 0.}},
        {.name = "an identity affine, the image at the origin", .affine = {1., 0., 0., 0., 1., 0.}},
        {.name = "an identity affine, a letterboxed 1280x720 image",
         .width = 1280,
         .height = 720,
         .affine = {1., 0., 0., 0., 1., 0.},
         .placed = std::array<std::int64_t, 4>{0, 140, 640, 360}},
        {.name = "a 1280x720 letterbox",
         .width = 1280,
         .height = 720,
         .affine = {2., 0., 0., 0., 2., -280.},
         .placed = std::array<std::int64_t, 4>{0, 140, 640, 360}},
        {.name = "an ROI",
         .affine = {.5, 0., 100., 0., .5, 100.},
         .primary = std::array<std::int64_t, 4>{100, 100, 320, 320},
         .has_roi = true},
        {.name = "a window of the source",
         .affine = {.5, 0., 0., 0., 1., 0.},
         .primary = std::array<std::int64_t, 4>{0, 0, 320, 640}},
        {.name = "a crop", .resize = "crop"},
        {.name = "a one-slot ROI list without a valid ROI", .roi_list = true, .valid = 0},
        {.name = "a two-slot ROI list", .roi_list = true, .capacity = 2},
    };
    // The seed every stage below was checked for: 640x640, original = model * 2 + (10, -10).
    core::BoxDecodeGeometryOptions seed{640, 640, 640, 640, ResizeMode::Letterbox};
    seed.model_to_original = std::array<float, 4>{2.F, 2.F, 10.F, -10.F};
    seed.complete_geometry = true;
    core::BoxDecodeGeometryOptions oriented = seed;
    oriented.uniform_transform_required = true;
    core::BoxDecodeGeometryOptions required = oriented;
    required.require_frame_transform = true;
    core::BoxDecodeGeometryOptions unseeded = seed;
    unseeded.model_to_original.reset();
    // A detection profile behind a frame-geometry source (BoxDecodeKernelAdmission.cpp): complete
    // geometry whose frames may publish no affine, the identity seed for preparation only.
    core::BoxDecodeGeometryOptions detection{640, 640, 640, 640, ResizeMode::Letterbox};
    detection.model_to_original = std::array<float, 4>{1.F, 1.F, 0.F, 0.F};
    detection.complete_geometry = true;
    detection.frame_affine_optional = true;
    // A profile that takes no transform behind a frame-geometry source: whole frames only.
    core::BoxDecodeGeometryOptions full_frame{640, 640, 640, 640, ResizeMode::Letterbox};
    full_frame.full_frame_only = true;
    full_frame.profile = "yolov8_pose";
    const std::vector<Stage> stages{
        {"each frame's size and affine", seed, true, true},
        {"each frame's affine, the size explicit", seed, false, false},
        {"equal scales (oriented boxes)", oriented, true, true},
        {"equal scales, each frame must bring its affine", required, true, true},
        {"no seed transform, resize mode not required", unseeded, true, false},
        {"a detection profile: each frame's size, its affine optional", detection, true, false},
        {"a detection profile: its affine optional, the size explicit", detection, false, false},
        {"a full-frame profile (pose, segmentation, SSD)", full_frame, false, false},
    };
    std::size_t refused = 0, compared = 0;
    for (const Stage& stage : stages) {
      refused += compare(stage, cases);
      compared += cases.size();
    }
    // Seed tensors (a model of several inputs without an image preproc): the GStreamer push's
    // GstSimaMeta against Dataflow's compact facts for the same Semantic::preprocess.
    simaai::neat::PreprocessRuntimeMeta square;
    square.original_width = square.original_height = 640;
    square.resized_width = square.resized_height = 640;
    square.resize_mode = "letterbox";
    square.affine_m00 = square.affine_scale_x = 2.;
    square.affine_m02 = square.affine_offset_x = 10.;
    square.affine_m11 = square.affine_scale_y = 2.;
    square.affine_m12 = square.affine_offset_y = -10.;
    simaai::neat::PreprocessRuntimeMeta letterbox;
    letterbox.original_width = 1280;
    letterbox.original_height = 720;
    letterbox.resized_width = 640;
    letterbox.resized_height = 360;
    letterbox.scaled_width = 640;
    letterbox.scaled_height = 360;
    letterbox.pad_top = letterbox.pad_bottom = 140;
    letterbox.resize_mode = "letterbox";
    letterbox.affine_m00 = letterbox.affine_scale_x = 2.;
    letterbox.affine_m11 = letterbox.affine_scale_y = 2.;
    letterbox.affine_m12 = letterbox.affine_offset_y = -280.;
    simaai::neat::PreprocessRuntimeMeta unpublished = letterbox;
    unpublished.affine_m00 = unpublished.affine_scale_x = 0.;
    unpublished.affine_m11 = unpublished.affine_scale_y = 0.;
    unpublished.affine_m12 = unpublished.affine_offset_y = 0.;
    const std::vector<std::pair<const char*, simaai::neat::PreprocessRuntimeMeta>> seeds{
        {"640x640, the seed's affine", square},
        {"a 1280x720 letterbox", letterbox},
        {"a 1280x720 letterbox without an affine", unpublished}};
    for (const Stage& stage : stages) {
      refused += compare_seeds(stage, seeds);
      compared += seeds.size();
    }
    require(refused > 0 && refused < compared, "the cases refuse some frames and take others");
    std::cout << "boxdecode_geometry_for_frames agrees with the resolver on " << compared
              << " frames of " << stages.size() << " stage geometries (" << refused
              << " refused)\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
