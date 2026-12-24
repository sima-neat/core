#include "model/Model.h"
#include "model/internal/MlaLayerStats.h"
#include "model/internal/MlaStageStats.h"
#include "model/internal/ModelPack.h"
#include "model/internal/ModelFormat.h"
#include "model/internal/ModelInternal.h"
#include "nodes/sima/internal/LetterboxGeometry.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/sima/BoxDecodeKernelAdmission.h"
#include "pipeline/internal/sima/BoxDecodeTypeUtils.h"
#include "pipeline/internal/TelemetryMonitorInternal.h"
#include "pipeline/internal/TensorMath.h"

#include <glib.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace simaai::neat {
namespace {

using internal::image_format_name;
using internal::preprocess_color_format_name;

const pipeline_internal::sima::MpkContract& require_mpk_contract(const Model& model) {
  const auto& contract = internal::ModelAccess::pack(model).mpk_contract();
  if (!contract)
    throw std::runtime_error("MLA profiling requires an MPK manifest");
  return *contract;
}

// MLA profiling is best effort: a failure keeps the measurements and names the reason.
std::string collection_status(const char* stats_name, const std::function<void()>& collect) {
  try {
    collect();
    return "ok";
  } catch (const std::exception& error) {
    std::cerr << "[WARN] Model::benchmark " << stats_name << " not collected: " << error.what()
              << "\n";
    return error.what();
  }
}

std::size_t synthetic_benchmark_input_bytes(const TensorSpec& spec) {
  if (spec.shape.empty()) {
    throw std::runtime_error("Model::benchmark: input_specs() entry has empty shape");
  }
  if (spec.dtypes.empty()) {
    throw std::runtime_error("Model::benchmark: input_specs() entry has no dtype");
  }
  if (!spec.required_segments.empty() || !spec.required_segment_names.empty()) {
    throw std::runtime_error(
        "Model::benchmark: segmented input specs are not supported by the synthetic benchmark");
  }
  const TensorDType dtype = spec.dtypes.front();
  const std::size_t elem = pipeline_internal::dtype_bytes(dtype);
  if (elem == 0U) {
    throw std::runtime_error("Model::benchmark: unsupported input dtype");
  }

  for (const int64_t dim : spec.shape) {
    if (dim <= 0) {
      throw std::runtime_error(
          "Model::benchmark: input_specs() must provide concrete dimensions for synthetic model "
          "benchmark input");
    }
  }

  internal::validate_synthetic_benchmark_image_format(spec);

  std::uint64_t element_count = 1;
  for (const int64_t dim : spec.shape) {
    const auto udim = static_cast<std::uint64_t>(dim);
    if (element_count > std::numeric_limits<std::uint64_t>::max() / udim) {
      throw std::runtime_error("Model::benchmark: synthetic input shape is too large");
    }
    element_count *= udim;
  }
  if (element_count > std::numeric_limits<std::uint64_t>::max() / elem) {
    throw std::runtime_error("Model::benchmark: synthetic input byte size is too large");
  }
  const auto bytes64 = element_count * static_cast<std::uint64_t>(elem);
  if (bytes64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("Model::benchmark: synthetic input byte size is too large");
  }
  return static_cast<std::size_t>(bytes64);
}

Tensor synthetic_benchmark_tensor_metadata(const TensorSpec& spec) {
  Tensor tensor;
  tensor.dtype = spec.dtypes.front();
  tensor.shape = spec.shape;
  tensor.strides_bytes = pipeline_internal::contiguous_strides_bytes(
      tensor.shape, pipeline_internal::dtype_bytes(tensor.dtype));
  if (spec.image_format.has_value()) {
    tensor.semantic.image = ImageSpec{*spec.image_format, ""};
    if (tensor.shape.size() == 2U) {
      tensor.layout = TensorLayout::HW;
      tensor.axis_semantics = {TensorAxisSemantic::H, TensorAxisSemantic::W};
    } else if (tensor.shape.size() == 3U) {
      tensor.layout = TensorLayout::HWC;
      tensor.axis_semantics = {TensorAxisSemantic::H, TensorAxisSemantic::W, TensorAxisSemantic::C};
    }
  }
  return tensor;
}

void fill_synthetic_benchmark_bytes(std::uint8_t* out, std::size_t bytes, std::size_t input_index) {
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<std::uint8_t>((i + input_index * 17U) & 0xffU);
  }
}

Tensor make_synthetic_benchmark_tensor(const TensorSpec& spec, std::size_t input_index) {
  const std::size_t bytes = synthetic_benchmark_input_bytes(spec);

  auto storage = make_cpu_owned_storage(bytes);
  auto map = storage->map(MapMode::Write);
  if (!map.data && bytes != 0U) {
    throw std::runtime_error("Model::benchmark: failed to map synthetic input storage");
  }
  fill_synthetic_benchmark_bytes(static_cast<std::uint8_t*>(map.data), bytes, input_index);

  Tensor tensor = synthetic_benchmark_tensor_metadata(spec);
  tensor.storage = std::move(storage);
  tensor.device = {DeviceType::CPU, 0};
  tensor.read_only = true;
  return tensor.dsp();
}

// Each input owns whole pages of the shared allocation, as it would in an allocation of its own,
// so a consumer that rounds an input's extent up to a page stays inside that input's slot.
constexpr std::size_t kSyntheticBenchmarkSlotAlignment = 4096U;

TensorList make_shared_synthetic_benchmark_tensors(const std::vector<TensorSpec>& specs) {
  std::vector<std::size_t> sizes;
  sizes.reserve(specs.size());
  for (const TensorSpec& spec : specs) {
    sizes.push_back(synthetic_benchmark_input_bytes(spec));
  }

  // Offsets and the total must be representable as both std::size_t and std::int64_t.
  const std::uint64_t max_size = std::numeric_limits<std::size_t>::max();
  const std::uint64_t max_signed = static_cast<std::uint64_t>(std::numeric_limits<int64_t>::max());
  const auto max_total = static_cast<std::size_t>(std::min(max_size, max_signed));
  const auto next_slot = [max_total](std::size_t end) {
    if (end > max_total - (kSyntheticBenchmarkSlotAlignment - 1U)) {
      throw std::runtime_error("Model::benchmark: synthetic input byte size is too large");
    }
    return (end + (kSyntheticBenchmarkSlotAlignment - 1U)) / kSyntheticBenchmarkSlotAlignment *
           kSyntheticBenchmarkSlotAlignment;
  };
  std::vector<std::size_t> offsets(specs.size(), 0U);
  std::size_t end = 0;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    const std::size_t offset = next_slot(end);
    if (sizes[i] > max_total - offset) {
      throw std::runtime_error("Model::benchmark: synthetic input byte size is too large");
    }
    offsets[i] = offset;
    end = offset + sizes[i];
  }
  const std::size_t total = next_slot(end);

  auto storage = make_cpu_owned_storage(total);
  auto map = storage->map(MapMode::Write);
  if (!map.data && total != 0U) {
    throw std::runtime_error("Model::benchmark: failed to map synthetic input storage");
  }
  auto* out = static_cast<std::uint8_t*>(map.data);
  std::fill_n(out, total, static_cast<std::uint8_t>(0));
  for (std::size_t i = 0; i < specs.size(); ++i) {
    fill_synthetic_benchmark_bytes(out + offsets[i], sizes[i], i);
  }

  Tensor staging;
  staging.storage = std::move(storage);
  staging.dtype = TensorDType::UInt8;
  staging.shape = {static_cast<int64_t>(total)};
  staging.strides_bytes = {1};
  staging.device = {DeviceType::CPU, 0};
  staging.read_only = true;
  const Tensor placed = staging.dsp();

  TensorList views;
  views.reserve(specs.size());
  for (std::size_t i = 0; i < specs.size(); ++i) {
    Tensor view = synthetic_benchmark_tensor_metadata(specs[i]);
    view.storage = placed.storage;
    view.device = placed.device;
    view.read_only = placed.read_only;
    view.byte_offset = static_cast<int64_t>(offsets[i]);
    view.route.memory_index = 0;
    view.route.physical_byte_offset = view.byte_offset;
    views.push_back(std::move(view));
  }
  return views;
}

struct BenchmarkInputGeometry {
  int width = 0;
  int height = 0;
  explicit operator bool() const {
    return width > 0 && height > 0;
  }
};

int benchmark_dim(int64_t value) {
  return (value > 0 && value <= static_cast<int64_t>(std::numeric_limits<int>::max()))
             ? static_cast<int>(value)
             : 0;
}

BenchmarkInputGeometry benchmark_tensor_geometry(const Tensor& tensor) {
  auto wh = [](int w, int h) { return BenchmarkInputGeometry{w, h}; };
  if (tensor.axis_semantics.size() == tensor.shape.size()) {
    BenchmarkInputGeometry g;
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
      if (tensor.axis_semantics[i] == TensorAxisSemantic::W)
        g.width = benchmark_dim(tensor.shape[i]);
      else if (tensor.axis_semantics[i] == TensorAxisSemantic::H)
        g.height = benchmark_dim(tensor.shape[i]);
    }
    if (g)
      return g;
  }

  const auto& s = tensor.shape;
  if (s.size() == 2U)
    return wh(benchmark_dim(s[1]), benchmark_dim(s[0]));
  if (s.size() == 3U) {
    const bool chw = s[0] > 0 && s[0] <= 4 && s[1] > 4 && s[2] > 4;
    return chw ? wh(benchmark_dim(s[2]), benchmark_dim(s[1]))
               : wh(benchmark_dim(s[1]), benchmark_dim(s[0]));
  }
  if (s.size() == 4U) {
    return (s[3] > 0 && s[3] <= 4) ? wh(benchmark_dim(s[2]), benchmark_dim(s[1]))
                                   : wh(benchmark_dim(s[3]), benchmark_dim(s[2]));
  }
  return {};
}

// Model input size: the resize target, then the MLA input, then the ingress contract.
BenchmarkInputGeometry benchmark_plan_geometry(const ResolvedPreprocessPlan& plan) {
  auto wh = [](int w, int h) { return BenchmarkInputGeometry{w, h}; };
  for (const auto g : {wh(plan.effective.resize.width, plan.effective.resize.height),
                       wh(plan.mla_contract.width, plan.mla_contract.height)}) {
    if (g)
      return g;
  }
  for (const auto& c : plan.ingress_contracts) {
    if (auto g = wh(c.width, c.height))
      return g;
  }
  return {};
}

// Image preprocessing routes take an HW/HWC source image; tensor routes take the model tensor.
bool benchmark_takes_source_image(const ResolvedPreprocessPlan& plan, bool has_image_format,
                                  std::size_t rank) {
  return plan.enabled && plan.resolved_kind == InputKind::Image && has_image_format &&
         (rank == 2U || rank == 3U);
}

// A batch-1 NHWC image is the same source image as its HWC form.
bool benchmark_takes_source_image(const ResolvedPreprocessPlan& plan, const Tensor& tensor) {
  const bool batch_of_one = tensor.shape.size() == 4U && tensor.shape[0] == 1;
  return benchmark_takes_source_image(plan, tensor.semantic.image.has_value(),
                                      batch_of_one ? 3U : tensor.shape.size());
}

// Source image size: the requested original size, then the source image's own size, then the
// model input size, then the input tensor's size.
BenchmarkInputGeometry benchmark_source_geometry(BenchmarkInputGeometry input, bool source_image,
                                                 const ResolvedPreprocessPlan& plan,
                                                 const BenchmarkOptions& options) {
  if (options.original_width.has_value() && options.original_height.has_value()) {
    return {*options.original_width, *options.original_height};
  }
  if (source_image && input) {
    return input;
  }
  if (const BenchmarkInputGeometry model = benchmark_plan_geometry(plan); model) {
    return model;
  }
  return input;
}

std::string benchmark_resize_mode(ResizeMode mode) {
  switch (mode) {
  case ResizeMode::Stretch:
    return "stretch";
  case ResizeMode::Letterbox:
    return "letterbox";
  case ResizeMode::Crop:
    return "crop";
  }
  return "stretch";
}

std::string benchmark_input_color(const Tensor& tensor, const ResolvedPreprocessPlan& plan) {
  if (tensor.semantic.image.has_value()) {
    if (const std::string token = internal::image_format_name(tensor.semantic.image->format);
        !token.empty())
      return token;
  }
  const std::string planned =
      internal::preprocess_color_format_name(plan.effective.color_convert.input_format);
  return planned.empty() ? "synthetic" : planned;
}

void validate_benchmark_options(const BenchmarkOptions& options) {
  if (options.num_samples <= 0) {
    throw std::runtime_error("Model::benchmark: num_samples must be > 0");
  }
  if (options.min_duration_ms < 0) {
    throw std::runtime_error("Model::benchmark: min_duration_ms must be >= 0");
  }
  if (options.original_width.has_value() != options.original_height.has_value()) {
    throw std::runtime_error(
        "Model::benchmark: original_width and original_height must be provided together");
  }
  if (options.original_width.has_value() &&
      (*options.original_width <= 0 || *options.original_height <= 0)) {
    throw std::runtime_error("Model::benchmark: original_width and original_height must be > 0");
  }
}

PreprocessRuntimeMeta
resolve_benchmark_preprocess_meta_impl(const Tensor& tensor, const ResolvedPreprocessPlan& plan,
                                       const internal::PreprocessContractFlags& flags,
                                       const BenchmarkOptions& options) {
  validate_benchmark_options(options);

  const BenchmarkInputGeometry tensor_geometry = benchmark_tensor_geometry(tensor);
  const BenchmarkInputGeometry source_geometry = benchmark_source_geometry(
      tensor_geometry, benchmark_takes_source_image(plan, tensor), plan, options);
  if (!source_geometry) {
    throw std::runtime_error(
        "Model::benchmark: unable to infer synthetic source geometry required by BoxDecode");
  }
  BenchmarkInputGeometry model_geometry = benchmark_plan_geometry(plan);
  if (!model_geometry) {
    model_geometry = tensor_geometry ? tensor_geometry : source_geometry;
  }

  const ResizeMode resize_mode = options.resize_mode.value_or(
      plan.effective.resize.enable == AutoFlag::On ? plan.effective.resize.mode
                                                   : ResizeMode::Stretch);

  PreprocessMetaTemplate meta_template;
  meta_template.enabled = true;
  meta_template.target_width = model_geometry.width;
  meta_template.target_height = model_geometry.height;
  meta_template.scaled_width = model_geometry.width;
  meta_template.scaled_height = model_geometry.height;
  meta_template.resize_mode = benchmark_resize_mode(resize_mode);
  meta_template.color_in = benchmark_input_color(tensor, plan);
  meta_template.color_out =
      internal::preprocess_color_format_name(plan.effective.color_convert.output_format);
  if (meta_template.color_out.empty()) {
    meta_template.color_out = meta_template.color_in;
  }
  meta_template.axis_perm = plan.effective.layout_convert.perm;
  meta_template.normalize = plan.effective.normalize.enable == AutoFlag::On;
  meta_template.quantize = flags.quant_needed;
  meta_template.tessellate = flags.tess_needed;

  InputOptions input_options;
  input_options.preprocess_meta = std::move(meta_template);
  const auto meta = make_simaai_preprocess_meta_from_template(input_options, source_geometry.width,
                                                              source_geometry.height);
  if (!meta.has_value()) {
    throw std::runtime_error(
        "Model::benchmark: failed to create synthetic preprocess metadata for BoxDecode");
  }
  return *meta;
}

void attach_benchmark_preprocess_meta_for_boxdecode(const Model& model,
                                                    const ResolvedPreprocessPlan& plan,
                                                    TensorList& inputs,
                                                    const BenchmarkOptions& options) {
  if (internal::ModelAccess::resolved_post_kind(model) != internal::PostRouteStageKind::BoxDecode)
    return;
  const auto decode_type = internal::ModelAccess::options(model).decode_type;
  if (pipeline_internal::sima::box_decode_type_is_sam(decode_type)) {
    validate_benchmark_options(options);
    const auto contract = internal::ModelAccess::build_boxdecode_stage_contract(model, false);
    const auto& roles = contract.payload.tensor_roles;
    // A prompt decoder's inputs are encoder outputs. Without published facts on
    // the provided inputs, assume the model's own encoder geometry; inputs that
    // carry semantic.preprocess keep theirs. A concept image model preprocesses
    // its own image, as any detection model does.
    if (std::find(roles.begin(), roles.end(),
                  pipeline_internal::sima::BoxDecodeTensorRole::SamConceptDetections) ==
        roles.end()) {
      const auto meta = internal::sam_benchmark_preprocess_meta(
          decode_type, options.original_width.value_or(1024),
          options.original_height.value_or(1024));
      for (Tensor& tensor : inputs)
        if (!tensor.semantic.preprocess)
          tensor.semantic.preprocess = meta;
      return;
    }
  }

  const internal::PreprocessContractFlags flags =
      internal::ModelAccess::preprocess_contract_flags(model);
  BenchmarkOptions geometry_options = options;
  if (!geometry_options.resize_mode.has_value()) {
    const bool resize_runs = plan.enabled && plan.effective.resize.enable != AutoFlag::Off;
    if (resize_runs) {
      geometry_options.resize_mode = plan.effective.resize.mode;
    } else {
      // A model-shaped synthetic tensor has identity geometry, but its nominal
      // resize policy still belongs to the decoded recipe. Absence of an image
      // resize is not evidence of Stretch (for example, YOLO26 segmentation).
      const auto contract = internal::ModelAccess::build_boxdecode_stage_contract(model, false);
      geometry_options.resize_mode =
          pipeline_internal::sima::default_boxdecode_resize_mode(contract.payload.decode_type);
    }
  }
  for (Tensor& tensor : inputs) {
    tensor.semantic.preprocess =
        internal::resolve_benchmark_preprocess_meta(tensor, plan, flags, geometry_options);
  }
}

TensorList make_synthetic_benchmark_inputs(const Model& model, const BenchmarkOptions& options) {
  const std::vector<TensorSpec> specs = model.input_specs();
  if (specs.empty()) {
    throw std::runtime_error("Model::benchmark: input_specs() returned no inputs");
  }
  const ResolvedPreprocessPlan plan = model.resolved_preprocess_plan();
  std::vector<TensorSpec> resolved_specs;
  resolved_specs.reserve(specs.size());
  for (const TensorSpec& spec : specs) {
    resolved_specs.push_back(internal::resolve_benchmark_input_spec(spec, plan, options));
  }
  TensorList inputs = internal::make_synthetic_benchmark_tensors(resolved_specs);
  attach_benchmark_preprocess_meta_for_boxdecode(model, plan, inputs, options);
  return inputs;
}

// Provided inputs are checked against the model, then placed like synthetic inputs so the
// measurement excludes a per-sample host import.
TensorList prepare_provided_benchmark_inputs(const Model& model, const BenchmarkOptions& options) {
  internal::ModelAccess::check_inputs(model, options.inputs, "Model::benchmark");
  const ResolvedPreprocessPlan plan = model.resolved_preprocess_plan();
  TensorList inputs;
  inputs.reserve(options.inputs.size());
  for (const Tensor& tensor : options.inputs) {
    internal::require_provided_source_geometry(tensor, plan, options);
    inputs.push_back(tensor.dsp());
  }
  attach_benchmark_preprocess_meta_for_boxdecode(model, plan, inputs, options);
  return inputs;
}

MeasureOptions make_benchmark_measure_options(int timeout_ms, bool include_plugin_latency,
                                              const std::string& input_source,
                                              std::string title = "NEAT Benchmark") {
  MeasureOptions opt;
  opt.duration_ms = timeout_ms;
  opt.warmup_ms = 0;
  opt.timeout_ms = timeout_ms;
  opt.include_plugin_latency = include_plugin_latency;
  opt.include_edge_latency = false;
  opt.include_message_latency = false;
  opt.title = std::move(title);
  opt.input = input_source;
  return opt;
}

void require_benchmark_output(const simaai::neat::Sample& out, const char* where) {
  if (out.empty()) {
    throw std::runtime_error(std::string("Model::benchmark: ") + where + " pull timed out");
  }
  (void)tensors_from_sample(out, true);
}

} // namespace

namespace internal {

void validate_synthetic_benchmark_image_format(const TensorSpec& spec) {
  if (spec.image_format == ImageSpec::PixelFormat::NV12 ||
      spec.image_format == ImageSpec::PixelFormat::NV16 ||
      spec.image_format == ImageSpec::PixelFormat::I420) {
    throw std::runtime_error(
        "Model::benchmark: planar image input specs are not supported by the synthetic benchmark");
  }
}

TensorList make_synthetic_benchmark_tensors(const std::vector<TensorSpec>& resolved_specs) {
  // GStreamer limits how many memories one buffer carries, so inputs beyond that limit share
  // one device allocation at page-aligned offsets.
  if (resolved_specs.size() > static_cast<std::size_t>(gst_buffer_get_max_memory())) {
    return make_shared_synthetic_benchmark_tensors(resolved_specs);
  }
  TensorList inputs;
  inputs.reserve(resolved_specs.size());
  for (std::size_t i = 0; i < resolved_specs.size(); ++i) {
    inputs.push_back(make_synthetic_benchmark_tensor(resolved_specs[i], i));
  }
  return inputs;
}

void require_provided_source_geometry(const Tensor& tensor, const ResolvedPreprocessPlan& plan,
                                      const BenchmarkOptions& options) {
  if (!options.original_width.has_value() || !benchmark_takes_source_image(plan, tensor))
    return;
  const BenchmarkInputGeometry image = benchmark_tensor_geometry(tensor);
  if (image.width == *options.original_width && image.height == *options.original_height)
    return;
  throw std::runtime_error("Model::benchmark: original_width x original_height (" +
                           std::to_string(*options.original_width) + "x" +
                           std::to_string(*options.original_height) +
                           ") must match the provided image (" + std::to_string(image.width) + "x" +
                           std::to_string(image.height) + "); omit them for provided images");
}

TensorSpec resolve_benchmark_input_spec(TensorSpec spec, const ResolvedPreprocessPlan& plan,
                                        const BenchmarkOptions& options) {
  if (!benchmark_takes_source_image(plan, spec.image_format.has_value(), spec.shape.size())) {
    return spec;
  }
  const BenchmarkInputGeometry spec_geometry{benchmark_dim(spec.shape[1]),
                                             benchmark_dim(spec.shape[0])};
  const BenchmarkInputGeometry source =
      benchmark_source_geometry(spec_geometry, true, plan, options);
  spec.shape[0] = source.height;
  spec.shape[1] = source.width;
  return spec;
}

PreprocessRuntimeMeta resolve_benchmark_preprocess_meta(const Tensor& tensor,
                                                        const ResolvedPreprocessPlan& plan,
                                                        const PreprocessContractFlags& flags,
                                                        const BenchmarkOptions& options) {
  // run() decodes with the metadata a provided tensor already carries, so keep it.
  if (tensor.semantic.preprocess.has_value())
    return *tensor.semantic.preprocess;
  return resolve_benchmark_preprocess_meta_impl(tensor, plan, flags, options);
}

PreprocessRuntimeMeta sam_benchmark_preprocess_meta(BoxDecodeType decode_type, int source_width,
                                                    int source_height) {
  if (source_width < 1 || source_height < 1)
    throw std::runtime_error("Model::benchmark: Segment Anything geometry must be positive");
  // Each model's encoder canvas and resize: MobileSAM letterboxes 1024 at the
  // top left; EdgeTAM and EfficientSAM stretch to 1024, EfficientSAM3 to 1008.
  const int canvas = decode_type == BoxDecodeType::EfficientSam3 ? 1008 : 1024;
  PreprocessRuntimeMeta meta;
  meta.original_width = source_width;
  meta.original_height = source_height;
  meta.resized_width = meta.resized_height = canvas;
  if (decode_type != BoxDecodeType::MobileSam) {
    meta.scaled_width = meta.scaled_height = canvas;
    meta.resize_mode = "stretch";
    meta.affine_m00 = meta.affine_scale_x = double(source_width) / canvas;
    meta.affine_m11 = meta.affine_scale_y = double(source_height) / canvas;
    return meta;
  }
  // The same rounding and per-axis affine the Model's top-left letterbox publishes.
  const int longest = std::max(source_width, source_height);
  meta.scaled_width = source_width == longest
                          ? canvas
                          : int(internal::nearest_letterbox_extent(source_width, canvas, longest));
  meta.scaled_height =
      source_height == longest
          ? canvas
          : int(internal::nearest_letterbox_extent(source_height, canvas, longest));
  if (meta.scaled_width < 1 || meta.scaled_height < 1)
    throw std::runtime_error("Model::benchmark: MobileSAM letterbox rounds the shorter image "
                             "side to zero pixels");
  meta.pad_right = canvas - meta.scaled_width;
  meta.pad_bottom = canvas - meta.scaled_height;
  meta.resize_mode = "letterbox";
  meta.affine_m00 = meta.affine_scale_x = double(source_width) / meta.scaled_width;
  meta.affine_m11 = meta.affine_scale_y = double(source_height) / meta.scaled_height;
  return meta;
}

Model::Options benchmark_build_model_options(const Model::Options& model_options) {
  Model::Options options = model_options;
  // Let per-run metadata override deprecated BoxDecode geometry.
  options.boxdecode_original_width = 0;
  options.boxdecode_original_height = 0;
  options.boxdecode_resize_mode.reset();
  return options;
}

} // namespace internal

BenchmarkReport internal::run_benchmark(Model& model, const BenchmarkOptions& options) {
  validate_benchmark_options(options);
  // This gate covers benchmark calls only; MLA profiling requires an idle devkit.
  static std::shared_mutex benchmark_gate;
  std::unique_lock exclusive(benchmark_gate, std::defer_lock);
  std::shared_lock shared(benchmark_gate, std::defer_lock);
  if (options.include_mla_layer_stats || options.include_mla_stage_stats) {
    exclusive.lock();
  } else {
    shared.lock();
  }
  const int num_samples = options.num_samples;
  const bool include_plugin_latency = options.include_plugin_latency;

  constexpr int kWarmupBatches = 100;
  constexpr int kTimeoutMs = 120000;
  const std::string input_source = options.inputs.empty() ? "synthetic" : "provided";
  const TensorList inputs = options.inputs.empty()
                                ? make_synthetic_benchmark_inputs(model, options)
                                : prepare_provided_benchmark_inputs(model, options);
  // num_samples counts inferences; each push submits one whole batch of them.
  const int logical_batch_size = model.compiled_batch_size();
  const int min_batches = 1 + (num_samples - 1) / logical_batch_size;
  const Model::Options benchmark_model_options =
      internal::ModelAccess::resolved_post_kind(model) == internal::PostRouteStageKind::BoxDecode
          ? internal::benchmark_build_model_options(internal::ModelAccess::options(model))
          : internal::ModelAccess::options(model);

  RunOptions latency_run_options;
  latency_run_options.startup_preflight = false;

  MeasureReport latency_measured;
  MeasureReport throughput_measured;
  int latency_batches = 0;
  {
    Model::Runner latency_runner = ModelAccess::build_benchmark_runner(
        model, inputs, latency_run_options, benchmark_model_options);
    for (int i = 0; i < kWarmupBatches; ++i) {
      if (!latency_runner.push(inputs)) {
        latency_runner.close();
        throw std::runtime_error("Model::benchmark: latency warmup push failed");
      }
      Sample out = latency_runner.pull(kTimeoutMs);
      require_benchmark_output(out, "latency warmup");
    }

    MeasureScope measure = latency_runner.start_measurement(make_benchmark_measure_options(
        kTimeoutMs, include_plugin_latency, input_source, "NEAT Benchmark latency"));
    const auto min_end =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(options.min_duration_ms);
    while (latency_batches < min_batches || std::chrono::steady_clock::now() < min_end) {
      if (!latency_runner.push(inputs)) {
        latency_runner.close();
        throw std::runtime_error("Model::benchmark: latency measured push failed");
      }
      Sample out = latency_runner.pull(kTimeoutMs);
      require_benchmark_output(out, "latency measured");
      ++latency_batches;
    }

    latency_measured = measure.stop();
    latency_runner.close();
  }

  Telemetry telemetry;

  RunOptions throughput_run_options;
  throughput_run_options.startup_preflight = false;

  int pushed = 0;
  {
    Model::Runner runner = ModelAccess::build_benchmark_runner(
        model, inputs, throughput_run_options, benchmark_model_options);
    const bool defer_eos_until_outputs_drained =
        ModelAccess::uses_direct_mla_public_output_boundary(model);
    for (int i = 0; i < kWarmupBatches; ++i) {
      if (!runner.push(inputs)) {
        runner.close();
        throw std::runtime_error("Model::benchmark: throughput warmup push failed");
      }
      Sample out = runner.pull(kTimeoutMs);
      require_benchmark_output(out, "throughput warmup");
    }

    TelemetryMonitor telemetry_monitor;
    internal::TelemetryMonitorAccess::prepare_benchmark(telemetry_monitor);
    MeasureScope measure = runner.start_measurement(make_benchmark_measure_options(
        kTimeoutMs, include_plugin_latency, input_source, "NEAT Benchmark throughput"));
    internal::TelemetryMonitorAccess::arm_benchmark(telemetry_monitor);
    const auto min_end =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(options.min_duration_ms);

    // Pull only after the corresponding input has been pushed.
    std::mutex count_mu;
    std::condition_variable count_cv;
    bool pushing = true;
    int pulled = 0;
    std::exception_ptr pull_error;
    std::thread pull_thread([&] {
      try {
        for (;;) {
          {
            std::unique_lock<std::mutex> lock(count_mu);
            count_cv.wait(lock, [&] { return pulled < pushed || !pushing; });
            if (pulled == pushed) {
              break;
            }
          }
          Sample out = runner.pull(kTimeoutMs);
          require_benchmark_output(out, "throughput measured");
          ++pulled;
        }
      } catch (...) {
        {
          std::lock_guard<std::mutex> lock(count_mu);
          pull_error = std::current_exception();
        }
        // Unblock a producer when output draining fails.
        runner.close_input();
      }
    });
    const auto finish_pushing = [&] {
      {
        std::lock_guard<std::mutex> lock(count_mu);
        pushing = false;
      }
      count_cv.notify_one();
    };

    try {
      while (pushed < min_batches || std::chrono::steady_clock::now() < min_end) {
        if (!runner.push(inputs)) {
          throw std::runtime_error("Model::benchmark: throughput measured push failed");
        }
        {
          std::lock_guard<std::mutex> lock(count_mu);
          ++pushed;
          if (pull_error) {
            break;
          }
        }
        count_cv.notify_one();
      }
      finish_pushing();
      if (!defer_eos_until_outputs_drained) {
        runner.close_input();
      }
      pull_thread.join();
      if (defer_eos_until_outputs_drained) {
        runner.close_input();
      }
    } catch (...) {
      finish_pushing();
      runner.close_input();
      if (pull_thread.joinable()) {
        pull_thread.join();
      }
      runner.close();
      // Report the pull failure that closed the input.
      if (pull_error) {
        std::rethrow_exception(pull_error);
      }
      throw;
    }
    if (pull_error) {
      runner.close();
      std::rethrow_exception(pull_error);
    }
    if (pulled != pushed) {
      runner.close();
      throw std::runtime_error("Model::benchmark: async measured output count mismatch");
    }

    // Seal without joining or contacting Sentinel while the model timer runs.
    // The final poll and worker teardown belong after the throughput window.
    internal::TelemetryMonitorAccess::seal_benchmark(telemetry_monitor);
    throughput_measured = measure.stop();
    telemetry = telemetry_monitor.stop();
    runner.close();
  }

  BenchmarkReport report = internal::build_benchmark_report_from_measurements(
      latency_measured, throughput_measured, num_samples, latency_batches, pushed,
      std::move(telemetry));
  report.input = input_source;
  if (options.include_mla_layer_stats) {
    report.mla_layer_stats.status = collection_status("MLA layer stats", [&] {
      report.mla_layer_stats.layers = collect_mla_layer_stats(
          require_mpk_contract(model), ModelAccess::pack(model).mla_profile_plugin_indices());
    });
  }
  if (options.include_mla_stage_stats) {
    report.mla_stage_stats.status = collection_status("MLA stage stats", [&] {
      report.mla_stage_stats.stages = collect_mla_stage_stats(require_mpk_contract(model));
    });
  }
  const double batch_throughput = throughput_measured.throughput_batches_per_s;
  const Telemetry& board = report.telemetry;

  const auto old_flags = std::cout.flags();
  const auto old_precision = std::cout.precision();
  std::cout << std::fixed << std::setprecision(2);
  std::cout << "NEAT Benchmark\n";
  std::cout << "Input: " << input_source << "\n";
  std::cout << "Samples: " << num_samples << " inferences\n";
  std::cout << "Compiled batch: " << logical_batch_size << "\n";
  std::cout << "Measurement detail: "
            << (include_plugin_latency ? "e2e+throughput+plugin-latency" : "e2e+throughput-only")
            << "\n";
  std::cout << "Latency: " << report.latency_ms << " ms per batch\n";
  std::cout << "Latency window: " << latency_measured.elapsed_s << " s, "
            << std::int64_t{latency_batches} * logical_batch_size << " inferences\n";
  std::cout << "FPS:     " << report.fps << " inferences/s\n";
  std::cout << "Batch throughput: " << batch_throughput << " batches/s\n";
  std::cout << "Throughput window: " << report.throughput_duration_ms / 1000.0 << " s, "
            << report.throughput_samples << " inferences\n";
  if (include_plugin_latency) {
    std::cout << "Plugin latency latency-run: " << latency_measured.plugin_latency_source << "/"
              << latency_measured.plugin_latency_status << " rows="
              << (latency_measured.plugin_latency.size() +
                  latency_measured.plugin_latency_unattributed.size())
              << "\n";
    std::cout << "Plugin latency throughput-run: " << throughput_measured.plugin_latency_source
              << "/" << throughput_measured.plugin_latency_status << " rows="
              << (throughput_measured.plugin_latency.size() +
                  throughput_measured.plugin_latency_unattributed.size())
              << "\n";
  }
  const auto print_metric = [](const char* label, const TelemetryStats& metric, const char* unit) {
    if (metric.samples == 0) {
      return;
    }
    std::cout << label << metric.mean << " " << unit;
    if (metric.minimum != metric.maximum) {
      std::cout << " avg, " << metric.maximum << " " << unit << " max";
    }
    std::cout << "\n";
  };
  if (board.power_som_watts.samples > 0) {
    std::cout << "Power:         " << report.avg_power_watts << " W avg, "
              << report.peak_power_watts << " W peak (SoM)\n";
    print_metric("MLA power:     ", board.power_mla_watts, "W");
    std::cout << "Energy:        " << report.energy_joules << " J for " << num_samples
              << " inferences\n";
  } else {
    std::cout << "Power: unavailable ("
              << (board.status == "ok" ? "Sentinel reported no SoM power" : board.status) << ")\n";
  }
  if (board.status == "ok") {
    print_metric("Die temp:      ", board.die_temperature_max_c, "°C");
    print_metric("CPU usage:     ", board.cpu_usage_pct, "%");
    print_metric("MLA memory:    ", board.mla_memory_mib, "MiB");
    print_metric("EV74 memory:   ", board.ev74_memory_mib, "MiB");
    print_metric("Linux memory:  ", board.linux_memory_used_mib, "MiB");
    std::cout << "Telemetry:     Sentinel " << board.sentinel_version << ", " << board.samples
              << " samples\n";
  }
  std::cout.flags(old_flags);
  std::cout.precision(old_precision);

  return report;
}

namespace internal {

namespace {

void require_benchmark_measure_report_window(const MeasureReport& report, const char* label,
                                             int expected_samples) {
  if (expected_samples <= 0) {
    throw std::runtime_error("Model::benchmark: expected_samples must be > 0");
  }
  const auto expected_u64 = static_cast<std::uint64_t>(expected_samples);
  const auto expected_size = static_cast<std::size_t>(expected_samples);
  if (report.counters.outputs_pulled != expected_u64) {
    std::ostringstream oss;
    oss << "Model::benchmark: " << label << " measured output count mismatch"
        << " (expected=" << expected_samples
        << ", outputs_pulled=" << report.counters.outputs_pulled << ")";
    throw std::runtime_error(oss.str());
  }
  if (report.end_to_end.count != expected_size) {
    std::ostringstream oss;
    oss << "Model::benchmark: " << label << " measurement collected " << report.end_to_end.count
        << " end-to-end samples for " << expected_samples
        << " pulled outputs; cannot publish benchmark result";
    throw std::runtime_error(oss.str());
  }
  if (report.graph_sample_timing_unkeyed != 0U || report.graph_sample_timing_misses != 0U) {
    std::ostringstream oss;
    oss << "Model::benchmark: " << label << " measurement has unreliable graph sample correlation"
        << " (unkeyed=" << report.graph_sample_timing_unkeyed
        << ", misses=" << report.graph_sample_timing_misses << ")";
    throw std::runtime_error(oss.str());
  }
  if (report.counters.inputs_dropped != 0U || report.counters.outputs_dropped != 0U) {
    std::ostringstream oss;
    oss << "Model::benchmark: " << label << " measurement dropped inputs or outputs"
        << " (inputs_dropped=" << report.counters.inputs_dropped
        << ", outputs_dropped=" << report.counters.outputs_dropped << ")";
    throw std::runtime_error(oss.str());
  }
}

void require_finite_positive(double value, const char* field) {
  if (!std::isfinite(value) || value <= 0.0) {
    std::ostringstream oss;
    oss << "Model::benchmark: " << field << " must be finite and positive; got " << value;
    throw std::runtime_error(oss.str());
  }
}

} // namespace

BenchmarkReport build_benchmark_report_from_measurements(const MeasureReport& latency_report,
                                                         const MeasureReport& throughput_report,
                                                         int num_samples, int latency_batches,
                                                         int throughput_batches,
                                                         Telemetry telemetry) {
  require_benchmark_measure_report_window(latency_report, "latency", latency_batches);
  require_benchmark_measure_report_window(throughput_report, "throughput", throughput_batches);

  const int latency_batch =
      latency_report.options.logical_batch_size > 0 ? latency_report.options.logical_batch_size : 1;
  const int throughput_batch = throughput_report.options.logical_batch_size > 0
                                   ? throughput_report.options.logical_batch_size
                                   : 1;
  if (latency_batch != throughput_batch) {
    std::ostringstream oss;
    oss << "Model::benchmark: latency and throughput measurement windows disagree on logical "
           "batch size"
        << " (latency=" << latency_batch << ", throughput=" << throughput_batch << ")";
    throw std::runtime_error(oss.str());
  }

  require_finite_positive(latency_report.end_to_end.avg_ms, "latency_ms");
  require_finite_positive(throughput_report.throughput_batches_per_s, "throughput_batches_per_s");
  require_finite_positive(throughput_report.throughput_inferences_per_s,
                          "throughput_inferences_per_s");

  const double expected_inference_tput =
      throughput_report.throughput_batches_per_s * static_cast<double>(throughput_batch);
  const double tolerance = std::max(1e-9, std::abs(expected_inference_tput) * 1e-9);
  if (std::abs(throughput_report.throughput_inferences_per_s - expected_inference_tput) >
      tolerance) {
    std::ostringstream oss;
    oss << "Model::benchmark: throughput_inferences_per_s must equal batches/s multiplied by "
           "logical batch size"
        << " (batches_per_s=" << throughput_report.throughput_batches_per_s
        << ", logical_batch_size=" << throughput_batch
        << ", inferences_per_s=" << throughput_report.throughput_inferences_per_s << ")";
    throw std::runtime_error(oss.str());
  }

  BenchmarkReport out;
  out.latency_ms = latency_report.end_to_end.avg_ms;
  out.latency_p50_ms = latency_report.end_to_end.p50_ms;
  out.latency_p95_ms = latency_report.end_to_end.p95_ms;
  out.latency_p99_ms = latency_report.end_to_end.p99_ms;
  out.fps = throughput_report.throughput_inferences_per_s;
  // The public field is an int: a window too long for it saturates instead of wrapping.
  out.throughput_samples = static_cast<int>(std::min<std::int64_t>(
      std::int64_t{throughput_batches} * throughput_batch, std::numeric_limits<int>::max()));
  out.throughput_duration_ms = throughput_report.elapsed_s * 1000.0;
  if (telemetry.power_som_watts.samples > 0) {
    out.avg_power_watts = telemetry.power_som_watts.mean;
    out.peak_power_watts = telemetry.power_som_watts.maximum;
    // Normalize energy to num_samples inferences, independent of window length.
    out.energy_joules = out.avg_power_watts * static_cast<double>(num_samples) / out.fps;
  }
  out.telemetry = std::move(telemetry);
  return out;
}

} // namespace internal

} // namespace simaai::neat
