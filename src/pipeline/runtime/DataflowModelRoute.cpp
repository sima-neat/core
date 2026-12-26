// A model route on the Dataflow backend (DataflowModelRoute.h).
#if defined(SIMANEAT_WITH_DATAFLOW)

#include "pipeline/runtime/DataflowModelRoute.h"

#include "builder/NodeContractProvider.h"
#include "nodes/common/Output.h"
#include "nodes/common/internal/QueueOptionsAccess.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/internal/ImageTransformPolicy.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/DetectionTypes.h"
#include "pipeline/FeatureTypes.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/CapsBridge.h"
#include "pipeline/internal/CapsText.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/InputPolicy.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/PipelineBuild.h"
#include "pipeline/internal/RenderedMlaContractQuery.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/sima/KernelTensorLayout.h"
#include "pipeline/internal/TensorUtil.h"
#include "pipeline/internal/UxLogging.h"
#include "pipeline/internal/sima/BoxDecodeGeometry.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include "pipeline/internal/sima/PreprocFrameAdapter.h"
#include "pipeline/internal/sima/StageRecipePreparation.h"
#include "pipeline/runtime/DataflowDecodeGeometry.h"
#include "pipeline/runtime/DataflowDeviceMemory.h"
#include "pipeline/runtime/DataflowInputBinding.h"
#include "pipeline/runtime/DataflowRun.h"

#include <simaai/scheduler/client/kernel.h>

#if defined(SIMANEAT_WITH_DATAFLOW_SOC)
#include "dataflow/soc/mla_op.h"
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
#include "dataflow/soc/kernel_op.h"
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace simaai::neat::runtime {

namespace {

namespace df = pipeline_internal::df;
namespace si = pipeline_internal::sima;
namespace client = ::simaai::scheduler::client;

std::string upper(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

// A contract dtype token as the published tensor-set descriptor carries it and the pull reads it
// (StageRecipePreparation.cpp tensorbuffer_dtype_from_token_local, InputStreamPull.cpp
// tensor_dtype_from_tensor_set_descriptor). nullopt: a token this backend does not carry.
std::optional<TensorDType> dtype_of(const std::string& token) {
  const std::string up = upper(token);
  if (up == "INT8" || up == "EVXX_INT8")
    return TensorDType::Int8;
  if (up == "UINT8" || up == "U8" || up == "EVXX_UINT8")
    return TensorDType::UInt8;
  if (up == "BF16" || up == "BFLOAT16" || up == "EVXX_BFLOAT16")
    return TensorDType::BFloat16;
  if (up == "FP32" || up == "FLOAT32" || up == "EVXX_FP32" || up == "EVXX_FLOAT32")
    return TensorDType::Float32;
  if (up == "INT16" || up == "EVXX_INT16")
    return TensorDType::Int16;
  if (up == "UINT16" || up == "EVXX_UINT16")
    return TensorDType::UInt16;
  if (up == "INT32" || up == "EVXX_INT32")
    return TensorDType::Int32;
  return std::nullopt;
}

// The output caps' format token (StageRecipePreparation.cpp
// processmla_caps_format_from_dtype_local): what a GStreamer pull leaves in TessSpec::format and
// in Sample::payload_tag.
std::string caps_format_of(const std::string& token) {
  const std::string up = upper(token);
  if (up.empty() || up == "INT8")
    return "EVXX_INT8";
  if (up == "FP32" || up == "FLOAT32")
    return "FP32";
  if (up == "FP64" || up == "FLOAT64")
    return "FP64";
  if (up == "BF16" || up == "BFLOAT16")
    return "EVXX_BFLOAT16";
  return up;
}

std::int64_t dtype_size(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::UInt16:
  case TensorDType::Int16:
  case TensorDType::BFloat16:
    return 2;
  case TensorDType::Int32:
  case TensorDType::Float32:
    return 4;
  case TensorDType::Float64:
    return 8;
  default:
    return 1;
  }
}

const char* dtype_text(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::UInt8:
    return "UInt8";
  case TensorDType::Int8:
    return "Int8";
  case TensorDType::UInt16:
    return "UInt16";
  case TensorDType::Int16:
    return "Int16";
  case TensorDType::Int32:
    return "Int32";
  case TensorDType::BFloat16:
    return "BFloat16";
  case TensorDType::Float32:
    return "Float32";
  case TensorDType::Float64:
    return "Float64";
  default:
    return "tensor";
  }
}

TensorLayout layout_of(const std::string& token) {
  const std::string normalized = si::tensorsemantics::normalize_layout_token(token);
  if (normalized == "HWC")
    return TensorLayout::HWC;
  if (normalized == "CHW")
    return TensorLayout::CHW;
  if (normalized == "HW")
    return TensorLayout::HW;
  return TensorLayout::Unknown;
}

// A slot's alignment in the runtime's pools: every alignment a kernel may ask of a tensor that is a
// view of a port's buffer (soc::KernelOp::Options::Packing) divides it, and BoxDecode's outputs
// lie at multiples of it in their one buffer (the layout GStreamer's stage arena gives them).
constexpr std::size_t kSlotAlignment = 64;

std::size_t aligned(std::size_t bytes) {
  return (bytes + kSlotAlignment - 1U) & ~(kSlotAlignment - 1U);
}

// The MLA's buffers: the model compiler makes each input and output buffer of a model a multiple
// of this many bytes, so a buffer is up to 15 bytes longer than the tensor in it
// (DataflowModelRoute.h, "The MLA's padding").
constexpr std::uint64_t kMlaBufferGranule = 16;

// Whether an MLA input buffer of `buffer` bytes is a tensor of `tensor` bytes with the MLA's
// padding behind it: longer than the tensor, and the tensor's bytes rounded up to the granule.
bool mla_pads(std::uint64_t tensor, std::uint64_t buffer) {
  return tensor != 0U && tensor < buffer &&
         (tensor + kMlaBufferGranule - 1U) / kMlaBufferGranule * kMlaBufferGranule == buffer;
}

// The axes of an image stage's frame tensor, [1, height, width, channels].
constexpr std::size_t kHeightAxis = 1, kWidthAxis = 2;

// The channels of a packed frame when nothing the build says gives them.
std::int64_t channels_of(std::string_view format) {
  return format == "GRAY8" ? 1 : 3;
}

// What a program sets when a Preproc's data type is one its kernel or a pull does not have.
constexpr const char* kPreprocDtypes = "set PreprocOptions::output_dtype to \"INT8\" or \"BF16\"";

std::string dims_text(const std::vector<std::int64_t>& shape) {
  std::string out = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    out += (i == 0 ? "" : ",") + std::to_string(shape[i]);
  }
  return out + "]";
}

// The rank, each dim and the shape of a tensor's caps.
void append_shape(pipeline_internal::CapsText& caps, const std::vector<std::int64_t>& shape) {
  caps.integer("rank", static_cast<std::int32_t>(shape.size()));
  std::string csv;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    caps.integer("dim" + std::to_string(i), static_cast<std::int32_t>(shape[i]));
    csv += (i == 0U ? "" : ",") + std::to_string(shape[i]);
  }
  caps.string("shape", csv);
}

// The `format` of the caps of an item of one tensor that says its detection format, when it is one
// FormatTag names; "" otherwise: the caps say the dtype
// (tensor_envelope_spec_from_sample_or_throw).
std::string detection_caps_format(std::span<const Tensor> item) {
  const auto& detection = item.front().semantic.detection;
  return item.size() == 1U && detection ? format_tag_name(FormatSpec(detection->format).tag) : "";
}

} // namespace

std::string dataflow_tensor_text(TensorDType dtype, const std::vector<std::int64_t>& shape) {
  return dtype_text(dtype) + (" " + dims_text(shape));
}

std::string dataflow_input_caps(std::span<const Tensor> item) {
  const Tensor& first = item.front();
  if (first.semantic.image) {
    pipeline_internal::CapsText caps("video/x-raw");
    caps.string("format", pipeline_internal::pixel_format_token(first.semantic.image->format))
        .integer("width", first.width())
        .integer("height", first.height());
    if (!first.semantic.image->color_space.empty()) {
      caps.string("colorimetry", first.semantic.image->color_space);
    }
    return caps.text();
  }
  std::string dtype = upper(dtype_text(first.dtype));
  std::string format = detection_caps_format(item);
  if (format.empty()) {
    format = dtype = normalize_tensor_caps_format(dtype);
  } else if (first.dtype == TensorDType::Float32 || first.dtype == TensorDType::BFloat16) {
    // Beside a format that is no dtype GStreamer writes the short name of the dtype.
    dtype = first.dtype == TensorDType::Float32 ? "FP32" : "BF16";
  }
  pipeline_internal::CapsText caps("application/vnd.simaai.tensor");
  caps.string("format", format)
      .string("representation", "tensor-set")
      .string("storage", "tensorbuffer");
  append_shape(caps, first.shape);
  return caps.string("dtype", dtype).text();
}

std::string DataflowInputCaps::of(std::span<const Tensor> item) {
  const Tensor& first = item.front();
  static const std::string none;
  const std::string& detection = first.semantic.detection ? first.semantic.detection->format : none;
  std::lock_guard<std::mutex> lock(mu_);
  const std::optional<ImageSpec>& image = first.semantic.image;
  if (text_.empty() || shape_ != first.shape || detection_ != detection ||
      image_.has_value() != image.has_value() ||
      (image && (image_->format != image->format || image_->color_space != image->color_space))) {
    text_ = dataflow_input_caps(item);
    shape_ = first.shape;
    detection_ = detection;
    image_ = image;
  }
  return text_;
}

bool dataflow_has_model_route() noexcept {
#if defined(SIMANEAT_WITH_DATAFLOW_SOC)
  return true;
#else
  return false;
#endif
}

#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)

// The frames of a route whose image preproc takes a size that changes between pushes
// (DataflowModelRoute.h).
//
// The stamp's user word of a frame states its geometry: bit 63, the width in bits 32..62, the
// height in bits 0..31 (frame_word). Bit 63 keeps Core's reading of the word as "pushed sequence
// number plus one" (DataflowInputPort::orig_input_seq) below zero, which is "none": a model
// route is a Run of one input, whose pushes leave the word to its backend. The runtime carries
// the word through every operator untouched (Stamp::user, derive()), so the BoxDecode operator's
// key function and the pull read from the message itself which frame it came from: there is no
// entry per frame, nothing to write before a push and nothing to retire when a frame is
// dropped, evicted or still in flight at a close.
//
// The table holds, per frame geometry, what Core derives from it: the preprocess facts and the
// two kernels. It is bounded (kKept geometries, the one used longest ago replaced), guarded by
// one mutex, and every entry is immutable and shared: a reader (the Worker inside a variant's
// make, a pull, a push) keeps what it read whatever is replaced meanwhile. An entry that was
// replaced while a frame of its geometry was in flight is made again from the word (cold). The
// Worker's key function reads the stamp alone: it takes no lock and allocates nothing.
//
// The two kernels of a geometry: the preproc's is made for the frame's size (its tensors are
// the frame's). The BoxDecode kernel is the Run's loaded one (`decode_kernel`, the port's
// bound's) with the frame's geometry in the variant the stage binds for it (Kernel::with): the
// original image size in "image_size", or, for oriented boxes, the size and the frame's
// model-to-original transform in "image_geometry". A variant keeps the kernel's tensors: the
// operator prepares it from one it keeps and runs it on the buffers it has admitted. A frame
// size resized with two scales that differ by more than the rounding to whole pixels (a stretch) is
// one an oriented-box decode does not take: it is refused at its push (FrameNotCarried) and the Run
// goes on. The table starts with the bound's geometry, whose kernels the Run loaded
// (seed_dataflow_frames).
struct DataflowFrames {
  using Adapter = si::kernel_lowering::PreprocFrameAdapter;
  // What the plan fixed.
  std::shared_ptr<const Adapter::CheckedPolicy> policy; ///< the image stage's checked policy
  /// The BoxDecode stage's recipe when the route has one behind its MLA stage; else null.
  std::shared_ptr<const si::KernelStageRecipe> decode;
  /// The image stage as planned at the port's bound: a geometry's is this with its request.
  DataflowModelStage preproc_stage;
  /// What the image stage publishes with a frame of the bound's size.
  PreprocessRuntimeMeta bound_preprocess;
  std::int64_t max_width = 0, max_height = 0; ///< the port's bound
  /// The stage's capacity envelope. The bound is below it where the Input's capacity is (its
  /// declared bound, or the seed's size: GStreamer's rule, resolve_shape_limits).
  std::int64_t envelope_width = 0, envelope_height = 0;
  std::int64_t channels = 0; ///< of a packed frame (0: NV12, I420)
  bool planar = false;       ///< NV12 or I420
  std::string format;        ///< the frames' format, for messages
  bool transform = false;    ///< the stage is a Resize, ColorConvert or Normalization
  /// The Input's capacity: `max_*`, or a larger one that it declares in front of such a stage.
  std::int64_t capacity_width = 0, capacity_height = 0;
  std::vector<Adapter::Facts> behind; ///< the own facts of the image Nodes behind the stage

  struct Geometry {
    std::uint64_t word = 0;
    PreprocessRuntimeMeta preprocess; ///< what the pull publishes with a frame of it
    std::shared_ptr<df::soc::Kernel> preproc, decode;
  };
  /// As many geometries as a soc::KernelOp keeps variants: a rotation of frame sizes that the
  /// operators keep finds every size in this table too.
  static constexpr std::size_t kKept = 16;
  static constexpr std::uint64_t kFrameWord = std::uint64_t{1} << 63;
  static std::uint64_t frame_word(std::int64_t width, std::int64_t height) noexcept {
    return kFrameWord | (static_cast<std::uint64_t>(width) << 32) |
           static_cast<std::uint64_t>(height);
  }
  static std::int64_t width_of(std::uint64_t word) noexcept {
    return static_cast<std::int64_t>((word & ~kFrameWord) >> 32);
  }
  static std::int64_t height_of(std::uint64_t word) noexcept {
    return static_cast<std::int64_t>(word & 0xFFFFFFFFU);
  }

  mutable std::mutex mu;
  mutable std::array<std::shared_ptr<const Geometry>, kKept> kept;
  mutable std::array<std::uint64_t, kKept> used{};
  mutable std::uint64_t clock = 0;
  /// The Run's BoxDecode kernel, at the port's bound (the operator's own); null without a
  /// BoxDecode stage. Written once when the route is loaded (seed_dataflow_frames), before its
  /// Session exists and before any push.
  std::shared_ptr<df::soc::Kernel> decode_kernel;
  /// The word of the frame that passed dataflow_frame_word last: a push of the same geometry
  /// compares with it and asks nothing else.
  mutable std::atomic<std::uint64_t> passed{0};
};

struct DataflowModelRoute::PushedDecode {
  std::shared_ptr<const si::KernelStageRecipe> recipe;
  std::shared_ptr<DataflowDecodeGeometries> geometries; ///< the Input's
  std::size_t index = 0;                                ///< of the decode there
};

#endif // SIMANEAT_WITH_DATAFLOW_SOC_KERNELS

namespace {

// The dtype of a kernel request's tensor, as Core's tensors name it.
std::optional<TensorDType> dtype_of(client::DType dtype) {
  switch (dtype) {
  case client::DType::Float32:
    return TensorDType::Float32;
  case client::DType::BFloat16:
    return TensorDType::BFloat16;
  case client::DType::Int8:
    return TensorDType::Int8;
  case client::DType::UInt8:
    return TensorDType::UInt8;
  case client::DType::Int16:
    return TensorDType::Int16;
  case client::DType::Int32:
    return TensorDType::Int32;
  case client::DType::UInt16:
    return TensorDType::UInt16;
  default:
    return std::nullopt;
  }
}

std::string scalar_text(const client::ParameterScalar& scalar) {
  return std::visit(
      [](const auto& value) -> std::string {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, std::string>) {
          return value;
        } else if constexpr (std::is_same_v<T, bool>) {
          return value ? "true" : "false";
        } else if constexpr (std::is_same_v<T, double>) {
          char text[40];
          std::snprintf(text, sizeof text, "%.17g", value);
          return text;
        } else {
          return std::to_string(value);
        }
      },
      scalar.value);
}

// A kernel request's parameters as text, for the [NEAT] trace: "name=value, ...".
std::string parameters_text(const std::vector<client::Parameter>& parameters) {
  std::string out;
  for (const client::Parameter& parameter : parameters) {
    out += (out.empty() ? "" : ", ") + parameter.name + "=";
    if (const auto* scalar = std::get_if<client::ParameterScalar>(&parameter.value.value)) {
      out += scalar_text(*scalar);
    } else if (const auto* array = std::get_if<client::ParameterArray>(&parameter.value.value)) {
      out += "[";
      for (std::size_t i = 0; i < array->size(); ++i) {
        out += (i == 0 ? "" : ",") + scalar_text((*array)[i]);
      }
      out += "]";
    } else {
      out += "(...)";
    }
  }
  return out;
}

// The EV74 firmware a kernel stage on the EV74 runs on (the Kernels package's).
constexpr std::string_view kKernelsFirmwareName = "sima-neat-native-cvu-fw";

const char* target_text(client::Hardware target) {
  return target == client::Hardware::A65 ? "A65" : "EV74";
}

// The caps format token of a kernel stage's output (StageRecipePreparation.cpp
// processcvu_caps_format_from_dtype_local): what a GStreamer pull leaves in TessSpec::format and
// in Sample::payload_tag behind a kernel stage.
std::string kernel_caps_format_of(const std::string& token, const std::string& fallback) {
  const std::string up = upper(token);
  if (up.empty()) {
    return fallback.empty() ? std::string("EVXX_INT8") : fallback;
  }
  if (up.rfind("EVXX_", 0) == 0) {
    return up;
  }
  if (up == "INT8" || up == "INT16" || up == "INT32") {
    return "EVXX_" + up;
  }
  if (up == "FP16" || up == "FLOAT16" || up == "HALF") {
    return "EVXX_FLOAT16";
  }
  if (up == "FP32" || up == "FLOAT32") {
    return "EVXX_FLOAT32";
  }
  if (up == "BF16" || up == "BFLOAT16") {
    return "EVXX_BFLOAT16";
  }
  return up;
}

// The stage's name: its name in the model package, with the prefix and suffix the Graph's creator
// set (plan_dataflow_model_route), as GStreamer's publication keys the stage
// (stage_key_from_stage_spec_local).
std::string stage_key_of(const si::StageStaticSpec& stage) {
  return stage.logical_stage_id.empty() ? stage.element_name : stage.logical_stage_id;
}

std::string stage_kind_text(const si::StageStaticSpec& stage) {
  if (stage.native_kernel && !stage.native_kernel->requests.empty()) {
    return stage.native_kernel->requests.front().operation + "@" +
           target_text(stage.native_kernel->target);
  }
  if (stage.native_kernel) {
    return (stage.processcvu.graph_name.empty() ? stage.kernel_kind : stage.processcvu.graph_name) +
           "@" + target_text(stage.native_kernel->target);
  }
  return stage.kernel_kind.empty() ? stage.plugin_kind : stage.kernel_kind;
}

// What stage `made` of `node` does, for a report's reader (DataflowModelStage::work).
const char* stage_work(const DataflowModelStage& made, const Node* node) {
  if (std::holds_alternative<DataflowModelStage::Mla>(made.kind)) {
    return "inference";
  }
  if (std::holds_alternative<DataflowModelStage::Wire>(made.kind)) {
    return "result formatting";
  }
  const auto* const image = dynamic_cast<const Preproc*>(node);
  if (const auto* policy = image ? internal::ImageTransformAccess::policy(*image) : nullptr) {
    switch (policy->mode) {
    case internal::ImageTransformMode::Resize:
      return "resizing";
    case internal::ImageTransformMode::ColorConvert:
      return "color conversion";
    case internal::ImageTransformMode::Normalization:
      return "normalization";
    }
  }
  constexpr std::array<std::pair<std::string_view, const char*>, 11> kWork{{
      {"preproc", "preprocessing"},
      {"boxdecode", "box decoding"},
      {"quant", "quantization"},
      {"quanttess", "quantization"},
      {"dequant", "dequantization"},
      {"detessdequant", "dequantization"},
      {"cast", "type conversion"},
      {"casttess", "type conversion"},
      {"detesscast", "type conversion"},
      {"tess", "layout conversion"},
      {"detess", "layout conversion"},
  }};
  const std::string& operation = std::get<DataflowModelStage::Kernel>(made.kind).operation;
  const auto* const known =
      std::ranges::find(kWork, operation, &decltype(kWork)::value_type::first);
  return known != kWork.end() ? known->second : "processing";
}

// A stage as an error names it: its place in the route, its name, its kind and target, its
// model: "stage 2 'detess_dequant_0' (kernel detessdequant on the EV74) of model yolo11n".
std::string stage_subject(std::size_t index, const si::StageStaticSpec& stage,
                          const std::string& model) {
  std::string kind;
  if (stage.payload_kind == si::StagePayloadKind::ProcessMla) {
    kind = "model on the MLA";
  } else if (stage.native_kernel) {
    const si::KernelStageRecipe& recipe = *stage.native_kernel;
    kind = "kernel " +
           (!recipe.requests.empty()               ? recipe.requests.front().operation
            : !stage.processcvu.graph_name.empty() ? stage.processcvu.graph_name
                                                   : stage.kernel_kind) +
           " on the " + target_text(recipe.target);
  } else {
    kind = stage.kernel_kind.empty() ? stage.plugin_kind : stage.kernel_kind;
  }
  return "stage " + std::to_string(index) + " '" + stage_key_of(stage) + "' (" + kind + ")" +
         (model.empty() ? std::string() : " of model " + model);
}

// The pulled tensor of the route: the last stage's one published output `out`, described as
// GStreamer's publication and pull describe it.
void describe_pulled(const si::StageStaticSpec& stage, const si::LogicalTensorStaticSpec& out,
                     TensorDType dtype, DataflowPulledTensor& pulled) {
  pulled.dtype = dtype;
  pulled.layout = layout_of(out.layout);
  pulled.shape = out.shape;
  pulled.strides_bytes = out.stride_bytes;
  if (pulled.strides_bytes.empty()) {
    // StageRecipePreparation.cpp contiguous_stride_bytes_local.
    pulled.strides_bytes.assign(pulled.shape.size(), 0);
    std::int64_t stride = dtype_size(pulled.dtype);
    for (std::size_t i = pulled.shape.size(); i-- > 0U;) {
      pulled.strides_bytes[i] = stride;
      stride *= std::max<std::int64_t>(pulled.shape[i], 1);
    }
  }
  pulled.byte_offset = out.byte_offset;
  pulled.size_bytes = out.size_bytes;
  pulled.stage_key = stage_key_of(stage);
  pulled.route.stage_key = pulled.stage_key;
  pulled.route.logical_index = out.logical_index;
  pulled.route.backend_output_index = out.backend_output_index;
  pulled.route.route_slot = out.output_slot;
  // One output buffer: the final layout's allocation 0 (build_publish_contract_from_manifest_
  // stage_local names a finalized stage's physical outputs "allocation_<index>").
  pulled.route.physical_index = 0;
  pulled.route.memory_index = 0;
  pulled.route.physical_byte_offset = out.byte_offset;
  pulled.route.name =
      out.logical_name.empty() ? "output" + std::to_string(out.logical_index) : out.logical_name;
  pulled.route.backend_name = out.backend_name;
  pulled.route.segment_name = "allocation_0";
  if (out.quant.has_value()) {
    QuantSpec quant;
    quant.axis = out.quant->axis;
    for (const double scale : out.quant->scales) {
      quant.scales.push_back(static_cast<float>(scale));
    }
    for (const std::int64_t zero_point : out.quant->zero_points) {
      quant.zero_points.push_back(static_cast<std::int32_t>(zero_point));
    }
    if (!quant.scales.empty()) {
      quant.scale = quant.scales.front();
    }
    if (!quant.zero_points.empty()) {
      quant.zero_point = quant.zero_points.front();
    }
    pulled.quant = std::move(quant);
  }
}

// Where an MLA stage of several input buffers reads them, when the kernel stage in front (`pre`)
// writes them all into one buffer (a model of several inputs, DataflowModelRoute.h): each physical
// output of `pre` at a multiple of kSlotAlignment, in its physical order, as long as the longer of
// what `pre` writes there and what the MLA reads there; each MLA input buffer a range of the
// output it is bound to, from the offset the manifest gives it there. Or the MLA reads one buffer
// that the package packs the outputs into: each where the package puts it.
struct MlaInputLayout {
  std::vector<std::size_t> buffer_at;            ///< per physical output of `pre`: its offset
  std::vector<DataflowModelStage::Range> inputs; ///< per MLA input buffer, the model's order
  std::size_t bytes = 0;                         ///< the one buffer's
};

// "" with `layout` filled; otherwise the fact about the MLA stage `mla` that this backend does
// not carry.
std::string lay_out_mla_inputs(const si::StageStaticSpec& pre, const si::StageStaticSpec& mla,
                               MlaInputLayout& layout) {
  const std::size_t buffers = pre.physical_outputs.size();
  const std::size_t inputs = mla.physical_inputs.size();
  const std::string of_pre = " of stage '" + stage_key_of(pre) + "'";
  const int batch = std::max(mla.processmla.batch_size, mla.processmla.batch_sz_model);
  // A package that packs the model's inputs: the MLA's one input buffer is the carrier that all
  // outputs of `pre` lie in, each at its offset there.
  if (inputs == 1U && buffers > 1U && mla.physical_inputs.front().model_carrier_id) {
    const si::PhysicalBufferStaticSpec& whole = mla.physical_inputs.front();
    std::size_t end = 0;
    for (const si::PhysicalBufferStaticSpec& part : pre.physical_outputs) {
      if (part.model_carrier_id != whole.model_carrier_id || part.source_byte_offset < 0 ||
          static_cast<std::uint64_t>(part.source_byte_offset) < end) {
        return "output " + std::to_string(part.physical_index) + of_pre +
               " has no place of its own in the MLA's one input buffer";
      }
      layout.buffer_at.push_back(static_cast<std::size_t>(part.source_byte_offset));
      end = layout.buffer_at.back() + static_cast<std::size_t>(part.size_bytes);
    }
    layout.bytes = static_cast<std::size_t>(whole.size_bytes);
    layout.inputs = {{0U, layout.bytes}};
    return end <= layout.bytes ? "" : "the outputs" + of_pre + " end behind its one input buffer";
  }
  // Which output of `pre` each MLA input buffer is, and where in it: the stage's binding of the
  // tensor in the buffer, and the buffer's own offset in its source.
  std::vector<std::size_t> source(inputs, buffers);
  for (const si::LogicalInputStaticSpec& tensor : mla.logical_inputs) {
    const std::string which = "its input tensor " + std::to_string(tensor.logical_index) + " (" +
                              tensor.logical_name + ")";
    if (tensor.physical_index < 0 || static_cast<std::size_t>(tensor.physical_index) >= inputs) {
      return which + " lies in an input buffer the stage does not have";
    }
    const auto k = static_cast<std::size_t>(tensor.physical_index);
    if (tensor.materialization_kind != si::TensorMaterializationKind::Direct ||
        tensor.byte_offset != 0 || tensor.size_bytes != mla.physical_inputs[k].size_bytes) {
      return which + " is not the whole of its input buffer (a repacked or offset view)";
    }
    const std::string& named = mla.physical_inputs[k].segment_name;
    // A batched model reads each output of `pre` as `batch` input buffers, one per batch entry,
    // named "<output>.batch.<entry>": entry b is the b-th of `batch` equal parts of the output,
    // back to back. The binding does not name that output (it counts the buffers); the carrier of
    // the model's execution plan does, as GStreamer's storage placement joins them.
    if (const std::size_t mark = named.rfind(".batch."); batch > 1 && mark != std::string::npos) {
      const si::PhysicalBufferStaticSpec& buffer = mla.physical_inputs[k];
      const std::string whose = named.substr(0, mark);
      const auto output = std::find_if(
          pre.logical_outputs.begin(), pre.logical_outputs.end(),
          [&whose](const si::LogicalTensorStaticSpec& out) { return out.logical_name == whose; });
      std::size_t entry = 0;
      const char* digits = named.c_str() + mark + 7;
      const bool numbered =
          *digits != '\0' && std::all_of(digits, named.c_str() + named.size(),
                                         [](char c) { return c >= '0' && c <= '9'; });
      if (numbered) {
        entry = static_cast<std::size_t>(std::strtoull(digits, nullptr, 10));
      }
      const int p = output == pre.logical_outputs.end() ? -1 : output->physical_index;
      if (!numbered || p < 0 || static_cast<std::size_t>(p) >= buffers ||
          !buffer.model_carrier_id ||
          pre.physical_outputs[static_cast<std::size_t>(p)].model_carrier_id !=
              buffer.model_carrier_id ||
          entry >= static_cast<std::size_t>(batch)) {
        return "its input buffer " + std::to_string(k) + " ('" + named +
               "') is a batch entry of no one output" + of_pre + " (of the model's batch of " +
               std::to_string(batch) + ")";
      }
      const std::uint64_t whole = pre.physical_outputs[static_cast<std::size_t>(p)].size_bytes;
      if (buffer.size_bytes * static_cast<std::uint64_t>(batch) != whole ||
          buffer.source_byte_offset !=
              static_cast<std::int64_t>(entry * static_cast<std::size_t>(buffer.size_bytes))) {
        return "its input buffer " + std::to_string(k) + " ('" + named + "') of " +
               std::to_string(buffer.size_bytes) + " bytes at " +
               std::to_string(buffer.source_byte_offset) + " is not batch entry " +
               std::to_string(entry) + " of output " + std::to_string(p) + " ('" + whose + "', " +
               std::to_string(whole) + " bytes)" + of_pre +
               ": the entries are not equal parts of it, back to back";
      }
      if (source[k] != buffers) {
        return which + " is bound to no one output buffer" + of_pre;
      }
      source[k] = static_cast<std::size_t>(p);
      continue;
    }
    if (batch > 1) {
      return "its input buffer " + std::to_string(k) + " ('" + named +
             "') is not a batch entry of an output" + of_pre + ", which each input buffer of " +
             "a batched model (batch " + std::to_string(batch) + ") is";
    }
    const auto binding =
        std::find_if(mla.input_bindings.begin(), mla.input_bindings.end(),
                     [&tensor](const si::InputBindingStaticSpec& candidate) {
                       return candidate.local_logical_input_index == tensor.logical_index;
                     });
    if (binding == mla.input_bindings.end() || binding->src_physical_output_index < 0 ||
        static_cast<std::size_t>(binding->src_physical_output_index) >= buffers ||
        source[k] != buffers) {
      return which + " is bound to no one output buffer" + of_pre;
    }
    source[k] = static_cast<std::size_t>(binding->src_physical_output_index);
    // The buffer's name is the output's: a buffer named otherwise is another view of the stage's
    // outputs.
    const auto produced = std::find_if(pre.logical_outputs.begin(), pre.logical_outputs.end(),
                                       [&](const si::LogicalTensorStaticSpec& out) {
                                         return out.physical_index == static_cast<int>(source[k]);
                                       });
    if (!named.empty() && produced != pre.logical_outputs.end() &&
        !produced->logical_name.empty() && named != produced->logical_name) {
      return "its input buffer " + std::to_string(k) + " ('" + named + "') is not output " +
             std::to_string(source[k]) + " ('" + produced->logical_name + "')" + of_pre;
    }
  }
  std::vector<std::size_t> span(buffers, 0U);
  for (std::size_t p = 0; p < buffers; ++p) {
    span[p] = static_cast<std::size_t>(pre.physical_outputs[p].size_bytes);
  }
  for (std::size_t k = 0; k < inputs; ++k) {
    const si::PhysicalBufferStaticSpec& buffer = mla.physical_inputs[k];
    if (source[k] == buffers) {
      return "its input buffer " + std::to_string(k) + " holds no input tensor";
    }
    if (buffer.size_bytes == 0U || buffer.source_byte_offset < 0) {
      return "its input buffer " + std::to_string(k) + " has no bytes or a negative offset in " +
             "its source";
    }
    span[source[k]] =
        std::max(span[source[k]], static_cast<std::size_t>(buffer.source_byte_offset) +
                                      static_cast<std::size_t>(buffer.size_bytes));
  }
  layout.buffer_at.assign(buffers, 0U);
  layout.bytes = 0;
  for (std::size_t p = 0; p < buffers; ++p) {
    layout.buffer_at[p] = layout.bytes;
    layout.bytes = aligned(layout.bytes + span[p]);
  }
  layout.inputs.clear();
  for (std::size_t k = 0; k < inputs; ++k) {
    const si::PhysicalBufferStaticSpec& buffer = mla.physical_inputs[k];
    layout.inputs.push_back(
        {layout.buffer_at[source[k]] + static_cast<std::size_t>(buffer.source_byte_offset),
         static_cast<std::size_t>(buffer.size_bytes)});
  }
  // The MLA takes disjoint ranges only (two input buffers of one output never share a byte).
  for (std::size_t a = 0; a < inputs; ++a) {
    for (std::size_t b = a + 1U; b < inputs; ++b) {
      if (layout.inputs[a].offset < layout.inputs[b].offset + layout.inputs[b].bytes &&
          layout.inputs[b].offset < layout.inputs[a].offset + layout.inputs[a].bytes) {
        return "its input buffers " + std::to_string(a) + " and " + std::to_string(b) +
               " share bytes of one output buffer" + of_pre;
      }
    }
  }
  return {};
}

// One MLA stage of the manifest as a route stage; "" or the fact about it that this backend does
// not carry (DataflowNotCarried::fact, the stage its subject). `next`
// is the stage behind it, null when the MLA stage is the route's last. The tensors the model
// publishes in an output buffer may be several, each at its byte offset (a detection model's
// heads), and the output buffers it writes may be several: the stage's one output port then holds
// them one behind the other in the model's order, each at a multiple of kSlotAlignment
// (DataflowModelStage::Mla::output_buffers). The route ends here and the pull returns the tensors
// as a list, or the stage behind is a kernel stage, whose kernels read them as views of the port.
// `prev` is the stage in front (null when the MLA stage is the route's first). A model of several
// input buffers reads them as ranges of the one buffer that a kernel stage of one invocation per
// input wrote (lay_out_mla_inputs).
std::string plan_mla_stage(const si::StageStaticSpec& stage, const si::StageStaticSpec* prev,
                           const si::StageStaticSpec* next, DataflowModelRoute& route) {
  const bool first = prev == nullptr;
  const bool last = next == nullptr;
  const si::ProcessMlaStagePayload& mla = stage.processmla;
  if (mla.model_path.empty()) {
    return "it names no model file";
  }
  // A batched model runs one job per frame: its batch entries are its input buffers (each a
  // batch entry of the pre stage's outputs, lay_out_mla_inputs) and its output buffers (one per
  // entry, which the stage behind reads back to back, mla_source).
  if ((mla.batch_size > 1 || mla.batch_sz_model > 1) && stage.physical_inputs.size() < 2U) {
    return "it is a batched MLA model (batch " +
           std::to_string(std::max(mla.batch_size, mla.batch_sz_model)) +
           ") whose batch entries are not its input buffers";
  }
  if (stage.physical_inputs.empty() || stage.logical_inputs.empty()) {
    return "it reads no input buffer";
  }
  const bool several = stage.physical_inputs.size() != 1U || stage.logical_inputs.size() != 1U;
  MlaInputLayout packed;
  if (several) {
    const std::string reads = "it reads " + std::to_string(stage.physical_inputs.size()) +
                              " input buffers (" + std::to_string(stage.logical_inputs.size()) +
                              " tensors)";
    // Planned by plan_general_stage: its output tensors in the MLA's one input buffer.
    const auto* const pre =
        first ? nullptr : std::get_if<DataflowModelStage::Kernel>(&route.stages.back().kind);
    if (!pre || pre->packed_outputs.empty() || route.inputs.empty()) {
      return reads +
             (first ? " that the application pushes"
                    : " behind stage '" + stage_key_of(*prev) + "' (" + stage_kind_text(*prev) +
                          ")") +
             ": an MLA stage of several input buffers runs behind the model's pre stage of one "
             "kernel invocation per input (Model::preprocess() in front of Model::inference())";
    }
    if (const std::string why = lay_out_mla_inputs(*prev, stage, packed); !why.empty()) {
      return why;
    }
  }
  const std::size_t tensors = stage.logical_outputs.size();
  const std::size_t buffers = stage.physical_outputs.size();
  if (buffers == 0U || tensors == 0U) {
    return "it writes " + std::to_string(buffers) + " output buffers (" + std::to_string(tensors) +
           " tensors): an MLA stage writes an output buffer and publishes a tensor in it";
  }
  // The output port: the model's one output buffer, or its several, one behind the other in the
  // model's order, each at a multiple of kSlotAlignment.
  std::vector<DataflowModelStage::Mla::Buffer> placed;
  placed.reserve(buffers);
  std::size_t port_bytes = 0;
  for (std::size_t b = 0; b < buffers; ++b) {
    const si::PhysicalBufferStaticSpec& buffer = stage.physical_outputs[b];
    if (buffers > 1U && (buffer.physical_index != static_cast<int>(b) || buffer.size_bytes == 0U)) {
      return "its " + std::to_string(buffers) +
             " output buffers are not listed in the model's "
             "order, each with its bytes (the one at place " +
             std::to_string(b) + " has the index " + std::to_string(buffer.physical_index) +
             " and " + std::to_string(buffer.size_bytes) + " bytes)";
    }
    const std::size_t at = aligned(port_bytes);
    placed.push_back({at, static_cast<std::size_t>(buffer.size_bytes), buffer.model_carrier_id,
                      buffer.source_byte_offset});
    port_bytes = at + static_cast<std::size_t>(buffer.size_bytes);
  }
  if (tensors > 1U && !last && !next->native_kernel) {
    return "it publishes " + std::to_string(tensors) +
           " tensors in its one output buffer and stage '" + stage_key_of(*next) + "' (" +
           stage_kind_text(*next) +
           ") reads them: behind an MLA stage of several tensors only a kernel stage runs (such a "
           "model also runs when Model::inference() is the route's last stage: the pull returns "
           "the tensors)";
  }
  const si::LogicalInputStaticSpec& in = stage.logical_inputs.front();
  const si::LogicalTensorStaticSpec& out = stage.logical_outputs.front();
  const si::PhysicalBufferStaticSpec& in_buffer = stage.physical_inputs.front();
  const std::optional<TensorDType> in_dtype = dtype_of(in.dtype);
  if (!several && !in_dtype) {
    return "the dtype '" + in.dtype + "' of its input is not a tensor dtype of Core";
  }
  if (!several &&
      (in.materialization_kind != si::TensorMaterializationKind::Direct || in.byte_offset != 0 ||
       in_buffer.size_bytes == 0U || in_buffer.source_byte_offset != 0)) {
    return "the MLA stage's input is not one whole buffer (a repacked or offset view)";
  }
  for (std::size_t i = 0; i < tensors; ++i) {
    // Each published tensor: a view of the one output buffer, in the stage's logical order (the
    // order GStreamer's tensor-set descriptor lists them in and its pull returns them in).
    const si::LogicalTensorStaticSpec& tensor = stage.logical_outputs[i];
    const std::string which =
        tensors == 1U ? std::string("the MLA stage's published output")
                      : "the MLA stage's published tensor " + std::to_string(i) + " of " +
                            std::to_string(tensors) + " (" + tensor.logical_name + ")";
    if (!dtype_of(tensor.dtype)) {
      return "the dtype '" + tensor.dtype + "' of " + which + " is not a tensor dtype of Core";
    }
    // Its buffer: the one buffer of a model that writes one; otherwise the one the manifest names.
    if (buffers > 1U &&
        (tensor.physical_index < 0 || static_cast<std::size_t>(tensor.physical_index) >= buffers)) {
      return which + " lies in output buffer " + std::to_string(tensor.physical_index) +
             ", and the model writes " + std::to_string(buffers) + " output buffers";
    }
    const std::uint64_t held =
        placed[buffers > 1U ? static_cast<std::size_t>(tensor.physical_index) : 0U].bytes;
    if (tensor.byte_offset < 0 || tensor.size_bytes == 0U ||
        static_cast<std::uint64_t>(tensor.byte_offset) > held ||
        tensor.size_bytes > held - static_cast<std::uint64_t>(tensor.byte_offset) ||
        tensor.shape.empty()) {
      return which + " does not lie in its output buffer";
    }
    if (tensors > 1U && ((buffers == 1U && tensor.physical_index > 0) ||
                         tensor.logical_index != static_cast<int>(i) ||
                         (i < stage.output_order.size() &&
                          (stage.output_order[i].logical_output_index != static_cast<int>(i) ||
                           stage.output_order[i].output_slot != static_cast<int>(i))))) {
      return which + " is not published in the stage's logical order from " +
             (buffers == 1U ? std::string("its one output buffer") : "its output buffers") +
             " (logical index " + std::to_string(tensor.logical_index) + ", buffer " +
             std::to_string(tensor.physical_index) + ")";
    }
  }
  // Where a published tensor lies in the output port: its buffer's place, its offset in the buffer.
  const auto in_port = [&](const si::LogicalTensorStaticSpec& tensor) {
    return static_cast<std::int64_t>(
               placed[buffers > 1U ? static_cast<std::size_t>(tensor.physical_index) : 0U].offset) +
           tensor.byte_offset;
  };
  DataflowModelStage planned;
  planned.key = stage_key_of(stage);
  planned.input_bytes = several ? packed.bytes : in_buffer.size_bytes;
  planned.output_bytes = port_bytes;
  DataflowModelStage::Mla& model = planned.kind.emplace<DataflowModelStage::Mla>();
  model.model_path = mla.model_path;
  model.inputs = std::move(packed.inputs);
  if (buffers > 1U) {
    model.output_buffers = placed;
  }
  if (first) {
    route.input_bytes = planned.input_bytes;
    route.input_dtype = *in_dtype;
    route.input_shape = in.shape;
    // The application pushes the MLA's input buffer. Where that is the model's tensor and the
    // MLA's padding, the binding's refusal of the model's tensor says so.
    std::uint64_t tensor_bytes = static_cast<std::uint64_t>(dtype_size(*in_dtype));
    for (const std::int64_t dim : in.shape) {
      tensor_bytes = dim > 0 ? tensor_bytes * static_cast<std::uint64_t>(dim) : 0U;
    }
    if (!in.shape.empty() && mla_pads(tensor_bytes, planned.input_bytes)) {
      route.input_padding = planned.input_bytes - tensor_bytes;
    }
  }
  if (last) {
    // A published tensor is a view of the pulled message at its place in the output port.
    const auto describe = [&](const si::LogicalTensorStaticSpec& tensor,
                              DataflowPulledTensor& pulled) {
      describe_pulled(stage, tensor, *dtype_of(tensor.dtype), pulled);
      pulled.byte_offset = in_port(tensor);
      pulled.route.physical_byte_offset = pulled.byte_offset;
    };
    describe(out, route.output);
    route.output.sample_label = route.output.stage_key;
    if (tensors == 1U) {
      route.output.format = caps_format_of(out.dtype);
    } else {
      // Several tensors: the stage's caps are the generic tensor-set's, without a format
      // (StageRecipePreparation.cpp build_kernel_stage_publication), so a GStreamer pull leaves
      // no TessSpec on the tensors and no tag on the Sample. Each further tensor is described as
      // the first is, and carries what an image preproc in front of the MLA publishes with every
      // frame, as the first does.
      route.output.more.reserve(tensors - 1U);
      for (std::size_t i = 1; i < tensors; ++i) {
        const si::LogicalTensorStaticSpec& tensor = stage.logical_outputs[i];
        DataflowPulledTensor& next = route.output.more.emplace_back();
        describe(tensor, next);
        next.preprocess = route.output.preprocess;
        next.frame_semantics = route.output.frame_semantics;
        next.frames = route.output.frames;
      }
    }
  }
  route.text += std::string(route.text.empty() ? "" : " -> ") + "MLA stage " + planned.key +
                " (depth " + std::to_string(model.depth) + "): ";
  if (several) {
    route.text += std::to_string(model.inputs.size()) + " inputs in one buffer of " +
                  std::to_string(planned.input_bytes) + " bytes:";
    for (const DataflowModelStage::Range& range : model.inputs) {
      route.text += " " + std::to_string(range.bytes) + " at " + std::to_string(range.offset) + ";";
    }
    route.text += " ";
  } else {
    route.text += "input " + in.dtype + " " + dims_text(in.shape) + " in " +
                  std::to_string(planned.input_bytes) + " bytes" +
                  (first && route.input_padding != 0U
                       ? " (the last " + std::to_string(route.input_padding) +
                             " the MLA's padding: the route's input is the whole buffer)"
                       : std::string()) +
                  ", ";
  }
  for (std::size_t i = 0; i < tensors; ++i) {
    const si::LogicalTensorStaticSpec& tensor = stage.logical_outputs[i];
    route.text += (i == 0U ? (tensors == 1U ? std::string("output ")
                                            : std::to_string(tensors) + " outputs in one buffer: ")
                           : std::string("; ")) +
                  tensor.dtype + " " + dims_text(tensor.shape) + " (" + tensor.layout + ") " +
                  std::to_string(tensor.size_bytes) + " bytes at " +
                  std::to_string(in_port(tensor)) + (tensor.quant ? ", quantized" : "");
  }
  route.text += " of " + std::to_string(planned.output_bytes);
  if (buffers > 1U) {
    route.text += " (the model's " + std::to_string(buffers) + " output buffers at";
    for (std::size_t b = 0; b < buffers; ++b) {
      route.text += (b == 0U ? " " : ", ") + std::to_string(placed[b].offset);
    }
    route.text += ")";
  }
  route.stages.push_back(std::move(planned));
  return {};
}

#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)

// What a kernel's port asks of a buffer it is a view of: its bytes (what the kernel reads or
// writes, the port's slot) and the alignment its tensor states (an MLA layout's, from the kernel; a
// dense or strided tensor's element alignment). soc::KernelOp checks every view against the
// kernel's own alignment again when the Run is built (instantiate: "a packing the kernel's tensors
// do not fit").
struct PortNeeds {
  std::size_t storage_bytes = 0, alignment_bytes = 0;
};
PortNeeds needs_of(const df::PortSpec& port) {
  return {df::slot_bytes(port), df::alignment_bytes(std::get<df::TensorSpec>(port.payload))};
}
std::vector<PortNeeds> needs_of(std::span<const df::PortSpec> ports) {
  std::vector<PortNeeds> out;
  for (const df::PortSpec& port : ports) {
    out.push_back(needs_of(port));
  }
  return out;
}

// The kernel of a kernel request as the Dataflow backend runs it: soc::Kernel::make, the
// runtime's own Kernels (cold; no device is touched). Defined with the kernels' making, below.
df::Result<std::shared_ptr<df::soc::Kernel>> make_request_kernel(
    std::string_view operation, bool ev74, std::span<const client::TensorSpec> inputs,
    std::span<const client::TensorSpec> outputs, std::span<const client::Parameter> parameters);

// The kernel of a request (`made`) when it is one this backend runs as one operator: `inputs` and
// `outputs` ports, no host tasks (unless `host_tasks`: a kernel that requires them gets the
// Runner's service from soc::KernelOp). What KernelOp does not run at all, make refuses with the
// fact (a varying input extent, a tensor it cannot hand the kernel); a workspace KernelOp gives
// the kernel. Null with `why`, the fact about the kernel, otherwise.
std::shared_ptr<df::soc::Kernel> plain_kernel(df::Result<std::shared_ptr<df::soc::Kernel>> made,
                                              std::size_t inputs, std::size_t outputs,
                                              std::string& why, bool host_tasks = false) {
  if (const df::Error* error = df::failure(made)) {
    why = error->message;
    return nullptr;
  }
  std::shared_ptr<df::soc::Kernel> kernel =
      std::get<std::shared_ptr<df::soc::Kernel>>(std::move(made));
  if (kernel->inputs().size() != inputs || kernel->outputs().size() != outputs) {
    why = "the kernel's contract has other ports than its request";
  } else if (kernel->host_tasks() && !host_tasks) {
    why = "the kernel needs host tasks";
  } else {
    return kernel;
  }
  return nullptr;
}

// A kernel stage's one output tensor (`planned`, as its own port; `needs`: what the kernel asks
// of it) in front of the MLA stage `next`, when the MLA's input buffer is that tensor and the
// MLA's padding: the stage's output port becomes the MLA's buffer as bytes and the tensor a view
// at its front (soc::KernelOp::Options::Packing), where the kernel writes its tensor's bytes and
// no others. The padding behind them is written by nobody after the port's pool wrote the slot
// with zeros when it made it (DataflowModelRoute.h, "The MLA's padding"). "" when the port stays
// the tensor's own (no MLA stage behind, or buffers that agree, or that differ otherwise: the
// route's check says so) and when it became the MLA's; otherwise the fact about the stage that
// this backend does not carry.
std::string pad_to_mla_input(const si::StageStaticSpec* next, const PortNeeds& needs,
                             DataflowModelStage& planned) {
  if (!next || next->payload_kind != si::StagePayloadKind::ProcessMla ||
      next->physical_inputs.size() != 1U ||
      !mla_pads(planned.output_bytes, next->physical_inputs.front().size_bytes)) {
    return {};
  }
  if (needs.alignment_bytes == 0U || kSlotAlignment % needs.alignment_bytes != 0U) {
    return "its output tensor asks for an alignment of " + std::to_string(needs.alignment_bytes) +
           " bytes, which the front of the MLA's input buffer (a buffer of bytes) does not have";
  }
  DataflowModelStage::Kernel& kernel = std::get<DataflowModelStage::Kernel>(planned.kind);
  kernel.packed_outputs.push_back(
      {kernel.output, 0U, static_cast<std::size_t>(planned.output_bytes)});
  planned.output_bytes = next->physical_inputs.front().size_bytes;
  return {};
}

// Where a kernel stage's input buffer lies in the output of the MLA stage in front of it: which of
// the MLA's output buffers it is in (`index`), that buffer's place in the MLA stage's one output
// port (`offset`) and its bytes, and where the stage's input buffer begins in it (`at`; negative:
// nowhere).
struct MlaSource {
  int index = 0;
  std::size_t offset = 0;
  std::uint64_t bytes = 0;
  std::int64_t at = 0;
};

// The MLA output buffer that a kernel stage's input buffer `carrier` (the manifest's physical
// input; null: the stage lists none) is in, behind the MLA stage `mla`.
//   - A model that writes one output buffer: that buffer, the port itself, at the place the
//     manifest gives (PhysicalBufferStaticSpec::source_byte_offset); an input that names another
//     source buffer is in none.
//   - A model that writes several: the buffer of the same carrier of the model's execution plan
//     (PhysicalBufferStaticSpec::model_carrier_id, the identity GStreamer's storage placement joins
//     a stage's input to its producer's output by) that holds the place the manifest gives in that
//     carrier. The manifest's source index says nothing there: it is 0 for every buffer a stage of
//     the model writes.
// Nothing: the input is in none of the MLA's output buffers.
std::optional<MlaSource> mla_source(const DataflowModelStage& mla,
                                    const si::PhysicalBufferStaticSpec* carrier) {
  const std::vector<DataflowModelStage::Mla::Buffer>& buffers =
      std::get<DataflowModelStage::Mla>(mla.kind).output_buffers;
  if (buffers.empty()) {
    if (carrier && carrier->source_physical_index > 0) {
      return std::nullopt;
    }
    return MlaSource{0, 0U, mla.output_bytes, carrier ? carrier->source_byte_offset : 0};
  }
  if (!carrier || !carrier->model_carrier_id) {
    return std::nullopt;
  }
  for (std::size_t b = 0; b < buffers.size(); ++b) {
    const DataflowModelStage::Mla::Buffer& buffer = buffers[b];
    if (buffer.carrier != carrier->model_carrier_id ||
        carrier->source_byte_offset < buffer.origin) {
      continue;
    }
    const std::int64_t at = carrier->source_byte_offset - buffer.origin;
    if (static_cast<std::uint64_t>(at) < buffer.bytes) {
      // The buffers of the carrier that follow this one back to back, both in the carrier and in
      // the port (a batched model's output: one buffer per batch entry, which the stage behind
      // reads as one tensor): one span of the port.
      std::uint64_t bytes = buffer.bytes;
      for (std::size_t n = b + 1U;
           n < buffers.size() && buffers[n].carrier == buffer.carrier &&
           buffers[n].origin == buffer.origin + static_cast<std::int64_t>(bytes) &&
           buffers[n].offset == buffer.offset + bytes;
           ++n) {
        bytes += buffers[n].bytes;
      }
      return MlaSource{static_cast<int>(b), buffer.offset, bytes, at};
    }
  }
  return std::nullopt;
}

// Why a kernel stage's input buffer `carrier` is in none of the output buffers of the MLA stage
// `mla` (mla_source gave nothing), as the end of a fact that begins "... reads".
std::string no_mla_source_text(const DataflowModelStage& mla,
                               const si::PhysicalBufferStaticSpec* carrier) {
  const std::size_t buffers = std::get<DataflowModelStage::Mla>(mla.kind).output_buffers.size();
  if (buffers == 0U) {
    return " output buffer " + std::to_string(carrier ? carrier->source_physical_index : 0) +
           " of the MLA stage '" + mla.key + "', which writes one output buffer";
  }
  return " a buffer that is none of the " + std::to_string(buffers) +
         " output buffers the MLA stage '" + mla.key + "' writes (" +
         (carrier && carrier->model_carrier_id
              ? "it names carrier " + std::to_string(*carrier->model_carrier_id) +
                    " of the model's plan at offset " + std::to_string(carrier->source_byte_offset)
              : std::string("it names no carrier of the model's plan")) +
         ")";
}

// "the output buffer of 1008 bytes", "output buffer 1 of 150528 bytes": the buffer `source` of the
// MLA stage `mla`, for a fact.
std::string mla_buffer_text(const DataflowModelStage& mla, const MlaSource& source) {
  return (std::get<DataflowModelStage::Mla>(mla.kind).output_buffers.empty()
              ? std::string("the output buffer")
              : "output buffer " + std::to_string(source.index)) +
         " of " + std::to_string(source.bytes) + " bytes";
}

// Where a kernel stage of several input tensors reads one of them behind the MLA stage: the offset
// in the MLA stage's output port, the MLA output buffer that holds it, and the output buffer that
// the manifest's source index of the tensor's input buffer names (only a BoxDecode stage's says
// which one, see mla_source).
struct MlaPlace {
  std::size_t offset = 0;
  int buffer = 0, source_index = 0;
};

// The place of the kernel port `port` (of `needs`) in the output port of the MLA stage `mla`: the
// place of the MLA output buffer that the tensor's input buffer is in, where that input buffer
// begins in it (mla_source), the tensor's place in the input buffer, the port's in the tensor. "",
// or why the kernel cannot read it there, to follow the tensor's name in a fact.
std::string place_in_mla_output(const si::StageStaticSpec& stage,
                                const client::TensorStagePort& port, const PortNeeds& needs,
                                const DataflowModelStage& mla, MlaPlace& place) {
  if (port.tensor >= stage.logical_inputs.size()) {
    return " reads an input tensor the stage does not have";
  }
  const si::LogicalInputStaticSpec& tensor = stage.logical_inputs[port.tensor];
  const auto carrier = std::find_if(stage.physical_inputs.begin(), stage.physical_inputs.end(),
                                    [&](const si::PhysicalBufferStaticSpec& buffer) {
                                      return buffer.physical_index == tensor.physical_index;
                                    });
  if (carrier == stage.physical_inputs.end()) {
    return " reads an input buffer the stage does not have";
  }
  const std::optional<MlaSource> within = mla_source(mla, &*carrier);
  if (!within) {
    return " reads" + no_mla_source_text(mla, &*carrier);
  }
  // In its buffer, then in the port.
  const std::uint64_t held = within->bytes;
  const std::int64_t at =
      within->at < 0 || tensor.byte_offset < 0 ? -1 : within->at + tensor.byte_offset;
  const std::uint64_t in_buffer =
      at < 0 ? held + 1U : static_cast<std::uint64_t>(at) + port.byte_offset;
  const std::uint64_t bytes = needs.storage_bytes;
  if (bytes == 0U || in_buffer > held || bytes > held - in_buffer) {
    return "'s input tensor of " + std::to_string(bytes) + " bytes at offset " +
           (at < 0 ? std::string("(negative)") : std::to_string(in_buffer)) + " does not lie in " +
           mla_buffer_text(mla, *within) + " that the MLA stage '" + mla.key + "' writes";
  }
  place = {within->offset + static_cast<std::size_t>(in_buffer), within->index,
           carrier->source_physical_index};
  if (needs.alignment_bytes == 0U || kSlotAlignment % needs.alignment_bytes != 0U ||
      place.offset % needs.alignment_bytes != 0U) {
    return "'s input tensor asks for an alignment of " + std::to_string(needs.alignment_bytes) +
           " bytes, which a view at offset " + std::to_string(place.offset) +
           " of the MLA's output buffer does not have";
  }
  return {};
}

// The tile description a stage publishes with a tiled output, as the application reads its packed
// storage of `bytes` (StageRecipePreparation.cpp apply_kernel_publication_views). Nothing: `out` is
// not `tensor` in its packed storage, or the tensor's layout has no such description.
std::optional<TessSpec> published_tiles(const client::TensorSpec& tensor,
                                        const si::LogicalTensorStaticSpec& out,
                                        std::uint64_t bytes) {
  const auto* const tiled = std::get_if<client::MlaTiled>(&tensor.layout);
  const char* const dtype = tensor.dtype == client::DType::BFloat16 ? "BF16"
                            : tensor.dtype == client::DType::Int8   ? "INT8"
                            : tensor.dtype == client::DType::UInt8  ? "UINT8"
                                                                    : nullptr;
  if (!tiled || !dtype || out.publication_relation != si::PublicationViewRelation::PackedStorage) {
    return std::nullopt;
  }
  TessSpec tess;
  tess.format = std::string("MLA_TILED_") + dtype +
                (tiled->channels == client::MlaTiled::Channels::Compact ? "_COMPACT" : "_PAD16");
  tess.slice_shape.assign(tiled->tile_shape.begin(), tiled->tile_shape.end());
  tess.axes.assign(tiled->axes.begin(), tiled->axes.end());
  tess.storage_bytes = bytes;
  return tess;
}

// Where the planes of a frame of `format` begin, one behind the other, and their pitches, its rows
// tight; a packed format has `channels` bytes a pixel.
std::vector<si::kernel_lowering::PreprocFrameAdapter::FramePlane>
tight_planes(std::string_view format, std::int64_t width, std::int64_t height,
             std::int64_t channels) {
  const auto w = static_cast<std::size_t>(width), luma = w * static_cast<std::size_t>(height);
  if (format == "NV12" || format == "NV16") {
    return {{0U, w}, {luma, w}};
  }
  if (format == "I420") {
    return {{0U, w}, {luma, w / 2U}, {luma + luma / 4U, w / 2U}};
  }
  return {{0U, w * static_cast<std::size_t>(channels)}};
}

// A UInt8 tensor with the planes of an NV12 or I420 (`format`) frame, and its name in messages.
bool is_planar_frame(const Tensor& tensor, std::string_view format) {
  const Plane* const luma = tensor.try_plane(PlaneRole::Y);
  return tensor.dtype == TensorDType::UInt8 && luma && luma->shape.size() >= 2U &&
         (format == "I420" ? tensor.is_i420() : tensor.is_nv12());
}
std::string planar_text(const std::string& format) {
  return "an " + format + " frame (a UInt8 tensor with a Y" +
         (format == "I420" ? ", a U and a V plane)" : " and a UV plane)");
}

// A stage's image as GStreamer's pull hands it out (TensorAdapters.cpp from_gst_video_sample).
void describe_image(const client::TensorStageImagePublication& image,
                    const si::ProcessCvuStagePayload& payload, DataflowPulledTensor& pulled) {
  const ImageSpec::PixelFormat format = pipeline_internal::pixel_format_from_gst(image.format);
  const bool colours = image.format == GST_VIDEO_FORMAT_RGB || image.format == GST_VIDEO_FORMAT_BGR;
  const std::int64_t pitch = image.planes.front().stride;
  pulled.image = ImageSpec{format, ""};
  pipeline_internal::CapsText caps("video/x-raw");
  caps.string("format", pipeline_internal::pixel_format_token(format))
      .integer("width", static_cast<std::int32_t>(image.width))
      .integer("height", static_cast<std::int32_t>(image.height));
  if (payload.image_fps_num > 0) {
    caps.fraction("framerate", payload.image_fps_num, payload.image_fps_den);
  }
  si::image_color_caps(image, payload, [&](const char* field, const char* text) {
    caps.string(field, text);
    if (std::string_view(field) == "colorimetry") {
      pulled.image->color_space = text;
    }
  });
  pulled.caps = caps.text();
  pulled.byte_offset = 0;
  pulled.layout = colours ? TensorLayout::HWC : TensorLayout::HW;
  using Axes = std::vector<std::int64_t>;
  pulled.shape = colours ? Axes{image.height, image.width, 3} : Axes{image.height, image.width};
  pulled.strides_bytes = colours ? Axes{pitch, 3, 1} : Axes{pitch, 1};
  constexpr PlaneRole kRoles[] = {PlaneRole::Y, PlaneRole::U, PlaneRole::V};
  const std::size_t planes = image.planes.size();
  for (std::size_t i = 0; planes > 1U && i < planes; ++i) {
    Plane& plane = pulled.planes.emplace_back();
    plane.role = i == 1U && planes == 2U ? PlaneRole::UV : kRoles[i];
    plane.shape = {image.planes[i].visible_rows, image.planes[i].visible_row_bytes};
    plane.strides_bytes = {image.planes[i].stride, 1};
    plane.byte_offset = static_cast<std::int64_t>(image.planes[i].byte_offset);
  }
}

// The image that a stage gives the one behind it; null: `stage` is none, or gives no image.
const client::TensorStageImagePublication* image_of(const si::StageStaticSpec* stage) {
  return stage && stage->native_kernel ? stage->native_kernel->image_publication.get() : nullptr;
}

// The frames an image stage is planned for: what the build says of the input's size.
struct PlannedFrame {
  /// The Input declares the frame's size: every frame has it. Otherwise width and height are a
  /// bound (0: none declared) and each frame brings its own size.
  bool fixed = false;
  std::int64_t width = 0, height = 0, channels = 0;
  /// The seed's size, when the build has a seed (0: none).
  std::int64_t seed_width = 0, seed_height = 0;
  std::string from; ///< who says the size, for messages
};

// What the build says of the frames the input will carry. The Input's declaration fixes their
// size (InputOptions::shape with every axis fixed, or width and height); a declaration that
// only bounds it (max_width and max_height, or a shape with dynamic axes and max_shape) and a
// build that says nothing leave it to each frame. A seed is an example of a frame, not a
// declaration: it must be a frame the stage takes, and fixes nothing. "" and `frame` set, or
// why the stage cannot be planned for such an input. `format`: the frames `route` reads.
std::string planned_frame(const InputOptions& declared, std::span<const Tensor> seed,
                          const std::string& format, const DataflowModelRoute& route,
                          PlannedFrame& frame) {
  const bool planar = format == "NV12" || format == "I420", gray = format == "GRAY8";
  const std::string reads = std::string(" where ") + route.owner() + " reads ";
  // [height, width, channels], or with a batch axis of 1 in front; -1: a dynamic axis.
  const auto of_shape = [gray](const std::vector<std::int64_t>& shape, std::int64_t& height,
                               std::int64_t& width, std::int64_t& channels) {
    if (gray && shape.size() == 2U) { // a GRAY8 image names no channel
      height = shape[0];
      width = shape[1];
      channels = 1;
      return true;
    }
    const std::size_t lead = shape.size() == 4U && shape[0] == 1 ? 1U : 0U;
    if (shape.size() != 3U + lead) {
      return false;
    }
    height = shape[lead];
    width = shape[lead + 1U];
    channels = shape[lead + 2U];
    return true;
  };
  if (!seed.empty()) {
    if (seed.size() != 1U) {
      return "the seed is several tensors: the stage reads one frame";
    }
    const Tensor& tensor = seed.front();
    if (planar) {
      const Plane* const luma = tensor.try_plane(PlaneRole::Y);
      if (!is_planar_frame(tensor, format) || luma->shape[0] <= 0 || luma->shape[1] <= 0) {
        return "the seed is not " + planar_text(format) + reads + format + " frames";
      }
      frame.seed_height = luma->shape[0];
      frame.seed_width = luma->shape[1];
    } else {
      if (tensor.is_composite()) {
        return "the seed is a planar image (NV12, I420)" + reads + "packed frames";
      }
      std::int64_t channels = 0;
      // Packed: its layout says HWC, or it says none and its axes say height, width, channels
      // (a Model's own dummy frame).
      using Axis = TensorAxisSemantic;
      const bool packed =
          tensor.layout == TensorLayout::HWC || (gray && tensor.layout == TensorLayout::HW) ||
          (tensor.layout == TensorLayout::Unknown &&
           (tensor.axis_semantics == std::vector<Axis>{Axis::H, Axis::W, Axis::C} ||
            tensor.axis_semantics == std::vector<Axis>{Axis::N, Axis::H, Axis::W, Axis::C}));
      if (tensor.dtype != TensorDType::UInt8 || !tensor.is_dense() || !packed ||
          !of_shape(tensor.shape, frame.seed_height, frame.seed_width, channels) ||
          frame.seed_height <= 0 || frame.seed_width <= 0 || channels <= 0) {
        return "the seed is not a packed UInt8 image of shape [height, width, channels] (or with "
               "a batch axis of 1 in front)";
      }
      frame.channels = channels;
    }
  }
  if (!declared.shape.empty()) {
    std::int64_t height = 0, width = 0, channels = 0;
    if (planar || declared.dtype != TensorDType::UInt8 ||
        !of_shape(declared.shape, height, width, channels) || channels <= 0) {
      return planar ? "the Input declares a tensor shape" + reads + format +
                          " frames (planes): declare the image's format and size instead"
                    : "the Input's declared shape is not a UInt8 frame [height, width, channels]";
    }
    frame.channels = channels;
    if (height > 0 && width > 0) {
      frame.fixed = true;
      frame.height = height;
      frame.width = width;
      frame.from = "the Input's declaration";
      return {};
    }
    // Dynamic axes: each frame's own size, up to the declared bound of the axis.
    std::int64_t max_height = 0, max_width = 0, max_channels = 0;
    if (!declared.max_shape.empty() &&
        !of_shape(declared.max_shape, max_height, max_width, max_channels)) {
      return "the Input's declared max_shape is not the bound of a frame [height, width, "
             "channels]";
    }
    frame.height = height > 0 ? height : std::max<std::int64_t>(max_height, 0);
    frame.width = width > 0 ? width : std::max<std::int64_t>(max_width, 0);
    frame.from = "each frame's own size";
    return {};
  }
  if (declared.width > 0 && declared.height > 0 && !planar) {
    frame.fixed = true;
    frame.width = declared.width;
    frame.height = declared.height;
    frame.from = "the Input's declaration";
    return {};
  }
  // NV12: one byte port whatever is declared, so a declared size is the port's frame.
  frame.width = declared.width > 0 ? declared.width : std::max(declared.max_width, 0);
  frame.height = declared.height > 0 ? declared.height : std::max(declared.max_height, 0);
  frame.from = "each frame's own size";
  return {};
}

// The image preproc stage (the Kernels package's "preproc", which GStreamer runs through a frame
// adapter); "" or the fact about it that this backend does not carry. With a declared frame
// size it is one kernel
// at that size. Without one the stage's request is the one at the port's bound and
// `route.frames` gives each frame its own (DataflowFrames). The requests, the published
// tensor's description and the preprocess facts all come from the stage's own checked policy
// (PreprocFrameAdapter), by the functions the adapter runs for a frame of that geometry. `next`
// is the stage behind it (null at the route's end): in front of an MLA stage whose input buffer
// is the kernel's tensor and the MLA's padding, the kernel writes at the buffer's front
// (pad_to_mla_input), whatever the frame's size (its output is the model's input).
std::string plan_frame_stage(const si::StageStaticSpec& stage, bool first, bool last,
                             const si::StageStaticSpec* next, const InputOptions& declared,
                             std::span<const Tensor> seed, const DataflowDecodedFrame* decoded,
                             const si::StageStaticSpec* before, DataflowModelRoute& route) {
  using Adapter = si::kernel_lowering::PreprocFrameAdapter;
  const client::TensorStageImagePublication* const front = image_of(before);
  const si::KernelStageRecipe& recipe = *stage.native_kernel;
  const si::ProcessCvuStagePayload& payload = stage.processcvu;
  if (!recipe.frame_adapter_factory || payload.graph_name != "preproc" || (!first && !front)) {
    return "it is an image stage with per-frame geometry that is not the image preproc at the "
           "route's front or behind a Node whose result is an image";
  }
  std::string format = upper(payload.input_img_type);
  // A camera's frames: a Model that reads NV12 or NV16 frames takes a camera of either, and one
  // that reads NV12, NV16 or YUYV frames a YUYV camera, the request made for the camera's own
  // format (the model's tensor side is the same). A YUYV request takes the frame's colour: the
  // program's PreprocOptions::input_color when it set one, else the camera's (CameraInfo::color).
  si::ProcessCvuStagePayload camera_payload;
  const si::ProcessCvuStagePayload* request_payload = &payload;
  const bool camera_yuyv = decoded && decoded->format == DataflowDecodedFrame::Format::YUYV;
  const bool transform = payload.image_transform != nullptr; // a Resize, ColorConvert, ...
  if (transform && camera_yuyv && dataflow_yuyv_format(format)) {
    format = dataflow_frame_format_name(decoded->format);
  } else if (decoded && !transform &&
             (format == "NV12" || format == "NV16" ||
              (camera_yuyv && dataflow_yuyv_format(format)))) {
    const char* const own = dataflow_frame_format_name(decoded->format);
    if (format != own || camera_yuyv) {
      camera_payload = payload;
      camera_payload.input_img_type = own;
      if (camera_yuyv && !camera_payload.input_color) {
        ImageColorOptions color;
        color.matrix = decoded->matrix;
        color.range = decoded->range;
        camera_payload.input_color = color;
      }
      request_payload = &camera_payload;
      format = own;
    }
  }
  if (first) {
    route.frame_format = format;
  }
  const bool planar = format == "NV12" || format == "I420";
  // NV16 frames come from a camera's decoder only (a 4:2:2 Motion JPEG camera): its frame is one
  // buffer of two planes, as an NV12 decoder's.
  const bool nv16 = format == "NV16" && (decoded || front);
  // YUYV frames come from a USB camera only: one packed plane at the camera's pitch.
  const bool yuyv = camera_yuyv && dataflow_yuyv_format(format);
  if (format != "RGB" && format != "BGR" && format != "GRAY8" && !planar && !nv16 && !yuyv) {
    return "it reads " + (format.empty() ? std::string("unnamed") : format) +
           " frames, where a pushed image is RGB, BGR, GRAY8, NV12 or I420" +
           (format == "NV16" ? std::string(": ") + kNv16AsNv12 : std::string());
  }
  const char* const decoder_format = decoded ? dataflow_frame_format_name(decoded->format) : "NV12";
  if (decoded && format != decoder_format) {
    return "it reads " + format + " frames, and the camera's decoder gives " + decoder_format +
           " frames";
  }
  if (payload.batch_size != 1) {
    return "it has a batch of " + std::to_string(payload.batch_size) +
           " (an ROI list or a batched model)";
  }
  // One tensor; of a Node whose result is an image, one per plane.
  const std::size_t written =
      recipe.image_publication ? recipe.image_publication->planes.size() : 1U;
  if (recipe.members.size() != 1U || recipe.members.front().outputs.size() != written ||
      !recipe.resolver_factories.empty() || !recipe.constant_data.empty() ||
      !recipe.private_buffers.empty() || !recipe.private_outputs.empty() ||
      stage.logical_outputs.size() != written) {
    return "it has several outputs, variants, constants or private buffers";
  }
  PlannedFrame frame;
  if (front) { // its result, of one size whatever the frame that was pushed
    frame.fixed = true;
    frame.width = front->width;
    frame.height = front->height;
    frame.from = "the result of the Node in front";
  } else if (decoded && decoded->width > 0) {
    // A camera's frames: one size, the stream's, known once the camera is connected.
    frame.fixed = true;
    frame.width = decoded->width;
    frame.height = decoded->height;
    frame.from = declared.width > 0 ? "the Input's declaration" : "the camera's frames";
  } else if (decoded) {
    // A camera not yet connected (DataflowDecodedFrame): planned at the stage's envelope, below,
    // its frame at the decoder's tight layout; the connection plans it again at its size.
  } else if (const std::string why = planned_frame(declared, seed, format, route, frame);
             !why.empty()) {
    return why;
  }
  auto checked = Adapter::check_policy(*request_payload);
  if (const auto* error = std::get_if<client::Error>(&checked)) {
    return "the stage's image policy does not check: " + error->field + ": " + error->message;
  }
  const std::shared_ptr<const Adapter::CheckedPolicy> policy =
      std::get<std::shared_ptr<const Adapter::CheckedPolicy>>(std::move(checked));
  if (const char* given = front ? gst_video_format_to_string(front->format) : nullptr;
      given && format != given) {
    return "it reads " + format + " frames and the Node in front of it gives " + given + " frames";
  }
  // The colour that the Node in front states in GStreamer's caps, or a connected YUYV camera.
  const bool stated = decoded && !decoded->colorimetry.empty();
  if (transform && (stated || (front && front->planes.size() > 1U))) {
    std::string color = stated ? decoded->colorimetry : std::string(), site;
    if (front) {
      si::image_color_caps(*front, before->processcvu,
                           [&](std::string_view field, const char* text) {
                             (field == "colorimetry" ? color : site) = text;
                           });
    }
    if (const auto error =
            Adapter::accepts_color(*policy, color.c_str(), front ? site.c_str() : nullptr)) {
      return "it reads another colour than " + frame.from + " (" + color + "; " + error->message +
             (front ? "): set the same color options in both" : "): set its color options to that");
    }
  }
  // The frame's request at one size, rows not padded: a slot of the input's pool holds exactly
  // the frame, and a wrapped frame is one whose rows are tight. A camera decoder's rows are its
  // pitch.
  // A camera decoder's frame: its rows at the decoder's pitch, each plane where the decoder writes
  // it (DecodeOp::FrameSpec), as GStreamer's video meta states them to the stage's bind.
  DataflowDecodedFrame camera;
  const auto request_at = [&](std::int64_t width, std::int64_t height) {
    std::vector<Adapter::FramePlane> planes = tight_planes(
        format, width, height, frame.channels > 0 ? frame.channels : channels_of(format));
    if (decoded) {
      const std::uint64_t at[2] = {camera.y_offset, camera.uv_offset};
      for (std::size_t i = 0; i < planes.size(); ++i) {
        planes[i] = {static_cast<std::size_t>(at[i]), camera.pitch};
      }
    }
    for (std::size_t i = 0; front && i < planes.size(); ++i) {
      planes[i] = {front->planes[i].byte_offset, static_cast<std::size_t>(front->planes[i].stride)};
    }
    return Adapter::checked_fixed_frame(policy, static_cast<std::size_t>(width),
                                        static_cast<std::size_t>(height), planes);
  };
  const auto [envelope_width, envelope_height] = Adapter::checked_envelope(*policy);
  std::int64_t declared_width = 0, declared_height = 0;
  if (!frame.fixed) {
    // The port's bound: the Input's capacity as GStreamer's build resolves it (InputPolicy.cpp
    // resolve_shape_limits: the declared bound, else the declared or the seed's size), inside
    // the stage's capacity envelope; the envelope when the build says nothing. A Resize says its
    // own largest input (ResizeOptions, else the seed's size): that is its envelope.
    declared_width = frame.width;
    declared_height = frame.height;
    if (frame.width <= 0 && !transform) {
      frame.width = frame.seed_width;
    }
    if (frame.height <= 0 && !transform) {
      frame.height = frame.seed_height;
    }
    const auto bound = [planar, nv16, yuyv](std::int64_t declared_bound, std::size_t envelope) {
      std::int64_t value = static_cast<std::int64_t>(envelope);
      if (declared_bound > 0 && declared_bound < value) {
        value = declared_bound;
      }
      return planar || nv16 || yuyv ? value & ~std::int64_t{1}
                                    : value; // a YUV frame's sizes are even
    };
    frame.width = bound(frame.width, envelope_width);
    frame.height = bound(frame.height, envelope_height);
  }
  if (decoded && decoded->width > 0) {
    camera = *decoded;
  } else if (decoded) {
    // The camera not yet connected: a frame at the envelope, its planes tight at its width.
    frame.fixed = true;
    frame.from = "the stage's largest frame (the camera's size is known once it is connected)";
    camera.width = static_cast<std::uint32_t>(frame.width);
    camera.height = static_cast<std::uint32_t>(frame.height);
    if (yuyv) {
      // One packed plane, two bytes a pixel.
      camera.pitch = camera.width * 2U;
      camera.bytes = std::uint64_t{camera.pitch} * camera.height;
      camera.format = DataflowDecodedFrame::Format::YUYV;
      camera.matrix = decoded->matrix;
      camera.range = decoded->range;
    } else {
      camera.pitch = camera.width;
      camera.uv_offset = std::uint64_t{camera.pitch} * camera.height;
      camera.bytes = camera.uv_offset + (nv16 ? camera.uv_offset : camera.uv_offset / 2U);
      camera.format =
          nv16 ? DataflowDecodedFrame::Format::NV16 : DataflowDecodedFrame::Format::NV12;
    }
  }
  // The seed is a frame the Run will be pushed: it must be one the stage takes. A seed of the
  // bound's size is checked as the bound, below.
  const bool seed_is_bound = frame.seed_width == frame.width && frame.seed_height == frame.height;
  if (!frame.fixed && frame.seed_width > 0 && !seed_is_bound) {
    if (frame.seed_width > frame.width || frame.seed_height > frame.height) {
      return "a " + std::to_string(frame.seed_width) + "x" + std::to_string(frame.seed_height) +
             " frame (the seed) is above the " + std::to_string(frame.width) + "x" +
             std::to_string(frame.height) +
             " the Input declares as its largest (InputOptions::max_width, max_height)";
    }
    auto seeded = request_at(frame.seed_width, frame.seed_height);
    if (const auto* error = std::get_if<client::Error>(&seeded)) {
      return "a " + std::to_string(frame.seed_width) + "x" + std::to_string(frame.seed_height) +
             " frame (the seed) is not one the stage takes: " + error->field + ": " +
             error->message;
    }
  }
  auto fixed = request_at(frame.width, frame.height);
  if (const auto* error = std::get_if<client::Error>(&fixed)) {
    return "a " + std::to_string(frame.width) + "x" + std::to_string(frame.height) + " frame (" +
           (frame.fixed     ? frame.from
            : seed_is_bound ? std::string("the seed")
                            : std::string("the input's bound")) +
           ") is not one the stage takes: " + error->field + ": " + error->message;
  }
  Adapter::FixedFrame& request = std::get<Adapter::FixedFrame>(fixed);
  const std::size_t planes = request.inputs.size();
  if (planes != (nv16 ? 2U : tight_planes(format, 2, 2, 1).size()) ||
      request.outputs.size() != written || request.inputs.front().shape.size() != 4U) {
    return "the frame's kernel request has other tensors than the frame's planes";
  }
  if (!planar && frame.channels > 0 && request.inputs.front().shape[3] != frame.channels) {
    return std::string(frame.seed_width > 0 ? "the seed" : "the Input's declaration") + " has " +
           std::to_string(frame.channels) + " channels where " + route.owner() + "'s " + format +
           " input has " + std::to_string(request.inputs.front().shape[3]);
  }
  std::string unsupported;
  const std::shared_ptr<df::soc::Kernel> plain = plain_kernel(
      make_request_kernel("preproc", true, request.inputs, request.outputs, request.parameters),
      planes, written, unsupported);
  if (!plain) {
    return unsupported;
  }
  const std::vector<PortNeeds> in_needs = needs_of(plain->inputs());
  const std::vector<PortNeeds> out_needs = needs_of(plain->outputs());
  const std::optional<TensorDType> in_dtype = dtype_of(request.inputs.front().dtype);
  const std::optional<TensorDType> out_dtype = dtype_of(request.outputs.front().dtype);
  if (front && transform) {
    // The facts are the pushed frame's, as GStreamer's image Nodes compose them; a Model's own
    // preproc behind an image states that image's.
    if (route.frames) {
      route.frames->behind.push_back(request.facts);
    }
    auto composed = Adapter::facts_behind(request.facts, *route.preproc_facts);
    if (const auto* error = std::get_if<client::Error>(&composed)) {
      return error->field + ": " + error->message;
    }
    request.facts = std::get<Adapter::Facts>(std::move(composed));
  } else if (front) {
    route.output.frames = nullptr;
  }
  const simaai::gst::TensorBufferPreprocessFacts* const facts =
      simaai::gst::tensor_buffer_preprocess_facts(request.facts);
  if (!out_dtype) {
    return std::string("no pulled tensor has the data type it writes: ") + kPreprocDtypes;
  }
  if (!in_dtype || !facts) {
    return "the frame's kernel request has no Core dtype or no preprocess facts";
  }
  DataflowModelStage planned;
  planned.key = stage_key_of(stage);
  planned.output_bytes = out_needs.front().storage_bytes;
  DataflowModelStage::Kernel& kernel = planned.kind.emplace<DataflowModelStage::Kernel>();
  kernel.ev74 = true;
  kernel.operation = "preproc";
  kernel.made = {plain};
  kernel.output = request.outputs.front();
  kernel.parameters = std::move(request.parameters);
  if (const auto image = Adapter::checked_image_publication(*policy);
      image && (written > 1U || (next && next->native_kernel) ||
                stage.physical_outputs.front().size_bytes != planned.output_bytes)) {
    // The image's surface as one buffer, its padding included: each plane a view at its place.
    planned.output_bytes = stage.physical_outputs.front().size_bytes;
    for (std::size_t i = 0; i < written; ++i) {
      kernel.packed_outputs.push_back(
          {request.outputs[i], image->planes[i].byte_offset, out_needs[i].storage_bytes});
    }
  }
  const std::uint64_t tensor_bytes = planned.output_bytes;
  if (const std::string why = pad_to_mla_input(next, out_needs.front(), planned); !why.empty()) {
    return why;
  }
  if (front) {
    // The buffer that the Node in front writes, each plane read where it lies.
    for (std::size_t i = 0; i < planes; ++i) {
      kernel.packed_inputs.push_back(
          {request.inputs[i], front->planes[i].byte_offset, in_needs[i].storage_bytes});
    }
    planned.input_bytes = route.stages.back().output_bytes;
  } else if (yuyv) {
    // A YUYV camera's frame: one port of bytes, the camera's buffer, its one packed plane at 0.
    kernel.packed_inputs.push_back({request.inputs[0], 0U, in_needs[0].storage_bytes});
    planned.input_bytes = camera.bytes;
    if (kernel.packed_inputs[0].bytes > camera.bytes) {
      return "the camera's YUYV plane does not lie in its frame's bytes";
    }
    route.frame_shape = {static_cast<std::int64_t>(planned.input_bytes)};
    route.planar_input = true;
  } else if (decoded) {
    // A camera decoder's frame: one port of bytes, the decoder's buffer, each plane read where the
    // decoder wrote it.
    const std::uint64_t at[2] = {camera.y_offset, camera.uv_offset};
    for (std::size_t plane = 0; plane < 2U; ++plane) {
      kernel.packed_inputs.push_back({request.inputs[plane], static_cast<std::size_t>(at[plane]),
                                      in_needs[plane].storage_bytes});
    }
    planned.input_bytes = camera.bytes;
    if (camera.y_offset + kernel.packed_inputs[0].bytes > camera.uv_offset ||
        camera.uv_offset + kernel.packed_inputs[1].bytes > camera.bytes) {
      return std::string("the camera decoder's ") + format +
             " planes do not lie in its frame's bytes";
    }
    route.frame_shape = {static_cast<std::int64_t>(planned.input_bytes)};
    route.planar_input = true;
  } else if (planar) {
    // One port of bytes, the frame at the bound as it is: the luma plane at 0, the chroma
    // plane (I420: both) behind its rows. A smaller frame's planes are written to the same offsets.
    const std::size_t luma = static_cast<std::size_t>(frame.width * frame.height);
    planned.input_bytes = luma + luma / 2U;
    const std::vector<Adapter::FramePlane> at = tight_planes(format, frame.width, frame.height, 1);
    for (std::size_t i = 0; i < planes; ++i) {
      kernel.packed_inputs.push_back({request.inputs[i], at[i].offset, in_needs[i].storage_bytes});
      if (kernel.packed_inputs[i].bytes >
          (i + 1U < planes ? at[i + 1U].offset : planned.input_bytes) - at[i].offset) {
        return "the " + format + " frame's planes do not lie in the frame's bytes";
      }
    }
    // Where the chroma plane begins in the frame's buffer (luma bytes) is checked against the
    // kernel's plane alignment by soc::KernelOp when the Run is built (a packing the kernel's
    // tensors do not fit), with this backend's error and its GStreamer remedy.
    route.frame_shape = {static_cast<std::int64_t>(planned.input_bytes)};
    route.planar_input = true;
  } else {
    kernel.input = request.inputs.front();
    planned.input_bytes = in_needs.front().storage_bytes;
    route.frame_shape = kernel.input.shape;
  }
  if (first) {
    route.input_bytes = planned.input_bytes;
    route.input_dtype = *in_dtype;
    route.kernel_input = true;
    route.ev74_input = true;
    route.frame_input = true;
    if (frame.fixed) {
      route.input_shape = route.frame_shape;
    }
  }
  try {
    // What GStreamer's pull leaves on every tensor behind this stage, for this frame size (a
    // route whose frames change size publishes each frame's own in its place).
    route.output.preprocess = preprocess_from_compact_facts(*facts);
    if (declared.preprocess_meta) { // a Model's own Input says how the program declared the axes
      route.output.preprocess->axis_perm = declared.preprocess_meta->axis_perm;
    }
    route.preproc_facts = std::make_shared<const simaai::gst::TensorBufferPreprocessFacts>(*facts);
    route.output.frame_semantics = true;
    if (route.output.frames) {
      route.frames->bound_preprocess = *route.output.preprocess;
    }
  } catch (const std::exception& error) {
    return error.what();
  }
  if (!frame.fixed) {
    // Each frame is run by its geometry's kernel: an RGB or BGR frame's extent on the bounded port
    // says its geometry; an NV12 frame's byte port does not, its stamp's user word does.
    kernel.variants = planar ? DataflowModelStage::Kernel::Variants::ImageByWord
                             : DataflowModelStage::Kernel::Variants::ImageByExtent;
    auto frames = std::make_shared<DataflowFrames>();
    frames->policy = policy;
    frames->preproc_stage = planned;
    frames->bound_preprocess = *route.output.preprocess;
    frames->max_width = frame.width;
    frames->max_height = frame.height;
    const bool open = transform && declared_width > 0 && declared_height > 0;
    frames->capacity_width = open ? declared_width : frame.width;
    frames->capacity_height = open ? declared_height : frame.height;
    // A Node of one size is asked for every frame within the capacity, and says its size.
    const bool one_size = transform && !payload.image_transform->dynamic_input();
    frames->envelope_width =
        one_size ? frames->capacity_width : static_cast<std::int64_t>(envelope_width);
    frames->envelope_height =
        one_size ? frames->capacity_height : static_cast<std::int64_t>(envelope_height);
    frames->channels = planar ? 0 : kernel.input.shape[3];
    frames->planar = planar;
    frames->format = format;
    frames->transform = transform;
    route.output.frames = frames.get();
    route.frames = std::move(frames);
  }
  const si::LogicalTensorStaticSpec& out = stage.logical_outputs.front();
  if (const auto image = Adapter::checked_image_publication(*policy); last && image) {
    describe_pulled(stage, out, TensorDType::UInt8, route.output);
    describe_image(*image, *request_payload, route.output);
    route.output.sample_label = route.output.route.name;
  } else if (last) {
    // Without normalize, PreprocOptions::output_dtype "INT8" is the name of the image's own bytes,
    // 0 to 255, which the kernel writes as UInt8 (PreprocFrameAdapter.cpp): a pull gives them
    // under the published name, as GStreamer's.
    client::TensorSpec tensor = kernel.output;
    const std::optional<TensorDType> published = dtype_of(out.dtype);
    if (published == TensorDType::Int8 && tensor.dtype == client::DType::UInt8) {
      tensor.dtype = client::DType::Int8;
    } else if (published != out_dtype) {
      return "the published tensor's dtype '" + out.dtype +
             "' is not the kernel's: " + kPreprocDtypes;
    }
    if (out.byte_offset != 0 || out.shape.empty() ||
        (out.size_bytes != 0U && out.size_bytes != planned.output_bytes)) {
      return "the published output (" + std::to_string(out.size_bytes) + " bytes at " +
             std::to_string(out.byte_offset) + ") is not the kernel's whole output buffer of " +
             std::to_string(planned.output_bytes) + " bytes";
    }
    describe_pulled(stage, out, *published, route.output);
    route.output.sample_label =
        payload.primary_output_name.empty() ? route.output.stage_key : payload.primary_output_name;
    if (std::holds_alternative<client::MlaTiled>(kernel.output.layout)) {
      // No caps format, the checked tile description, and no strides on the pulled tensor
      // whatever the manifest's logical output states (a tiled tensor is read through its
      // storage).
      route.output.tess = published_tiles(tensor, out, planned.output_bytes);
      if (!route.output.tess) {
        return "it publishes its tiled output as another view than its packed storage "
               "(publication relation " +
               std::to_string(static_cast<int>(out.publication_relation)) + ")";
      }
      route.output.format.clear();
      route.output.strides_bytes.clear();
    } else {
      route.output.format = kernel_caps_format_of(out.dtype, payload.output_dtype);
    }
  }
  route.text +=
      "kernel stage " + planned.key + " (preproc on the EV74 for " +
      (frame.fixed ? std::to_string(frame.width) + "x" + std::to_string(frame.height) + " " +
                         format + " frames, " + frame.from
                   : format + " frames of a size that may change with each push, up to " +
                         std::to_string(frame.width) + "x" + std::to_string(frame.height) +
                         (planar ? " (the port's frame: its planes are " +
                                       std::string(planes == 2U ? "two" : "three") +
                                       " views of the port's bytes)"
                                 : "") +
                         ", a kernel per frame size; at the bound") +
      "; " + parameters_text(kernel.parameters) + "): " + std::to_string(planned.input_bytes) +
      " -> " + std::to_string(tensor_bytes) + " bytes" +
      (kernel.packed_outputs.empty() || recipe.image_publication
           ? std::string()
           : " at the front of the MLA's input buffer of " + std::to_string(planned.output_bytes)) +
      (last ? ", output " + out.dtype + " " + dims_text(out.shape) + " " +
                  std::to_string(out.size_bytes) + " bytes at " + std::to_string(out.byte_offset)
            : std::string());
  route.stages.push_back(std::move(planned));
  return {};
}

// The decode families the BoxDecode stage runs: the (profile, task) pairs of the Kernels package's
// "boxdecode" whose wire a device row has shown byte-equal to GStreamer's. The stage has one shape
// for every family (one decode kernel on the heads in the MLA's buffer, the stage's serializer over
// its outputs); what a family's row shows is its own: the kernel's one-phase entry gives the bytes
// of the staged entry GStreamer's host tasks give it, and its per-frame geometry variant gives the
// bytes of the request. A family is added with its row; one without a row is not carried.
struct CarriedDecode {
  std::string_view profile, task;
};
constexpr CarriedDecode kCarriedDecodes[] = {
    {"yolo_dfl_v1", "detection"},
    {"yolo_dfl_obb_v1", "detection"},
    {"yolo26_obb_v1", "detection"},
    {"yolo26_v1", "detection"},
    {"yolox_v1", "detection"},
    {"yolo26_v1", "pose"},
    {"yolo26_v1", "segmentation"},
    {"detr_v1", "detection"},
    {"ssd_multiclass_v1", "detection"},
    {"magicleap_demo_v1", "features"},
    {"a65_v1", "features"},
};

bool carried_decode(std::string_view profile, std::string_view task) {
  for (const CarriedDecode& carried : kCarriedDecodes) {
    if (carried.profile == profile && carried.task == task) {
      return true;
    }
  }
  return false;
}

// "yolo_dfl_v1/detection, yolo26_v1/detection, ...": the families, for the text of a refusal.
std::string carried_decodes_text() {
  std::string out;
  for (const CarriedDecode& carried : kCarriedDecodes) {
    out +=
        (out.empty() ? "" : ", ") + std::string(carried.profile) + "/" + std::string(carried.task);
  }
  return out;
}

// One tensor of one kernel of a stage: which kernel, which tensor of the stage it is
// (TensorStageMember's port), the tensor as the kernel's request states it, and what the kernel
// asks of its bytes.
struct KernelTensor {
  std::size_t kernel = 0;
  client::TensorStagePort port;
  client::TensorSpec tensor;
  PortNeeds needs;
};

std::size_t dense_bytes(const client::TensorSpec& tensor); // defined below

// The input port of a route's first stage: the tensors the application pushes (defined below).
std::string place_pushed(const si::StageStaticSpec& stage, const std::vector<KernelTensor>& reads,
                         DataflowModelStage& planned, DataflowModelRoute& route);

// A kernel request's tensor as the runtime states it (defined with the kernels' making, below).
std::optional<df::TensorSpec> runtime_tensor(const client::TensorSpec& tensor);

// The two byte counts the Run's kernel object holds a dense or strided tensor of a request in
// (soc::Kernel::make checks the Kernels package's count against them): `own`, the tensor's own
// extent, to the end of its last element; and for a strided tensor `whole`, its rows whole,
// every row of its outermost dimension to the end of its pitch (a head whose pixels are pitched
// for more channels than it has, read to the end of the last pixel's padding). Both 0: an MLA
// layout, whose bytes are the Kernels package's, or a tensor the runtime does not state.
struct KernelObjectBytes {
  std::size_t own = 0, whole = 0;
};
KernelObjectBytes kernel_object_bytes(const client::TensorSpec& tensor) {
  const std::optional<df::TensorSpec> spec = runtime_tensor(tensor);
  if (!spec || std::holds_alternative<df::MlaTiled>(spec->layout) ||
      std::holds_alternative<df::MlaCBlocked>(spec->layout)) {
    return {};
  }
  const df::PortSpec port{.payload = *spec, .memory = df::MemoryKind::Host};
  if (df::validate(port)) {
    return {};
  }
  KernelObjectBytes held{df::slot_bytes(port), 0};
  std::int64_t whole = 0;
  if (const auto* strided = std::get_if<df::Strided>(&spec->layout);
      strided && spec->shape.rank > 0U &&
      !__builtin_mul_overflow(strided->stride_bytes[0], spec->shape.dims[0].max, &whole) &&
      whole > 0) {
    held.whole = static_cast<std::size_t>(whole);
  }
  return held;
}

// The BoxDecode stage at the route's end, behind the MLA stage or first, as two route stages: the
// Kernels package's "boxdecode" with its heads as views of the MLA stage's output port (which holds
// the model's one output buffer or its several), or of the port the application's heads are pushed
// into (place_pushed), and its outputs as views of one small buffer, and Core's wire serializer
// behind it; "" or the fact about it that this backend does not carry. The request, the heads'
// places, the serializer and the published tensor's description are the stage's own
// (KernelStageRecipe::BoxDecodeProgram, the manifest); the original image size and the resize mode
// are those of the frames the route's image preproc was planned for. The stage in front is the MLA
// stage when there is one (the planner declines two kernel stages in a row, and the wire serializer
// is a route's last stage).
std::string plan_boxdecode_stage(const si::StageStaticSpec& stage, bool first, bool last,
                                 std::span<const Tensor> seed,
                                 const std::shared_ptr<DataflowDecodeGeometries>& geometries,
                                 DataflowModelRoute& route) {
  const si::KernelStageRecipe& recipe = *stage.native_kernel;
  const si::KernelStageRecipe::BoxDecodeProgram& program = *recipe.boxdecode_program;
  if (!last) {
    return "it is not the route's last stage: BoxDecode publishes the boxes the application pulls";
  }
  if (!carried_decode(program.profile, program.task)) {
    return "it decodes profile '" + program.profile + "', task '" + program.task +
           "': the BoxDecode stage runs the decode families " + carried_decodes_text() + " only";
  }
  // SuperPoint's decode publishes feature points in either of its two wires (Semantic::feature on
  // a strict pull, as GStreamer's).
  // The box family (BBOX, BBOX_POSE, BBOX_SEGMENTATION, BBOX_SEGMENTATION_POSE: the tag the
  // recipe's wire format names, contracts::boxdecode_output_format) is published as the recipe
  // states it.
  const bool features = recipe.output_format == kFeatureFormatPointsV1 ||
                        recipe.output_format == kFeatureFormatLegacyA65V0;
  if (!program.write || (!detection_format_is_bbox_family(recipe.output_format) &&
                         recipe.output_format != kDetectionFormatBboxObbV1 && !features)) {
    return "it publishes another wire than BBOX, BBOX_POSE, BBOX_SEGMENTATION, "
           "BBOX_SEGMENTATION_POSE, BBOX_OBB_V1, FEATURE_POINTS_V1 or "
           "FEATURE_POINTS_LEGACY_A65_V0 ('" +
           recipe.output_format + "')";
  }
  // The decode is the recipe's first member (BoxDecodeProgram::member) when no detess member is
  // in front of it, and the stage's host task (the serializer) the second.
  if (recipe.members.size() != 2U) {
    return "it runs " + std::to_string(recipe.members.size()) +
           " invocations where it runs the decode and its serializer (detess invocations in front "
           "of the decode: heads in tiled, not C-blocked, storage)";
  }
  const client::TensorStageMember& member = recipe.members.front();
  if (!recipe.constant_data.empty() || !member.dependencies.empty() ||
      member.inputs.size() != program.request.inputs.size() ||
      member.outputs.size() != program.request.outputs.size() || member.inputs.empty() ||
      stage.logical_outputs.size() != 1U) {
    return "it is not one decode on the A65 from the stage's inputs into one published wire";
  }
  // The frames' geometry: what the route's image preproc publishes with every frame, a constant
  // of the frame size it was planned for. The request is the one GStreamer's resolver selects
  // for such a frame.
  const PreprocessRuntimeMeta* facts =
      route.output.preprocess ? &*route.output.preprocess : nullptr;
  // No image preproc in front: the application states the geometry with the tensors that it pushes
  // (DataflowDecodeGeometry.h).
  const bool pushed_facts = !facts && geometries && !program.frame_independent;
  route.fixed_decode = !facts && !geometries && !program.frame_independent;
  // The request for such frames, as GStreamer's resolver selects it (its own reading of the facts
  // and its selection; BoxDecodeGeometry.h). A decode that reads no image geometry: its request,
  // for every frame. One of pushed facts: its request, of which each geometry's kernel is a
  // variant. A decode whose original size is explicit, behind frames of a changing size:
  // its request too, of which each frame's kernel is a variant. Not the bound's: where the explicit
  // size is not the bound's that one has no transform, and so no variant that takes a frame's.
  const bool own_request = program.frame_independent || pushed_facts ||
                           (route.output.frames && !program.size_from_frame);
  auto fixed = own_request ? client::Result<si::BoxDecodeFrameGeometry>(si::BoxDecodeFrameGeometry{
                                 .cold = true, .request = program.request})
                           : si::boxdecode_geometry_for_frames(recipe, route.preproc_facts.get());
  if (const auto* error = std::get_if<client::Error>(&fixed)) {
    return (facts ? "the frames of the route's image preproc (" +
                        std::to_string(facts->original_width) + "x" +
                        std::to_string(facts->original_height) + ", resize mode '" +
                        facts->resize_mode + "') are not ones the decode takes: "
                  : std::string("the route has no image preproc stage in front, whose frame size "
                                "at the build fixes the decode's image geometry (here the "
                                "geometry comes with each frame): ")) +
           error->message;
  }
  si::KernelStageRecipe::Request& request = std::get<si::BoxDecodeFrameGeometry>(fixed).request;
  std::string unsupported;
  const std::shared_ptr<df::soc::Kernel> plain = plain_kernel(
      make_request_kernel(request.operation, false, request.inputs, request.outputs,
                          request.parameters),
      request.inputs.size(), request.outputs.size(), unsupported, program.frame_independent);
  if (!plain) {
    return unsupported;
  }
  const std::vector<PortNeeds> in_needs = needs_of(plain->inputs());
  const std::vector<PortNeeds> out_needs = needs_of(plain->outputs());
  DataflowModelStage decode;
  decode.key = stage_key_of(stage);
  DataflowModelStage::Kernel& kernel = decode.kind.emplace<DataflowModelStage::Kernel>();
  kernel.operation = request.operation;
  kernel.made = {plain};
  // The heads: each the kernel's tensor where the manifest places it in the MLA's output port, or
  // the tensor the application pushes.
  if (first) {
    route.pushed_heads = true;
    // A head whose pixels are pitched for more channels than it has: the tensor of them all.
    std::vector<KernelTensor> heads;
    for (std::size_t i = 0; i < member.inputs.size(); ++i) {
      heads.push_back({0, member.inputs[i], request.inputs[i], in_needs[i]});
      if (member.inputs[i].tensor < stage.logical_inputs.size()) {
        KernelTensor& head = heads.back();
        head.tensor.shape = stage.logical_inputs[head.port.tensor].shape;
        if (std::holds_alternative<client::MlaCBlocked>(head.tensor.layout)) {
          // As the MLA leaves it, padded blocks of channels: its bytes, read as they lie.
          const std::size_t one = pipeline_internal::dtype_bytes(*dtype_of(head.tensor.dtype));
          head.tensor.shape = {static_cast<std::int64_t>(in_needs[i].storage_bytes / one)};
        }
        head.tensor.layout = client::Contiguous{};
        head.needs.storage_bytes = std::max(in_needs[i].storage_bytes, dense_bytes(head.tensor));
      }
    }
    if (std::string why = place_pushed(stage, heads, decode, route); !why.empty()) {
      return why;
    }
    for (std::size_t i = 0; i < kernel.packed_inputs.size(); ++i) {
      kernel.packed_inputs[i].tensor = request.inputs[i];
      kernel.packed_inputs[i].bytes = in_needs[i].storage_bytes;
    }
    for (std::size_t i = 0; i < seed.size() && i < route.inputs.size(); ++i) {
      if (!seed[i].is_dense() || seed[i].is_contiguous()) {
        continue;
      }
      // The kernel reads a pitched head as it lies, or packed: its request says which.
      const client::TensorSpec& read = request.inputs[i];
      const auto* const pitch = std::get_if<client::Strided>(&read.layout);
      DataflowModelRoute::PackedInput& input = route.inputs[i];
      input.shape = seed[i].shape;
      input.strides_bytes = seed[i].strides_bytes;
      input.bytes = static_cast<std::size_t>(dtype_size(seed[i].dtype));
      bool lies = pitch && input.shape.size() >= read.shape.size();
      for (std::size_t d = input.shape.size(), r = read.shape.size(); d-- > 0U;) {
        input.bytes += static_cast<std::size_t>((input.shape[d] - 1) * input.strides_bytes[d]);
        lies = lies && (r == 0U || input.strides_bytes[d] == pitch->strides_bytes[--r]);
      }
      if (!lies && in_needs[i].storage_bytes != dense_bytes(read)) {
        return "its kernel reads head " + std::to_string(i) + " with other strides than it has";
      }
      if (!lies) {
        input = {input.name, input.dtype, read.shape, dense_bytes(read), input.offset, {}};
      }
    }
  } else {
    decode.input_bytes = route.stages.back().output_bytes;
  }
  for (std::size_t i = 0; !first && i < member.inputs.size(); ++i) {
    const DataflowModelStage& mla = route.stages.back();
    const client::TensorStagePort& port = member.inputs[i];
    if (port.source != client::TensorStagePortSource::Input ||
        port.tensor >= stage.logical_inputs.size()) {
      return "it reads a private buffer";
    }
    const std::string head =
        "head " + std::to_string(i) + " (" + stage.logical_inputs[port.tensor].logical_name + ")";
    const std::size_t bytes = in_needs[i].storage_bytes;
    MlaPlace place;
    if (const std::string why = place_in_mla_output(stage, port, in_needs[i], mla, place);
        !why.empty()) {
      return head + why;
    }
    // Heads are often of one size, and a head read in another's buffer gives wrong boxes without
    // an error. The stage names each head's buffer twice, by its carrier and by its index.
    if (place.source_index != place.buffer) {
      return head + " is in output buffer " + std::to_string(place.buffer) +
             " of the MLA stage by its carrier and in output buffer " +
             std::to_string(place.source_index) + " by its index";
    }
    if (const KernelObjectBytes held = kernel_object_bytes(request.inputs[i]);
        held.own != 0U && held.own != bytes && held.whole != bytes) {
      return head + " is a tensor of " + dims_text(request.inputs[i].shape) +
             " whose kernel reads " + std::to_string(bytes) +
             " bytes of it, which is neither the tensor's own extent (" + std::to_string(held.own) +
             " bytes)" +
             (held.whole != 0U ? " nor its rows whole to the end of their pitch (" +
                                     std::to_string(held.whole) + " bytes)"
                               : std::string());
    }
    for (const DataflowModelStage::View& other : kernel.packed_inputs) {
      if (place.offset < other.offset + other.bytes && other.offset < place.offset + bytes) {
        return head + " shares bytes with another head in the MLA's output";
      }
    }
    kernel.packed_inputs.push_back({request.inputs[i], place.offset, bytes});
  }
  // The kernel's outputs: one buffer, each at a slot's alignment.
  std::size_t end = 0;
  for (std::size_t i = 0; i < request.outputs.size(); ++i) {
    const PortNeeds& needs = out_needs[i];
    if (needs.storage_bytes == 0U || needs.alignment_bytes == 0U ||
        kSlotAlignment % needs.alignment_bytes != 0U) {
      return "the kernel's output " + std::to_string(i) + " asks for an alignment of " +
             std::to_string(needs.alignment_bytes) + " bytes, which a packed port does not have";
    }
    const std::size_t offset = aligned(end);
    kernel.packed_outputs.push_back({request.outputs[i], offset, needs.storage_bytes});
    end = offset + needs.storage_bytes;
  }
  decode.output_bytes = aligned(end);
  kernel.parameters = std::move(request.parameters);
  if (route.output.frames && !program.frame_independent) {
    // Frames of a changing size: the frame's geometry is its stamp's user word (the MLA's
    // buffer does not tell it); each geometry's kernel is a variant of this one (DataflowFrames).
    kernel.variants = DataflowModelStage::Kernel::Variants::DecodeByWord;
  } else if (pushed_facts) {
    kernel.variants = DataflowModelStage::Kernel::Variants::DecodeByWord; // the push's word
    route.pushed_decode = std::make_shared<const DataflowModelRoute::PushedDecode>(
        DataflowModelRoute::PushedDecode{stage.native_kernel, geometries, geometries->add()});
  }
  // The wire, as the stage publishes it: one UINT8 tensor of the serializer's bytes.
  const si::LogicalTensorStaticSpec& out = stage.logical_outputs.front();
  const std::optional<TensorDType> published = dtype_of(out.dtype);
  if (!published || *published != TensorDType::UInt8 || out.byte_offset != 0 ||
      out.size_bytes != program.wire_bytes || out.shape.empty()) {
    return "the published output (" + out.dtype + ", " + std::to_string(out.size_bytes) +
           " bytes at " + std::to_string(out.byte_offset) + ") is not the wire of " +
           std::to_string(program.wire_bytes) + " bytes";
  }
  DataflowModelStage wire;
  wire.key = decode.key + "_wire";
  wire.input_bytes = decode.output_bytes;
  wire.output_bytes = program.wire_bytes;
  wire.kind = DataflowModelStage::Wire{kernel.packed_outputs, program.wire, program.write};
  describe_pulled(stage, out, *published, route.output);
  // The stage's wire identity (finalize_stage_publications: the caps format), on the Sample and,
  // as GStreamer's pull leaves it, in both the legacy TessSpec and Semantic::detection.
  route.output.format = recipe.output_format;
  route.output.wire = true;
  if (!features) {
    route.output.detection = DetectionSpec{recipe.output_format};
  }
  route.output.frame_semantics = true;
  route.output.sample_label = stage.processcvu.primary_output_name.empty()
                                  ? route.output.stage_key
                                  : stage.processcvu.primary_output_name;
  std::string heads;
  for (const DataflowModelStage::View& view : kernel.packed_inputs) {
    heads += (heads.empty() ? "" : ", ") + dims_text(view.tensor.shape) + " at " +
             std::to_string(view.offset);
  }
  route.text +=
      " -> kernel stage " + decode.key + " (boxdecode on the A65, " + program.profile + " " +
      program.task +
      (facts ? " for " + std::to_string(facts->original_width) + "x" +
                   std::to_string(facts->original_height) + " " + facts->resize_mode + " frames" +
                   (route.output.frames
                        ? " at the bound, a kernel per frame size by the stamp's user "
                          "word"
                        : "")
       : pushed_facts ? ", a kernel per image geometry that the pushed tensors state"
                      : "") +
      "; " + std::to_string(kernel.packed_inputs.size()) + " heads in the " +
      std::to_string(decode.input_bytes) + " bytes: " + heads + "; " +
      std::to_string(kernel.packed_outputs.size()) + " outputs in " +
      std::to_string(decode.output_bytes) + " bytes; " + parameters_text(kernel.parameters) +
      ") -> wire " + recipe.output_format + " (Core's serializer on the Worker): output " +
      out.dtype + " " + dims_text(out.shape) + " " + std::to_string(out.size_bytes) + " bytes";
  if (route.output.frames && !program.frame_independent) {
    // Frames of a changing size: the kernel planned here is the operator's own, at the port's
    // bound; each frame size is checked by the same function (DataflowFrames).
    route.frames->decode = stage.native_kernel;
  }
  route.stages.push_back(std::move(decode));
  route.stages.push_back(std::move(wire));
  return {};
}

#endif // SIMANEAT_WITH_DATAFLOW_SOC_KERNELS

// What the planner reads besides the manifest (plan_dataflow_route_stages).
struct PlanInput {
  const InputOptions& declared;
  std::span<const Tensor> seed;
  const std::string& ev74_obstacle;
  const DataflowDecodedFrame* decoded =
      nullptr;                                 ///< a camera decoder's frames (DataflowRoutePlan.h)
  const si::StageStaticSpec* before = nullptr; ///< the stage in front of the planned one
  const std::shared_ptr<DataflowDecodeGeometries>& geometries;
};

#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)

// "its kernel tracker (1 of 2)": kernel `m` of the stage, for a fact.
std::string kernel_text(const si::KernelStageRecipe& recipe, std::size_t m) {
  const std::size_t n = recipe.members.size();
  return "its kernel " + (m < recipe.requests.size() ? recipe.requests[m].operation : "") +
         (n == 1U ? "" : " (" + std::to_string(m + 1U) + " of " + std::to_string(n) + ")");
}

// Appends the view of a kernel's tensor `one` at `offset` of a port of bytes, whose slots begin at
// a multiple of kSlotAlignment; "" or why the kernel cannot have it there.
std::string add_view(const si::KernelStageRecipe& recipe, const KernelTensor& one,
                     std::size_t offset, std::vector<DataflowModelStage::View>& side) {
  const std::size_t alignment = one.needs.alignment_bytes;
  if (alignment == 0U || kSlotAlignment % alignment != 0U || offset % alignment != 0U) {
    return kernel_text(recipe, one.kernel) + " asks for an alignment of " +
           std::to_string(alignment) + " bytes, which a tensor at " + std::to_string(offset) +
           " of a buffer of bytes does not have";
  }
  side.push_back({one.tensor, offset, one.needs.storage_bytes});
  return {};
}

// The bytes of a dense tensor of `tensor`'s shape and dtype.
std::size_t dense_bytes(const client::TensorSpec& tensor) {
  std::size_t bytes = pipeline_internal::dtype_bytes(*dtype_of(tensor.dtype));
  for (const std::int64_t dim : tensor.shape) {
    bytes *= static_cast<std::uint64_t>(dim);
  }
  return bytes;
}

// Whether a tensor's bytes are those of a dense tensor of its shape.
bool lies_dense(const client::TensorSpec& tensor) {
  const auto* const strided = std::get_if<client::Strided>(&tensor.layout);
  if (!strided) {
    return !si::kernel_tensor_requires_detessellation(tensor);
  }
  const std::vector<std::int64_t> dense = pipeline_internal::contiguous_strides_bytes(
      tensor.shape, pipeline_internal::dtype_bytes(*dtype_of(tensor.dtype)));
  return std::equal(dense.begin(), dense.end(), strided->strides_bytes.begin());
}

// The kernels of a stage, each made of its recorded request, with all their tensors in the
// kernels' order. They run beside each other, which is right in any order: none reads what another
// writes (refused here), and no two write the same bytes (place_outputs). A dependency that a
// recipe records between kernels without shared bytes is an order only, and needs nothing here.
// `pushed`: the stage reads the application's tensors.
std::string make_stage_kernels(const si::KernelStageRecipe& recipe, bool pushed,
                               DataflowModelStage::Kernel& kernel, std::vector<KernelTensor>& reads,
                               std::vector<KernelTensor>& writes) {
  if (recipe.members.empty()) {
    return "it runs no kernel invocation";
  }
  if (recipe.requests.size() != recipe.members.size()) {
    return "its contract records no kernel request, which this backend builds the kernel from";
  }
  if (!recipe.resolver_factories.empty() || !recipe.private_buffers.empty() ||
      !recipe.private_outputs.empty()) {
    return "it has per-frame variants or private buffers";
  }
  for (std::size_t m = 0; m < recipe.members.size(); ++m) {
    const client::TensorStageMember& member = recipe.members[m];
    si::KernelStageRecipe::Request request = recipe.requests[m];
    if (member.inputs.size() != request.inputs.size() ||
        member.outputs.size() != request.outputs.size() || member.resolve_factory) {
      return kernel_text(recipe, m) + " is not the one its request states";
    }
    for (const auto* const side : {&request.inputs, &request.outputs}) {
      if (!std::ranges::all_of(*side, [](const client::TensorSpec& tensor) {
            return dtype_of(tensor.dtype).has_value();
          })) {
        return kernel_text(recipe, m) + ": a tensor's dtype has no Core dtype";
      }
    }
    for (client::TensorSpec& tensor : request.inputs) {
      // A pushed tensor stated with the strides of a dense tensor is that dense tensor: the
      // kernel's own port then, which takes a device tensor without a copy.
      if (pushed && std::holds_alternative<client::Strided>(tensor.layout) && lies_dense(tensor)) {
        tensor.layout = client::Contiguous{};
      }
    }
    std::string unsupported;
    std::shared_ptr<df::soc::Kernel> made =
        plain_kernel(make_request_kernel(request.operation, kernel.ev74, request.inputs,
                                         request.outputs, request.parameters),
                     request.inputs.size(), request.outputs.size(), unsupported,
                     /*host_tasks=*/true);
    if (!made) {
      return kernel_text(recipe, m) + ": " + unsupported;
    }
    for (std::size_t i = 0; i < request.inputs.size(); ++i) {
      if (member.inputs[i].source == client::TensorStagePortSource::Output) {
        return kernel_text(recipe, m) + " reads another kernel's output";
      }
      reads.push_back(
          {m, member.inputs[i], std::move(request.inputs[i]), needs_of(made->inputs()[i])});
    }
    for (std::size_t i = 0; i < request.outputs.size(); ++i) {
      writes.push_back(
          {m, member.outputs[i], std::move(request.outputs[i]), needs_of(made->outputs()[i])});
    }
    kernel.made.push_back(std::move(made));
  }
  kernel.operation = recipe.requests.front().operation;
  kernel.parameters = recipe.requests.front().parameters;
  kernel.input = reads.empty() ? client::TensorSpec{} : reads.front().tensor;
  kernel.output = writes.empty() ? client::TensorSpec{} : writes.front().tensor;
  return {};
}

// The input port of the route's first stage. One kernel's one dense tensor: the port is that
// tensor. Otherwise one buffer: every tensor the application pushes, in its declared order, and
// behind them the constants the kernels read, each at a multiple of kSlotAlignment.
std::string place_pushed(const si::StageStaticSpec& stage, const std::vector<KernelTensor>& reads,
                         DataflowModelStage& planned, DataflowModelRoute& route) {
  using Source = client::TensorStagePortSource;
  const si::KernelStageRecipe& recipe = *stage.native_kernel;
  DataflowModelStage::Kernel& kernel = std::get<DataflowModelStage::Kernel>(planned.kind);
  route.kernel_input = true;
  route.ev74_input = kernel.ev74;
  const std::size_t n = stage.logical_inputs.size();
  if (reads.size() == 1U && n <= 1U && recipe.constant_data.empty() &&
      reads.front().port.byte_offset == 0U && reads.front().port.source == Source::Input &&
      std::holds_alternative<client::Contiguous>(reads.front().tensor.layout)) {
    planned.input_bytes = reads.front().needs.storage_bytes;
    route.input_bytes = planned.input_bytes;
    route.input_dtype = *dtype_of(reads.front().tensor.dtype);
    route.input_shape = reads.front().tensor.shape;
    return {};
  }
  // Which tensor of the stage each pushed tensor is: a model's stage names the model's input in
  // the tensor's buffer. A Node's are the pushed ones in their order, wherever in a buffer of the
  // program's each of them lies: a push brings the tensors, not the buffer.
  // Behind the model's MLA the source index of every buffer is 0: heads in a buffer each are told
  // apart by their carriers, and are pushed in the stage's order, which is the MLA's.
  bool heads = n > 1U;
  for (std::size_t p = 0; p < stage.physical_inputs.size(); ++p) {
    const auto carrier = stage.physical_inputs.begin() + static_cast<std::ptrdiff_t>(p);
    heads = heads && carrier->source_physical_index == 0 && carrier->source_byte_offset == 0 &&
            carrier->model_carrier_id &&
            std::none_of(stage.physical_inputs.begin(), carrier, [&](const auto& other) {
              return other.model_carrier_id == carrier->model_carrier_id;
            });
  }
  route.pushed_heads = route.pushed_heads || heads;
  std::vector<std::size_t> pushed(n, n);
  for (std::size_t t = 0; t < n; ++t) {
    const si::LogicalInputStaticSpec& in = stage.logical_inputs[t];
    const auto p = static_cast<std::size_t>(in.physical_index);
    if (in.physical_index < 0 || p >= stage.physical_inputs.size() ||
        (in.byte_offset != 0 && !route.node) ||
        in.materialization_kind != si::TensorMaterializationKind::Direct) {
      return "its input tensor " + std::to_string(t) + " (" + in.logical_name +
             ") is not the whole of a buffer of the stage";
    }
    const int declared = heads ? -1 : stage.physical_inputs[p].source_physical_index;
    const std::size_t j = route.node ? t : declared < 0 ? p : static_cast<std::size_t>(declared);
    if (j >= n || pushed[j] != n || (heads && p != t)) {
      return "its input buffers are not the " + std::to_string(n) +
             " tensors the application pushes, one each";
    }
    pushed[j] = t;
  }
  std::vector<const DataflowModelRoute::PackedInput*> tensors(n);
  std::size_t end = 0;
  route.inputs.reserve(n);
  for (const std::size_t t : pushed) {
    const si::LogicalInputStaticSpec& in = stage.logical_inputs[t];
    const auto reader = std::ranges::find_if(reads, [t](const KernelTensor& read) {
      return read.port.source == Source::Input && read.port.tensor == t;
    });
    if (reader == reads.end()) {
      return "none of its kernels reads its input tensor " + std::to_string(t) + " (" +
             in.logical_name + ")";
    }
    const TensorDType dtype = *dtype_of(reader->tensor.dtype);
    const bool strided = !in.stride_bytes.empty() &&
                         in.stride_bytes != pipeline_internal::contiguous_strides_bytes(
                                                in.shape, pipeline_internal::dtype_bytes(dtype));
    const auto bytes = static_cast<std::size_t>(
        strided ? reader->needs.storage_bytes
        : route.node
            ? dense_bytes(reader->tensor)
            : stage.physical_inputs[static_cast<std::size_t>(in.physical_index)].size_bytes);
    route.inputs.push_back(
        {in.logical_name.empty() ? "input" + std::to_string(route.inputs.size()) : in.logical_name,
         dtype, in.shape, bytes, end, strided ? in.stride_bytes : std::vector<std::int64_t>{}});
    tensors[t] = &route.inputs.back();
    end = aligned(end + bytes);
  }
  route.constants = {recipe.constant_data, end};
  end = aligned(end + recipe.constant_data.size());
  for (const KernelTensor& read : reads) {
    const bool constant = read.port.source == Source::Constant;
    if (!constant && read.port.tensor >= n) {
      return kernel_text(recipe, read.kernel) + " reads an input tensor the stage does not have";
    }
    // A push brings the bytes of a dense tensor (a kernel's strides are then another order of its
    // axes), or a tensor as it lies in the strides the kernel reads.
    if (read.needs.storage_bytes != dense_bytes(read.tensor) &&
        (constant || tensors[read.port.tensor]->strides_bytes.empty())) {
      return kernel_text(recipe, read.kernel) +
             " reads a padded or tiled tensor from the application";
    }
    const std::size_t held =
        constant ? recipe.constant_data.size() : tensors[read.port.tensor]->bytes;
    if (read.port.byte_offset > held || read.needs.storage_bytes > held - read.port.byte_offset) {
      return kernel_text(recipe, read.kernel) + " reads " +
             std::to_string(read.needs.storage_bytes) + " bytes at " +
             std::to_string(read.port.byte_offset) + " of a tensor of " + std::to_string(held);
    }
    const std::size_t place = constant ? route.constants.offset : tensors[read.port.tensor]->offset;
    if (const std::string why =
            add_view(recipe, read, place + read.port.byte_offset, kernel.packed_inputs);
        !why.empty()) {
      return why;
    }
    if (!constant) {
      kernel.packed_inputs.back().item =
          static_cast<std::size_t>(tensors[read.port.tensor] - route.inputs.data());
    }
  }
  planned.input_bytes = end;
  route.input_bytes = end;
  route.input_dtype = TensorDType::UInt8;
  route.input_shape = {static_cast<std::int64_t>(end)};
  return {};
}

// The input port of a stage behind the MLA stage `mla`: the MLA's output port, each tensor a view
// of it at the place the manifest gives (place_in_mla_output), so that what the MLA leaves in its
// padding reaches no kernel. One tensor that is the whole port: the port is that tensor.
std::string place_behind_mla(const si::StageStaticSpec& stage,
                             const std::vector<KernelTensor>& reads, const DataflowModelStage& mla,
                             DataflowModelStage& planned) {
  DataflowModelStage::Kernel& kernel = std::get<DataflowModelStage::Kernel>(planned.kind);
  planned.input_bytes = mla.output_bytes;
  for (const KernelTensor& read : reads) {
    const std::string which = kernel_text(*stage.native_kernel, read.kernel);
    if (read.port.source != client::TensorStagePortSource::Input) {
      return which + " reads a constant beside the MLA's output";
    }
    MlaPlace place;
    if (const std::string why = place_in_mla_output(stage, read.port, read.needs, mla, place);
        !why.empty()) {
      return which + why;
    }
    if (reads.size() > 1U || place.offset != 0U || read.needs.storage_bytes != mla.output_bytes) {
      kernel.packed_inputs.push_back({read.tensor, place.offset, read.needs.storage_bytes});
    }
  }
  return {};
}

// Whether two kernels mean the same bytes by `a` and `b`: one shape, or two dense ones that differ
// in dimensions of one alone (an image Node's result has a batch of one, its reader's may not).
bool same_shape(const client::TensorSpec& a, const client::TensorSpec& b) {
  const auto without_ones = [](std::vector<std::int64_t> shape) {
    std::erase(shape, 1);
    return shape;
  };
  return a.shape == b.shape ||
         (lies_dense(a) && lies_dense(b) && without_ones(a.shape) == without_ones(b.shape));
}

// The port between two kernel stages, two Nodes of the program in a row: a buffer of the one tensor
// that the stage `front` writes, which the kernel behind it reads whole and in the same layout.
std::string place_behind_kernel(const si::StageStaticSpec& stage,
                                const std::vector<KernelTensor>& reads, DataflowModelStage& front,
                                DataflowModelStage& planned) {
  auto& writer = std::get<DataflowModelStage::Kernel>(front.kind);
  auto& reader = std::get<DataflowModelStage::Kernel>(planned.kind);
  const client::TensorSpec& read = reader.input;
  if (reads.size() != 1U || reads.front().port.source != client::TensorStagePortSource::Input ||
      reads.front().port.byte_offset != 0U || writer.made.size() != 1U ||
      writer.packed_outputs.size() > 1U || !same_shape(read, writer.output) ||
      read.dtype != writer.output.dtype ||
      !((lies_dense(read) && lies_dense(writer.output)) ||
        reader.made.front()->inputs().front().payload ==
            writer.made.front()->outputs().front().payload)) {
    return kernel_text(*stage.native_kernel, 0U) +
           " does not read the one whole tensor of the Node in front of it: run the two Nodes in "
           "Graphs of their own";
  }
  planned.input_bytes = front.output_bytes;
  writer.packed_outputs = {{writer.output, 0U, static_cast<std::size_t>(front.output_bytes)}};
  reader.packed_inputs = {{read, 0U, reads.front().needs.storage_bytes}};
  return {};
}

// An output tensor of a stage: its place in the stage's output port, its bytes, and the tensor as
// a kernel writes it (null: none does).
struct StageOutput {
  std::size_t offset = 0;
  std::uint64_t bytes = 0;
  const client::TensorSpec* tensor = nullptr;
};

// The output port of a stage. One kernel's one tensor: the port is that tensor (in front of the MLA
// stage `mla` with the MLA's padding behind it, pad_to_mla_input). Otherwise one buffer: the MLA's
// input buffer (lay_out_mla_inputs), or, at the route's end (`mla` null), the stage's output
// tensors one behind the other, each at a multiple of kSlotAlignment: in their order behind an MLA
// stage; the largest first where the stage is the route's `first`, as GStreamer's arena has them.
std::string place_outputs(const si::StageStaticSpec& stage, const std::vector<KernelTensor>& writes,
                          const si::StageStaticSpec* mla, bool first, DataflowModelStage& planned,
                          std::vector<StageOutput>& outputs) {
  const si::KernelStageRecipe& recipe = *stage.native_kernel;
  DataflowModelStage::Kernel& kernel = std::get<DataflowModelStage::Kernel>(planned.kind);
  for (std::size_t w = 0; w < writes.size(); ++w) {
    const KernelTensor& write = writes[w];
    const std::string which = kernel_text(recipe, write.kernel);
    const std::size_t begin = write.port.byte_offset, end = begin + write.needs.storage_bytes;
    if (write.port.source != client::TensorStagePortSource::Output ||
        write.port.tensor >= writes.size()) {
      return which + " writes a tensor that is no output of the stage";
    }
    for (std::size_t v = 0; v < w; ++v) {
      if (writes[v].port.tensor == write.port.tensor &&
          begin < writes[v].port.byte_offset + writes[v].needs.storage_bytes &&
          writes[v].port.byte_offset < end) {
        return which + " writes bytes that another tensor of the stage's kernels has";
      }
    }
    if (outputs.size() <= write.port.tensor) {
      outputs.resize(write.port.tensor + 1U);
    }
    StageOutput& output = outputs[write.port.tensor];
    output.bytes = std::max<std::uint64_t>(output.bytes, end);
    output.tensor = output.tensor ? output.tensor : &write.tensor;
  }
  if (writes.size() == 1U && writes.front().port.byte_offset == 0U) {
    planned.output_bytes = writes.front().needs.storage_bytes;
    return pad_to_mla_input(mla, writes.front().needs, planned);
  }
  MlaInputLayout handed;
  if (mla) {
    if (const std::string why = lay_out_mla_inputs(stage, *mla, handed); !why.empty()) {
      return "the MLA stage '" + stage_key_of(*mla) +
             "' behind it does not read its outputs as ranges of one buffer: " + why;
    }
    for (std::size_t k = 0; k < outputs.size(); ++k) {
      const auto out = std::ranges::find_if(
          stage.logical_outputs, [k](const si::LogicalTensorStaticSpec& tensor) {
            return tensor.backend_output_index == static_cast<int>(k);
          });
      const std::size_t p = out == stage.logical_outputs.end() || out->physical_index < 0
                                ? handed.buffer_at.size()
                                : static_cast<std::size_t>(out->physical_index);
      if (p >= handed.buffer_at.size() || out->byte_offset != 0 ||
          outputs[k].bytes != stage.physical_outputs[p].size_bytes) {
        return "its output tensor " + std::to_string(k) +
               " is not the whole of a buffer that the MLA stage reads";
      }
      outputs[k].offset = handed.buffer_at[p];
    }
    planned.output_bytes = handed.bytes;
  } else {
    std::vector<StageOutput*> placed;
    for (StageOutput& output : outputs) {
      placed.push_back(&output);
    }
    if (first) {
      std::ranges::stable_sort(placed, std::ranges::greater{}, &StageOutput::bytes);
    }
    for (StageOutput* const output : placed) {
      output->offset = static_cast<std::size_t>(planned.output_bytes);
      planned.output_bytes = aligned(output->offset + static_cast<std::size_t>(output->bytes));
    }
  }
  for (const KernelTensor& write : writes) {
    if (const std::string why =
            add_view(recipe, write, outputs[write.port.tensor].offset + write.port.byte_offset,
                     kernel.packed_outputs);
        !why.empty()) {
      return why;
    }
  }
  return {};
}

// What the route's last stage publishes, as GStreamer's publication describes it: each published
// tensor a view of the one pulled message, in the stage's order.
std::string publish_outputs(const si::StageStaticSpec& stage,
                            const std::vector<StageOutput>& outputs, DataflowPulledTensor& front) {
  if (stage.logical_outputs.empty()) {
    return "it publishes no tensor";
  }
  // The visual Nodes and the transforms are GStreamer's processcvu elements, whose one dense tensor
  // has a format in its caps and whose output has a name of its own; every other kernel stage gives
  // the generic tensor-set and the first tensor's name (StageRecipePreparation.cpp
  // finalize_processcvu_publication, build_kernel_stage_publication).
  const bool processcvu = stage.payload_kind == si::StagePayloadKind::ProcessCvu;
  for (std::size_t t = 0; t < stage.logical_outputs.size(); ++t) {
    const si::LogicalTensorStaticSpec& out = stage.logical_outputs[t];
    const std::string which =
        "the published tensor " + std::to_string(t) + " (" + out.logical_name + ")";
    const std::size_t k =
        out.backend_output_index < 0 ? t : static_cast<std::size_t>(out.backend_output_index);
    if (k >= outputs.size() || !outputs[k].tensor || out.byte_offset < 0 || out.size_bytes == 0U ||
        out.shape.empty() || static_cast<std::uint64_t>(out.byte_offset) > outputs[k].bytes ||
        out.size_bytes > outputs[k].bytes - static_cast<std::uint64_t>(out.byte_offset)) {
      return which + " does not lie in what the kernels write";
    }
    const client::TensorSpec& tensor = *outputs[k].tensor;
    const std::optional<TensorDType> dtype = dtype_of(tensor.dtype);
    if (dtype_of(out.dtype) != dtype) {
      return which + " has the dtype '" + out.dtype + "', not the kernel's";
    }
    DataflowPulledTensor& pulled = t == 0U ? front : front.more.emplace_back();
    describe_pulled(stage, out, *dtype, pulled);
    pulled.byte_offset += static_cast<std::int64_t>(outputs[k].offset);
    pulled.route.physical_byte_offset = pulled.byte_offset;
    if (si::kernel_tensor_requires_detessellation(tensor)) {
      pulled.tess = published_tiles(tensor, out, outputs[k].bytes);
      if (!pulled.tess) {
        return which + " is tiled, and is not published as its packed storage";
      }
      pulled.strides_bytes.clear();
      pulled.frame_semantics = true;
    } else if (std::holds_alternative<client::Strided>(tensor.layout) && out.stride_bytes.empty()) {
      return which + " is strided, and its strides are not published";
    } else if (processcvu && stage.logical_outputs.size() == 1U) {
      pulled.format = kernel_caps_format_of(out.dtype, stage.processcvu.output_dtype);
    }
    if (t > 0U) { // what an image preproc in front of the MLA publishes with every frame
      pulled.preprocess = front.preprocess;
      pulled.frame_semantics = pulled.frame_semantics || front.frame_semantics;
      pulled.frames = front.frames;
    }
  }
  const std::string& name = processcvu ? stage.processcvu.primary_output_name
                                       : stage.logical_outputs.front().logical_name;
  front.sample_label = name.empty() ? front.stage_key : name;
  return {};
}

// A kernel stage as one operator, whatever kernels it runs and however many tensors they read and
// write: a Model's transforms, and a processing Node of the program's own. All of it is read from
// the stage's checked recipe (each kernel's request, which tensor of the stage each of its ports
// is) and the stage's published tensors. No kernel and no Node is named: a new one needs no line
// here.
std::string plan_general_stage(const si::StageStaticSpec& stage, const si::StageStaticSpec* next,
                               DataflowModelRoute& route) {
  const si::KernelStageRecipe& recipe = *stage.native_kernel;
  const bool first = route.stages.empty();
  const bool to_mla = next && next->payload_kind == si::StagePayloadKind::ProcessMla;
  DataflowModelStage planned;
  planned.key = stage_key_of(stage);
  DataflowModelStage::Kernel& kernel = planned.kind.emplace<DataflowModelStage::Kernel>();
  kernel.ev74 = recipe.target != client::Hardware::A65;
  std::vector<KernelTensor> reads, writes;
  std::vector<StageOutput> outputs;
  std::string why = make_stage_kernels(recipe, first, kernel, reads, writes);
  if (why.empty()) {
    why = first ? place_pushed(stage, reads, planned, route)
          : std::holds_alternative<DataflowModelStage::Kernel>(route.stages.back().kind)
              ? place_behind_kernel(stage, reads, route.stages.back(), planned)
              : place_behind_mla(stage, reads, route.stages.back(), planned);
  }
  if (why.empty()) {
    why = place_outputs(stage, writes, to_mla ? next : nullptr, first, planned, outputs);
  }
  if (why.empty() && !next) {
    why = publish_outputs(stage, outputs, route.output);
  }
  if (!why.empty()) {
    return why;
  }
  const auto views = [](const std::vector<DataflowModelStage::View>& side) {
    std::string text;
    for (const DataflowModelStage::View& view : side) {
      text += (text.empty() ? " (" : ", ") + std::to_string(view.bytes) + " at " +
              std::to_string(view.offset);
    }
    return text.empty() ? text : text + ")";
  };
  route.text += (first ? "kernel stage " : " -> kernel stage ") + planned.key + " (";
  for (std::size_t m = 0; m < recipe.requests.size(); ++m) {
    const std::string parameters = parameters_text(recipe.requests[m].parameters);
    route.text += (m == 0U ? "" : ", ") + recipe.requests[m].operation +
                  (parameters.empty() ? "" : "; " + parameters);
  }
  route.text += std::string(" on the ") + target_text(recipe.target) +
                "): " + std::to_string(planned.input_bytes) + " bytes" +
                views(kernel.packed_inputs) + " -> " + std::to_string(planned.output_bytes) +
                " bytes" + views(kernel.packed_outputs);
  route.stages.push_back(std::move(planned));
  return {};
}

#endif // SIMANEAT_WITH_DATAFLOW_SOC_KERNELS

// The preprocs of `images` in place of the kernels of the planned pre stage that read those inputs
// as ready tensors; "" or why one does not go there. What the MLA reads stays as it is, so a
// preproc writes exactly the tensor of the kernel it replaces.
std::string take_images(std::span<const DataflowImageInput> images, DataflowModelRoute& route) {
  auto* const pre = std::get_if<DataflowModelStage::Kernel>(&route.stages.front().kind);
  if (!pre || !pre->ev74 || pre->made.size() < 2U ||
      pre->packed_inputs.size() != pre->made.size() ||
      pre->packed_outputs.size() != pre->made.size()) {
    return "it is not one kernel per input on the EV74, which prepares the images: leave "
           "processcvu.pre_run_target at AUTO";
  }
  bool one_geometry = true;
  for (const DataflowImageInput& image : images) {
    const DataflowModelRoute::PackedInput& input = route.inputs[image.item];
    const DataflowModelStage& alone = image.route->stages.front();
    const auto& preproc = std::get<DataflowModelStage::Kernel>(alone.kind);
    auto read = pre->packed_inputs.begin();
    std::size_t k = 0;
    while (read->item != image.item) {
      read += static_cast<std::ptrdiff_t>(pre->made[k++]->inputs().size());
    }
    const DataflowModelStage::View& written = pre->packed_outputs[k];
    if (preproc.output != written.tensor || alone.output_bytes != written.bytes) {
      return "the image preproc of input \"" + input.name + "\" writes " +
             dims_text(preproc.output.shape) + " in " + std::to_string(alone.output_bytes) +
             " bytes where the MLA reads " + dims_text(written.tensor.shape) + " in " +
             std::to_string(written.bytes) + " bytes of another layout or type";
    }
    if (k == 0U) {
      pre->operation = preproc.operation;
      pre->parameters = preproc.parameters;
    }
    pre->made[k] = preproc.made.front();
    std::vector<DataflowModelStage::View> planes = preproc.packed_inputs;
    if (planes.empty()) {
      planes = {{preproc.input, 0U, static_cast<std::size_t>(alone.input_bytes)}};
    }
    for (DataflowModelStage::View& plane : planes) {
      plane.offset += input.offset;
      plane.item = image.item;
    }
    pre->packed_inputs.insert(pre->packed_inputs.erase(read), planes.begin(), planes.end());
    one_geometry = one_geometry && same_decode_facts(*image.route->output.preprocess,
                                                     *images.front().route->output.preprocess);
    route.text += "; input " + input.name + " from images by " + image.route->text;
  }
  if (one_geometry) { // of the results, and of a box decode behind the MLA
    route.preproc_facts = images.front().route->preproc_facts;
    route.output.preprocess = images.front().route->output.preprocess;
    route.output.frame_semantics = true;
  }
  return {};
}

// One kernel stage of the manifest (its checked recipe, as prepare_kernel_stage_recipes left it)
// as a route stage; "" or the fact about it that this backend does not carry. `board` is set
// when that fact is the board's: the stage is placed on the EV74 and the EV74 does not run the
// Kernels firmware (`in.ev74_obstacle` says what it runs). `next` is the stage behind it (null
// at the route's end).
std::string plan_kernel_stage(const si::StageStaticSpec& stage, bool first, bool last,
                              const si::StageStaticSpec* next, const PlanInput& in,
                              DataflowModelRoute& route, bool& board) {
  const si::KernelStageRecipe& recipe = *stage.native_kernel;
  board = false;
#if !defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
  (void)recipe;
  (void)first;
  (void)last;
  (void)next;
  (void)in;
  (void)route;
  return "this build of libsima_neat runs no kernel stage on the Dataflow backend (it was built "
         "without the Runner's Executor and the Kernels package)";
#else
  const bool ev74 = recipe.target != client::Hardware::A65;
  if (ev74 && !in.ev74_obstacle.empty()) {
    // Never the A65 kernel in the EV74's place: the placement is the Graph's (the processcvu run
    // target policy), not this backend's. It is the runtime's own condition (soc::KernelOp
    // refuses the EV74 target on it at instantiate), asked at the plan because an input may be
    // bound, and its Session instantiated, only by its first push.
    board = true;
    return in.ev74_obstacle + ", and the Dataflow backend runs EV74 kernels on the firmware '" +
           std::string(kKernelsFirmwareName) + "' only";
  }
  const bool images =
      recipe.frame_adapter_factory || recipe.image_publication || stage.image_publication;
  if (!first && ((images && !image_of(in.before)) || recipe.boxdecode_program) &&
      std::holds_alternative<DataflowModelStage::Kernel>(route.stages.back().kind)) {
    return "it reads the tensors of the kernel stage in front of it: run the two Nodes in Graphs "
           "of their own";
  }
  if (images) {
    return plan_frame_stage(stage, first, last, next, in.declared, in.seed,
                            first ? in.decoded : nullptr, in.before, route);
  }
  if (recipe.boxdecode_program) {
    return plan_boxdecode_stage(stage, first, last, in.seed, in.geometries, route);
  }
  return plan_general_stage(stage, next, route);
#endif
}

} // namespace

namespace {

std::string image_node_text(const Preproc& node) {
  constexpr const char* kNames[] = {"node Resize", "node ColorConvert", "node Normalization"};
  const auto* const policy = internal::ImageTransformAccess::policy(node);
  const std::string label = node.user_label();
  return kNames[static_cast<std::size_t>(policy->mode)] +
         (label.empty() ? std::string() : " '" + label + "'");
}

} // namespace

std::optional<Tensor> dataflow_declared_tensor(const InputOptions& declared) {
  if (declared.shape.empty()) {
    return std::nullopt;
  }
  Tensor tensor;
  tensor.dtype = declared.dtype;
  tensor.shape = declared.shape;
  for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
    if (tensor.shape[i] <= 0) { // an axis of any size up to its bound: planned at the bound
      tensor.shape[i] = i < declared.max_shape.size() ? declared.max_shape[i] : 0;
    }
    if (tensor.shape[i] <= 0) {
      return std::nullopt;
    }
  }
  const std::size_t element = pipeline_internal::dtype_bytes(tensor.dtype);
  tensor.strides_bytes = pipeline_internal::contiguous_strides_bytes(tensor.shape, element);
  tensor.storage = make_cpu_owned_storage(static_cast<std::size_t>(tensor.shape.front()) *
                                          static_cast<std::size_t>(tensor.strides_bytes.front()));
  return tensor;
}

namespace {

// The tensors the route's first stage reads, for the contracts of the nodes that take their shape,
// dtype and geometry from them, as GStreamer's build compiles them: the build's seed, else a tensor
// as the Input declares it. None: the Input declares no shape.
std::optional<Sample> route_ingress(const InputOptions& declared, std::span<const Tensor> seed) {
  if (!seed.empty()) {
    return sample_from_tensors(TensorList(seed.begin(), seed.end()));
  }
  std::optional<Tensor> tensor = dataflow_declared_tensor(declared);
  return tensor ? std::optional(sample_from_tensors({std::move(*tensor)})) : std::nullopt;
}

// What an image Node says of a camera's frame it does not take, with what the program can change.
std::string image_node_fact(const Preproc& node, const std::string& fact) {
  std::string text = image_node_text(node) + ": " + fact;
  if (fact.find("fixed per run") != std::string::npos) {
    text += "; it keeps the " + std::to_string(node.options().input_width()) + "x" +
            std::to_string(node.options().input_height()) + " " + node.options().input_img_type +
            " frames that another Graph gave it: make a new Node for this Graph";
  } else if (fact.find("BoxAverage") != std::string::npos) {
    text += ": resize in two steps, or set another ResizeOptions::interpolation";
  } else if (fact.find("chroma grid") != std::string::npos) {
    text += ": put a ColorConvert to RGB in front of it, or keep the camera's shape";
  }
  return text;
}

// Sets the image Nodes of a route, as copies (such a Node keeps the first format and size it is
// given), to the camera's frames. What a Node says of frames it does not take, or nothing.
std::string read_camera(std::vector<std::shared_ptr<Node>>& route,
                        const DataflowDecodedFrame& camera) {
  InputOptions frames = dynamic_cast<const Input&>(*route.front()).options();
  frames.format = camera.format == DataflowDecodedFrame::Format::YUYV
                      ? "YUY2"
                      : dataflow_frame_format_name(camera.format);
  frames.width = static_cast<int>(camera.width);
  frames.height = static_cast<int>(camera.height);
  std::vector<std::shared_ptr<Node>> images{route.front() = nodes::Input(frames)};
  for (std::size_t i = 1; i < route.size(); ++i) {
    if (!dataflow_image_node(*route[i])) {
      continue; // a Queue, or what reads the last Node's image
    }
    const auto own = std::make_shared<Preproc>(static_cast<const Preproc&>(*route[i]));
    images.push_back(route[i] = own);
    std::string error;
    try {
      session_build_apply_derived_input_contracts(&images);
      CompiledNodeContract compiled;
      (void)own->compile_node_contract({}, &compiled, &error);
    } catch (const std::exception& refused) {
      error = refused.what();
    }
    if (!error.empty()) {
      return image_node_fact(*own, error);
    }
  }
  return {};
}

} // namespace

bool dataflow_image_node(const Node& node) {
  const auto* const preproc = dynamic_cast<const Preproc*>(&node);
  return preproc && internal::ImageTransformAccess::policy(*preproc);
}

std::optional<si::SimaPluginStaticManifest>
dataflow_model_manifest(const std::vector<std::shared_ptr<Node>>& nodes,
                        const GraphOptions& options, pipeline_internal::DataflowNotCarried* why,
                        const DataflowDecodedFrame* decoded, const std::optional<Sample>& ingress) {
  std::vector<std::shared_ptr<Node>> route = nodes;
  if (decoded && route.size() > 1U && dataflow_image_node(*route[1])) {
    if (std::string fact = read_camera(route, *decoded); !fact.empty()) {
      *why = {error_codes::kPipelineShape,
              "a camera's " + std::to_string(decoded->width) + "x" +
                  std::to_string(decoded->height) + " " +
                  dataflow_frame_format_name(decoded->format) + " frame",
              std::move(fact)};
      return std::nullopt;
    }
  }
  const auto decline = [why](std::string fact) {
    why->subject = "this graph";
    why->fact = std::move(fact);
    return std::nullopt;
  };
  // The contracts of the route's nodes, compiled and rendered as GStreamer's build compiles them
  // (maybe_compile_build_result_contracts): the Graph's processcvu options decide each kernel
  // stage's target (the processcvu run target policy).
  ContractCompileInput input;
  input.pipeline_label = "DataflowModelRoute";
  input.processcvu_requested_run_target = options.processcvu_requested_run_target;
  input.processcvu = options.processcvu;
  input.ingress.ingress_sample = ingress;
  si::ManifestBuildDiagnostics diagnostics;
  std::optional<si::SimaPluginStaticManifest> manifest;
  try {
    manifest = pipeline_internal::rendered_stage_query::rendered_manifest_from_nodes(
        std::span<const std::shared_ptr<Node>>(route), input, &diagnostics);
  } catch (const std::exception& error) {
    diagnostics.errors.push_back(error.what());
  }
  if (!manifest || !diagnostics.errors.empty()) {
    std::string errors;
    for (const std::string& error : diagnostics.errors) {
      errors += "\n  - " + error;
    }
    if (ingress) {
      // The program's mistake on either backend: GStreamer's build says it with these words.
      pipeline_internal::error_util::throw_session_error(
          error_codes::kPipelineShape, "Graph::build(input): contract compilation failed" + errors,
          {}, "Supply the required input context and correct the reported stage contract.");
    }
    why->code = error_codes::kInputShape; // what a Node's first item gives (derive_config)
    return decline("the contracts of its nodes do not compile without the tensors they read "
                   "(declare them with InputOptions::shape and dtype, or build a graph of one "
                   "chain with its first tensors, Graph::build(inputs)):" +
                   errors);
  }
  // A camera's YUYV frames: the image preproc of YUYV frames that states no input colour takes the
  // camera's, which the lowering below asks of every YUYV request (a colour the stage states is
  // the program's and is kept).
  if (decoded && decoded->format == DataflowDecodedFrame::Format::YUYV) {
    for (si::StageStaticSpec& stage : manifest->stages) {
      si::ProcessCvuStagePayload& payload = stage.processcvu;
      if (stage.payload_kind != si::StagePayloadKind::ProcessMla && !payload.image_transform &&
          !payload.input_color && dataflow_yuyv_format(payload.input_img_type)) {
        ImageColorOptions color;
        color.matrix = decoded->matrix;
        color.range = decoded->range;
        payload.input_color = color;
      }
    }
  }
  // The kernel stages' checked recipes, by the function GStreamer's build lowers them with: the
  // canonical operation, its tensors and parameters, checked by the Kernels package for the
  // stage's target. Cold; no device is touched.
  const bool kernels = std::any_of(manifest->stages.begin(), manifest->stages.end(),
                                   [](const si::StageStaticSpec& stage) {
                                     return stage.payload_kind != si::StagePayloadKind::ProcessMla;
                                   });
  if (kernels) {
    try {
      const std::optional<si::SimaPluginStaticManifest> original = manifest;
      if (auto failure =
              si::prepare_kernel_stage_recipes(&*manifest, original, {}, {}, NameTransform{})) {
        return decline(
            "its kernel stages do not lower: " + failure->field + ": " + failure->message +
            (failure->field == "outputs[0].dtype" && failure->message.starts_with("Preproc")
                 ? std::string("; ") + kPreprocDtypes
                 : std::string()));
      }
    } catch (const std::exception& error) {
      return decline(std::string("its kernel stages do not lower: ") + error.what());
    }
  }
  return manifest;
}

namespace {

// Sample::caps_string of a route's output: the caps GStreamer's publication of the route's last
// stage gives its buffers (StageRecipePreparation.cpp), in GStreamer's text (CapsText). One tensor
// with a caps format: that format as the format and the dtype, the rank, each dim and the shape
// (processmla_make_tensor_caps_from_tensor). Several tensors, a tiled one, or the BoxDecode wire:
// the generic tensor-set's, the wire with its format (build_kernel_stage_publication).
std::string dataflow_output_caps(const DataflowPulledTensor& out) {
  pipeline_internal::CapsText caps("application/vnd.simaai.tensor");
  if (out.more.empty() && !out.format.empty() && !out.wire && !out.shape.empty()) {
    caps.string("format", out.format).string("dtype", out.format);
    append_shape(caps, out.shape);
  } else {
    caps.string("representation", "tensor-set").string("storage", "tensorbuffer");
    if (out.wire && !out.format.empty()) {
      caps.string("format", out.format);
    }
  }
  return caps.text();
}

} // namespace

std::shared_ptr<const DataflowModelRoute> plan_dataflow_route_stages(
    const si::SimaPluginStaticManifest& manifest, const InputOptions& declared,
    std::span<const Tensor> seed, const std::string& ev74_obstacle,
    pipeline_internal::DataflowNotCarried* why, const DataflowDecodedFrame* decoded,
    std::span<const DataflowImageInput> images, bool node,
    std::span<const std::shared_ptr<Node>> route,
    const std::shared_ptr<DataflowDecodeGeometries>& geometries) {
  const auto decline = [why](std::string subject, std::string fact) {
    why->subject = std::move(subject);
    why->fact = std::move(fact);
    return nullptr;
  };
  const std::string of_model =
      manifest.model_id.empty() ? std::string() : " of model " + manifest.model_id;
  if (manifest.stages.empty()) {
    return decline("the model route" + of_model, "the model's nodes render no stage");
  }
  std::string kinds;
  for (const si::StageStaticSpec& stage : manifest.stages) {
    kinds += (kinds.empty() ? "" : ", ") + stage_kind_text(stage);
  }
  // The whole route as a subject, for a fact that is no one stage's.
  const std::string route_subject = "the model route" + of_model + " (" +
                                    std::to_string(manifest.stages.size()) + " stages: " + kinds +
                                    ")";
  PlanInput in{declared, seed, ev74_obstacle, decoded, nullptr, geometries};
  auto planned = std::make_shared<DataflowModelRoute>();
  planned->node = node;
  std::size_t mla_stages = 0;
  // Per Node with a contract (StageStaticSpec::compile_node_index): the Queues in front of it.
  std::vector<DataflowQueues> queues(1);
  std::vector<const Node*> nodes;  // the Queues left out
  std::vector<std::size_t> places; // per Node with a contract: its place among them
  for (const std::shared_ptr<Node>& vertex : route) {
    if (!queues.back().add(*vertex)) {
      if (dynamic_cast<const NodeContractProvider*>(vertex.get())) {
        queues.emplace_back();
        places.push_back(nodes.size());
      }
      nodes.push_back(vertex.get());
    }
    const auto* const output = dynamic_cast<const Output*>(vertex.get());
    planned->dsp_output |= output && output->options().placement == OutputPlacement::DSP;
  }
  for (std::size_t i = 0; i < manifest.stages.size(); ++i) {
    const std::size_t at = planned->stages.size();
    const si::StageStaticSpec& stage = manifest.stages[i];
    const bool first = i == 0U;
    const bool last = i + 1U == manifest.stages.size();
    std::string fact;
    bool board = false;
    in.before = first ? nullptr : &manifest.stages[i - 1U];
    if (stage.payload_kind == si::StagePayloadKind::ProcessMla) {
      ++mla_stages;
      fact = plan_mla_stage(stage, first ? nullptr : &manifest.stages[i - 1U],
                            last ? nullptr : &manifest.stages[i + 1U], *planned);
    } else if (stage.native_kernel) {
      if (!first && !planned->node &&
          std::holds_alternative<DataflowModelStage::Kernel>(planned->stages.back().kind)) {
        fact = "it is the second of two kernel stages in a row (the route's stages: " + kinds + ")";
      } else {
        fact = plan_kernel_stage(stage, first, last, last ? nullptr : &manifest.stages[i + 1U], in,
                                 *planned, board);
        if (first && fact.empty() && !images.empty()) {
          fact = take_images(images, *planned);
        }
      }
    } else {
      fact = "it is neither an MLA stage nor a kernel stage";
    }
    if (!fact.empty()) {
      if (board) {
        why->code = error_codes::kDispatcherUnavailable;
        why->remedy = pipeline_internal::DataflowRemedy::BackendOrFirmware;
      }
      return decline(stage_subject(i, stage, manifest.model_id), std::move(fact));
    }
    if (const auto vertex = stage.compile_node_index; vertex && *vertex < queues.size()) {
      DataflowModelStage& behind = planned->stages[at]; // the first one of that Node
      behind.queue = std::exchange(queues[*vertex], {}).depth(behind.input_bytes);
    }
    const std::size_t place = stage.compile_node_index && *stage.compile_node_index < places.size()
                                  ? places[*stage.compile_node_index]
                                  : 0U;
    for (std::size_t made = at; made < planned->stages.size(); ++made) {
      planned->stages[made].node = place == 0U ? nodes.size() : place - 1U; // the Input is first
      planned->stages[made].work =
          stage_work(planned->stages[made], place == 0U ? nullptr : nodes[place]);
    }
  }
  // Exactly one MLA stage, or one kernel stage alone (Model::preprocess() between the Input and
  // the Output: the image preproc, or a canonical transform of the application's tensor), or the
  // program's own Nodes.
  if (mla_stages != 1U && !(mla_stages == 0U && planned->kernel_input &&
                            (manifest.stages.size() == 1U || planned->node))) {
    return decline(route_subject, "it is a route with " + std::to_string(mla_stages) +
                                      " MLA stages: a route has exactly one MLA stage, or is "
                                      "one kernel stage alone");
  }
  if (decoded && !planned->planar_input) {
    const std::string frames = dataflow_frame_format_name(decoded->format);
    return decline(route_subject, "its first stage is not the image preproc of " + frames +
                                      " frames, and the route takes the camera decoder's " +
                                      frames + " frames");
  }
  // Each stage reads the buffer the stage in front writes. Beside the MLA stage a kernel stage's
  // port was brought to the MLA's buffer where that is the kernel's tensor and the MLA's padding
  // (pad_to_mla_input, place_behind_mla), so what differs here is neither.
  for (std::size_t i = 0; i + 1U < planned->stages.size(); ++i) {
    if (planned->stages[i].output_bytes != planned->stages[i + 1U].input_bytes) {
      return decline(route_subject,
                     "stage '" + planned->stages[i].key + "' writes " +
                         std::to_string(planned->stages[i].output_bytes) + " bytes and stage '" +
                         planned->stages[i + 1U].key + "' reads " +
                         std::to_string(planned->stages[i + 1U].input_bytes) +
                         ": not one whole buffer handed on, nor a tensor at the front of an MLA "
                         "input buffer that is the tensor's bytes rounded up to a multiple of " +
                         std::to_string(kMlaBufferGranule));
    }
  }
  // One tensor whose stage says no format in its caps has no TessSpec, as on GStreamer.
  planned->output.beyond_leaf = planned->output.frame_semantics || planned->output.format.empty() ||
                                !planned->output.more.empty();
  if (!planned->output.image) {
    planned->output.caps = dataflow_output_caps(planned->output);
  }
  return planned;
}

std::shared_ptr<const DataflowModelRoute>
plan_dataflow_model_route(const std::vector<std::shared_ptr<Node>>& route,
                          const GraphOptions& options, const InputOptions& declared,
                          std::span<const Tensor> seed, pipeline_internal::DataflowNotCarried* why,
                          const DataflowDecodedFrame* decoded,
                          std::span<const DataflowImageInput> images, bool node,
                          const std::shared_ptr<DataflowDecodeGeometries>& geometries) {
  node = node || (decoded && route.size() > 1U && dataflow_image_node(*route[1]));
  std::optional<si::SimaPluginStaticManifest> manifest =
      dataflow_model_manifest(route, options, why, decoded, route_ingress(declared, seed));
  if (!manifest) {
    return nullptr;
  }
  // A prefix or suffix in `options` names the stages as GStreamer's build names its elements
  // (apply_name_transform over the manifest's stages): the route's stage key, and the Sample label
  // drawn from it, carry it. Without one a stage keeps its name in the model package.
  const NameTransform names = make_name_transform(options);
  if (name_transform_enabled(names)) {
    for (si::StageStaticSpec& stage : manifest->stages) {
      stage.element_name = apply_name_transform(names, stage.element_name);
      stage.logical_stage_id = apply_name_transform(names, stage.logical_stage_id);
      for (si::InputBindingStaticSpec& binding : stage.input_bindings) {
        binding.src_stage_id = apply_name_transform(names, binding.src_stage_id);
      }
    }
  }
  std::string ev74_obstacle;
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
  // Asked only of a route with a kernel stage on the EV74. Cold: sysfs is read; nothing is
  // opened on the device.
  if (std::any_of(
          manifest->stages.begin(), manifest->stages.end(), [](const si::StageStaticSpec& stage) {
            return stage.native_kernel && stage.native_kernel->target != client::Hardware::A65;
          })) {
    (void)df::soc::ev74_runs_kernels_firmware(&ev74_obstacle);
  }
#endif
  std::shared_ptr<const DataflowModelRoute> planned = plan_dataflow_route_stages(
      *manifest, declared, seed, ev74_obstacle, why, decoded, images, node, route, geometries);
  if (!planned && manifest->model_id.empty() && manifest->stages.size() == 1U) {
    // One Node of the program's own: named as the program knows it, not as a stage of a route.
    const auto node = std::find_if(route.begin(), route.end(), [](const auto& vertex) {
      return dynamic_cast<const NodeContractProvider*>(vertex.get()) != nullptr;
    });
    why->subject = "node " + (*node)->kind();
    const auto* const image = dynamic_cast<const Preproc*>(node->get());
    if (image && dataflow_image_node(*image)) {
      why->subject = image_node_text(*image);
    }
  }
  return planned;
}

InputOptions dataflow_model_input_contract(const DataflowModelRoute& route,
                                           const InputOptions& declared) {
  InputOptions contract;
  contract.memory_policy = declared.memory_policy;
  contract.pool_max_buffers = declared.pool_max_buffers;
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
  if (route.frames) {
    const DataflowFrames& frames = *route.frames;
    contract.payload_type = PayloadType::Image;
    contract.format = frames.format;
    contract.max_width = static_cast<int>(frames.max_width);
    contract.max_height = static_cast<int>(frames.max_height);
    return contract;
  }
#endif
  if (route.frame_input || !route.kernel_input || route.input_shape.empty()) {
    return declared;
  }
  contract.payload_type = PayloadType::Tensor;
  contract.shape = route.input_shape;
  contract.dtype = route.input_dtype;
  return contract;
}

std::string bind_dataflow_model_input(const DataflowModelRoute& route, const InputOptions& declared,
                                      DataflowInputBinding& binding) {
  // The kernel reads the bytes as frames of the Model's format, whatever they are.
  const std::string frames = dataflow_frame_format(declared, binding);
  if (route.frame_input && !frames.empty() && frames != route.frame_format) {
    return frames + " frames where " + route.owner() + " reads " + route.frame_format +
           " frames: declare and push " + route.frame_format +
           " frames, or set the Model's preprocess.color_convert.input_format to " + frames;
  }
  // The first stage's input: the MLA's (an MLA-only route), or the model's public tensor. In
  // front of an image preproc whose frames change size, the port's bound.
  const std::vector<std::int64_t>& want = route.frames ? route.frame_shape : route.input_shape;
  const std::string input =
      route.owner() + std::string(route.kernel_input ? "'s input" : "'s MLA input");
  // An MLA stage first, with a buffer longer than the model's tensor: the input is the buffer, and
  // the refusal of the model's tensor says what the buffer is (GStreamer's inference-only ingress
  // refuses that tensor by the same count of bytes).
  const std::string expected =
      input + " is " +
      (route.planar_input ? "an " + route.frame_format + " frame in "
       : !route.inputs.empty()
           ? "its " + std::to_string(route.inputs.size()) + " tensors in one buffer of "
       : route.frames              ? "a frame of up to " + dims_text(want) + " in "
       : route.input_padding != 0U ? dims_text(want) + " in a buffer of "
                                   : dims_text(want) + " of ") +
      std::to_string(route.input_bytes) + " bytes" +
      (route.input_padding != 0U
           ? " (the tensor's " + std::to_string(route.input_bytes - route.input_padding) + " and " +
                 std::to_string(route.input_padding) + " of the MLA's padding)"
           : std::string());
  const bool planes = binding.planes != DataflowInputBinding::Planes::None;
  if (binding.is_record() || (planes && !route.planar_input)) {
    return "an item of several tensors or planes where one dense tensor is expected; " + expected;
  }
  if (route.planar_input && !planes) {
    return "a dense tensor where " + std::string(route.owner()) + " reads " +
           planar_text(route.frame_format) + "; " + expected;
  }
  // An A65 kernel reads through the CPU's address, in any memory.
  if (binding.spec.memory == df::MemoryKind::Host && (!route.kernel_input || route.ev74_input)) {
    return "an input in system memory (InputOptions::memory_policy SystemMemory, or "
           "use_simaai_pool = false) in front of " +
           std::string(route.owner()) + ": " + (route.kernel_input ? "the EV74" : "the MLA") +
           " takes device memory";
  }
  if (binding.dtype != route.input_dtype) {
    return "dtype differs from " + input + "; " + expected;
  }
  const auto describe = [&binding] {
    std::array<char, df::kDescribeMax> text{};
    df::Writer writer{std::span<char>(text)};
    df::describe(binding.spec, writer);
    binding.text = std::string(writer.view());
  };
  if (route.planar_input) {
    // NV12 frames: the port is one buffer of bytes, the frame at the bound as it is; the planes
    // are the kernel's two views of it (soc::KernelOp::Options::Packing). The binding is that
    // byte tensor from here on: a pushed frame is brought to it by the frames' own push.
    df::TensorSpec bytes;
    bytes.dtype = df::DType::UInt8;
    bytes.shape.rank = 1;
    bytes.shape.dims[0] = df::Dim(want.front());
    bytes.layout = df::Dense{};
    binding.spec.payload = bytes;
    if (const df::Status status = df::validate(binding.spec)) {
      return std::string("the input's spec is not valid: ") + status->message;
    }
    binding.planes = DataflowInputBinding::Planes::None;
    binding.rank = 1;
    describe();
  } else if (route.frame_input) {
    // In front of the image preproc the port is the kernel's tensor: the frame the route was
    // built for, wherever in the declaration's bounds that is, or (frames of a changing size)
    // every frame up to the route's bound. The item's shape must admit it, with or without the
    // kernel's leading batch axis.
    auto* spec = std::get_if<df::TensorSpec>(&binding.spec.payload);
    bool fits = spec && std::holds_alternative<df::Dense>(spec->layout) && spec->shape.rank != 0 &&
                spec->shape.rank <= want.size();
    // A GRAY8 image names no channel.
    const std::size_t tail = fits && spec->shape.rank == 2U && want.back() == 1 ? 1U : 0U;
    const std::size_t lead = fits ? want.size() - spec->shape.rank - tail : 0U;
    for (std::size_t i = 0; fits && i < want.size(); ++i) {
      // A changing size: the item's own height and width (a seed's, a first push's) bind
      // nothing; its other axes must be the frame's.
      const bool sized = route.frames && (i == kHeightAxis || i == kWidthAxis);
      fits = i < lead || i + tail >= want.size()
                 ? want[i] == 1
                 : sized || spec->shape.dims[i - lead].contains(want[i]);
    }
    if (!fits) {
      return std::string(route.frames ? "a tensor that is not a frame the model's image stage "
                                        "takes; "
                                      : "a tensor that is not a frame of the size the Run was "
                                        "built for; ") +
             expected;
    }
    spec->shape.rank = static_cast<std::uint8_t>(want.size());
    for (std::size_t i = 0; i < want.size(); ++i) {
      spec->shape.dims[i] = route.frames && (i == kHeightAxis || i == kWidthAxis)
                                ? df::Dim(1, want[i])
                                : df::Dim(want[i]);
    }
    if (const df::Status status = df::validate(binding.spec)) {
      return std::string("the input's spec is not valid: ") + status->message;
    }
    binding.rank = want.size();
    if (tail != 0U) { // as dataflow_model_input_view brings each image to the port
      binding.layout = TensorLayout::HWC;
    }
    describe();
  } else {
    // A kernel reads one size: an axis the Input bounds (InputOptions::max_*) is the kernel's.
    auto* spec = std::get_if<df::TensorSpec>(&binding.spec.payload);
    if (route.kernel_input && spec && !spec->shape.fixed() && spec->shape.rank == want.size()) {
      for (std::size_t i = 0; i < want.size(); ++i) {
        if (spec->shape.dims[i].contains(want[i])) {
          spec->shape.dims[i] = df::Dim(want[i]);
        }
      }
      describe();
    }
    // Any other bounded axis is fixed at its bound: the model's input has one size.
    if (const std::string why = fix_dataflow_binding_at_bound(binding); !why.empty()) {
      return why;
    }
  }
  if (df::slot_bytes(binding.spec) != route.input_bytes) {
    return "a tensor of " + std::to_string(df::slot_bytes(binding.spec)) + " bytes; " + expected;
  }
  if (route.ev74_input && binding.spec.memory != df::MemoryKind::Ev74) {
    // The compiler gives such an input an Ev74 pool whatever was declared.
    return "an input outside EV74 memory in front of a kernel stage on the EV74, which reaches "
           "linux,cma memory only";
  }
  if (route.kernel_input && !route.frame_input) {
    // The kernel's port is the kernel's tensor: the Feed's spec must be exactly it (the push
    // brings a tensor without some of the unit axes to it, dataflow_model_input_view). A frame
    // route's spec was set to it above.
    const auto* spec = std::get_if<df::TensorSpec>(&binding.spec.payload);
    bool same =
        spec && spec->shape.rank == want.size() && std::holds_alternative<df::Dense>(spec->layout);
    for (std::size_t i = 0; same && i < want.size(); ++i) {
      same = spec->shape.dims[i].max == want[i];
    }
    if (!same) {
      return "a tensor of another shape or layout; " + expected;
    }
  }
  binding.pulled = &route.output;
  return {};
}

void apply_dataflow_frame_semantics(const DataflowPulledTensor& pulled, Tensor& tensor) {
  if (pulled.tess) {
    tensor.semantic.tess = pulled.tess;
  }
  if (pulled.preprocess) {
    tensor.semantic.preprocess = pulled.preprocess;
  }
  if (pulled.detection) {
    tensor.semantic.detection = pulled.detection;
  }
  if (pulled.image) {
    tensor.semantic.image = pulled.image;
    tensor.planes = pulled.planes;
    tensor.route = {}; // a video frame's buffer names no tensor
  }
}

namespace {
// The preprocess facts of the frame whose stamp's user word is `word`, on a route whose frames
// change size (`frames`, defined with the table's functions below); null when `frames` is.
std::shared_ptr<const PreprocessRuntimeMeta> frame_facts(const DataflowFrames* frames,
                                                         std::uint64_t word);
} // namespace

[[gnu::cold]] void fill_dataflow_stage_tensors(
    const DataflowPulledTensor& pulled, const std::shared_ptr<TensorBuffer>& storage,
    const df::Message& message, const std::shared_ptr<const TensorEnvelope>& envelope,
    TensorList& out) {
  // The frame's own preprocess facts, on a route whose frames change size: by the geometry the
  // push stated in the message's stamp.
  const std::shared_ptr<const PreprocessRuntimeMeta> own =
      pulled.frames ? frame_facts(pulled.frames, message.stamp().user) : nullptr;
  // Behind a merge of cameras of unlike layouts: the facts of the frame's camera's layout.
  const PreprocessRuntimeMeta* layout = nullptr;
  for (const auto& [stream, facts] : pulled.stream_preprocess) {
    if (stream == message.stamp().stream.value) {
      layout = facts;
      break;
    }
  }
  const auto fill = [&](const DataflowPulledTensor& one) {
    Tensor& tensor = out.emplace_back();
    // The stage's output buffer is a slot of its own pool (or its Owned copy): from byte 0.
    dataflow_device::fill_stage_leaf(tensor, one, storage, 0);
    if (one.format.empty()) {
      // No format in the stage's caps (several tensors, or a tiled one whose description follows):
      // GStreamer's pull leaves no TessSpec for it.
      tensor.semantic.tess.reset();
    }
    if (one.frame_semantics) {
      apply_dataflow_frame_semantics(one, tensor);
      if (own && one.preprocess) {
        tensor.semantic.preprocess = *own;
      } else if (layout && one.preprocess) {
        tensor.semantic.preprocess = *layout;
      }
    }
    tensor.envelope = envelope;
  };
  out.reserve(out.size() + 1U + pulled.more.size());
  fill(pulled);
  for (const DataflowPulledTensor& next : pulled.more) {
    fill(next);
  }
}

namespace {

// What a pushed frame carries that the route's image preproc stage does not take.
constexpr const char* kFrameWithRois =
    "it carries ROI metadata (Semantic::preprocess with an ROI or an ROI list) in front of the "
    "image preproc stage";

// A frame's image format as the route's frames name theirs (DataflowFrames::format).
[[maybe_unused]] std::string_view pixel_format_text(ImageSpec::PixelFormat format) {
  switch (format) {
  case ImageSpec::PixelFormat::RGB:
    return "RGB";
  case ImageSpec::PixelFormat::BGR:
    return "BGR";
  case ImageSpec::PixelFormat::GRAY8:
    return "GRAY8";
  case ImageSpec::PixelFormat::NV12:
    return "NV12";
  case ImageSpec::PixelFormat::NV16:
    return "NV16";
  case ImageSpec::PixelFormat::I420:
    return "I420";
  case ImageSpec::PixelFormat::UNKNOWN:
    break;
  }
  return "";
}

[[noreturn]] void throw_frame_not_carried(const char* where, const char* fact) {
  pipeline_internal::throw_dataflow_not_carried(where,
                                                {error_codes::kInputShape, "this frame", fact});
}

} // namespace

void refuse_dataflow_frame(const DataflowModelRoute& route, const Tensor& tensor,
                           const char* where) {
  if (tensor.semantic.preprocess && tensor.semantic.preprocess->has_roi_list()) {
    throw_frame_not_carried(where, kFrameWithRois);
  }
  const std::vector<std::int64_t>& want = route.input_shape;
  const std::size_t rank = tensor.shape.size();
  if (tensor.is_composite() || want.size() != 4U || (rank != 3U && rank != 4U) ||
      (rank == 4U && tensor.shape[0] != 1)) {
    return;
  }
  const std::size_t lead = rank - 3U;
  if (tensor.shape[lead] != want[1] || tensor.shape[lead + 1U] != want[2]) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape,
        std::string(where) + ": a frame of " + std::to_string(tensor.shape[lead + 1U]) + "x" +
            std::to_string(tensor.shape[lead]) + " where the Input declares " +
            std::to_string(want[2]) + "x" + std::to_string(want[1]) +
            ": on the Dataflow backend a declared frame size (InputOptions width and height, or "
            "a shape with every axis fixed) is the size of every frame; for frames whose size "
            "changes, declare InputOptions::max_width and max_height instead, or no size");
  }
}

#if !defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)

// A build without the kernel operator plans no image stage: no route has frames.
namespace {
std::shared_ptr<const PreprocessRuntimeMeta> frame_facts(const DataflowFrames*, std::uint64_t) {
  return nullptr;
}
} // namespace

std::uint64_t dataflow_frame_word(const DataflowModelRoute&, const Tensor&, const char*) {
  return 0;
}

bool dataflow_planar_frame_wraps(const DataflowModelRoute&, const Tensor&) {
  return false;
}

bool copy_dataflow_planar_frame(const DataflowModelRoute&, const Tensor&, std::span<std::byte>) {
  return false;
}

#endif

void check_dataflow_packed_item(const DataflowModelRoute& route, std::span<const Tensor> item,
                                const char* where) {
  const auto refuse = [where](const std::string& why) {
    pipeline_internal::error_util::throw_session_error(error_codes::kInputShape,
                                                       std::string(where) + ": " + why);
  };
  const std::size_t n = route.inputs.size();
  if (item.size() != n) {
    std::string names;
    for (const DataflowModelRoute::PackedInput& input : route.inputs) {
      names += (names.empty() ? "" : ", ") + input.name;
    }
    refuse("an item of " + std::to_string(item.size()) + " tensor(s) where " + route.owner() +
           " takes its " + std::to_string(n) + " inputs (" + names +
           ") in one push, in that order");
  }
  // Heads that say they are the model's in another order would decode to wrong results.
  std::uint64_t said = 0;
  bool moved = false;
  for (std::size_t i = 0; route.pushed_heads && i < n && n < 64U; ++i) {
    const auto head = static_cast<std::size_t>(item[i].route.logical_index);
    said |= head < n ? std::uint64_t{1} << head : 0U;
    moved = moved || head != i;
  }
  if (moved && said == (std::uint64_t{1} << n) - 1U) {
    refuse("the item's tensors are the model's heads in another order than the model's "
           "(Tensor::route.logical_index)");
  }
  for (std::size_t i = 0; i < n; ++i) {
    const DataflowModelRoute::PackedInput& input = route.inputs[i];
    const Tensor& tensor = item[i];
    const bool as_it_lies = !input.strides_bytes.empty();
    if (tensor.is_composite() || !tensor.is_dense() || tensor.dtype != input.dtype ||
        (as_it_lies ? tensor.shape != input.shape || tensor.strides_bytes != input.strides_bytes
                    : tensor.dense_bytes_tight() != input.bytes)) {
      refuse("tensor " + std::to_string(i) + " of the item is not " + route.owner() + "'s input '" +
             input.name + "': a dense " + dtype_text(input.dtype) + " tensor of " +
             dims_text(input.shape) + " (" + std::to_string(input.bytes) + " bytes)" +
             (as_it_lies ? " with the strides " + dims_text(input.strides_bytes) : std::string()));
    }
  }
}

namespace {
bool copy_as_it_lies(const Tensor& tensor, std::uint8_t* to, std::size_t bytes) {
  const Mapping mapping = pipeline_internal::map_dense_tensor_read(tensor);
  if (!mapping.data || mapping.size_bytes < bytes) {
    return false;
  }
  std::memcpy(to, mapping.data, bytes);
  return true;
}
} // namespace

std::size_t copy_dataflow_packed_item(const DataflowModelRoute& route, std::span<const Tensor> item,
                                      std::span<std::byte> slot) {
  auto* const to = reinterpret_cast<std::uint8_t*>(slot.data());
  for (std::size_t i = 0; i < item.size(); ++i) {
    const DataflowModelRoute::PackedInput& input = route.inputs[i];
    if (input.offset > slot.size() || input.bytes > slot.size() - input.offset ||
        !(input.strides_bytes.empty()
              ? item[i].copy_dense_bytes_tight_to(to + input.offset, input.bytes)
              : copy_as_it_lies(item[i], to + input.offset, input.bytes))) {
      return i;
    }
  }
  if (!route.constants.bytes.empty()) {
    std::memcpy(slot.data() + route.constants.offset, route.constants.bytes.data(),
                route.constants.bytes.size());
  }
  return item.size();
}

const Tensor& dataflow_model_input_view(const DataflowModelRoute& route, const Tensor& tensor,
                                        Tensor& view) {
  if (!route.kernel_input && tensor.has_tiled_storage()) {
    // An MLA reads its input buffer as it is: a tiled tensor is pushed as its packed bytes.
    const std::int64_t element = dtype_size(tensor.dtype);
    view = tensor;
    view.shape = {static_cast<std::int64_t>(tensor.semantic.tess->storage_bytes) / element};
    view.strides_bytes = {element};
    view.layout = TensorLayout::Unknown;
    view.axis_semantics.clear();
    view.semantic.tess.reset();
    return view;
  }
  if (!route.kernel_input && tensor.semantic.byte_stream && tensor.shape.size() == 1U &&
      dtype_size(tensor.dtype) == 1U) {
    // So is a stream of bytes, whose count the binding's check holds against the buffer.
    const std::int64_t element = dtype_size(route.input_dtype);
    if (element <= 0 || tensor.shape.front() % element != 0 || !tensor.is_contiguous()) {
      return tensor;
    }
    view = tensor;
    view.dtype = route.input_dtype;
    view.shape = {tensor.shape.front() / element};
    view.strides_bytes = {element};
    view.semantic.byte_stream.reset();
    return view;
  }
  const std::vector<std::int64_t>& want = route.frames ? route.frame_shape : route.input_shape;
  if (!route.kernel_input || route.planar_input || tensor.shape.size() >= want.size() ||
      tensor.shape.empty() || !tensor.is_dense() ||
      (!tensor.is_contiguous() && !route.frame_input)) {
    return tensor;
  }
  const bool padded = !tensor.is_contiguous(); // a frame's rows: copied into the slot tight
  // From the last axis: the tensor's own, or a unit axis that it leaves out.
  view = tensor;
  view.shape.assign(want.size(), 1);
  std::size_t left = tensor.shape.size();
  for (std::size_t i = want.size(); i-- > 0U;) {
    // A changing size: the frame's own height and width (dataflow_frame_word holds them
    // against the bound).
    const bool sized = route.frames && (i == kHeightAxis || i == kWidthAxis);
    if (left > 0U && (sized || want[i] == tensor.shape[left - 1U])) {
      view.shape[i] = tensor.shape[--left];
    } else if (want[i] != 1) {
      return tensor;
    } else if (i + 1U == want.size() && view.layout == TensorLayout::HW) {
      view.layout = TensorLayout::HWC; // the image's one channel, stated
    }
  }
  if (left > 0U) {
    return tensor;
  }
  std::int64_t stride = dtype_size(tensor.dtype);
  view.strides_bytes.assign(view.shape.size(), 0);
  for (std::size_t i = view.shape.size(); i-- > 0U;) {
    if (padded && i == kHeightAxis) {
      stride = tensor.strides_bytes[tensor.shape.size() == 2U ? 0U : tensor.shape.size() - 3U];
    }
    view.strides_bytes[i] = stride;
    stride *= std::max<std::int64_t>(view.shape[i], 1);
  }
  // The axes' names, where the tensor names them: a frame's height, width and channels behind the
  // stage's one batch axis (a Model's own dummy frame, which says no layout). Otherwise none.
  using Axis = TensorAxisSemantic;
  if (want.size() == 4U && tensor.axis_semantics == std::vector<Axis>{Axis::H, Axis::W, Axis::C}) {
    view.axis_semantics = {Axis::N, Axis::H, Axis::W, Axis::C};
  } else if (!view.axis_semantics.empty()) {
    view.axis_semantics.clear();
  }
  return view;
}

std::optional<DataflowInputBinding>
bind_dataflow_seed(const DataflowModelRoute* route, const InputOptions& declared,
                   std::span<const Tensor> seed, std::string* why, const DataflowBindSite& site) {
  Tensor view;
  if (route && seed.size() == 1U) {
    seed = {&dataflow_model_input_view(*route, seed.front(), view), 1};
  }
  return bind_dataflow_item(declared, seed, why, site);
}

#if defined(SIMANEAT_WITH_DATAFLOW_SOC)

namespace {

// One Run's model and kernels, in stage order (one of the two per stage).
struct LoadedRoute {
  std::vector<std::shared_ptr<df::soc::MlaModel>> models;
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
  std::vector<std::shared_ptr<df::soc::Kernel>> kernels;
  // A kernel stage of several invocations: each one's kernel, in order (kernels[i] is the first);
  // empty for any other stage.
  std::vector<std::vector<std::shared_ptr<df::soc::Kernel>>> invocations;
#endif
};

#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)

static_assert(static_cast<int>(df::DType::Float32) == static_cast<int>(client::DType::Float32) &&
              static_cast<int>(df::DType::BFloat16) == static_cast<int>(client::DType::BFloat16) &&
              static_cast<int>(df::DType::Int8) == static_cast<int>(client::DType::Int8) &&
              static_cast<int>(df::DType::UInt8) == static_cast<int>(client::DType::UInt8) &&
              static_cast<int>(df::DType::Int16) == static_cast<int>(client::DType::Int16) &&
              static_cast<int>(df::DType::Int32) == static_cast<int>(client::DType::Int32) &&
              static_cast<int>(df::DType::Float16) == static_cast<int>(client::DType::Float16) &&
              static_cast<int>(df::DType::UInt16) == static_cast<int>(client::DType::UInt16));

// A kernel request's tensor (the Scheduler client's vocabulary) in the runtime's, which mirrors
// it. An MLA layout's bytes and alignment are left for the kernel to give (soc::Kernel::make); its
// format token, which only names the layout in messages, is the dtype's.
std::optional<df::TensorSpec> runtime_tensor(const client::TensorSpec& tensor) {
  if (tensor.shape.empty() || tensor.shape.size() > df::kMaxRank) {
    return std::nullopt;
  }
  df::TensorSpec out;
  out.dtype = static_cast<df::DType>(static_cast<int>(tensor.dtype));
  out.shape.rank = static_cast<std::uint8_t>(tensor.shape.size());
  for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
    if (tensor.shape[i] <= 0) {
      return std::nullopt;
    }
    out.shape.dims[i] = df::Dim(tensor.shape[i]);
  }
  const std::optional<df::FormatToken> token = df::FormatToken::of(df::dtype_name(out.dtype));
  if (std::holds_alternative<client::Contiguous>(tensor.layout)) {
    out.layout = df::Dense{};
  } else if (const auto* strided = std::get_if<client::Strided>(&tensor.layout)) {
    df::Strided layout;
    for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
      layout.stride_bytes[i] = strided->strides_bytes[i];
    }
    out.layout = layout;
  } else if (const auto* tiled = std::get_if<client::MlaTiled>(&tensor.layout)) {
    df::MlaTiled layout;
    layout.tile_shape = tiled->tile_shape;
    layout.axes = tiled->axes;
    layout.channels = tiled->channels == client::MlaTiled::Channels::PadTo16
                          ? df::MlaTiled::Channels::PadTo16
                          : df::MlaTiled::Channels::Compact;
    layout.format = *token;
    out.layout = layout;
  } else if (const auto* blocked = std::get_if<client::MlaCBlocked>(&tensor.layout)) {
    df::MlaCBlocked layout;
    layout.tile_shape = blocked->tile_shape;
    layout.format = *token;
    out.layout = layout;
  } else {
    return std::nullopt;
  }
  return out;
}

df::soc::KernelParameter::Scalar runtime_scalar(const client::ParameterScalar& scalar) {
  return std::visit([](const auto& value) { return df::soc::KernelParameter::Scalar(value); },
                    scalar.value);
}

df::soc::KernelParameter runtime_parameter(const client::Parameter& parameter) {
  df::soc::KernelParameter out;
  out.name = parameter.name;
  if (const auto* scalar = std::get_if<client::ParameterScalar>(&parameter.value.value)) {
    out.value = runtime_scalar(*scalar);
  } else if (const auto* array = std::get_if<client::ParameterArray>(&parameter.value.value)) {
    std::vector<df::soc::KernelParameter::Scalar> values;
    for (const client::ParameterScalar& value : *array) {
      values.push_back(runtime_scalar(value));
    }
    out.value = std::move(values);
  } else {
    std::vector<df::soc::KernelParameter::Record> records;
    for (const client::ParameterRecord& record :
         std::get<client::ParameterRecords>(parameter.value.value)) {
      df::soc::KernelParameter::Record fields;
      for (const client::ScalarParameter& field : record) {
        fields.emplace_back(field.name, runtime_scalar(field.value));
      }
      records.push_back(std::move(fields));
    }
    out.value = std::move(records);
  }
  return out;
}

// The kernel's tensors of one side, in the runtime's vocabulary: the side's one tensor, or, for a
// side whose tensors are views of one buffer, every one of them. False when one has no
// description in the runtime.
bool runtime_side(const client::TensorSpec& one, const std::vector<DataflowModelStage::View>& views,
                  std::vector<df::TensorSpec>& out) {
  const auto add = [&out](const client::TensorSpec& tensor) {
    const std::optional<df::TensorSpec> spec = runtime_tensor(tensor);
    if (spec) {
      out.push_back(*spec);
    }
    return spec.has_value();
  };
  if (views.empty()) {
    return add(one);
  }
  return std::all_of(views.begin(), views.end(),
                     [&add](const DataflowModelStage::View& view) { return add(view.tensor); });
}

// Whether the kernel's tensors of one side have the bytes the plan read from the stage Core
// lowered for GStreamer.
bool same_bytes(std::span<const df::PortSpec> made, std::uint64_t bytes,
                const std::vector<DataflowModelStage::View>& views) {
  if (views.empty()) {
    return made.size() == 1U && df::slot_bytes(made.front()) == bytes;
  }
  bool same = made.size() == views.size();
  for (std::size_t i = 0; same && i < views.size(); ++i) {
    same = df::slot_bytes(made[i]) == views[i].bytes;
  }
  return same;
}

df::Result<std::shared_ptr<df::soc::Kernel>> make_request_kernel(
    std::string_view operation, bool ev74, std::span<const client::TensorSpec> inputs,
    std::span<const client::TensorSpec> outputs, std::span<const client::Parameter> parameters) {
  constexpr df::Error kNotDescribed{.code = df::ErrorCode::Unsupported,
                                    .origin = df::Origin::Core,
                                    .phase = df::Phase::Describe,
                                    .message = "a tensor of the kernel's request is not one the "
                                               "Dataflow runtime describes"};
  std::vector<df::TensorSpec> ins, outs;
  for (const client::TensorSpec& tensor : inputs) {
    const std::optional<df::TensorSpec> spec = runtime_tensor(tensor);
    if (!spec) {
      return kNotDescribed;
    }
    ins.push_back(*spec);
  }
  for (const client::TensorSpec& tensor : outputs) {
    const std::optional<df::TensorSpec> spec = runtime_tensor(tensor);
    if (!spec) {
      return kNotDescribed;
    }
    outs.push_back(*spec);
  }
  std::vector<df::soc::KernelParameter> given;
  for (const client::Parameter& parameter : parameters) {
    given.push_back(runtime_parameter(parameter));
  }
  return df::soc::Kernel::make(operation,
                               ev74 ? df::soc::Kernel::Target::Ev74 : df::soc::Kernel::Target::A65,
                               ins, outs, given);
}

// The soc::Kernel of a kernel stage. Throws NeatError when the Kernels package refuses the
// request or the kernel's bytes are not the stage's.
std::shared_ptr<df::soc::Kernel> make_kernel(const DataflowModelStage& stage, const char* where,
                                             pipeline_internal::DataflowErrorSite site) {
  const DataflowModelStage::Kernel& request = std::get<DataflowModelStage::Kernel>(stage.kind);
  const std::string name = "kernel stage " + stage.key + " (" + request.operation + ")";
  std::vector<df::TensorSpec> inputs, outputs;
  if (!runtime_side(request.input, request.packed_inputs, inputs) ||
      !runtime_side(request.output, request.packed_outputs, outputs)) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kPipelineShape,
        std::string(where) + ": " + name +
            " has a tensor the Dataflow runtime does not describe (Dataflow backend)");
  }
  std::vector<df::soc::KernelParameter> parameters;
  for (const client::Parameter& parameter : request.parameters) {
    parameters.push_back(runtime_parameter(parameter));
  }
  // The plan made it (DataflowModelStage::Kernel::made); otherwise it is made here.
  df::Result<std::shared_ptr<df::soc::Kernel>> made =
      !request.made.empty() && request.made.front()
          ? df::Result<std::shared_ptr<df::soc::Kernel>>(request.made.front())
          : df::soc::Kernel::make(request.operation,
                                  request.ev74 ? df::soc::Kernel::Target::Ev74
                                               : df::soc::Kernel::Target::A65,
                                  inputs, outputs, parameters);
  if (const df::Error* error = df::failure(made)) {
    pipeline_internal::throw_dataflow_error(*error, where, name, site);
  }
  std::shared_ptr<df::soc::Kernel> kernel =
      std::get<std::shared_ptr<df::soc::Kernel>>(std::move(made));
  if (!same_bytes(kernel->inputs(), stage.input_bytes, request.packed_inputs) ||
      !same_bytes(kernel->outputs(), stage.output_bytes, request.packed_outputs)) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kPipelineShape,
        std::string(where) + ": " + name + " does not have the " +
            std::to_string(stage.input_bytes) + " and " + std::to_string(stage.output_bytes) +
            " bytes of the stage Core lowered for GStreamer (Dataflow backend)");
  }
  return kernel;
}

// ---- the frames' table (DataflowFrames) ---------------------------------------------------

using FrameGeometry = std::shared_ptr<const DataflowFrames::Geometry>;

// A frame geometry this backend does not carry: the fact about "this frame" (the one error form),
// where a std::string in its place is a mistake of the frame.
struct FrameNotCarried {
  std::string fact;
};
using FrameGeometryOrWhy = std::variant<FrameGeometry, std::string, FrameNotCarried>;

// Why `found` is no geometry, as one text.
std::string no_geometry_text(const FrameGeometryOrWhy& found) {
  if (const std::string* why = std::get_if<std::string>(&found)) {
    return *why;
  }
  const FrameNotCarried* const not_carried = std::get_if<FrameNotCarried>(&found);
  return not_carried ? not_carried->fact : std::string();
}

// The decode kernel `base` for frames of `geometry`: the variant the stage binds for them, with
// their values ("image_size", or "image_geometry" with the model-to-original transform as well);
// `base` itself where it binds none.
df::Result<std::shared_ptr<df::soc::Kernel>>
decode_variant(const std::shared_ptr<df::soc::Kernel>& base,
               const si::BoxDecodeFrameGeometry& geometry) {
  if (geometry.variant.empty()) {
    return base;
  }
  using Scalar = df::soc::KernelParameter::Scalar;
  std::vector<df::soc::KernelParameter> values;
  values.push_back(
      {"image_size", std::vector<Scalar>{Scalar{std::int64_t{geometry.image_size[0]}},
                                         Scalar{std::int64_t{geometry.image_size[1]}}}});
  if (geometry.model_to_original) {
    // The FP32 values the resolver hands the variant, each widened once.
    std::vector<Scalar> transform;
    for (const float value : *geometry.model_to_original) {
      transform.push_back(Scalar{static_cast<double>(value)});
    }
    values.push_back({"model_to_original", std::move(transform)});
  }
  return base->with(geometry.variant, values);
}

// What Core derives from one frame geometry, by the functions the plan used for the port's
// bound: the image stage's request for it and the facts it publishes
// (PreprocFrameAdapter::checked_fixed_frame), what the BoxDecode stage runs for frames of it
// (boxdecode_geometry_for_frames), and the two kernels made of them. Cold: the Kernels package
// checks the preproc's request and the decode's variant. The geometry, or why it has none.
FrameGeometryOrWhy make_frame_geometry(const DataflowFrames& frames, std::uint64_t word,
                                       const char* where) {
  using Adapter = DataflowFrames::Adapter;
  const std::int64_t width = DataflowFrames::width_of(word);
  const std::int64_t height = DataflowFrames::height_of(word);
  if ((word & DataflowFrames::kFrameWord) == 0U || width <= 0 || height <= 0) {
    return std::string("the message's stamp states no frame geometry");
  }
  auto fixed = Adapter::checked_fixed_frame(
      frames.policy, static_cast<std::size_t>(width), static_cast<std::size_t>(height),
      tight_planes(frames.format, width, height, frames.channels));
  if (const auto* error = std::get_if<client::Error>(&fixed)) {
    return error->field + ": " + error->message;
  }
  Adapter::FixedFrame& request = std::get<Adapter::FixedFrame>(fixed);
  df::Result<std::shared_ptr<df::soc::Kernel>> made =
      make_request_kernel("preproc", true, request.inputs, request.outputs, request.parameters);
  if (const df::Error* error = df::failure(made)) {
    return std::string(error->message);
  }
  const std::shared_ptr<df::soc::Kernel> preproc =
      std::get<std::shared_ptr<df::soc::Kernel>>(std::move(made));
  for (const Adapter::Facts& own : frames.behind) {
    const auto* const upstream = simaai::gst::tensor_buffer_preprocess_facts(request.facts);
    auto composed = upstream ? Adapter::facts_behind(own, *upstream) : Adapter::Facts{};
    if (const auto* error = std::get_if<client::Error>(&composed)) {
      return error->field + ": " + error->message;
    }
    request.facts = std::get<Adapter::Facts>(std::move(composed));
  }
  const simaai::gst::TensorBufferPreprocessFacts* const facts =
      simaai::gst::tensor_buffer_preprocess_facts(request.facts);
  const std::size_t planes = request.inputs.size();
  if (!facts || preproc->inputs().size() != planes) {
    return std::string("the frame's kernel request has other tensors than the frame's planes");
  }
  auto geometry = std::make_shared<DataflowFrames::Geometry>();
  geometry->word = word;
  try {
    geometry->preprocess = preprocess_from_compact_facts(*facts);
    geometry->preprocess.axis_perm = frames.bound_preprocess.axis_perm;
    DataflowModelStage stage = frames.preproc_stage;
    DataflowModelStage::Kernel& kernel = std::get<DataflowModelStage::Kernel>(stage.kind);
    kernel.parameters = std::move(request.parameters);
    if (frames.planar) {
      // The planes at the port's offsets, each as long as this frame's.
      for (std::size_t i = 0; i < planes; ++i) {
        kernel.packed_inputs[i].tensor = request.inputs[i];
        kernel.packed_inputs[i].bytes = df::slot_bytes(preproc->inputs()[i]);
      }
    } else {
      kernel.input = request.inputs.front();
      stage.input_bytes = df::slot_bytes(preproc->inputs().front());
    }
    kernel.made = {preproc}; // this geometry's kernel, not the bound's
    geometry->preproc = make_kernel(stage, where, pipeline_internal::DataflowErrorSite::Running);
    if (frames.decode) {
      // The resolver's checks for such a frame (its resize mode, its size, its affine); then the
      // Run's kernel, or the variant the stage binds for a frame's geometry with the frame's
      // values: "image_size", or "image_geometry" with the model-to-original transform as well.
      auto decode = si::boxdecode_geometry_for_frames(*frames.decode, facts);
      if (const auto* error = std::get_if<client::Error>(&decode)) {
        // An oriented-box decode maps a box back with one scale for both axes. The resolver takes
        // two scales that differ by the letterbox's rounding to whole pixels, and refuses others
        // (a stretch).
        if (frames.decode->boxdecode_program->geometry.uniform_transform_required &&
            !si::boxdecode_uniform_affine(facts->affine, static_cast<int>(facts->original_width),
                                          static_cast<int>(facts->original_height),
                                          facts->placed)) {
          const PreprocessRuntimeMeta& own = geometry->preprocess;
          char scales[96];
          std::snprintf(scales, sizeof scales, "%.9g across, %.9g down", own.affine_m00,
                        own.affine_m11);
          return FrameNotCarried{
              "it is resized onto the model's " + std::to_string(own.resized_width) + "x" +
              std::to_string(own.resized_height) + " canvas with two different scales (" + scales +
              "), and the oriented-box decode maps boxes back with one scale"};
        }
        return "the decode does not take such frames: " + error->message;
      }
      auto varied =
          decode_variant(frames.decode_kernel, std::get<si::BoxDecodeFrameGeometry>(decode));
      if (const df::Error* error = df::failure(varied)) {
        return std::string("the decode does not take such frames: ") + error->message;
      }
      geometry->decode = std::get<std::shared_ptr<df::soc::Kernel>>(std::move(varied));
    }
  } catch (const std::exception& error) {
    return std::string(error.what());
  }
  return FrameGeometry(std::move(geometry));
}

// The table's first entry: the port's bound's geometry, whose kernels the Run loaded (the
// operators' own, made from the plan's requests for that geometry), so that a frame of the
// bound's size (the seed's, typically) makes no kernel at its first push; and the BoxDecode
// kernel each geometry's decode is a variant of.
void seed_dataflow_frames(DataflowFrames& frames, std::shared_ptr<df::soc::Kernel> preproc,
                          std::shared_ptr<df::soc::Kernel> decode) {
  frames.decode_kernel = decode;
  if (frames.decode && !frames.decode->boxdecode_program->size_from_frame) {
    return; // an explicit original size: the decode is loaded for no frame (plan_boxdecode_stage)
  }
  auto bound = std::make_shared<DataflowFrames::Geometry>();
  bound->word = DataflowFrames::frame_word(frames.max_width, frames.max_height);
  bound->preprocess = frames.bound_preprocess;
  bound->preproc = std::move(preproc);
  bound->decode = std::move(decode);
  std::lock_guard<std::mutex> lock(frames.mu);
  frames.kept[0] = std::move(bound);
  frames.used[0] = ++frames.clock;
}

// The table's entry for the geometry `word` states, made and kept when the table has none (the
// entry used longest ago leaves; whoever still reads it keeps it).
FrameGeometryOrWhy frame_geometry(const DataflowFrames& frames, std::uint64_t word,
                                  const char* where) {
  const auto kept = [&frames, word]() -> FrameGeometry {
    for (std::size_t i = 0; i < DataflowFrames::kKept; ++i) {
      if (frames.kept[i] && frames.kept[i]->word == word) {
        frames.used[i] = ++frames.clock;
        return frames.kept[i];
      }
    }
    return nullptr;
  };
  {
    std::lock_guard<std::mutex> lock(frames.mu);
    if (FrameGeometry found = kept()) {
      return found;
    }
  }
  FrameGeometryOrWhy made = make_frame_geometry(frames, word, where);
  if (!std::holds_alternative<FrameGeometry>(made)) {
    return made;
  }
  FrameGeometry replaced; // released outside the lock
  std::lock_guard<std::mutex> lock(frames.mu);
  if (FrameGeometry found = kept()) {
    return found; // another thread made it meanwhile
  }
  std::size_t slot = 0;
  for (std::size_t i = 0; i < DataflowFrames::kKept; ++i) {
    if (!frames.kept[i]) {
      slot = i;
      break;
    }
    if (frames.used[i] < frames.used[slot]) {
      slot = i;
    }
  }
  replaced = std::move(frames.kept[slot]);
  frames.kept[slot] = std::get<FrameGeometry>(made);
  frames.used[slot] = ++frames.clock;
  return made;
}

std::shared_ptr<const PreprocessRuntimeMeta> frame_facts(const DataflowFrames* frames,
                                                         std::uint64_t word) {
  if (!frames) {
    return nullptr;
  }
  FrameGeometryOrWhy found = frame_geometry(*frames, word, "Run::pull");
  if (!std::holds_alternative<FrameGeometry>(found)) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kRuntimePull,
        "Run::pull: no preprocess facts for the pulled frame's geometry: " +
            no_geometry_text(found) + " (Dataflow backend)");
  }
  const FrameGeometry& geometry = std::get<FrameGeometry>(found);
  return std::shared_ptr<const PreprocessRuntimeMeta>(geometry, &geometry->preprocess);
}

// The decode kernel `base` for pushed frames that say `facts` (DataflowDecodeGeometries::Make).
std::shared_ptr<void> pushed_decode_kernel(const si::KernelStageRecipe& recipe,
                                           const std::shared_ptr<df::soc::Kernel>& base,
                                           const std::optional<PreprocessRuntimeMeta>& facts,
                                           const char* where) {
  const auto refuse = [where](const std::string& why) {
    pipeline_internal::error_util::throw_session_error(error_codes::kInputShape,
                                                       std::string(where) + ": " + why);
  };
  std::optional<simaai::gst::TensorBufferPreprocessFacts> compact;
  if (facts) {
    compact = compact_facts_from_preprocess(*facts);
  }
  const auto geometry = si::boxdecode_geometry_for_frames(recipe, compact ? &*compact : nullptr);
  if (const auto* error = std::get_if<client::Error>(&geometry)) {
    refuse(error->message);
  }
  auto varied = decode_variant(base, std::get<si::BoxDecodeFrameGeometry>(geometry));
  if (const df::Error* error = df::failure(varied)) {
    refuse("the decode does not take such frames: " + std::string(error->message));
  }
  return std::get<std::shared_ptr<df::soc::Kernel>>(std::move(varied));
}

df::Error no_frame_kernel() noexcept {
  df::Error error = df::make_error(df::ErrorCode::InvalidArgument, df::Phase::Process,
                                   "no kernel for a frame's geometry, which its push had made");
  error.origin = df::Origin::Core;
  return error;
}

// A variant's kernel for the Worker (soc::KernelOp::Options::Variants::make): the table's, which
// the frame's push made; made again when the table let it go meanwhile (a geometry its push
// passed, so a failure here is only out of memory: its text is the operator's, below).
df::Result<std::shared_ptr<df::soc::Kernel>>
frame_kernel(const DataflowFrames& frames, std::uint64_t word, bool decode) noexcept {
  try {
    FrameGeometryOrWhy found = frame_geometry(frames, word, "the Dataflow route's operator");
    if (const FrameGeometry* geometry = std::get_if<FrameGeometry>(&found)) {
      return decode ? (*geometry)->decode : (*geometry)->preproc;
    }
  } catch (...) {
  }
  return no_frame_kernel();
}

#endif // SIMANEAT_WITH_DATAFLOW_SOC_KERNELS

std::shared_ptr<df::soc::MlaModel> load_model(const DataflowModelStage& stage, const char* where) {
  const std::string& path = std::get<DataflowModelStage::Mla>(stage.kind).model_path;
  df::Result<std::shared_ptr<df::soc::MlaModel>> loaded = df::soc::MlaModel::load(path);
  if (const df::Error* error = df::failure(loaded)) {
    pipeline_internal::throw_dataflow_error(*error, where, "MLA model " + path,
                                            pipeline_internal::DataflowErrorSite::Build);
  }
  std::shared_ptr<df::soc::MlaModel> model =
      std::get<std::shared_ptr<df::soc::MlaModel>>(std::move(loaded));
  const std::span<const df::PortSpec> inputs = model->inputs();
  const std::span<const df::PortSpec> outputs = model->outputs();
  // The model's buffers as the plan read them from the package's contract. Inputs: the stage's
  // one input buffer, or each range of it that a model of several inputs reads. Outputs: the one
  // that is the stage's output port, or the several that port holds.
  const DataflowModelStage::Mla& planned = std::get<DataflowModelStage::Mla>(stage.kind);
  std::vector<std::uint64_t> read, contract;
  for (const DataflowModelStage::Range& range : planned.inputs) {
    read.push_back(range.bytes);
  }
  if (read.empty()) {
    read.push_back(stage.input_bytes);
  }
  for (const DataflowModelStage::Mla::Buffer& buffer : planned.output_buffers) {
    contract.push_back(buffer.bytes);
  }
  if (contract.empty()) {
    contract.push_back(stage.output_bytes);
  }
  bool same = inputs.size() == read.size() && outputs.size() == contract.size();
  for (std::size_t i = 0; same && i < read.size(); ++i) {
    same = df::slot_bytes(inputs[i]) == read[i];
  }
  for (std::size_t b = 0; same && b < contract.size(); ++b) {
    same = df::slot_bytes(outputs[b]) == contract[b];
  }
  if (!same) {
    const auto list = [](std::size_t count, const auto& bytes_of) {
      std::string text;
      for (std::size_t i = 0; i < count; ++i) {
        text += (i == 0U ? "" : ", ") + std::to_string(bytes_of(i));
      }
      return text;
    };
    pipeline_internal::error_util::throw_session_error(
        error_codes::kPipelineShape,
        std::string(where) + ": the MLA model " + path + " has " + std::to_string(inputs.size()) +
            " input(s) of " +
            list(inputs.size(), [&](std::size_t i) { return df::slot_bytes(inputs[i]); }) +
            " bytes and " + std::to_string(outputs.size()) + " output(s) of " +
            list(outputs.size(), [&](std::size_t i) { return df::slot_bytes(outputs[i]); }) +
            " bytes, not the " + std::to_string(read.size()) + " input(s) of " +
            list(read.size(), [&](std::size_t i) { return read[i]; }) + " and the " +
            std::to_string(contract.size()) + " output(s) of " +
            list(contract.size(), [&](std::size_t i) { return contract[i]; }) +
            " bytes of the model package's contract (Dataflow backend)");
  }
  return model;
}

// A port that is one buffer of bytes: UInt8 [bytes] dense (what soc::MlaModel::outputs() gives
// for a model's output buffer, and what a packed side of soc::KernelOp is).
df::PortSpec byte_port(std::uint64_t bytes, df::MemoryKind memory) {
  df::TensorSpec tensor;
  tensor.dtype = df::DType::UInt8;
  tensor.shape.rank = 1;
  tensor.shape.dims[0] = df::Dim(static_cast<std::int64_t>(bytes));
  tensor.layout = df::Dense{};
  df::PortSpec port;
  port.payload = tensor;
  port.memory = memory;
  return port;
}

// Core's BoxDecode wire serializer as an operator behind the BoxDecode kernel (GStreamer runs it
// as the stage's host task): one message of the kernel's outputs in, one wire out, written on
// the Worker by the stage's own serializer. Nothing is allocated per message. The wire leaves in
// device memory (Dms0), as every model route's last stage's output does (Core's pull hands a
// DMA-BUF out), written here by the CPU: the port is job-written, so the write epoch on the loan
// is begun here and ended by the Worker when the step, submitted and completed at once, retires.
class BoxDecodeWireOp final : public df::Operator {
public:
  BoxDecodeWireOp(const df::PortSpec& input, const df::PortSpec& output,
                  const DataflowModelStage::Wire& wire)
      : in_spec_(input), out_spec_(output), program_(wire.program), write_(wire.write),
        inputs_(wire.inputs.size()) {
    offsets_.reserve(wire.inputs.size());
    for (std::size_t i = 0; i < wire.inputs.size(); ++i) {
      offsets_.push_back(wire.inputs[i].offset);
      inputs_[i] = {nullptr, wire.inputs[i].bytes};
    }
  }

  [[nodiscard]] df::OperatorSpec describe() override {
    df::OperatorSpec spec;
    spec.inputs.push_back({.name = "in", .port = &in_, .spec = &in_spec_});
    spec.outputs.push_back({.name = "out", .port = &out_, .spec = &out_spec_, .job_written = true});
    // A promise the runtime holds it to behind a merge (LatestMerge, decision 113): each process()
    // that takes a message publishes exactly one wire, an empty result's included (a wire of zero
    // boxes), or returns an error; there is no drain(). Keep it true if this operator changes.
    spec.one_result_per_input = true;
    return spec;
  }

  [[nodiscard]] df::Result<df::InFlight> process(df::Step& step) noexcept override {
    df::Message message = in_.receive();
    if (const df::Status begun = step.begin_write(0)) [[unlikely]] {
      return *begun;
    }
    const std::byte* const from = message.bytes().data();
    const std::span<std::byte> to = step.loan(0).bytes();
    for (std::size_t i = 0; i < inputs_.size(); ++i) {
      inputs_[i].data = from + offsets_[i];
    }
    if (write_(program_.get(), inputs_, {to.data(), to.size()})) [[unlikely]] {
      df::Error error = df::make_error(df::ErrorCode::Internal, df::Phase::Process,
                                       "the BoxDecode wire serializer refused the kernel's "
                                       "outputs");
      error.origin = df::Origin::Core;
      return error;
    }
    // A camera's media row, as the kernel in front handed it on (the port carries one then).
    if (df::MediaRow* const row = step.loan(0).media(); row != nullptr && message.media()) {
      *row = *message.media();
    }
    const df::InFlight job = step.submit({&message, 1}, df::derive(message.stamp()));
    job.complete();
    return job;
  }

private:
  df::In<df::Tensor> in_;
  df::Out<df::Tensor> out_;
  df::PortSpec in_spec_, out_spec_;
  std::shared_ptr<const void> program_;
  decltype(DataflowModelStage::Wire::write) write_;
  std::vector<std::size_t> offsets_; ///< each kernel output's offset in the message
  std::vector<client::ConstBytes>
      inputs_; ///< the serializer's inputs: bytes fixed, data per message
};

} // namespace

#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)

std::uint64_t dataflow_frame_word(const DataflowModelRoute& route, const Tensor& tensor,
                                  const char* where) {
  const DataflowFrames& frames = *route.frames;
  const char* const image_stage = route.node ? "the Node" : "the model's image preproc stage";
  const auto refuse = [where](const std::string& why) {
    pipeline_internal::error_util::throw_session_error(error_codes::kInputShape,
                                                       std::string(where) + ": " + why);
  };
  // A frame that says it is of another image format than the route's frames: GStreamer's push
  // check (validate_public_input) and its text, before anything else is read of it.
  if (tensor.semantic.image && pixel_format_text(tensor.semantic.image->format) != frames.format) {
    refuse("simaai::neat::Tensor image format mismatch");
  }
  std::int64_t width = 0, height = 0;
  if (frames.planar) {
    if (!is_planar_frame(tensor, frames.format)) {
      refuse("a tensor that is not " + planar_text(frames.format) + " where " + route.owner() +
             " reads " + frames.format + " frames (Dataflow backend)");
    }
    if (frames.transform) { // GStreamer checks the colour in the frame's caps
      const std::string& color = tensor.semantic.image ? tensor.semantic.image->color_space : "";
      if (const auto error = DataflowFrames::Adapter::accepts_color(
              *frames.policy, color.empty() ? nullptr : color.c_str())) {
        refuse("a frame of colour " + color + " where the Node reads another (" + error->message +
               "): set color.range and color.matrix in the Node's options to the frame's");
      }
    }
    const Plane* const luma = tensor.try_plane(PlaneRole::Y);
    height = luma->shape[0];
    width = luma->shape[1];
  } else {
    const std::size_t rank = tensor.shape.size();
    const std::size_t lead = rank == 4U ? 1U : 0U;
    if (tensor.is_composite() || tensor.dtype != TensorDType::UInt8 || !tensor.is_dense() ||
        (rank != 3U && rank != 4U && (rank != 2U || frames.channels != 1)) ||
        (rank == 4U && tensor.shape[0] != 1) ||
        (rank != 2U && tensor.shape[lead + 2U] != frames.channels)) {
      refuse("a tensor that is not a packed UInt8 " + frames.format +
             " frame of shape [height, width, " + std::to_string(frames.channels) +
             "] (or with a batch axis of 1 in front), which is what " + image_stage +
             " reads (Dataflow backend)");
    }
    height = tensor.shape[lead];
    width = tensor.shape[lead + 1U];
  }
  // An upstream stage's preprocess metadata without an ROI is not read, as GStreamer's image
  // stage does not read it on a frame that is not the build's seed: the frame is the stage's
  // input as it is, and the pull publishes the stage's own facts.
  if (tensor.semantic.preprocess && tensor.semantic.preprocess->has_roi_list()) {
    throw_frame_not_carried(where, kFrameWithRois);
  }
  // Above the Input's capacity (its declared bound, or its seed's size): GStreamer's refusal, which
  // GStreamer gives a frame above both before anything of the stage is asked.
  const auto above = [where](const char* axis, std::int64_t actual, std::int64_t capacity) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputCapacity,
        pipeline_internal::shape_limit_exceeded_message(where, axis, static_cast<int>(actual),
                                                        static_cast<int>(capacity)),
        {}, pipeline_internal::shape_limit_fix_hint(axis, static_cast<int>(actual)));
  };
  if (width > frames.capacity_width) {
    above("width", width, frames.capacity_width);
  }
  if (height > frames.capacity_height) {
    above("height", height, frames.capacity_height);
  }
  if (width <= 0 || height <= 0 || width > frames.envelope_width ||
      height > frames.envelope_height) {
    if (frames.transform && width > 0 && height > 0) {
      refuse(pipeline_internal::resize_bound_exceeded_message(width, height, frames.envelope_width,
                                                              frames.envelope_height));
    }
    refuse("a frame of " + std::to_string(width) + "x" + std::to_string(height) + " where " +
           image_stage + " takes frames up to " + std::to_string(frames.envelope_width) + "x" +
           std::to_string(frames.envelope_height) +
           " (the capacity it is prepared for): push frames within that size (Dataflow "
           "backend)");
  }
  const std::uint64_t word = DataflowFrames::frame_word(width, height);
  if (word == frames.passed.load(std::memory_order_relaxed)) {
    return word;
  }
  // The geometry's kernels are made here when the table has none, so that the Worker is never
  // asked for one the Kernels package refuses.
  const FrameGeometryOrWhy found = frame_geometry(frames, word, where);
  if (const FrameNotCarried* not_carried = std::get_if<FrameNotCarried>(&found)) {
    throw_frame_not_carried(where, not_carried->fact.c_str());
  }
  if (const std::string* why = std::get_if<std::string>(&found)) {
    refuse("a " + std::to_string(width) + "x" + std::to_string(height) + " " + frames.format +
           " frame is not one " + image_stage + " takes: " + *why + " (Dataflow backend)");
  }
  frames.passed.store(word, std::memory_order_relaxed);
  return word;
}

bool dataflow_planar_frame_wraps(const DataflowModelRoute& route, const Tensor& tensor) {
  const std::vector<DataflowModelStage::View>& views =
      std::get<DataflowModelStage::Kernel>(route.frames->preproc_stage.kind).packed_inputs;
  const auto same = [&](PlaneRole role, const DataflowModelStage::View& view) {
    const Plane* const plane = tensor.try_plane(role);
    const std::int64_t rows = view.tensor.shape[1];
    const std::int64_t row_bytes = view.tensor.shape[2] * view.tensor.shape[3];
    return plane && plane->byte_offset == static_cast<std::int64_t>(view.offset) &&
           plane->shape.size() >= 2U && plane->shape[0] == rows && plane->shape[1] == row_bytes &&
           (plane->strides_bytes.empty() || plane->strides_bytes[0] == row_bytes) &&
           (plane->strides_bytes.size() < 2U || plane->strides_bytes[1] == 1);
  };
  return tensor.byte_offset == 0 && same(PlaneRole::Y, views[0]) &&
         (views.size() == 2U ? same(PlaneRole::UV, views[1])
                             : same(PlaneRole::U, views[1]) && same(PlaneRole::V, views[2]));
}

bool copy_dataflow_planar_frame(const DataflowModelRoute& route, const Tensor& tensor,
                                std::span<std::byte> slot) {
  const DataflowFrames& frames = *route.frames;
  // The port's offsets (the frame at the bound as it is); this frame's rows tight at each.
  const std::vector<DataflowModelStage::View>& views =
      std::get<DataflowModelStage::Kernel>(frames.preproc_stage.kind).packed_inputs;
  std::size_t next = 0;
  const auto copy = [&](const std::uint8_t* from, std::int64_t stride, int row_bytes, int rows) {
    const std::size_t at = views[next].offset, row = static_cast<std::size_t>(row_bytes);
    const std::size_t end = ++next < views.size() ? views[next].offset : slot.size();
    if (!from || row_bytes <= 0 || rows <= 0 || end > slot.size() || end < at ||
        end - at < row * static_cast<std::size_t>(rows)) {
      return false;
    }
    auto* const to = reinterpret_cast<std::uint8_t*>(slot.data()) + at;
    for (std::size_t r = 0; r < static_cast<std::size_t>(rows); ++r) {
      std::memcpy(to + r * row, from + r * static_cast<std::size_t>(stride), row);
    }
    return true;
  };
  try {
    if (frames.format == "I420") {
      const std::optional<I420Mapped> mapped = tensor.map_i420_read();
      return mapped && [&](const I420View& v) {
        return copy(v.y, v.y_stride, v.width, v.height) &&
               copy(v.u, v.u_stride, v.width / 2, v.height / 2) &&
               copy(v.v, v.v_stride, v.width / 2, v.height / 2);
      }(mapped->view);
    }
    const std::optional<Nv12Mapped> mapped = tensor.map_nv12_read();
    return mapped && [&](const Nv12View& v) {
      return copy(v.y, v.y_stride, v.width, v.height) &&
             copy(v.uv, v.uv_stride, v.width, v.height / 2);
    }(mapped->view);
  } catch (const std::exception&) {
    return false;
  }
}

#endif // SIMANEAT_WITH_DATAFLOW_SOC_KERNELS

std::shared_ptr<void> load_dataflow_model_route(const DataflowModelRoute& route,
                                                const char* where) {
  // A model route's process keeps the output a GStreamer Run of it would give: the drivers' lines
  // off stdout and stderr (Core's filter, which GStreamer's initialisation installs elsewhere).
  pipeline_internal::ux::install_device_log_filters();
  auto loaded = std::make_shared<LoadedRoute>();
  loaded->models.resize(route.stages.size());
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
  loaded->kernels.resize(route.stages.size());
  loaded->invocations.resize(route.stages.size());
  std::shared_ptr<df::soc::Kernel> decode; // BoxDecode's: the kernel stage in front of the wire
#endif
  for (std::size_t i = 0; i < route.stages.size(); ++i) {
    const DataflowModelStage& stage = route.stages[i];
    if (std::holds_alternative<DataflowModelStage::Mla>(stage.kind)) {
      loaded->models[i] = load_model(stage, where);
    } else if (std::holds_alternative<DataflowModelStage::Kernel>(stage.kind)) {
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
      const DataflowModelStage::Kernel& request = std::get<DataflowModelStage::Kernel>(stage.kind);
      if (request.made.size() < 2U) {
        loaded->kernels[i] = make_kernel(stage, where, pipeline_internal::DataflowErrorSite::Build);
      } else {
        loaded->invocations[i] = request.made;
        loaded->kernels[i] = request.made.front();
      }
#else
      pipeline_internal::error_util::throw_session_error(
          error_codes::kPipelineShape, std::string(where) +
                                           ": this build of libsima_neat has no kernel operator "
                                           "(dataflow::soc)");
#endif
    } else {
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
      decode = loaded->kernels[i - 1U]; // Core's serializer itself loads nothing
#endif
    }
  }
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
  if (route.frames) {
    seed_dataflow_frames(*route.frames, loaded->kernels.front(), std::move(decode));
  } else if (route.pushed_decode) {
    const DataflowModelRoute::PushedDecode& pushed = *route.pushed_decode;
    pushed.geometries->set(pushed.index,
                           [recipe = pushed.recipe, decode](const auto& facts, const char* call) {
                             return pushed_decode_kernel(*recipe, decode, facts, call);
                           });
  }
#endif
  return loaded;
}

std::vector<DataflowJoinedInput> dataflow_joined_inputs(const DataflowModelRoute& route,
                                                        const std::shared_ptr<void>& loaded_route,
                                                        df::MemoryKind memory) {
  std::vector<DataflowJoinedInput> ports;
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
  const auto* const pre = route.inputs.empty() || route.stages.empty()
                              ? nullptr
                              : std::get_if<DataflowModelStage::Kernel>(&route.stages.front().kind);
  if (!pre || pre->made.size() != route.inputs.size() || memory == df::MemoryKind::Host ||
      !loaded_route) {
    return ports;
  }
  const auto loaded = std::static_pointer_cast<LoadedRoute>(loaded_route);
  if (loaded->invocations.front().empty()) {
    return ports;
  }
  const std::vector<std::shared_ptr<df::soc::Kernel>>& kernels = loaded->invocations.front();
  for (std::size_t k = 0; k < kernels.size(); ++k) {
    const std::size_t item = pre->packed_inputs[k].item; // the pushed tensor the kernel reads
    if (kernels[k]->inputs().size() != 1U ||
        df::slot_bytes(kernels[k]->inputs().front()) != route.inputs[item].bytes) {
      return {};
    }
    df::PortSpec spec = kernels[k]->inputs().front();
    spec.memory = pre->ev74 ? df::MemoryKind::Ev74 : memory;
    ports.push_back({std::move(spec), item});
  }
#else
  (void)route;
  (void)loaded_route;
  (void)memory;
#endif
  return ports;
}

std::string dataflow_layout_route_fact(const DataflowModelRoute& route,
                                       const DataflowModelRoute& layout) {
  if (layout.stages.size() != route.stages.size()) {
    return "its route has " + std::to_string(layout.stages.size()) + " stages and the first " +
           "camera's " + std::to_string(route.stages.size());
  }
  for (std::size_t i = route.node ? 0U : 1U; i < route.stages.size(); ++i) {
    const DataflowModelStage& lead = route.stages[i];
    const DataflowModelStage& own = layout.stages[i];
    const std::string stage = "stage " + lead.key + ": ";
    const bool behind = i > 0U; // the first reads each camera's frames as they are
    if (lead.kind.index() != own.kind.index() || (behind && lead.input_bytes != own.input_bytes) ||
        lead.output_bytes != own.output_bytes) {
      return stage + (behind ? "it is another stage for these frames than for the first camera's"
                             : "it gives another image than for the first camera's: "
                               "put a Resize or a ColorConvert in front");
    }
    const auto* kernel = std::get_if<DataflowModelStage::Kernel>(&lead.kind);
    if (!kernel) {
      continue;
    }
    const auto& mine = std::get<DataflowModelStage::Kernel>(own.kind);
    bool same = kernel->operation == mine.operation && kernel->ev74 == mine.ev74 &&
                (!behind || kernel->packed_inputs.size() == mine.packed_inputs.size()) &&
                kernel->packed_outputs.size() == mine.packed_outputs.size() &&
                kernel->made.size() == mine.made.size();
    for (std::size_t v = 0; same && behind && v < kernel->packed_inputs.size(); ++v) {
      same = kernel->packed_inputs[v].offset == mine.packed_inputs[v].offset;
    }
    for (std::size_t v = 0; same && v < kernel->packed_outputs.size(); ++v) {
      same = kernel->packed_outputs[v].offset == mine.packed_outputs[v].offset;
    }
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
    // A kernel made at the plan (BoxDecode's): a layout's kernel is a variant of the operator's,
    // which keeps its ports.
    for (std::size_t v = 0; same && v < kernel->made.size(); ++v) {
      const std::shared_ptr<df::soc::Kernel>& a = kernel->made[v];
      const std::shared_ptr<df::soc::Kernel>& b = mine.made[v];
      same = a && b && (!behind || a->inputs().size() == b->inputs().size()) &&
             a->outputs().size() == b->outputs().size();
      for (std::size_t t = 0; same && behind && t < a->inputs().size(); ++t) {
        same = a->inputs()[t] == b->inputs()[t];
      }
      for (std::size_t t = 0; same && t < a->outputs().size(); ++t) {
        same = a->outputs()[t] == b->outputs()[t];
      }
    }
#endif
    if (!same) {
      return stage + "its kernel (" + kernel->operation +
             ") has other tensors for these frames than for the first camera's, and one operator "
             "runs the frames of every camera of the merge";
    }
  }
  return {};
}

std::vector<std::uint32_t> add_dataflow_model_ops(df::Net& net, const DataflowModelRoute& route,
                                                  const std::shared_ptr<void>& loaded_route,
                                                  const df::PortSpec& input, df::PortSpec& output,
                                                  bool joined, bool media,
                                                  std::span<const DataflowLayoutRoute> layouts,
                                                  const std::string& suffix,
                                                  const DataflowRouteBranches* branches) {
  const auto loaded = std::static_pointer_cast<LoadedRoute>(loaded_route);
  std::vector<std::uint32_t> operators;
  // What the previous operator's output port carries, which the next one's input port must be.
  df::PortSpec carried = input;
  for (std::size_t i = 0; i < route.stages.size(); ++i) {
    const DataflowModelStage& stage = route.stages[i];
    const bool last = i + 1U == route.stages.size();
    (void)last; // read with the kernel operator only
    if (std::holds_alternative<DataflowModelStage::Mla>(stage.kind)) {
      const std::shared_ptr<df::soc::MlaModel>& model = loaded->models[i];
      const DataflowModelStage::Mla& planned = std::get<DataflowModelStage::Mla>(stage.kind);
      df::soc::MlaOp::Options options;
      options.depth = planned.depth;
      options.inputs = {carried};
      // A model of several inputs: each one a range of the one buffer the stage in front wrote.
      if (!planned.inputs.empty()) {
        options.pack_inputs.bytes = stage.input_bytes;
        for (const DataflowModelStage::Range& range : planned.inputs) {
          options.pack_inputs.offsets.push_back(range.offset);
        }
      }
      // The output port: at the route's end, or in front of a kernel whose tensors are views of
      // this buffer (BoxDecode's heads; one tensor shorter than the buffer, which ends in the
      // MLA's padding), the MLA's output buffer as it is (bytes; a pulled tensor is a view of it,
      // DataflowPulledTensor). In front of a kernel whose one input is the whole buffer, that
      // kernel's tensor (the MLA's bytes, typed as the kernel reads them). A model of several
      // output buffers: one port of bytes that holds them all, each written at its place
      // (Options::pack_outputs). Either way in the MLA's memory (Dms0) for an A65 kernel, which
      // reads it through the CPU's address, and in Ev74 memory for a kernel on the EV74, which
      // reaches linux,cma only and reads it by descriptor.
      carried = model->outputs().front();
      if (!planned.output_buffers.empty()) {
        options.pack_outputs.bytes = stage.output_bytes;
        for (const DataflowModelStage::Mla::Buffer& buffer : planned.output_buffers) {
          options.pack_outputs.offsets.push_back(buffer.offset);
        }
        carried = byte_port(stage.output_bytes, df::MemoryKind::Dms0);
      }
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
      if (!last) {
        const auto& next = std::get<DataflowModelStage::Kernel>(route.stages[i + 1U].kind);
        if (next.packed_inputs.empty()) {
          carried = loaded->kernels[i + 1U]->inputs().front();
        }
        carried.memory = next.ev74 ? df::MemoryKind::Ev74 : df::MemoryKind::Dms0;
      }
#endif
      if (last && route.dsp_output) {
        carried.memory = df::MemoryKind::Ev74;
      }
      carried.media = media;
      options.outputs = {carried};
      operators.push_back(net.add<df::soc::MlaOp>("mla" + suffix, model, std::move(options)).index);
      continue;
    }
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_KERNELS)
    if (const auto* wire = std::get_if<DataflowModelStage::Wire>(&stage.kind)) {
      df::PortSpec produced = byte_port(
          stage.output_bytes, route.dsp_output ? df::MemoryKind::Ev74 : df::MemoryKind::Dms0);
      produced.media = media;
      operators.push_back(
          net.add<BoxDecodeWireOp>(stage.key + suffix, carried, produced, *wire).index);
      carried = produced;
      continue;
    }
    const DataflowModelStage::Kernel& request = std::get<DataflowModelStage::Kernel>(stage.kind);
    const std::shared_ptr<df::soc::Kernel>& kernel = loaded->kernels[i];
    // Where the ports' bytes live. A kernel on the EV74 has its ports in Ev74 memory by itself
    // (Options{}): it reads and writes by descriptor, and the Plan settles the Feed's or the
    // MLA's port in front of it and the MLA's or the Fetch's behind it to that memory. An A65
    // kernel reads its input through the CPU's address, in whatever memory the previous operator
    // (or the Feed) publishes, and writes its output into device memory (Dms0): the MLA takes it
    // by descriptor, and at the route's end Core's pull hands a DMA-BUF out, as GStreamer's
    // appsink does; the write epoch of that output is the runtime's (a job-written port). BoxDecode
    // writes its outputs into one host buffer, which the wire operator behind it reads on the
    // Worker. A kernel whose one output is the front of the MLA's longer input buffer writes into
    // a port of that buffer's bytes, in the memory it would write its own tensor in.
    df::soc::KernelOp::Options options;
    options.media = media;
    df::PortSpec produced = kernel->outputs().front();
    if (!request.packed_outputs.empty()) {
      produced = byte_port(stage.output_bytes, produced.memory);
    }
    produced.media = media;
    // The pre stage of a model of several inputs with a Feed per input (dataflow_joined_inputs):
    // its input side is not packed, each kernel reads its own port's buffer.
    const bool joins = (joined || branches) && i == 0U && !route.inputs.empty();
    if (!request.ev74) {
      const bool host_out =
          !last && std::holds_alternative<DataflowModelStage::Wire>(route.stages[i + 1U].kind);
      options.inputs.assign(joins ? route.inputs.size() : 1U, carried.memory);
      const auto* const next =
          last ? nullptr : std::get_if<DataflowModelStage::Kernel>(&route.stages[i + 1U].kind);
      const bool dsp = next ? next->ev74 : last && route.dsp_output;
      options.outputs = {host_out ? df::MemoryKind::Host
                         : dsp    ? df::MemoryKind::Ev74
                                  : df::MemoryKind::Dms0};
      produced.memory = options.outputs.front();
    }
    if (joins && branches) {
      options.paired = true;
      options.reused = branches->reused;
      options.joined.ports = branches->ports;
      for (const DataflowModelStage::View& view : request.packed_inputs) {
        const auto port = std::ranges::find(branches->items, view.item) - branches->items.begin();
        options.joined.views.push_back(
            {.port = static_cast<std::uint32_t>(port),
             .offset = view.offset - route.inputs[view.item].offset + branches->offsets[port]});
      }
      if (!request.ev74) { // each as its producer gives it
        options.inputs.clear();
        for (const df::PortSpec& port : branches->ports) {
          options.inputs.push_back(port.memory);
        }
      }
    }
    // A packed side: one port of the side's bytes, each kernel tensor a view of it at its offset
    // (the planes of an NV12 frame in the Feed's buffer; the heads in the MLA's buffer, read
    // through the CPU's address behind the port's invalidate; BoxDecode's outputs).
    if (!request.packed_inputs.empty() && !joins) {
      options.pack_inputs.bytes = stage.input_bytes;
      for (const DataflowModelStage::View& view : request.packed_inputs) {
        options.pack_inputs.offsets.push_back(view.offset);
      }
    }
    if (!request.packed_outputs.empty()) {
      options.pack_outputs.bytes = stage.output_bytes;
      for (const DataflowModelStage::View& view : request.packed_outputs) {
        options.pack_outputs.offsets.push_back(view.offset);
      }
    }
    // Frames of a changing size: the operator keeps a kernel per frame geometry and runs each
    // message with its own, the frames' table's (DataflowFrames).
    const std::shared_ptr<DataflowFrames>& frames = route.frames;
    using Variants = DataflowModelStage::Kernel::Variants;
    if (request.variants == Variants::ImageByExtent) {
      // RGB or BGR frames on the Feed's bounded tensor: the message's extent is the frame's size.
      options.variants.input = std::get<df::TensorSpec>(carried.payload);
      options.variants.make = [frames](std::uint64_t, const df::Extent& extent) {
        return frame_kernel(
            *frames, DataflowFrames::frame_word(extent.dims[kWidthAxis], extent.dims[kHeightAxis]),
            false);
      };
    } else if (i == 0U && layouts.size() > 1U) {
      // A merge of unlike cameras: a frame's kernel and its planes' offsets are its camera's
      // layout's, found by the frame's stream; the port is the merge's bounded bytes.
      std::vector<std::shared_ptr<df::soc::Kernel>> kernels;
      std::vector<std::vector<std::size_t>> offsets;
      for (std::uint32_t key = 0; key < layouts.size(); ++key) {
        const DataflowModelStage& own = layouts[key].route->stages.front();
        kernels.push_back(
            make_kernel(own, "Graph::build", pipeline_internal::DataflowErrorSite::Build));
        offsets.emplace_back();
        for (const DataflowModelStage::View& view :
             std::get<DataflowModelStage::Kernel>(own.kind).packed_inputs) {
          offsets.back().push_back(view.offset);
        }
        for (const std::uint32_t stream : layouts[key].streams) {
          options.variants.streams.push_back({stream, key});
        }
      }
      options.variants.input = std::get<df::TensorSpec>(carried.payload);
      options.pack_inputs.bytes =
          static_cast<std::size_t>(options.variants.input->shape.dims[0].max);
      options.variants.make = [kernels](std::uint64_t key, const df::Extent&)
          -> df::Result<std::shared_ptr<df::soc::Kernel>> { return kernels[key]; };
      options.variants.input_offsets = [offsets](std::uint64_t key, const df::Extent&) {
        return offsets[key];
      };
    } else if (i > 0U && layouts.size() > 1U && !last &&
               std::holds_alternative<DataflowModelStage::Wire>(route.stages[i + 1U].kind)) {
      // A merge of unlike cameras: the BoxDecode kernel of a frame's camera's layout (that
      // layout's route's, made at its plan with the layout's image size and geometry), found by
      // the frame's stream; the heads' port and offsets are the operator's.
      std::vector<std::shared_ptr<df::soc::Kernel>> kernels;
      for (std::uint32_t key = 0; key < layouts.size(); ++key) {
        kernels.push_back(make_kernel(layouts[key].route->stages[i], "Graph::build",
                                      pipeline_internal::DataflowErrorSite::Build));
        for (const std::uint32_t stream : layouts[key].streams) {
          options.variants.streams.push_back({stream, key});
        }
      }
      options.variants.make = [kernels](std::uint64_t key, const df::Extent&)
          -> df::Result<std::shared_ptr<df::soc::Kernel>> { return kernels[key]; };
    } else if (request.variants == Variants::DecodeByWord && route.pushed_decode) {
      options.variants.keyed = true; // the key is the stamp's user word (DataflowDecodeGeometry.h)
      options.variants.make = [decode = route.pushed_decode](std::uint64_t word, const df::Extent&)
          -> df::Result<std::shared_ptr<df::soc::Kernel>> {
        if (auto kernel = decode->geometries->kernel(decode->index, word)) {
          return std::static_pointer_cast<df::soc::Kernel>(std::move(kernel));
        }
        return no_frame_kernel();
      };
    } else if (request.variants != Variants::None) {
      const bool decode = request.variants == Variants::DecodeByWord;
      options.variants.keyed = true; // the key is the stamp's user word (dataflow_frame_word)
      options.variants.make = [frames, decode](std::uint64_t word, const df::Extent&) {
        return frame_kernel(*frames, word, decode);
      };
    }
    carried = produced;
    // A stage of several invocations: one operator runs each one's kernel per message, in order.
    operators.push_back(
        loaded->invocations[i].empty()
            ? net.add<df::soc::KernelOp>(stage.key + suffix, kernel, std::move(options)).index
            : net.add<df::soc::KernelOp>(stage.key + suffix, loaded->invocations[i],
                                         std::move(options))
                  .index);
#endif
  }
  output = carried;
  return operators;
}

#else

std::string dataflow_layout_route_fact(const DataflowModelRoute&, const DataflowModelRoute&) {
  return {};
}

std::shared_ptr<void> load_dataflow_model_route(const DataflowModelRoute&, const char* where) {
  pipeline_internal::error_util::throw_session_error(
      error_codes::kPipelineShape,
      std::string(where) + ": this build of libsima_neat has no MLA operator (dataflow::soc)");
}

std::vector<DataflowJoinedInput>
dataflow_joined_inputs(const DataflowModelRoute&, const std::shared_ptr<void>&, df::MemoryKind) {
  return {};
}

std::vector<std::uint32_t> add_dataflow_model_ops(df::Net&, const DataflowModelRoute&,
                                                  const std::shared_ptr<void>&, const df::PortSpec&,
                                                  df::PortSpec&, bool, bool,
                                                  std::span<const DataflowLayoutRoute>,
                                                  const std::string&,
                                                  const DataflowRouteBranches*) {
  pipeline_internal::error_util::throw_session_error(
      error_codes::kPipelineShape,
      "Graph::build: this build of libsima_neat has no MLA operator (dataflow::soc)");
}

#endif // SIMANEAT_WITH_DATAFLOW_SOC

void add_node_times(const df::Session& session, std::span<const DataflowTimedOp> ops,
                    std::vector<DataflowNodeTime>& out) {
  if (ops.empty()) {
    return;
  }
  const df::SessionReport report = session.report(); // its operators are in the order of their work
  for (const df::OperatorReport& at : report.operators) {
    for (const DataflowTimedOp& timed : ops) {
      if (timed.op == at.op) {
        const df::WorkTime& work = at.work_time;
        out.push_back({.vertex = timed.vertex,
                       .work = timed.work,
                       .samples = work.count,
                       .total_ns = static_cast<std::uint64_t>(work.total_ns),
                       .min_ns = static_cast<std::uint64_t>(work.min_ns),
                       .max_ns = static_cast<std::uint64_t>(work.max_ns)});
      }
    }
  }
}

DataflowRoutePart
add_dataflow_route(df::Net& net, const DataflowModelRoute& route,
                   std::span<const std::size_t> nodes, const std::shared_ptr<void>& loaded,
                   const DataflowHead& head, std::span<const DataflowRouteOutput> outputs,
                   const char* where, pipeline_internal::DataflowErrorSite site, bool joined,
                   bool media, std::span<const DataflowLayoutRoute> layouts,
                   const std::string& suffix, const DataflowRouteBranches* branches) {
  const auto connect = [&](df::OutputRef from, df::InputRef to, const df::LinkPolicy& link) {
    if (const df::Status status = net.connect(from, to, link)) {
      pipeline_internal::throw_dataflow_error(*status, where, {}, site);
    }
  };
  DataflowRoutePart part;
  df::PortSpec produced;
  const std::vector<std::uint32_t> ops = add_dataflow_model_ops(
      net, route, loaded, head.spec, produced, joined, media, layouts, suffix, branches);
  const auto op = [&ops](std::size_t i) { return df::OperatorRef<df::Operator>{ops[i]}; };
  const df::OutputRef results = op(ops.size() - 1U).out();
  // The Outputs' links are connected first, so that the Session's report lists them first, as for
  // an Input that feeds its Output directly.
  for (const DataflowRouteOutput& output : outputs) {
    const df::OperatorRef<df::Fetch> fetch =
        net.add<df::Fetch>(output.name, produced, df::Fetch::Options{.retained = 1});
    part.fetches.push_back(fetch.index);
    df::LinkPolicy link = kDataflowRouteLink;
    link.depth = output.depth;
    link.overflow = output.drop ? df::Overflow::DropOldest : link.overflow;
    connect(results, fetch.in(), link);
  }
  for (std::size_t i = ops.size() - 1U; i > 0U; --i) {
    df::LinkPolicy link = kDataflowRouteLink;
    link.depth = std::max(link.depth, route.stages[i].queue);
    connect(op(i - 1U).out(), op(i).in(), link);
  }
  connect(head.from, op(0).in(), head.link);
  part.first = ops.front();
  for (std::size_t i = 0; i < ops.size(); ++i) {
    if (const DataflowModelStage& stage = route.stages[i]; stage.node < nodes.size()) {
      part.timed.push_back({ops[i], nodes[stage.node], stage.work});
    }
  }
  part.results = {results, std::move(produced), kDataflowRouteLink};
  return part;
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW
