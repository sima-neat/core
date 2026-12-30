#include "pipeline/internal/sima/CanonicalKernelLowering.h"
#include "pipeline/internal/sima/CanonicalStageIdentity.h"
#include "pipeline/internal/sima/TensorSemanticsUtil.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace simaai::neat::pipeline_internal::sima::kernel_lowering {
using namespace ::simaai::scheduler::client;
namespace kernels = ::simaai::scheduler::client;
using ::simaai::scheduler::client::check_kernel;
using ::simaai::scheduler::client::inspect_kernel;
namespace {
Error invalid(const char* field, const char* message) {
  return {ErrorCode::InvalidRequest, field, message};
}
struct Family {
  std::string_view canonical;
  enum Scalar { None, Quant, Dequant, Tess } scalar;
};
constexpr std::array families{Family{"cast", Family::None},
                              Family{"quant", Family::Quant},
                              Family{"dequant", Family::Dequant},
                              Family{"casttess", Family::None},
                              Family{"detesscast", Family::None},
                              Family{"quanttess", Family::Quant},
                              Family{"detessdequant", Family::Dequant},
                              Family{"tess", Family::Tess},
                              Family{"detess", Family::None}};

Result<DType> dtype(std::string_view meaning, std::uint32_t wire) {
  if (const auto scalar = scalar_from_model_descriptor(meaning, wire))
    return *scalar;
  return Error{ErrorCode::InvalidRequest, "dtype",
               "missing, ambiguous or contradictory scalar type: name='" + std::string(meaning) +
                   "', wire=" + std::to_string(wire)};
}

Result<TensorSpec> tensor(const sima_ev_tensor_desc& desc, DType scalar,
                          bool blocked_bf16 = false) {
  if (desc.shape.rank == 0 || desc.shape.rank > std::size(desc.shape.sizes))
    return invalid("shape.rank", "legacy tensor rank must be in [1,6]");
  TensorSpec result{std::vector<std::int64_t>(desc.shape.rank), scalar};
  // Packed wire fields may be unaligned. Copy values rather than binding spans
  // or references into their storage.
  for (std::size_t i = 0; i < desc.shape.rank; ++i)
    result.shape[i] = desc.shape.sizes[i];
  if (desc.layout_kind == SIMA_EV_LAYOUT_STRIDED) {
    kernels::Strided strides;
    std::int64_t dense =
        (result.dtype == DType::Int8 || result.dtype == DType::UInt8)
            ? 1
            : (result.dtype == DType::Float32 || result.dtype == DType::Int32 ? 4 : 2);
    bool contiguous = true;
    for (std::size_t i = desc.shape.rank; i-- > 0;) {
      strides.strides_bytes[i] = desc.layout.strided.strides_bytes[i];
      if (result.shape[i] <= 0 || (result.shape[i] > 1 && strides.strides_bytes[i] != dense))
        contiguous = false;
      if (result.shape[i] > 0 &&
          dense <= std::numeric_limits<std::int64_t>::max() / result.shape[i])
        dense *= result.shape[i];
      else
        contiguous = false;
    }
    result.layout = contiguous ? Layout{kernels::Contiguous{}} : Layout{strides};
    return result;
  }
  if (desc.layout_kind != SIMA_EV_LAYOUT_TILED)
    return invalid("layout", "opaque legacy storage has no canonical tensor mapping");
  if (desc.layout.tiled.tile_align_bytes != kernels::MlaTiled::tile_alignment_bytes)
    return invalid("tile_align_bytes", "native MLA tiles require 16-byte alignment");
  constexpr auto compact = SIMA_EV_TILED_FLAG_COMPACT_CHANNELS;
  constexpr auto padded = SIMA_EV_TILED_FLAG_PADDED_HWC_C16;
  constexpr auto blocked = SIMA_EV_TILED_FLAG_CBLOCK16;
  const auto authored_flags = desc.layout.tiled.flags;
  const auto flags = blocked_bf16 ? static_cast<std::uint32_t>(blocked) : authored_flags;
  if (blocked_bf16 && (authored_flags & ~(compact | padded | blocked)))
    return invalid("layout.flags", "unknown authored blocked BF16 encoding");
  if ((flags & ~(compact | padded | blocked)) != 0 ||
      (flags != 0 && flags != compact && flags != padded && flags != blocked))
    return invalid("layout.flags", "unsupported or conflicting legacy tiled encoding");
  // NONE is operation-dependent in the legacy ABI (DetessDequant uses
  // CBlock16), not an alias for pixel-major PadTo16. Fail closed until a
  // family-specific conversion/materialization is explicitly implemented.
  if (flags == SIMA_EV_TILED_FLAG_NONE)
    return invalid("layout.flags", "untagged legacy tiled encoding requires explicit migration");
  kernels::MlaTiled tiled;
  tiled.channels =
      flags & compact ? kernels::MlaTiled::Channels::Compact : kernels::MlaTiled::Channels::PadTo16;
  for (std::size_t i = 0; i < desc.shape.rank; ++i) {
    const auto semantic = desc.shape.axis_semantics[i];
    int component = -1;
    switch (semantic) {
    case SIMA_EV_AXIS_D:
      component = 0;
      break;
    case SIMA_EV_AXIS_H:
      component = 1;
      break;
    case SIMA_EV_AXIS_W:
      component = 2;
      break;
    case SIMA_EV_AXIS_C:
      component = 3;
      break;
    case SIMA_EV_AXIS_N:
    case SIMA_EV_AXIS_UNKNOWN:
      if (desc.layout.tiled.tile_sizes[i] != 1)
        return invalid("layout.tile", "outer-dimension tiling requires explicit migration");
      break;
    default:
      return invalid("shape.axis", "unknown legacy axis semantic");
    }
    if (component >= 0) {
      if (tiled.axes[component] != -1)
        return invalid("shape.axis", "duplicate tiled axis semantic");
      tiled.axes[component] = static_cast<std::int8_t>(i);
      tiled.tile_shape[component] = desc.layout.tiled.tile_sizes[i];
    }
  }
  if (tiled.axes[3] < 0)
    return invalid("shape.axis", "tiled channel axis must be explicit");
  if (flags == blocked) {
    // Compiler CBlock16 is a distinct physical reader, not a padded-HWC alias.
    // Preserve the declared shape; the native blocked contract uses trailing HWC.
    const auto rank = static_cast<int>(desc.shape.rank);
    if (rank < 3 || tiled.axes[1] != rank - 3 || tiled.axes[2] != rank - 2 ||
        tiled.axes[3] != rank - 1 ||
        (tiled.axes[0] >= 0 && (result.shape[tiled.axes[0]] != 1 || tiled.tile_shape[0] != 1)))
      return invalid("layout.axes",
                     "blocked transport requires trailing HWC and untiled outer axes");
    const auto extent = [&](int component) {
      const auto axis = tiled.axes[component];
      return axis < 0 ? std::int64_t(1) : std::min(result.shape[axis], tiled.tile_shape[component]);
    };
    // Retain the established fast route only where byte identity is proved.
    // BF16 block-local byte planes are never covered by this INT8 proof.
    const bool identical = result.dtype == DType::Int8 && extent(1) > 0 && extent(2) > 0 &&
                           extent(3) > 0 && (extent(3) <= 16 || (extent(1) == 1 && extent(2) == 1));
    result.layout = identical
                        ? Layout{tiled}
                        : Layout{kernels::MlaCBlocked{
                              {tiled.tile_shape[1], tiled.tile_shape[2], tiled.tile_shape[3]}}};
    return result;
  }
  result.layout = tiled;
  return result;
}

} // namespace

Result<TensorSpec> tensor_spec_from_model_descriptor(const sima_ev_tensor_desc& descriptor,
                                                     std::string_view meaning) {
  auto scalar = dtype(meaning, descriptor.dtype);
  if (const auto* error = std::get_if<Error>(&scalar))
    return *error;
  return tensor(descriptor, std::get<DType>(scalar));
}

Result<TensorSpec> tensor_spec_from_model_descriptor(const AuthoredTensorDescriptor& authored) {
  return tensor(authored.descriptor(), authored.scalar());
}

Result<std::shared_ptr<KernelStageRecipe>> check_transform_stage(const StageStaticSpec& stage) {
  const auto& cfg = stage.processcvu;
  const auto family = std::find_if(families.begin(), families.end(), [&](const Family& f) {
    return f.canonical == canonical_transform_operation(cfg.graph_name);
  });
  if (family == families.end())
    return invalid("graph", "unknown canonical transform operation");
  const auto count = cfg.input_tensors.size();
  if (!count || count > std::size_t(std::numeric_limits<std::int32_t>::max()) ||
      cfg.output_tensors.size() != count || cfg.batch_size <= 0 ||
      cfg.num_in_tensor != static_cast<std::int32_t>(count))
    return invalid("tensors", "inconsistent transform arity or batch count");
  if (count > std::numeric_limits<std::size_t>::max() / std::size_t(cfg.batch_size))
    return invalid("batch_size", "transform member count overflow");
  const auto target = cfg.resolved_exec_backend == "A65" ? Hardware::A65 : Hardware::EV74;
  if (cfg.resolved_exec_backend != "A65" && cfg.resolved_exec_backend != "EV74" &&
      cfg.resolved_exec_backend != "EVXX")
    return invalid("target", "Core must resolve the backend before preparation");
  const auto exact = [count](const auto& array) { return array.empty() || array.size() == count; };
  if (!exact(cfg.q_scale_list) || !exact(cfg.dq_scale_list) || !exact(cfg.q_zp_list) ||
      !exact(cfg.dq_zp_list))
    return invalid("parameters", "per-member arrays must be empty or match tensor count");
  const auto same_float_values = [](const auto& left, const auto& right) {
    return left.size() == right.size() &&
           std::equal(left.begin(), left.end(), right.begin(), [](double a, double b) {
             return static_cast<float>(a) == static_cast<float>(b);
           });
  };
  if (family->scalar == Family::Dequant &&
      ((!cfg.q_scale_list.empty() && !cfg.dq_scale_list.empty() &&
        !same_float_values(cfg.q_scale_list, cfg.dq_scale_list)) ||
       (!cfg.q_zp_list.empty() && !cfg.dq_zp_list.empty() && cfg.q_zp_list != cfg.dq_zp_list)))
    return invalid("quantization", "contradictory quant/dequant arrays");
  if (family->canonical == "detesscast" &&
      (stage.logical_inputs.size() != count ||
       std::any_of(
           stage.logical_inputs.begin(), stage.logical_inputs.end(), [](const auto& logical) {
             return logical.materialization_kind != TensorMaterializationKind::Direct &&
                    logical.materialization_kind != TensorMaterializationKind::OffsetView &&
                    logical.materialization_kind != TensorMaterializationKind::Bf16LaneSplitRepack;
           })))
    return invalid("materialization", "DetessCast requires exact input materialization policy");
  struct Transform {
    TensorSpec input, output;
    std::vector<Parameter> parameters;
    std::size_t slices = 1, input_stride = 0, output_stride = 0;
  };
  std::vector<Transform> transforms;
  transforms.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& legacy_input = cfg.input_tensors[i].descriptor();
    const auto& legacy_output = cfg.output_tensors[i].descriptor();
    if (legacy_input.shape.rank != legacy_output.shape.rank ||
        legacy_input.shape.rank > std::size(legacy_input.shape.sizes))
      return invalid("shape", "transform input/output ranks differ");
    for (std::size_t axis = 0; axis < legacy_input.shape.rank; ++axis)
      if (legacy_input.shape.sizes[axis] != legacy_output.shape.sizes[axis] ||
          legacy_input.shape.axis_semantics[axis] != legacy_output.shape.axis_semantics[axis])
        return invalid("shape", "transform input/output logical axes differ");
    const auto operation = family->canonical;
    const bool complete_hwc = (operation == "detessdequant" || operation == "detesscast") &&
                              tensorsemantics::is_short_cblock16_frame(legacy_input) &&
                              legacy_output.layout_kind == SIMA_EV_LAYOUT_STRIDED;
    const auto lower_port = [complete_hwc](const AuthoredTensorDescriptor& port,
                                           bool blocked_bf16 = false) {
      const auto& src = port.descriptor();
      if (!complete_hwc)
        return tensor(src, port.scalar(), blocked_bf16);
      // The blocked reader requires HWC. Missing spatial axes address one element.
      auto desc = src;
      constexpr std::array axes{SIMA_EV_AXIS_H, SIMA_EV_AXIS_W, SIMA_EV_AXIS_C};
      desc.shape.rank = 3U;
      for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        desc.shape.axis_semantics[axis] = axes[axis];
        desc.shape.sizes[axis] = sima_ev_axis_size(&src.shape, axes[axis], 1);
        if (src.layout_kind == SIMA_EV_LAYOUT_TILED)
          desc.layout.tiled.tile_sizes[axis] = sima_ev_tensor_tile_axis_size(&src, axes[axis], 1);
        else
          desc.layout.strided.strides_bytes[axis] =
              sima_ev_tensor_axis_stride_bytes(&src, axes[axis], 0);
      }
      return tensor(desc, port.scalar(), blocked_bf16);
    };
    auto in = lower_port(cfg.input_tensors[i],
                         operation == "detesscast" && (cfg.opt_flags & (1U << 6)) != 0);
    auto out = lower_port(cfg.output_tensors[i]);
    const auto at_port = [&](Error error, const char* port) {
      error.field = std::string(port) + "[" + std::to_string(i) + "]." + error.field;
      error.message = cfg.graph_name + ": " + error.message;
      return error;
    };
    if (auto* error = std::get_if<Error>(&in))
      return at_port(*error, "inputs");
    if (auto* error = std::get_if<Error>(&out))
      return at_port(*error, "outputs");
    Transform transform{
        std::get<TensorSpec>(std::move(in)), std::get<TensorSpec>(std::move(out)), {}};
    if (i < stage.logical_inputs.size() && stage.logical_inputs[i].materialization_kind ==
                                               TensorMaterializationKind::Bf16LaneSplitRepack)
      return invalid("materialization", "lane-split repack must be explicitly "
                                        "materialized before native execution");
    if (family->scalar == Family::Quant || family->scalar == Family::Dequant) {
      const bool dequant = family->scalar == Family::Dequant;
      const auto& scales =
          dequant && !cfg.dq_scale_list.empty() ? cfg.dq_scale_list : cfg.q_scale_list;
      const auto& zeros = dequant && !cfg.dq_zp_list.empty() ? cfg.dq_zp_list : cfg.q_zp_list;
      if ((scales.empty() && !cfg.has_q_scale) || (zeros.empty() && !cfg.has_q_zp))
        return invalid("quantization", "each transform member requires scale and zero point");
      const float authored = scales.empty() ? cfg.q_scale : scales[i];
      if (!(authored > 0) || !std::isfinite(authored))
        return invalid("scale", "legacy public scale must be finite and positive");
      // Old prepared fields retain the public multiplier; the old descriptor
      // builder applied this reciprocal exactly once for both dequant families.
      const float scalar = dequant ? 1.0f / authored : authored;
      const std::int32_t zero_point = zeros.empty() ? cfg.q_zp : zeros[i];
      if (dequant) {
        transform.parameters = {{"scale", scalar}, {"zero_point", zero_point}};
      } else {
        constexpr std::array<std::string_view, 4> modes{"toward_zero", "nearest_even",
                                                        "toward_positive", "toward_negative"};
        const int round = cfg.round_off;
        if (round < 0 || round >= static_cast<int>(modes.size()))
          return invalid("round_off", "unsupported legacy rounding mode");
        transform.parameters = {
            {"multiplier", scalar}, {"zero_point", zero_point}, {"rounding", modes[round]}};
      }
    }
    // An Unpack view can interleave batch samples with other heads. Native
    // tiled readers own contiguous outer volumes; bind each sample directly
    // rather than repacking that strided view into another allocation.
    if (legacy_input.layout_kind == SIMA_EV_LAYOUT_TILED && legacy_input.shape.rank == 4U &&
        legacy_input.shape.axis_semantics[0] == SIMA_EV_AXIS_N &&
        legacy_input.shape.sizes[0] > 1U && i < stage.logical_inputs.size() &&
        !stage.logical_inputs[i].stride_bytes.empty()) {
      const auto slices = std::size_t(legacy_input.shape.sizes[0]);
      const auto stride = stage.logical_inputs[i].stride_bytes.front();
      if (stride > 0 && std::uint64_t(stride) > legacy_input.storage.nbytes / slices) {
        transform.slices = slices;
        transform.input_stride = std::size_t(stride);
        if (const auto* dense = std::get_if<kernels::Strided>(&transform.output.layout)) {
          if (dense->strides_bytes.front() <= 0)
            return invalid("outputs.layout", "batched output requires a positive sample stride");
          transform.output_stride = std::size_t(dense->strides_bytes.front());
        }
        transform.input.shape[0] = transform.output.shape[0] = 1;
      }
    }
    if (const auto* tile = std::get_if<kernels::MlaTiled>(&transform.output.layout);
        tile && family->scalar == Family::Tess && transform.output.dtype == DType::Int8 &&
        tile->channels == kernels::MlaTiled::Channels::PadTo16)
      return invalid("channel_padding", "legacy Tess has no explicit native INT8 padding value");
    transforms.push_back(std::move(transform));
  }
  auto recipe = std::make_shared<KernelStageRecipe>();
  recipe->target = target;
  auto& members = recipe->members;
  members.reserve(count * std::size_t(cfg.batch_size));
  for (std::size_t i = 0; i < count; ++i) {
    // Core emits the named canonical request directly. Numerical validation and
    // operation resolution remain in the operation-owned Kernels provider.
    const auto& transform = transforms[i];
    const std::span<const TensorSpec> in{&transform.input, 1}, out{&transform.output, 1};
    auto compiled = check_kernel({family->canonical, target, in, out, transform.parameters});
    if (const auto* error = std::get_if<Error>(&compiled))
      return *error;
    auto executable = std::get<KernelExecutable>(std::move(compiled));
    auto inspected = inspect_kernel(executable);
    if (const auto* error = std::get_if<Error>(&inspected))
      return *error;
    const auto& contract = std::get<KernelInspection>(inspected);
    const auto in_bytes = contract.input_requirements()[0].storage_bytes;
    const auto out_bytes = contract.output_requirements()[0].storage_bytes;
    const auto input_stride = transform.input_stride ? transform.input_stride : in_bytes;
    const auto output_stride = transform.output_stride ? transform.output_stride : out_bytes;
    const auto slices = transform.slices;
    const auto batches = std::size_t(cfg.batch_size);
    const auto maximum = std::numeric_limits<std::size_t>::max();
    if ((input_stride && (slices - 1U) > (maximum - in_bytes) / input_stride) ||
        (output_stride && (slices - 1U) > (maximum - out_bytes) / output_stride))
      return invalid("storage", "strided batch span overflow");
    const auto input_span = (slices - 1U) * input_stride + in_bytes;
    const auto output_span = (slices - 1U) * output_stride + out_bytes;
    if (input_span > maximum / batches || output_span > maximum / batches)
      return invalid("storage", "batched transform span overflow");
    const auto matches = [](std::uint64_t declared, std::size_t span) {
      return declared == 0 || declared == span;
    };
    if (!matches(cfg.input_tensors[i].descriptor().storage.nbytes, input_span) ||
        !matches(cfg.output_tensors[i].descriptor().storage.nbytes, output_span))
      return invalid("storage", "declared span differs from checked batch storage");
    for (std::size_t batch = 0; batch < batches; ++batch) {
      for (std::size_t slice = 0; slice < slices; ++slice) {
        gs::TensorStageMember member;
        member.executable = executable;
        member.inputs.push_back(
            {i, batch * input_span + slice * input_stride, gs::TensorStagePortSource::Input});
        member.outputs.push_back(
            {i, batch * output_span + slice * output_stride, gs::TensorStagePortSource::Output});
        members.push_back(std::move(member));
      }
    }
  }
  return recipe;
}
} // namespace simaai::neat::pipeline_internal::sima::kernel_lowering
