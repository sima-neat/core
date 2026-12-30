#include "nodes/sima/Cast.h"

#include "gst/GstHelpers.h"
#include "pipeline/internal/SampleUtil.h"
#include "pipeline/internal/TensorBufferEnvelope.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/contract/CompiledNodeContractQuery.h"
#include "pipeline/internal/contract/ContractFacts.h"
#include "pipeline/internal/sima/StaticSpecBuilders.h"
#include "pipeline/internal/sima/TensorSemanticsUtil.h"
#include "pipeline/internal/sima/stagesemantics/ProcessCvuRuntimeConfigAdapterInternal.h"
#include "pipeline/internal/sima/stagesemantics/ProcessCvuStageSemantics.h"
#include "pipeline/internal/sima/stagesemantics/TransportStageSemantics.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>

namespace simaai::neat {
namespace {

std::string upper_copy_local(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return value;
}

std::string default_logical_stage_id_local(const Node& node, const std::string& element_name) {
  const std::string user_label = node.user_label();
  return user_label.empty() ? element_name : user_label;
}

std::string tensor_name_from_logical_output_local(
    const pipeline_internal::sima::LogicalTensorStaticSpec& logical, std::size_t index) {
  if (!logical.backend_name.empty()) {
    return logical.backend_name;
  }
  if (!logical.logical_name.empty()) {
    return logical.logical_name;
  }
  if (!logical.segment_name.empty()) {
    return logical.segment_name;
  }
  return "output_tensor_" + std::to_string(index);
}

std::string tensor_name_from_sample_local(const Tensor& tensor, std::size_t index) {
  if (!tensor.route.backend_name.empty()) {
    return tensor.route.backend_name;
  }
  if (!tensor.route.name.empty()) {
    return tensor.route.name;
  }
  if (!tensor.route.segment_name.empty()) {
    return tensor.route.segment_name;
  }
  return "output_tensor_" + std::to_string(index);
}

std::string normalize_runtime_dtype_local(std::string token) {
  token = upper_copy_local(std::move(token));
  if (token.find("BF16") != std::string::npos || token.find("BFLOAT16") != std::string::npos) {
    return "BF16";
  }
  if (token.find("FP32") != std::string::npos || token.find("FLOAT32") != std::string::npos) {
    return "FP32";
  }
  return token;
}

std::size_t runtime_dtype_bytes_local(const std::string& token) {
  const std::string up = normalize_runtime_dtype_local(token);
  if (up == "BF16") {
    return 2U;
  }
  if (up == "FP32") {
    return 4U;
  }
  return 0U;
}

std::string cast_output_dtype_local(CastDirection direction) {
  return (direction == CastDirection::Fp32ToBf16) ? std::string("BF16") : std::string("FP32");
}

bool scale_byte_count_local(std::int64_t in_value, std::size_t in_elem_bytes,
                            std::size_t out_elem_bytes, std::int64_t* out_value) {
  if (!out_value || in_elem_bytes == 0U || out_elem_bytes == 0U || in_value < 0) {
    return false;
  }
  if (in_value >
      std::numeric_limits<std::int64_t>::max() / static_cast<std::int64_t>(out_elem_bytes)) {
    return false;
  }
  const std::int64_t numerator = in_value * static_cast<std::int64_t>(out_elem_bytes);
  if (numerator % static_cast<std::int64_t>(in_elem_bytes) != 0) {
    return false;
  }
  *out_value = numerator / static_cast<std::int64_t>(in_elem_bytes);
  return true;
}

bool scale_size_bytes_local(std::uint64_t in_value, std::size_t in_elem_bytes,
                            std::size_t out_elem_bytes, std::uint64_t* out_value) {
  if (!out_value || in_elem_bytes == 0U || out_elem_bytes == 0U) {
    return false;
  }
  if (in_value > std::numeric_limits<std::uint64_t>::max() / out_elem_bytes) {
    return false;
  }
  const std::uint64_t numerator = in_value * static_cast<std::uint64_t>(out_elem_bytes);
  if (numerator % static_cast<std::uint64_t>(in_elem_bytes) != 0U) {
    return false;
  }
  *out_value = numerator / static_cast<std::uint64_t>(in_elem_bytes);
  return true;
}

bool transform_logical_output_for_cast(const pipeline_internal::sima::LogicalTensorStaticSpec& src,
                                       CastDirection direction,
                                       pipeline_internal::sima::LogicalTensorStaticSpec* out,
                                       std::string* err) {
  if (!out) {
    if (err) {
      *err = "cast contract transform requires output logical tensor";
    }
    return false;
  }
  *out = src;
  const std::size_t in_elem_bytes = runtime_dtype_bytes_local(src.dtype);
  const std::size_t out_elem_bytes = runtime_dtype_bytes_local(cast_output_dtype_local(direction));
  if (in_elem_bytes == 0U || out_elem_bytes == 0U) {
    if (err) {
      *err = "cast contract transform requires FP32/BF16 upstream dtype facts";
    }
    return false;
  }
  std::int64_t scaled_offset = 0;
  std::uint64_t scaled_size = 0U;
  if (!scale_byte_count_local(src.byte_offset, in_elem_bytes, out_elem_bytes, &scaled_offset) ||
      !scale_size_bytes_local(src.size_bytes, in_elem_bytes, out_elem_bytes, &scaled_size)) {
    if (err) {
      *err = "cast contract transform encountered non-aligned logical byte facts";
    }
    return false;
  }
  out->dtype = cast_output_dtype_local(direction);
  out->dtype_source = pipeline_internal::sima::DTypeSource::InternalContract;
  out->byte_offset = scaled_offset;
  out->size_bytes = scaled_size;
  for (auto& stride : out->stride_bytes) {
    if (stride == 0) {
      continue;
    }
    std::int64_t scaled_stride = 0;
    if (!scale_byte_count_local(stride, in_elem_bytes, out_elem_bytes, &scaled_stride)) {
      if (err) {
        *err = "cast contract transform encountered non-aligned stride bytes";
      }
      return false;
    }
    stride = scaled_stride;
  }
  out->quant.reset();
  return true;
}

std::uint64_t logical_tensor_physical_span_bytes_local(
    const pipeline_internal::sima::LogicalTensorStaticSpec& tensor) {
  const std::size_t elem_bytes = runtime_dtype_bytes_local(tensor.dtype);
  if (tensor.shape.empty() || tensor.stride_bytes.empty() ||
      tensor.shape.size() != tensor.stride_bytes.size() || elem_bytes == 0U) {
    return tensor.size_bytes;
  }
  std::uint64_t max_offset = 0U;
  for (std::size_t i = 0; i < tensor.shape.size(); ++i) {
    if (tensor.shape[i] <= 0 || tensor.stride_bytes[i] < 0) {
      return tensor.size_bytes;
    }
    if (tensor.shape[i] == 1) {
      continue;
    }
    const auto dim = static_cast<std::uint64_t>(tensor.shape[i] - 1);
    const auto stride = static_cast<std::uint64_t>(tensor.stride_bytes[i]);
    const std::uint64_t delta = dim * stride;
    if (dim > 0U && delta / dim != stride) {
      return tensor.size_bytes;
    }
    if (max_offset > (std::numeric_limits<std::uint64_t>::max() - delta)) {
      return tensor.size_bytes;
    }
    max_offset += delta;
  }
  if (max_offset > (std::numeric_limits<std::uint64_t>::max() - elem_bytes)) {
    return tensor.size_bytes;
  }
  return std::max<std::uint64_t>(tensor.size_bytes, max_offset + elem_bytes);
}

bool can_pack_cast_fanout_to_single_parent_local(const CompiledRuntimeContract& upstream,
                                                 std::string* segment_name_out) {
  if (upstream.logical_outputs.empty()) {
    return false;
  }
  const auto& first = upstream.logical_outputs.front();
  const int physical_index = first.physical_index;
  const std::string segment_name = first.segment_name;
  for (const auto& logical : upstream.logical_outputs) {
    if (logical.physical_index != physical_index) {
      return false;
    }
    if (!segment_name.empty() && !logical.segment_name.empty() &&
        logical.segment_name != segment_name) {
      return false;
    }
  }
  if (segment_name_out) {
    *segment_name_out = segment_name;
  }
  return true;
}

std::string runtime_dtype_token_from_tensor_local(TensorDType dtype) {
  switch (dtype) {
  case TensorDType::UInt8:
    return "UINT8";
  case TensorDType::Int8:
    return "INT8";
  case TensorDType::UInt16:
    return "UINT16";
  case TensorDType::Int16:
    return "INT16";
  case TensorDType::Int32:
    return "INT32";
  case TensorDType::BFloat16:
    return "BF16";
  case TensorDType::Float32:
    return "FP32";
  case TensorDType::Float64:
    return "FP64";
  }
  return {};
}

std::string runtime_layout_token_from_tensor_local(const Tensor& tensor) {
  if (!tensor.axis_semantics.empty()) {
    const auto is_exact = [&](std::initializer_list<TensorAxisSemantic> expected) {
      return tensor.axis_semantics.size() == expected.size() &&
             std::equal(tensor.axis_semantics.begin(), tensor.axis_semantics.end(),
                        expected.begin(), expected.end());
    };
    if (is_exact({TensorAxisSemantic::H, TensorAxisSemantic::W}) ||
        is_exact({TensorAxisSemantic::N, TensorAxisSemantic::H, TensorAxisSemantic::W})) {
      return "HW";
    }
    if (is_exact({TensorAxisSemantic::H, TensorAxisSemantic::W, TensorAxisSemantic::C}) ||
        is_exact({TensorAxisSemantic::N, TensorAxisSemantic::H, TensorAxisSemantic::W,
                  TensorAxisSemantic::C})) {
      return "HWC";
    }
    if (is_exact({TensorAxisSemantic::C, TensorAxisSemantic::H, TensorAxisSemantic::W}) ||
        is_exact({TensorAxisSemantic::N, TensorAxisSemantic::C, TensorAxisSemantic::H,
                  TensorAxisSemantic::W})) {
      return "CHW";
    }
  }
  switch (tensor.layout) {
  case TensorLayout::CHW:
    return "CHW";
  case TensorLayout::HW:
    return "HW";
  case TensorLayout::HWC:
    return "HWC";
  case TensorLayout::Unknown:
  default:
    return {};
  }
}

CompiledRuntimeContract
build_cast_runtime_contract_from_upstream_local(const CompiledRuntimeContract& upstream,
                                                CastDirection direction, std::string* err) {
  CompiledRuntimeContract runtime;
  runtime.plugin_kind = "cast";
  runtime.logical_inputs.reserve(upstream.logical_outputs.size());
  runtime.logical_outputs.reserve(upstream.logical_outputs.size());
  runtime.output_order = upstream.output_order;

  for (std::size_t i = 0; i < upstream.logical_outputs.size(); ++i) {
    const auto& logical = upstream.logical_outputs[i];
    pipeline_internal::sima::LogicalInputStaticSpec input_logical;
    input_logical.logical_index = logical.logical_index;
    input_logical.backend_input_index = logical.backend_output_index;
    input_logical.physical_index = logical.physical_index;
    input_logical.shape = logical.shape;
    input_logical.stride_bytes = logical.stride_bytes;
    input_logical.byte_offset = logical.byte_offset;
    input_logical.size_bytes = logical.size_bytes;
    input_logical.dtype = logical.dtype;
    input_logical.layout = logical.layout;
    input_logical.logical_name = logical.logical_name;
    input_logical.backend_name = logical.backend_name;
    input_logical.segment_name = logical.segment_name;
    input_logical.quant = logical.quant;
    runtime.logical_inputs.push_back(std::move(input_logical));

    pipeline_internal::sima::LogicalTensorStaticSpec transformed;
    if (!transform_logical_output_for_cast(logical, direction, &transformed, err)) {
      return {};
    }
    runtime.logical_outputs.push_back(std::move(transformed));
  }

  std::string packed_segment_name;
  const bool packed_single_parent =
      can_pack_cast_fanout_to_single_parent_local(upstream, &packed_segment_name);
  if (packed_single_parent) {
    const auto source_physical = !upstream.physical_outputs.empty()
                                     ? upstream.physical_outputs.front()
                                     : pipeline_internal::sima::PhysicalBufferStaticSpec{};
    std::uint64_t packed_input_size_bytes = 0U;
    std::uint64_t packed_output_size_bytes = 0U;
    for (auto& logical : runtime.logical_inputs) {
      logical.physical_index = 0;
      if (!packed_segment_name.empty()) {
        logical.segment_name = packed_segment_name;
      }
      packed_input_size_bytes = std::max<std::uint64_t>(
          packed_input_size_bytes,
          static_cast<std::uint64_t>(std::max<std::int64_t>(logical.byte_offset, 0)) +
              logical_tensor_physical_span_bytes_local(
                  pipeline_internal::sima::LogicalTensorStaticSpec{
                      .logical_index = logical.logical_index,
                      .backend_output_index = logical.backend_input_index,
                      .physical_index = logical.physical_index,
                      .byte_offset = logical.byte_offset,
                      .size_bytes = logical.size_bytes,
                      .shape = logical.shape,
                      .stride_bytes = logical.stride_bytes,
                      .dtype = logical.dtype,
                      .layout = logical.layout,
                      .logical_name = logical.logical_name,
                      .backend_name = logical.backend_name,
                      .segment_name = logical.segment_name,
                      .quant = logical.quant}));
    }
    for (auto& logical : runtime.logical_outputs) {
      logical.physical_index = 0;
      if (!packed_segment_name.empty()) {
        logical.segment_name = packed_segment_name;
      }
      packed_output_size_bytes = std::max<std::uint64_t>(
          packed_output_size_bytes,
          static_cast<std::uint64_t>(std::max<std::int64_t>(logical.byte_offset, 0)) +
              logical_tensor_physical_span_bytes_local(logical));
    }
    for (auto& route : runtime.output_order) {
      if (!packed_segment_name.empty()) {
        route.segment_name = packed_segment_name;
      }
    }
    runtime.physical_inputs = {
        pipeline_internal::sima::specbuilders::build_physical_buffer_static_spec(
            0, 0, packed_input_size_bytes, source_physical.device_kind,
            packed_segment_name.empty() ? source_physical.segment_name : packed_segment_name,
            source_physical.source_physical_index, source_physical.source_byte_offset)};
    runtime.physical_outputs = {
        pipeline_internal::sima::specbuilders::build_physical_buffer_static_spec(
            0, 0, packed_output_size_bytes, source_physical.device_kind,
            packed_segment_name.empty() ? source_physical.segment_name : packed_segment_name,
            source_physical.source_physical_index, source_physical.source_byte_offset)};
  } else {
    runtime.physical_inputs = upstream.physical_outputs;
    runtime.physical_outputs = upstream.physical_outputs;
  }
  for (auto& physical : runtime.physical_outputs) {
    const std::size_t in_elem_bytes = runtime_dtype_bytes_local(
        !upstream.logical_outputs.empty() ? upstream.logical_outputs.front().dtype : std::string());
    const std::size_t out_elem_bytes =
        runtime_dtype_bytes_local(cast_output_dtype_local(direction));
    if (in_elem_bytes == 0U || out_elem_bytes == 0U) {
      continue;
    }
    std::int64_t scaled_offset = 0;
    std::uint64_t scaled_size = 0U;
    if (!scale_byte_count_local(physical.source_byte_offset, in_elem_bytes, out_elem_bytes,
                                &scaled_offset) ||
        (!packed_single_parent && !scale_size_bytes_local(physical.size_bytes, in_elem_bytes,
                                                          out_elem_bytes, &scaled_size))) {
      if (err) {
        *err = "cast contract transform encountered non-aligned physical byte facts";
      }
      return {};
    }
    physical.source_byte_offset = scaled_offset;
    if (!packed_single_parent) {
      physical.size_bytes = scaled_size;
    }
  }
  runtime.output_quant.clear();
  return runtime;
}

// Ingress tensors are bound by pushed position. Tensor::route describes the producer's layout,
// not the storage of the pushed frame.
CompiledRuntimeContract build_cast_runtime_contract_from_sample_local(const Sample& sample,
                                                                      bool copy_input,
                                                                      CastDirection direction,
                                                                      std::string* err) {
  const auto fail = [&](std::string message) {
    if (err) {
      *err = std::move(message);
    }
    return CompiledRuntimeContract{};
  };
  CompiledRuntimeContract runtime;
  runtime.plugin_kind = "cast";
  const TensorList tensors = tensors_from_sample(sample, true);

  // A copying push delivers every tensor tightly packed; otherwise the envelope keeps or drops
  // strides.
  pipeline_internal::TensorBufferView envelope;
  std::shared_ptr<void> envelope_holder;
  if (!copy_input) {
    std::string error;
    envelope_holder = pipeline_internal::sample_to_gst_envelope_holder(sample, &error);
    if (!envelope_holder ||
        !pipeline_internal::tensor_buffer_descriptor_from_sample(
            static_cast<GstSample*>(envelope_holder.get()), &envelope, &error)) {
      return fail("Cast: cannot resolve ingress carriers: " + error);
    }
    if (envelope.tensors.size() != tensors.size()) {
      return fail("Cast: cannot resolve ingress carriers: envelope tensor count differs");
    }
  }

  // Output order follows route.logical_index; the pushed position selects the carrier.
  std::vector<std::size_t> position(tensors.size());
  std::iota(position.begin(), position.end(), std::size_t{0});
  std::stable_sort(position.begin(), position.end(), [&](std::size_t lhs, std::size_t rhs) {
    return tensors[lhs].route.logical_index < tensors[rhs].route.logical_index;
  });

  // MLA ports are matched by segment name: keep route.segment_name when it tells every tensor
  // apart.
  bool route_segments_distinct = true;
  for (std::size_t i = 0; route_segments_distinct && i < tensors.size(); ++i) {
    const std::string& name = tensors[i].route.segment_name;
    route_segments_distinct =
        !name.empty() &&
        std::none_of(tensors.begin(), tensors.begin() + static_cast<std::ptrdiff_t>(i),
                     [&](const Tensor& other) { return other.route.segment_name == name; });
  }

  const std::string output_dtype = cast_output_dtype_local(direction);
  const std::size_t out_elem_bytes = runtime_dtype_bytes_local(output_dtype);
  runtime.physical_inputs.resize(tensors.size());
  runtime.physical_outputs.reserve(tensors.size());
  runtime.logical_inputs.reserve(tensors.size());
  runtime.logical_outputs.reserve(tensors.size());
  runtime.output_order.reserve(tensors.size());
  for (std::size_t k = 0; k < position.size(); ++k) {
    const std::size_t p = position[k];
    const Tensor& tensor = tensors[p];
    const int rank = static_cast<int>(k);
    const int carrier = static_cast<int>(p);
    const std::size_t in_elem_bytes = pipeline_internal::dtype_bytes(tensor.dtype);
    if (in_elem_bytes == 0U || out_elem_bytes == 0U) {
      return fail("cast contract compile requires typed ingress tensor element size");
    }
    std::uint64_t elements = 1U;
    for (const auto dim : tensor.shape) {
      if (dim <= 0) {
        return fail("cast contract compile requires positive ingress tensor shape");
      }
      elements *= static_cast<std::uint64_t>(dim);
    }
    const std::string layout = runtime_layout_token_from_tensor_local(tensor);
    if (layout.empty()) {
      return fail("cast contract compile missing explicit tensor layout semantics");
    }
    const std::string logical_name = tensor_name_from_sample_local(tensor, k);
    const std::string backend_name =
        !tensor.route.backend_name.empty() ? tensor.route.backend_name : logical_name;
    const std::string segment_name =
        route_segments_distinct ? tensor.route.segment_name : logical_name;

    pipeline_internal::sima::LogicalInputStaticSpec input_logical;
    input_logical.logical_index = rank;
    input_logical.backend_input_index = rank;
    input_logical.physical_index = carrier;
    input_logical.shape = tensor.shape;
    input_logical.stride_bytes =
        copy_input ? pipeline_internal::contiguous_strides_bytes(tensor.shape, in_elem_bytes)
                   : envelope.tensors[p].stride_bytes;
    input_logical.byte_offset = 0;
    input_logical.size_bytes = elements * in_elem_bytes;
    input_logical.dtype = runtime_dtype_token_from_tensor_local(tensor.dtype);
    input_logical.dtype_source = pipeline_internal::sima::DTypeSource::TypedObject;
    input_logical.layout = layout;
    input_logical.logical_name = logical_name;
    input_logical.backend_name = backend_name;
    input_logical.segment_name = segment_name;

    pipeline_internal::sima::LogicalTensorStaticSpec logical;
    logical.logical_index = rank;
    logical.backend_output_index = rank;
    logical.physical_index = rank;
    logical.output_slot = rank;
    logical.tensor_index = rank;
    logical.byte_offset = 0;
    logical.size_bytes = elements * out_elem_bytes;
    logical.shape = tensor.shape;
    logical.stride_bytes = input_logical.stride_bytes;
    for (auto& stride : logical.stride_bytes) {
      if (stride == 0) {
        continue;
      }
      std::int64_t scaled_stride = 0;
      if (!scale_byte_count_local(stride, in_elem_bytes, out_elem_bytes, &scaled_stride)) {
        return fail("cast contract compile encountered non-aligned ingress tensor stride bytes");
      }
      stride = scaled_stride;
    }
    logical.dtype = output_dtype;
    logical.dtype_source = pipeline_internal::sima::DTypeSource::InternalContract;
    logical.layout = layout;
    logical.logical_name = logical_name;
    logical.backend_name = backend_name;
    logical.segment_name = segment_name;

    runtime.physical_inputs[p] =
        pipeline_internal::sima::specbuilders::build_physical_buffer_static_spec(
            carrier, carrier, input_logical.size_bytes, pipeline_internal::sima::DeviceKind::Cpu,
            segment_name, carrier, 0);
    runtime.physical_outputs.push_back(
        pipeline_internal::sima::specbuilders::build_physical_buffer_static_spec(
            rank, rank, logical.size_bytes, pipeline_internal::sima::DeviceKind::Cpu, segment_name,
            rank, 0));
    runtime.output_order.push_back(pipeline_internal::sima::StageOutputRoute{
        rank, rank, rank, logical.backend_name, logical.segment_name});
    runtime.logical_inputs.push_back(std::move(input_logical));
    runtime.logical_outputs.push_back(std::move(logical));
  }

  runtime.output_quant.clear();
  return runtime;
}

} // namespace

Cast::Cast(CastOptions opt) : opt_(std::move(opt)) {}

std::string Cast::backend_fragment(int node_index) const {
  require_element("neatkernelrunner", "Cast::backend_fragment");
  const std::string name =
      opt_.element_name.empty() ? ("n" + std::to_string(node_index) + "_cast") : opt_.element_name;
  std::ostringstream ss;
  // Stage identity and capacity travel through the typed Runtime context, not
  // legacy GObject properties.
  ss << "neatkernelrunner name=" << name;
  return ss.str();
}

std::vector<std::string> Cast::element_names(int node_index) const {
  if (!opt_.element_name.empty()) {
    return {opt_.element_name};
  }
  return {"n" + std::to_string(node_index) + "_cast"};
}

OutputSpec Cast::output_spec(const OutputSpec& input) const {
  OutputSpec out = input;
  const std::string format = upper_copy_local(out.format);
  const std::string dtype = upper_copy_local(out.dtype);

  if (opt_.direction == CastDirection::Bf16ToFp32) {
    if (dtype.empty() || dtype.find("BF16") != std::string::npos ||
        dtype.find("BFLOAT16") != std::string::npos) {
      out.dtype = "Float32";
    }
    if (format.empty() || format.find("BF16") != std::string::npos ||
        format.find("BFLOAT16") != std::string::npos) {
      out.format = "FP32";
    }
    if (out.byte_size > 0U) {
      out.byte_size *= 2U;
    }
  } else {
    if (dtype.empty() || dtype.find("FP32") != std::string::npos ||
        dtype.find("FLOAT32") != std::string::npos) {
      out.dtype = "BFloat16";
    }
    if (format.empty() || format.find("FP32") != std::string::npos ||
        format.find("FLOAT32") != std::string::npos) {
      out.format = "BF16";
    }
    if (out.byte_size > 1U) {
      out.byte_size /= 2U;
    }
  }
  out.certainty = SpecCertainty::Hint;
  out.note = "cast";
  return out;
}

NodeContractDefinition Cast::contract_definition() const {
  NodeContractDefinition def;
  def.node_kind = kind();
  def.plugin_kind = "processcvu";

  ContractPortSpec input;
  input.port_id = "input_tensor";
  input.media_type = "application/vnd.simaai.tensor";
  input.required_segment_names = {"input_tensor"};
  def.inputs.push_back(std::move(input));

  ContractPortSpec output;
  output.port_id = "output_tensor";
  output.media_type = "application/vnd.simaai.tensor";
  output.required_segment_names = {"output_tensor"};
  def.outputs.push_back(std::move(output));
  return def;
}

bool Cast::compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                                 std::string* err) const {
  const std::string element_name = element_names(input.node_index).empty()
                                       ? std::string("cast")
                                       : element_names(input.node_index).front();
  const std::string logical_stage_id = default_logical_stage_id_local(*this, element_name);
  if (!opt_.compiled_contract) {
    CompiledRuntimeContract runtime;
    if (const auto* upstream_runtime =
            compiled_runtime_contract_from_stage(input.immediate_upstream);
        upstream_runtime && !upstream_runtime->logical_outputs.empty()) {
      runtime =
          build_cast_runtime_contract_from_upstream_local(*upstream_runtime, opt_.direction, err);
    } else if (input.ingress.ingress_sample.has_value()) {
      runtime = build_cast_runtime_contract_from_sample_local(
          *input.ingress.ingress_sample, input.ingress.copy_input, opt_.direction, err);
    } else {
      if (err) {
        *err = "Cast: compiled processcvu contract or typed upstream/ingress sample is required";
      }
      return false;
    }
    if (runtime.logical_outputs.empty()) {
      if (err && err->empty()) {
        *err = "Cast: failed to derive transport runtime contract";
      }
      return false;
    }
    pipeline_internal::sima::stagesemantics::TransportCanonicalFacts facts;
    facts.plugin_kind = "cast";
    facts.kernel_kind = "cast";
    // Standalone Cast is executed by processcvu too. Retain its transport
    // identity/routing but supply the same checked graph-221 payload used by
    // model-managed Cast, rather than a metadata-only CastPreparedStage.
    namespace semantics = pipeline_internal::sima::stagesemantics;
    semantics::CompiledProcessCvuRuntimeConfig cvu;
    cvu.graph_family = cvu.graph_name = "cast";

    cvu.input_dtype = opt_.direction == CastDirection::Fp32ToBf16 ? "FP32" : "BF16";
    cvu.output_dtype = cvu.out_dtype = cast_output_dtype_local(opt_.direction);
    const auto append = [&](const auto& tensor, auto& tensors, auto& shapes) {
      std::vector<int> shape;
      for (const auto dimension : tensor.shape) {
        if (dimension <= 0 || dimension > std::numeric_limits<int>::max()) {
          throw std::invalid_argument("Cast: descriptor dimension is outside int range");
        }
        shape.push_back(static_cast<int>(dimension));
      }
      sima_ev_tensor_desc descriptor{};
      std::string error;
      if (!pipeline_internal::sima::tensorsemantics::build_dense_tensor_desc(
              shape, tensor.dtype, tensor.layout, &descriptor, &error, "Cast: missing descriptor",
              "Cast: invalid rank", "Cast: invalid dimension", "Cast: invalid dtype",
              "Cast: missing strides")) {
        throw std::invalid_argument(error);
      }
      if (tensor.byte_offset < 0 ||
          (!tensor.stride_bytes.empty() && tensor.stride_bytes.size() != shape.size())) {
        throw std::invalid_argument("Cast: invalid descriptor offset/stride rank");
      }
      descriptor.storage.addr = static_cast<std::uint64_t>(tensor.byte_offset);
      for (std::size_t axis = 0; axis < tensor.stride_bytes.size(); ++axis) {
        if (tensor.stride_bytes[axis] <= 0) {
          throw std::invalid_argument("Cast: nonpositive descriptor stride");
        }
        descriptor.layout.strided.strides_bytes[axis] = tensor.stride_bytes[axis];
      }
      tensors.emplace_back(descriptor, tensor.dtype);
      shapes.push_back(std::move(shape));
    };
    try {
      const auto append_checked = [&](const auto& tensor, auto& physicals, auto& tensors,
                                      auto& shapes) {
        append(tensor, tensors, shapes);
        const auto& descriptor = tensors.back().descriptor();
        std::uint64_t span = runtime_dtype_bytes_local(tensor.dtype);
        for (std::size_t axis = 0; axis < tensor.shape.size(); ++axis) {
          const auto count = static_cast<std::uint64_t>(tensor.shape[axis] - 1);
          const auto stride = descriptor.layout.strided.strides_bytes[axis];
          if (count && stride > (std::numeric_limits<std::uint64_t>::max() - span) / count)
            throw std::invalid_argument("Cast: strided span overflows");
          span += count * stride;
        }
        const auto offset = static_cast<std::uint64_t>(tensor.byte_offset);
        if (offset > std::numeric_limits<std::uint64_t>::max() - span)
          throw std::invalid_argument("Cast: addressed extent overflows");
        auto physical = std::find_if(physicals.begin(), physicals.end(), [&](const auto& value) {
          return value.physical_index == tensor.physical_index;
        });
        if (physical == physicals.end())
          throw std::invalid_argument("Cast: tensor has no physical carrier");
        physical->size_bytes = std::max(physical->size_bytes, offset + span);
      };
      for (const auto& tensor : runtime.logical_inputs)
        append_checked(tensor, runtime.physical_inputs, cvu.input_tensors, cvu.input_shapes);
      for (const auto& tensor : runtime.logical_outputs)
        append_checked(tensor, runtime.physical_outputs, cvu.output_tensors, cvu.output_shapes);
      if (runtime.input_bindings.empty()) {
        for (const auto& tensor : runtime.logical_inputs) {
          const auto physical = std::find_if(
              runtime.physical_inputs.begin(), runtime.physical_inputs.end(),
              [&](const auto& value) { return value.physical_index == tensor.physical_index; });
          runtime.input_bindings.push_back(
              pipeline_internal::sima::specbuilders::build_input_binding_static_spec(
                  0, tensor.logical_index, physical->segment_name, tensor.segment_name,
                  tensor.logical_index, tensor.logical_index, tensor.physical_index,
                  physical->size_bytes, 0, true));
        }
      }
      for (const auto& physical : runtime.physical_inputs)
        cvu.physical_input_names.push_back(physical.segment_name);
      for (const auto& physical : runtime.physical_outputs)
        cvu.physical_output_names.push_back(physical.segment_name);
      cvu.default_input_name = cvu.physical_input_names.front();
      cvu.runtime_input_names = cvu.physical_input_names;
      cvu.runtime_output_names = cvu.physical_output_names;
      for (std::size_t i = 0; i < runtime.logical_outputs.size(); ++i)
        cvu.published_output_names.push_back(
            tensor_name_from_logical_output_local(runtime.logical_outputs[i], i));
      cvu.primary_output_name = cvu.published_output_names.front();
      cvu.primary_output_transport_kind =
          pipeline_internal::sima::ProcessCvuOutputTransportKind::Dense;
      cvu.primary_output_semantic_kind =
          pipeline_internal::sima::ProcessCvuOutputSemanticKind::Tensor;
      for (const auto& physical : runtime.physical_outputs) {
        const auto logical = std::find_if(
            runtime.logical_outputs.begin(), runtime.logical_outputs.end(),
            [&](const auto& tensor) { return tensor.physical_index == physical.physical_index; });
        if (logical == runtime.logical_outputs.end())
          throw std::invalid_argument("Cast: physical output lacks a logical tensor");
        cvu.runtime_output_logical_shapes.emplace_back(logical->shape.begin(),
                                                       logical->shape.end());
      }
      facts.payload_kind = pipeline_internal::sima::StagePayloadKind::ProcessCvu;
      facts.processcvu_payload =
          semantics::build_processcvu_payload_from_runtime_config_internal(cvu);
    } catch (const std::exception& exception) {
      if (err)
        *err = exception.what();
      return false;
    }
    facts.runtime_contract = std::move(runtime);
    const auto compiled =
        pipeline_internal::sima::stagesemantics::build_transport_compiled_contract_from_facts(
            facts);
    return pipeline_internal::sima::stagesemantics::build_transport_node_contract(
        kind(), element_name, logical_stage_id, contract_definition(), compiled, out, err);
  }
  return pipeline_internal::sima::stagesemantics::build_processcvu_node_contract(
      kind(), element_name, logical_stage_id, contract_definition(), *opt_.compiled_contract, out,
      err);
}

void Cast::apply_compiled_contract(const CompiledNodeContract&, std::string* err) {
  if (err) {
    err->clear();
  }
}

} // namespace simaai::neat

namespace simaai::neat::nodes {

std::shared_ptr<simaai::neat::Node> Cast(CastOptions opt) {
  return std::make_shared<simaai::neat::Cast>(std::move(opt));
}

} // namespace simaai::neat::nodes
