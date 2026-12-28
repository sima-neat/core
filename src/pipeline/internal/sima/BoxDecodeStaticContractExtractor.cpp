#include "pipeline/internal/sima/BoxDecodeStaticContractExtractor.h"
#include "pipeline/internal/sima/BoxDecodeTypeUtils.h"
#include "pipeline/internal/contract/CompiledNodeContractQuery.h"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <array>
#include <cctype>
#include <limits>
#include <queue>
#include <unordered_map>
#include <unordered_set>

namespace simaai::neat::pipeline_internal::sima {
namespace {

void set_error(std::string* error_message, const std::string& message);
bool quant_contract_complete(const std::optional<MpkQuantContract>& quant);
bool tensor_name_looks_class_prob_local(const std::string& raw_name);
bool tensor_name_looks_class_logit_local(const std::string& raw_name);
bool tensor_name_looks_dequant_stage_local(const std::string& raw_name);
bool tensor_name_declares_probability_domain_local(const std::string& raw_name);
struct BoxDecodeTensorLineageFactsLocal;
enum class BoxDecodeTensorRoleLocal;
std::optional<std::pair<BoxDecodeTensorRoleLocal, int>>
classify_boxdecode_tensor_semantics_from_name_local(const std::string& raw_name);
bool contract_looks_grouped_by_role_yolov8_local(const BoxDecodeStaticContract& contract);
std::string lower_copy_local(std::string value);
int to_non_negative_int_local(std::int64_t value);

std::string tensor_name_from_logical_output_local(const LogicalTensorStaticSpec& logical,
                                                  std::size_t index) {
  if (!logical.backend_name.empty()) {
    return logical.backend_name;
  }
  if (!logical.logical_name.empty()) {
    return logical.logical_name;
  }
  if (!logical.segment_name.empty()) {
    return logical.segment_name;
  }
  return "input_tensor_" + std::to_string(index);
}

bool dims_from_logical_output_local(const LogicalTensorStaticSpec& logical, int* out_h, int* out_w,
                                    int* out_c) {
  if (!out_h || !out_w || !out_c) {
    return false;
  }
  std::vector<std::int64_t> dims = logical.shape;
  if (dims.size() == 4U && dims.front() == 1) {
    dims.erase(dims.begin());
  }
  if (dims.size() != 2U && dims.size() != 3U) {
    return false;
  }
  const std::string layout = lower_copy_local(logical.layout);
  if ((layout == "chw" || layout == "nchw") && dims.size() == 3U) {
    *out_c = to_non_negative_int_local(dims[0]);
    *out_h = to_non_negative_int_local(dims[1]);
    *out_w = to_non_negative_int_local(dims[2]);
  } else if (layout == "hw" || dims.size() == 2U) {
    *out_h = to_non_negative_int_local(dims[0]);
    *out_w = to_non_negative_int_local(dims[1]);
    *out_c = 1;
  } else {
    *out_h = to_non_negative_int_local(dims[0]);
    *out_w = to_non_negative_int_local(dims[1]);
    *out_c = (dims.size() > 2U) ? to_non_negative_int_local(dims[2]) : 1;
  }
  return *out_h > 0 && *out_w > 0 && *out_c > 0;
}

std::vector<const LogicalTensorStaticSpec*>
ordered_logical_outputs_from_runtime_contract_local(const CompiledRuntimeContract& runtime) {
  std::vector<const LogicalTensorStaticSpec*> ordered;
  ordered.reserve(runtime.logical_outputs.size());
  std::unordered_set<int> seen_logical;
  if (!runtime.output_order.empty()) {
    for (const auto& route : runtime.output_order) {
      const LogicalTensorStaticSpec* match = nullptr;
      if (route.logical_output_index >= 0) {
        for (const auto& logical : runtime.logical_outputs) {
          if (logical.logical_index == route.logical_output_index) {
            match = &logical;
            break;
          }
        }
      }
      if (!match && route.tensor_index >= 0 &&
          static_cast<std::size_t>(route.tensor_index) < runtime.logical_outputs.size()) {
        match = &runtime.logical_outputs[static_cast<std::size_t>(route.tensor_index)];
      }
      if (!match) {
        continue;
      }
      if (match->logical_index >= 0 && !seen_logical.insert(match->logical_index).second) {
        continue;
      }
      ordered.push_back(match);
    }
  }
  if (ordered.empty()) {
    for (const auto& logical : runtime.logical_outputs) {
      ordered.push_back(&logical);
    }
    std::stable_sort(ordered.begin(), ordered.end(),
                     [](const LogicalTensorStaticSpec* lhs, const LogicalTensorStaticSpec* rhs) {
                       return lhs->logical_index < rhs->logical_index;
                     });
  }
  return ordered;
}

std::string lower_copy_local(std::string value) {
  for (char& c : value) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return value;
}

int to_non_negative_int_local(std::int64_t value) {
  if (value <= 0) {
    return 0;
  }
  if (value > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
    return std::numeric_limits<int>::max();
  }
  return static_cast<int>(value);
}

std::string normalize_mpk_dtype_token_local(std::string raw) {
  for (char& c : raw) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  constexpr const char* kPrefixes[] = {"EVXX_", "EV81_", "EV80_", "EV79_"};
  for (const char* prefix : kPrefixes) {
    if (raw.rfind(prefix, 0U) == 0U) {
      raw.erase(0U, std::char_traits<char>::length(prefix));
      break;
    }
  }
  if (raw.find("BFLOAT16") != std::string::npos || raw.find("BF16") != std::string::npos) {
    return "BF16";
  }
  if (raw.find("FLOAT32") != std::string::npos || raw.find("FP32") != std::string::npos) {
    return "FP32";
  }
  if (raw.find("FLOAT16") != std::string::npos || raw.find("FP16") != std::string::npos) {
    return "FP16";
  }
  if (raw.find("UINT8") != std::string::npos) {
    return "UINT8";
  }
  if (raw.find("INT8") != std::string::npos) {
    return "INT8";
  }
  if (raw.find("UINT16") != std::string::npos) {
    return "UINT16";
  }
  if (raw.find("INT16") != std::string::npos) {
    return "INT16";
  }
  if (raw.find("UINT32") != std::string::npos) {
    return "UINT32";
  }
  if (raw.find("INT32") != std::string::npos) {
    return "INT32";
  }
  return raw;
}

bool dtype_is_quantized_like_local(std::string raw) {
  raw = normalize_mpk_dtype_token_local(std::move(raw));
  if (raw.empty()) {
    return false;
  }
  if (raw.find("BF16") != std::string::npos || raw.find("BFLOAT16") != std::string::npos ||
      raw.find("FP16") != std::string::npos || raw.find("FP32") != std::string::npos ||
      raw.find("FLOAT") != std::string::npos) {
    return false;
  }
  return raw.find("INT8") != std::string::npos || raw.find("UINT8") != std::string::npos ||
         raw.find("INT16") != std::string::npos || raw.find("UINT16") != std::string::npos ||
         raw.find("INT32") != std::string::npos || raw.find("UINT32") != std::string::npos;
}

std::optional<std::int64_t> quant_min_code_for_dtype_local(std::string raw) {
  raw = normalize_mpk_dtype_token_local(std::move(raw));
  if (raw == "INT8") {
    return static_cast<std::int64_t>(std::numeric_limits<std::int8_t>::min());
  }
  if (raw == "UINT8") {
    return 0;
  }
  if (raw == "INT16") {
    return static_cast<std::int64_t>(std::numeric_limits<std::int16_t>::min());
  }
  if (raw == "UINT16") {
    return 0;
  }
  if (raw == "INT32") {
    return static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::min());
  }
  if (raw == "UINT32") {
    return 0;
  }
  return std::nullopt;
}

std::optional<std::int64_t> quant_max_code_for_dtype_local(std::string raw) {
  raw = normalize_mpk_dtype_token_local(std::move(raw));
  if (raw == "INT8") {
    return static_cast<std::int64_t>(std::numeric_limits<std::int8_t>::max());
  }
  if (raw == "UINT8") {
    return static_cast<std::int64_t>(std::numeric_limits<std::uint8_t>::max());
  }
  if (raw == "INT16") {
    return static_cast<std::int64_t>(std::numeric_limits<std::int16_t>::max());
  }
  if (raw == "UINT16") {
    return static_cast<std::int64_t>(std::numeric_limits<std::uint16_t>::max());
  }
  if (raw == "INT32") {
    return static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max());
  }
  if (raw == "UINT32") {
    return static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max());
  }
  return std::nullopt;
}

bool tensor_name_explicitly_declares_score_semantics_local(
    const BoxDecodeTensorStaticContract& tensor) {
  return tensor_name_looks_class_prob_local(tensor.logical_name) ||
         tensor_name_looks_class_logit_local(tensor.logical_name) ||
         tensor_name_looks_class_prob_local(tensor.backend_name) ||
         tensor_name_looks_class_logit_local(tensor.backend_name) ||
         tensor_name_looks_class_prob_local(tensor.source_segment_name) ||
         tensor_name_looks_class_logit_local(tensor.source_segment_name);
}

bool decode_type_is_yolov8_family_local(BoxDecodeType decode_type) {
  return decode_type == BoxDecodeType::YoloV8 || decode_type == BoxDecodeType::YoloV8Seg ||
         decode_type == BoxDecodeType::YoloV8Pose || decode_type == BoxDecodeType::YoloV8Obb;
}

bool decode_type_is_yolov26_family_local(BoxDecodeType decode_type) {
  return decode_type == BoxDecodeType::YoloV26 || decode_type == BoxDecodeType::YoloV26Pose ||
         decode_type == BoxDecodeType::YoloV26Seg || decode_type == BoxDecodeType::YoloV26Obb;
}

bool decode_type_is_raw_yolov6_yolox_family_local(BoxDecodeType decode_type) {
  return decode_type == BoxDecodeType::YoloV6 || decode_type == BoxDecodeType::YoloX;
}

int logical_channel_depth_local(const BoxDecodeTensorStaticContract& tensor) {
  if (tensor.slice_shape.size() >= 3U && tensor.slice_shape.back() > 0) {
    return tensor.slice_shape.back();
  }
  if (tensor.input_shape.size() >= 3U && tensor.input_shape.back() > 0) {
    return tensor.input_shape.back();
  }
  return 0;
}

bool tensor_name_looks_objectness_logit_local(const BoxDecodeTensorStaticContract& tensor) {
  auto looks = [](std::string raw) {
    raw = lower_copy_local(raw);
    return raw.find("obj_logit") != std::string::npos ||
           raw.find("objectness_logit") != std::string::npos ||
           raw.find("object_logit") != std::string::npos;
  };
  return looks(tensor.logical_name) || looks(tensor.backend_name) ||
         looks(tensor.source_segment_name);
}

int infer_raw_yolo_class_depth_local(const BoxDecodeStaticContract& contract) {
  int best = 0;
  for (const auto& tensor : contract.tensors) {
    const int c = logical_channel_depth_local(tensor);
    if (c <= 4) {
      continue;
    }
    if (tensor_name_looks_objectness_logit_local(tensor)) {
      continue;
    }
    best = std::max(best, c);
  }
  return best;
}

void apply_raw_yolov6_yolox_contract_overrides_local(BoxDecodeStaticContract* contract) {
  if (!contract || !decode_type_is_raw_yolov6_yolox_family_local(contract->decode_type)) {
    return;
  }
  // The raw-head surgeries deliberately cut before the final CPU-friendly
  // nonlinear decode: class/objectness tensors are logits, not probabilities.
  if (contract->score_activation == BoxDecodeScoreActivation::Unknown) {
    contract->score_activation = BoxDecodeScoreActivation::Sigmoid;
  }
  if (contract->decode_type_option == BoxDecodeTypeOption::Auto) {
    contract->decode_type_option = contract->decode_type == BoxDecodeType::YoloX
                                       ? BoxDecodeTypeOption::Split3Interleaved
                                       : BoxDecodeTypeOption::InterleavedByHeadLogit;
  }
  if (contract->num_classes <= 0) {
    contract->num_classes = infer_raw_yolo_class_depth_local(*contract);
  }
}

void maybe_infer_score_activation_from_boxdecode_contract_local(BoxDecodeStaticContract* contract) {
  if (!contract || contract->score_activation != BoxDecodeScoreActivation::Unknown ||
      box_decode_type_is_ssd_family(contract->decode_type)) {
    return;
  }
  if (contract->decode_type == BoxDecodeType::Detr) {
    // A logit endpoint does not distinguish sigmoid from classwise softmax.
    // Classic DETR fixes that choice independently of export endpoint names.
    contract->score_activation = BoxDecodeScoreActivation::Softmax;
    return;
  }
  if (contract->decode_type == BoxDecodeType::RcnnStage1 ||
      contract->decode_type == BoxDecodeType::DetrFocal) {
    // RPN objectness and focal query scores are independent sigmoid logits.
    contract->score_activation = BoxDecodeScoreActivation::Sigmoid;
    return;
  }
  bool saw_prob_tensor = false;
  bool saw_logit_tensor = false;
  for (const auto& tensor : contract->tensors) {
    saw_prob_tensor = saw_prob_tensor ||
                      tensor_name_declares_probability_domain_local(tensor.logical_name) ||
                      tensor_name_declares_probability_domain_local(tensor.backend_name) ||
                      tensor_name_declares_probability_domain_local(tensor.source_segment_name);
    saw_logit_tensor = saw_logit_tensor ||
                       tensor_name_looks_class_logit_local(tensor.logical_name) ||
                       tensor_name_looks_class_logit_local(tensor.backend_name) ||
                       tensor_name_looks_class_logit_local(tensor.source_segment_name);
  }
  if (saw_prob_tensor && !saw_logit_tensor) {
    contract->score_activation = BoxDecodeScoreActivation::Identity;
    return;
  }
  if (saw_logit_tensor && !saw_prob_tensor) {
    contract->score_activation = BoxDecodeScoreActivation::Sigmoid;
    return;
  }
}

bool quantized_tensor_looks_probability_domain_local(const BoxDecodeTensorStaticContract& tensor,
                                                     double dq_scale, std::int64_t dq_zp) {
  if (!dtype_is_quantized_like_local(tensor.data_type) || dq_scale <= 0.0) {
    return false;
  }
  const auto qmin = quant_min_code_for_dtype_local(tensor.data_type);
  const auto qmax = quant_max_code_for_dtype_local(tensor.data_type);
  if (!qmin.has_value() || !qmax.has_value() || dq_zp != *qmin) {
    return false;
  }
  const double min_value = (static_cast<double>(*qmin) - static_cast<double>(dq_zp)) / dq_scale;
  const double max_value = (static_cast<double>(*qmax) - static_cast<double>(dq_zp)) / dq_scale;
  return std::abs(min_value) <= 1e-9 && max_value <= 1.05;
}

void maybe_override_quantized_yolov8_score_activation_local(BoxDecodeStaticContract* contract) {
  if (!contract || !decode_type_is_yolov8_family_local(contract->decode_type) ||
      !contract->quant_needed || contract->score_activation != BoxDecodeScoreActivation::Unknown ||
      contract->tensors.size() != contract->dq_scale.size() ||
      contract->tensors.size() != contract->dq_zp.size() || contract->tensors.empty()) {
    return;
  }
  if (std::any_of(contract->tensors.begin(), contract->tensors.end(), [](const auto& tensor) {
        return tensor_name_explicitly_declares_score_semantics_local(tensor);
      })) {
    return;
  }
  int max_depth = 0;
  for (const auto& tensor : contract->tensors) {
    max_depth = std::max(max_depth, tensor.input_shape.size() >= 3 ? tensor.input_shape[2] : 0);
  }
  if (max_depth <= 4) {
    return;
  }
  bool saw_score_tensor = false;
  for (std::size_t i = 0; i < contract->tensors.size(); ++i) {
    const auto& tensor = contract->tensors[i];
    if ((tensor.input_shape.size() >= 3 ? tensor.input_shape[2] : 0) != max_depth) {
      continue;
    }
    saw_score_tensor = true;
    if (!quantized_tensor_looks_probability_domain_local(tensor, contract->dq_scale[i],
                                                         contract->dq_zp[i])) {
      return;
    }
  }
  if (saw_score_tensor) {
    contract->score_activation = BoxDecodeScoreActivation::Identity;
  }
}

void maybe_default_float_yolo_score_activation_local(BoxDecodeStaticContract* contract) {
  if (!contract || contract->score_activation != BoxDecodeScoreActivation::Unknown ||
      contract->quant_needed) {
    return;
  }
  if (decode_type_is_yolov8_family_local(contract->decode_type) ||
      decode_type_is_yolov26_family_local(contract->decode_type) ||
      decode_type_is_raw_yolov6_yolox_family_local(contract->decode_type)) {
    contract->score_activation = BoxDecodeScoreActivation::Sigmoid;
  }
}

bool contract_looks_grouped_by_role_yolov8_local(const BoxDecodeStaticContract& contract) {
  if (contract.tensors.size() < 2U || (contract.tensors.size() % 2U) != 0U) {
    return false;
  }
  const std::size_t heads = contract.tensors.size() / 2U;
  for (std::size_t i = 0; i < heads; ++i) {
    const auto& bbox = contract.tensors[i];
    const auto& score = contract.tensors[i + heads];
    const int bbox_w = bbox.input_shape.size() >= 2 ? bbox.input_shape[1] : 0;
    const int bbox_h = bbox.input_shape.size() >= 1 ? bbox.input_shape[0] : 0;
    const int bbox_d = bbox.input_shape.size() >= 3 ? bbox.input_shape[2] : 0;
    const int score_w = score.input_shape.size() >= 2 ? score.input_shape[1] : 0;
    const int score_h = score.input_shape.size() >= 1 ? score.input_shape[0] : 0;
    const int score_d = score.input_shape.size() >= 3 ? score.input_shape[2] : 0;
    if (bbox_w <= 0 || bbox_h <= 0 || bbox_d <= 0 || score_w <= 0 || score_h <= 0 || score_d <= 0) {
      return false;
    }
    if (bbox_w != score_w || bbox_h != score_h) {
      return false;
    }
  }
  return true;
}

void maybe_infer_yolov8_decode_type_option_local(BoxDecodeStaticContract* contract) {
  if (!contract ||
      (!decode_type_is_yolov8_family_local(contract->decode_type) &&
       !decode_type_is_yolov26_family_local(contract->decode_type)) ||
      contract->decode_type_option != BoxDecodeTypeOption::Auto ||
      !contract_looks_grouped_by_role_yolov8_local(*contract)) {
    return;
  }

  bool saw_probability_name = false;
  bool saw_logit_name = false;
  for (const auto& tensor : contract->tensors) {
    saw_probability_name =
        saw_probability_name ||
        tensor_name_declares_probability_domain_local(tensor.logical_name) ||
        tensor_name_declares_probability_domain_local(tensor.backend_name) ||
        tensor_name_declares_probability_domain_local(tensor.source_segment_name);
    saw_logit_name = saw_logit_name || tensor_name_looks_class_logit_local(tensor.logical_name) ||
                     tensor_name_looks_class_logit_local(tensor.backend_name) ||
                     tensor_name_looks_class_logit_local(tensor.source_segment_name);
  }

  if (saw_probability_name && !saw_logit_name) {
    contract->decode_type_option = BoxDecodeTypeOption::GroupedByRoleProbability;
    return;
  }
  if (saw_logit_name && !saw_probability_name) {
    contract->decode_type_option = BoxDecodeTypeOption::GroupedByRoleLogit;
    return;
  }
  if (contract->score_activation == BoxDecodeScoreActivation::Sigmoid) {
    contract->decode_type_option = BoxDecodeTypeOption::GroupedByRoleLogit;
    return;
  }
  if (contract->score_activation == BoxDecodeScoreActivation::Identity) {
    contract->decode_type_option = BoxDecodeTypeOption::GroupedByRoleProbability;
    return;
  }
}

std::string dtype_token_from_tensor_local(const TensorDType dtype) {
  switch (dtype) {
  case TensorDType::BFloat16:
    return "BF16";
  case TensorDType::Float32:
    return "FP32";
  case TensorDType::Float64:
    return "FP64";
  case TensorDType::Int8:
    return "INT8";
  case TensorDType::UInt8:
    return "UINT8";
  case TensorDType::Int16:
    return "INT16";
  case TensorDType::UInt16:
    return "UINT16";
  case TensorDType::Int32:
    return "INT32";
  default:
    return {};
  }
}

int dtype_size_bytes_local(std::string raw) {
  raw = normalize_mpk_dtype_token_local(std::move(raw));
  if (raw == "INT8" || raw == "UINT8") {
    return 1;
  }
  if (raw == "BF16" || raw == "FP16" || raw == "INT16" || raw == "UINT16") {
    return 2;
  }
  if (raw == "FP32" || raw == "INT32" || raw == "UINT32") {
    return 4;
  }
  if (raw == "FP64") {
    return 8;
  }
  return 0;
}

std::optional<TensorLayout> tensor_layout_from_contract_token_local(std::string raw) {
  raw = lower_copy_local(std::move(raw));
  if (raw == "chw") {
    return TensorLayout::CHW;
  }
  if (raw == "hwc") {
    return TensorLayout::HWC;
  }
  if (raw == "hw") {
    return TensorLayout::HW;
  }
  return std::nullopt;
}

TensorLayout resolve_tensor_layout_local(const Tensor& tensor,
                                         const std::optional<InputContract>& input_contract) {
  if (tensor.layout != TensorLayout::Unknown) {
    return tensor.layout;
  }
  if (input_contract.has_value() && !input_contract->layout.empty()) {
    if (const auto parsed = tensor_layout_from_contract_token_local(input_contract->layout)) {
      return *parsed;
    }
  }
  if (tensor.shape.size() == 2U) {
    return TensorLayout::HW;
  }
  if (tensor.shape.size() == 3U) {
    return TensorLayout::HWC;
  }
  if (tensor.shape.size() == 4U && tensor.shape.front() == 1) {
    return TensorLayout::HWC;
  }
  return TensorLayout::Unknown;
}

std::string layout_token_from_tensor_layout_local(TensorLayout layout) {
  switch (layout) {
  case TensorLayout::CHW:
    return "CHW";
  case TensorLayout::HWC:
    return "HWC";
  case TensorLayout::HW:
    return "HW";
  case TensorLayout::Unknown:
  default:
    return {};
  }
}

bool dims_from_tensor_local(const Tensor& tensor,
                            const std::optional<InputContract>& input_contract, int* out_h,
                            int* out_w, int* out_c) {
  if (!out_h || !out_w || !out_c) {
    return false;
  }
  std::vector<std::int64_t> dims = tensor.shape;
  if (dims.size() == 4U && dims.front() == 1) {
    dims.erase(dims.begin());
  }
  if (dims.size() != 2U && dims.size() != 3U) {
    return false;
  }
  const TensorLayout layout = resolve_tensor_layout_local(tensor, input_contract);
  if (layout == TensorLayout::CHW && dims.size() == 3U) {
    *out_c = to_non_negative_int_local(dims[0]);
    *out_h = to_non_negative_int_local(dims[1]);
    *out_w = to_non_negative_int_local(dims[2]);
  } else if (layout == TensorLayout::HW || dims.size() == 2U) {
    *out_h = to_non_negative_int_local(dims[0]);
    *out_w = to_non_negative_int_local(dims[1]);
    *out_c = 1;
  } else {
    *out_h = to_non_negative_int_local(dims[0]);
    *out_w = to_non_negative_int_local(dims[1]);
    *out_c = dims.size() > 2U ? to_non_negative_int_local(dims[2]) : 1;
  }
  return *out_h > 0 && *out_w > 0 && *out_c > 0;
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
  return "input_tensor_" + std::to_string(index);
}

std::uint64_t dense_tensor_bytes_local(const Tensor& tensor,
                                       const std::string& dtype_token_override) {
  if (!dtype_token_override.empty()) {
    const int elem_bytes = dtype_size_bytes_local(dtype_token_override);
    if (elem_bytes > 0 && !tensor.shape.empty()) {
      std::uint64_t elements = 1;
      for (const auto dim : tensor.shape) {
        if (dim <= 0) {
          return 0;
        }
        elements *= static_cast<std::uint64_t>(dim);
      }
      return elements * static_cast<std::uint64_t>(elem_bytes);
    }
  }
  return static_cast<std::uint64_t>(tensor.cpu().contiguous().copy_payload_bytes().size());
}

bool dtype_is_float_like_local(std::string raw) {
  raw = normalize_mpk_dtype_token_local(std::move(raw));
  return raw == "BF16" || raw == "FP16" || raw == "FP32" || raw == "FP64";
}

float bfloat16_to_float_local(std::uint16_t raw) {
  const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16U;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

float fp16_to_float_local(std::uint16_t raw) {
  const std::uint32_t sign = static_cast<std::uint32_t>(raw & 0x8000U) << 16U;
  const std::uint32_t exp = (raw >> 10U) & 0x1FU;
  const std::uint32_t mant = raw & 0x03FFU;

  std::uint32_t bits = 0U;
  if (exp == 0U) {
    if (mant != 0U) {
      std::uint32_t normalized = mant;
      int shift = 0;
      while ((normalized & 0x0400U) == 0U) {
        normalized <<= 1U;
        ++shift;
      }
      normalized &= 0x03FFU;
      const std::uint32_t fp32_exp = 127U - 15U - static_cast<std::uint32_t>(shift) + 1U;
      bits = sign | (fp32_exp << 23U) | (normalized << 13U);
    } else {
      bits = sign;
    }
  } else if (exp == 0x1FU) {
    bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    const std::uint32_t fp32_exp = exp + (127U - 15U);
    bits = sign | (fp32_exp << 23U) | (mant << 13U);
  }

  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

bool sample_float_value_at_local(const std::vector<std::uint8_t>& payload, const std::string& dtype,
                                 std::size_t elem_index, float* out_value) {
  if (!out_value) {
    return false;
  }
  const std::string normalized = normalize_mpk_dtype_token_local(dtype);
  if (normalized == "BF16") {
    const std::size_t byte_offset = elem_index * 2U;
    if (byte_offset + 1U >= payload.size()) {
      return false;
    }
    const std::uint16_t raw = static_cast<std::uint16_t>(payload[byte_offset]) |
                              (static_cast<std::uint16_t>(payload[byte_offset + 1U]) << 8U);
    *out_value = bfloat16_to_float_local(raw);
    return true;
  }
  if (normalized == "FP16") {
    const std::size_t byte_offset = elem_index * 2U;
    if (byte_offset + 1U >= payload.size()) {
      return false;
    }
    const std::uint16_t raw = static_cast<std::uint16_t>(payload[byte_offset]) |
                              (static_cast<std::uint16_t>(payload[byte_offset + 1U]) << 8U);
    *out_value = fp16_to_float_local(raw);
    return true;
  }
  if (normalized == "FP32") {
    const std::size_t byte_offset = elem_index * 4U;
    if (byte_offset + 3U >= payload.size()) {
      return false;
    }
    std::uint32_t raw = 0U;
    std::memcpy(&raw, payload.data() + byte_offset, sizeof(raw));
    std::memcpy(out_value, &raw, sizeof(raw));
    return true;
  }
  return false;
}

std::optional<BoxDecodeScoreActivation>
maybe_infer_float_yolov8_score_activation_from_sample_values_local(
    const TensorList& tensors, const std::optional<InputContract>& input_contract) {
  int max_depth = 0;
  std::vector<std::size_t> candidate_indices;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    int h = 0;
    int w = 0;
    int c = 0;
    if (!dims_from_tensor_local(tensors[i], input_contract, &h, &w, &c)) {
      continue;
    }
    if (c > max_depth) {
      max_depth = c;
      candidate_indices.clear();
      candidate_indices.push_back(i);
    } else if (c == max_depth) {
      candidate_indices.push_back(i);
    }
  }
  if (max_depth <= 4 || candidate_indices.empty()) {
    return std::nullopt;
  }

  double min_value = std::numeric_limits<double>::infinity();
  double max_value = -std::numeric_limits<double>::infinity();
  std::size_t sampled_values = 0U;

  for (const std::size_t tensor_index : candidate_indices) {
    const auto& tensor = tensors[tensor_index];
    const std::string dtype =
        normalize_mpk_dtype_token_local(dtype_token_from_tensor_local(tensor.dtype));
    if (!dtype_is_float_like_local(dtype)) {
      return std::nullopt;
    }
    const int elem_bytes = dtype_size_bytes_local(dtype);
    if (elem_bytes <= 0) {
      return std::nullopt;
    }

    const std::vector<std::uint8_t> payload = tensor.cpu().contiguous().copy_payload_bytes();
    if (payload.empty() || (payload.size() % static_cast<std::size_t>(elem_bytes)) != 0U) {
      return std::nullopt;
    }

    const std::size_t elem_count = payload.size() / static_cast<std::size_t>(elem_bytes);
    const std::size_t sample_limit = 4096U;
    const std::size_t step = std::max<std::size_t>(1U, elem_count / sample_limit);
    for (std::size_t elem = 0U; elem < elem_count; elem += step) {
      float value = 0.0f;
      if (!sample_float_value_at_local(payload, dtype, elem, &value) || !std::isfinite(value)) {
        return std::nullopt;
      }
      min_value = std::min(min_value, static_cast<double>(value));
      max_value = std::max(max_value, static_cast<double>(value));
      ++sampled_values;
    }
  }

  if (sampled_values == 0U) {
    return std::nullopt;
  }
  if (min_value < -0.05 || max_value > 1.25) {
    return BoxDecodeScoreActivation::Sigmoid;
  }
  return std::nullopt;
}

std::optional<BoxDecodeScoreActivation> resolve_boxdecode_score_activation_from_sample_local(
    const TensorList& tensors, BoxDecodeType decode_type,
    const std::optional<InputContract>& input_contract, std::string* error_message) {
  if (decode_type == BoxDecodeType::Detr)
    return BoxDecodeScoreActivation::Softmax;
  if (decode_type == BoxDecodeType::RcnnStage1 || decode_type == BoxDecodeType::DetrFocal)
    return BoxDecodeScoreActivation::Sigmoid;
  if (decode_type == BoxDecodeType::SuperPoint) {
    // Detector-logit normalization is part of the explicit SuperPoint profile,
    // not a BoxDecode class-score activation inferred from tensor names.
    return BoxDecodeScoreActivation::Unknown;
  }
  if (box_decode_type_is_ssd_family(decode_type)) {
    // SSD score domains are fixed by the selected geometry recipe. Tensor names
    // are routing labels and must not override that recipe's activation.
    return BoxDecodeScoreActivation::Unknown;
  }
  bool saw_prob_tensor = false;
  bool saw_logit_tensor = false;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const std::string name = tensor_name_from_sample_local(tensors[i], i);
    saw_prob_tensor = saw_prob_tensor || tensor_name_declares_probability_domain_local(name);
    saw_logit_tensor = saw_logit_tensor || tensor_name_looks_class_logit_local(name);
  }
  if (saw_prob_tensor && saw_logit_tensor) {
    set_error(error_message,
              "boxdecode inferred input tensors expose both class_prob and class_logit semantics");
    return std::nullopt;
  }
  if (saw_prob_tensor) {
    return BoxDecodeScoreActivation::Identity;
  }
  if (saw_logit_tensor) {
    return BoxDecodeScoreActivation::Sigmoid;
  }
  if (!box_decode_type_is_oriented(decode_type) &&
      (decode_type_is_yolov8_family_local(decode_type) ||
       decode_type_is_yolov26_family_local(decode_type))) {
    if (const auto inferred = maybe_infer_float_yolov8_score_activation_from_sample_values_local(
            tensors, input_contract);
        inferred.has_value()) {
      return inferred;
    }
  }
  if (decode_type_is_yolov8_family_local(decode_type) ||
      decode_type_is_yolov26_family_local(decode_type) ||
      decode_type == BoxDecodeType::YoloXSegPose) {
    // The packed YOLOX export is always raw logits, so names cannot make it ambiguous.
    // Resolving it here keeps a head named class_score_0 or output_3 constructible. A
    // declared probability domain is caught above and rejected by the family override.
    return BoxDecodeScoreActivation::Sigmoid;
  }
  if (decode_type == BoxDecodeType::Ssd) {
    // SSD confidence heads are class logits decoded with a softmax over the class dimension
    // (background included). The activation is implied by the decode type, so raw/manual-wired SSD
    // loc/conf tensors resolve without needing special class_logit tensor names (this matches the
    // softmax default the static-contract normalization applies downstream).
    return BoxDecodeScoreActivation::Softmax;
  }
  set_error(error_message,
            "boxdecode inferred input tensors require explicit class score activation semantics");
  return std::nullopt;
}

bool tensor_name_looks_detess_stage_local(const std::string& raw_name) {
  const std::string name = lower_copy_local(raw_name);
  return name.find("detessellate_") != std::string::npos ||
         name.find("detessellation_transform") != std::string::npos ||
         name.find("tuple_get_item_") != std::string::npos;
}

bool tensor_name_looks_generic_output_local(const std::string& raw_name) {
  const std::string name = lower_copy_local(raw_name);
  return name.empty() || name.rfind("pass_through_out_", 0U) == 0U ||
         name.rfind("output_tensor_", 0U) == 0U || name == "output_tensor";
}

bool tensor_name_is_aux_parent_local(std::string raw_name) {
  raw_name = lower_copy_local(std::move(raw_name));
  if (raw_name.empty() || raw_name == "parent" || raw_name == "mla_output_tensor" ||
      raw_name == "__mla_parent__") {
    return true;
  }
  if (raw_name.rfind("mla_", 0U) != 0U) {
    return false;
  }
  const char* suffix = raw_name.c_str() + 4;
  if (!suffix || !*suffix) {
    return false;
  }
  for (const char* p = suffix; *p != '\0'; ++p) {
    if (std::isdigit(static_cast<unsigned char>(*p)) == 0) {
      return false;
    }
  }
  return true;
}

std::optional<int> tensor_name_head_index_local(std::string raw_name) {
  raw_name = lower_copy_local(std::move(raw_name));
  if (raw_name.empty()) {
    return std::nullopt;
  }

  const std::string tuple_token = "tuple_get_item_";
  const std::size_t tuple_pos = raw_name.find(tuple_token);
  if (tuple_pos != std::string::npos) {
    std::size_t idx_start = tuple_pos + tuple_token.size();
    std::size_t idx_end = idx_start;
    while (idx_end < raw_name.size() &&
           std::isdigit(static_cast<unsigned char>(raw_name[idx_end])) != 0) {
      ++idx_end;
    }
    if (idx_end > idx_start) {
      try {
        return std::stoi(raw_name.substr(idx_start, idx_end - idx_start));
      } catch (...) {
        return std::nullopt;
      }
    }
  }

  const std::size_t us = raw_name.rfind('_');
  if (us != std::string::npos && (us + 1U) < raw_name.size()) {
    std::size_t idx_end = us + 1U;
    while (idx_end < raw_name.size() &&
           std::isdigit(static_cast<unsigned char>(raw_name[idx_end])) != 0) {
      ++idx_end;
    }
    if (idx_end == raw_name.size() && idx_end > (us + 1U)) {
      try {
        return std::stoi(raw_name.substr(us + 1U));
      } catch (...) {
        return std::nullopt;
      }
    }
  }
  return std::nullopt;
}

bool tensor_name_looks_raw_mla_head_local(std::string raw_name) {
  raw_name = lower_copy_local(std::move(raw_name));
  if (raw_name.empty() || tensor_name_is_aux_parent_local(raw_name)) {
    return false;
  }
  if (raw_name.find("mla_") == std::string::npos) {
    return false;
  }
  return tensor_name_head_index_local(raw_name).has_value();
}

bool sample_tensor_semantics_require_tess_local(
    const Tensor& tensor, const std::string& tensor_name, const std::string& input_dtype,
    const std::optional<InputContract>& input_contract) {
  if (!tensor.semantic.tess.has_value()) {
    return false;
  }
  if (tensor_name_looks_detess_stage_local(tensor_name) ||
      tensor_name_looks_generic_output_local(tensor_name)) {
    return false;
  }
  if (tensor_name_looks_raw_mla_head_local(tensor_name)) {
    return true;
  }

  int h = 0;
  int w = 0;
  int c = 0;
  const bool has_dense_geometry =
      dims_from_tensor_local(tensor, input_contract, &h, &w, &c) && h > 0 && w > 0 && c > 0;
  if (has_dense_geometry && dtype_is_float_like_local(input_dtype)) {
    return false;
  }
  return true;
}

void maybe_reorder_tensors_by_logical_index_local(TensorList* tensors) {
  if (!tensors || tensors->empty()) {
    return;
  }
  const bool all_have_logical_index =
      std::all_of(tensors->begin(), tensors->end(),
                  [](const auto& tensor) { return tensor.route.logical_index >= 0; });
  if (!all_have_logical_index) {
    return;
  }
  std::stable_sort(tensors->begin(), tensors->end(), [](const auto& a, const auto& b) {
    return a.route.logical_index < b.route.logical_index;
  });
}

bool dims_from_mpk_shape_for_input_nhwc_local(const std::vector<std::int64_t>& raw_shape,
                                              int* out_h, int* out_w, int* out_c) {
  if (!out_h || !out_w || !out_c || raw_shape.empty()) {
    return false;
  }
  int n = 1;
  int h = 0;
  int w = 0;
  int c = 0;
  if (raw_shape.size() >= 4U) {
    n = to_non_negative_int_local(raw_shape[raw_shape.size() - 4U]);
    h = to_non_negative_int_local(raw_shape[raw_shape.size() - 3U]);
    w = to_non_negative_int_local(raw_shape[raw_shape.size() - 2U]);
    c = to_non_negative_int_local(raw_shape[raw_shape.size() - 1U]);
  } else if (raw_shape.size() == 3U) {
    h = to_non_negative_int_local(raw_shape[0]);
    w = to_non_negative_int_local(raw_shape[1]);
    c = to_non_negative_int_local(raw_shape[2]);
  } else if (raw_shape.size() == 2U) {
    h = to_non_negative_int_local(raw_shape[0]);
    w = to_non_negative_int_local(raw_shape[1]);
    c = 1;
  } else {
    h = 1;
    w = to_non_negative_int_local(raw_shape[0]);
    c = 1;
  }
  if (n <= 0) {
    n = 1;
  }
  (void)n;
  if (h <= 0 || w <= 0 || c <= 0) {
    return false;
  }
  *out_h = h;
  *out_w = w;
  *out_c = c;
  return true;
}

// Segment Anything IoU predictions are a [1, K] vector of K channels at one pixel. The
// generic rank-2 reading ([H, W] with one channel) stays unchanged elsewhere.
bool dims_from_mpk_shape_local(const std::vector<std::int64_t>& raw_shape, int* out_h, int* out_w,
                               int* out_c, bool vector_heads) {
  if (vector_heads && raw_shape.size() == 2U && raw_shape[0] == 1 && raw_shape[1] > 0 &&
      raw_shape[1] <= std::numeric_limits<int>::max() && out_h && out_w && out_c) {
    *out_h = 1;
    *out_w = 1;
    *out_c = static_cast<int>(raw_shape[1]);
    return true;
  }
  return dims_from_mpk_shape_for_input_nhwc_local(raw_shape, out_h, out_w, out_c);
}

bool dims_from_mpk_tess_slice_shape_local(const std::vector<std::int64_t>& slice_shape, int* out_h,
                                          int* out_w, int* out_c) {
  if (!out_h || !out_w || !out_c) {
    return false;
  }
  int d = 1;
  int h = 0;
  int w = 0;
  int c = 0;
  if (slice_shape.size() == 4U) {
    d = to_non_negative_int_local(slice_shape[0]);
    h = to_non_negative_int_local(slice_shape[1]);
    w = to_non_negative_int_local(slice_shape[2]);
    c = to_non_negative_int_local(slice_shape[3]);
  } else if (slice_shape.size() == 3U) {
    d = 1;
    h = to_non_negative_int_local(slice_shape[0]);
    w = to_non_negative_int_local(slice_shape[1]);
    c = to_non_negative_int_local(slice_shape[2]);
  } else {
    return false;
  }
  if (d <= 0) {
    d = 1;
  }
  (void)d;
  if (h <= 0 || w <= 0 || c <= 0) {
    return false;
  }
  *out_h = h;
  *out_w = w;
  *out_c = c;
  return true;
}

bool kernel_is_detess_like_local(const std::string& kernel_kind) {
  const std::string token = lower_copy_local(kernel_kind);
  if (token.find("detessdequant") != std::string::npos) {
    return false;
  }
  return token.find("detessellate") != std::string::npos || token == "detess" ||
         token.find("detessellation") != std::string::npos ||
         token.find("detess_") != std::string::npos;
}

bool kernel_is_dequant_like_local(const std::string& kernel_kind) {
  const std::string token = lower_copy_local(kernel_kind);
  return token.find("dequant") != std::string::npos;
}

std::string stage_identity_token_local(const MpkPluginIoContract& plugin) {
  std::string token = plugin.kernel;
  if (!plugin.name.empty()) {
    if (!token.empty()) {
      token.push_back('|');
    }
    token += plugin.name;
  }
  if (!plugin.plugin_id.empty()) {
    if (!token.empty()) {
      token.push_back('|');
    }
    token += plugin.plugin_id;
  }
  if (!plugin.executable.empty()) {
    if (!token.empty()) {
      token.push_back('|');
    }
    token += plugin.executable;
  }
  return token;
}

bool stage_is_detess_like_local(const MpkPluginIoContract& plugin) {
  return kernel_is_detess_like_local(stage_identity_token_local(plugin));
}

bool stage_is_dequant_like_local(const MpkPluginIoContract& plugin) {
  return kernel_is_dequant_like_local(stage_identity_token_local(plugin));
}

bool stage_is_boxdecode_like_local(const MpkPluginIoContract& plugin) {
  const std::string token = lower_copy_local(stage_identity_token_local(plugin));
  return token.find("boxdecode") != std::string::npos ||
         token.find("objectdecode") != std::string::npos;
}

bool stage_preserves_score_domain_local(const MpkPluginIoContract& plugin) {
  const std::string kernel = lower_copy_local(plugin.kernel);
  const std::string processor = lower_copy_local(plugin.processor);
  if (processor != "ev74") {
    return false;
  }
  if (kernel == "cast" || kernel == "cast_transform") {
    return plugin.input_tensors.size() == 1U && plugin.output_tensors.size() == 1U;
  }
  if (kernel == "pass_through" || kernel == "passthrough") {
    return !plugin.input_tensors.empty() &&
           plugin.input_tensors.size() == plugin.output_tensors.size();
  }
  return false;
}

bool stage_is_typed_sigmoid_local(const MpkPluginIoContract& plugin) {
  const std::string kernel = lower_copy_local(plugin.kernel);
  const std::string processor = lower_copy_local(plugin.processor);
  return processor == "ev74" && (kernel == "sigmoid" || kernel == "sigmoid_transform") &&
         plugin.input_tensors.size() == 1U && plugin.output_tensors.size() == 1U;
}

bool stage_is_typed_dequant_local(const MpkPluginIoContract& plugin) {
  const std::string kernel = lower_copy_local(plugin.kernel);
  const std::string processor = lower_copy_local(plugin.processor);
  return processor == "ev74" &&
         (kernel == "dequant" || kernel == "dequantize" || kernel == "dequant_transform" ||
          kernel == "dequantization_transform") &&
         plugin.input_tensors.size() == 1U && plugin.output_tensors.size() == 1U;
}

bool stage_is_typed_detess_local(const MpkPluginIoContract& plugin) {
  const std::string kernel = lower_copy_local(plugin.kernel);
  const std::string processor = lower_copy_local(plugin.processor);
  return processor == "ev74" &&
         (kernel == "detess" || kernel == "detessellate" || kernel == "detess_transform" ||
          kernel == "detessellation_transform") &&
         plugin.input_tensors.size() == 1U && plugin.output_tensors.size() == 1U;
}

bool stage_is_domain_preserving_layout_view_local(const MpkPluginIoContract& plugin) {
  const std::string kernel = lower_copy_local(plugin.kernel);
  const std::string processor = lower_copy_local(plugin.processor);
  const bool typed_processor = processor == "ev74";
  const bool one_to_one = plugin.input_tensors.size() == 1U && plugin.output_tensors.size() == 1U;
  const bool exact_layout_kernel =
      kernel == "detess" || kernel == "detessellate" || kernel == "detess_transform" ||
      kernel == "detessellation_transform" || kernel == "slice" || kernel == "slice_transform" ||
      kernel == "reshape" || kernel == "reshape_transform" || kernel == "flatten" ||
      kernel == "flatten_transform" || kernel == "batchflatten" || kernel == "batch_flatten" ||
      kernel == "transpose" || kernel == "transpose_transform" || kernel == "permute" ||
      kernel == "permute_transform" || kernel == "squeeze" || kernel == "squeeze_transform";
  return typed_processor && one_to_one && exact_layout_kernel;
}

enum class BoxDecodeTensorRoleLocal {
  Unknown = 0,
  Regression,
  Score,
  Angle,
};

enum class BoxDecodeScoreDomainLocal {
  Unknown = 0,
  Probability,
  Logit,
};

struct BoxDecodeTensorLineageFactsLocal {
  BoxDecodeTensorRoleLocal role = BoxDecodeTensorRoleLocal::Unknown;
  BoxDecodeScoreDomainLocal score_domain = BoxDecodeScoreDomainLocal::Unknown;
  std::optional<int> head_index;
  std::optional<BoxDecodeSourceStorageKind> source_storage_kind;
  std::optional<std::array<int, 3>> dense_source_hwc;
  std::optional<std::array<int, 3>> logical_slice_hwc;
  std::optional<std::array<int, 3>> packed_frame_hwc;
  std::optional<std::array<int, 3>> detess_slice;
  std::optional<std::array<int, 3>> detess_transport_input_hwc;
  std::optional<std::uint64_t> detess_transport_size_bytes;
  std::optional<std::uint64_t> source_size_bytes;
  std::optional<std::string> source_dtype;
  std::optional<double> dq_scale;
  std::optional<std::int64_t> dq_zp;
};

std::string
synthesize_boxdecode_tensor_name_from_lineage_local(const BoxDecodeTensorLineageFactsLocal& facts) {
  if (!facts.head_index.has_value()) {
    return {};
  }
  switch (facts.role) {
  case BoxDecodeTensorRoleLocal::Angle:
    return "angle_" + std::to_string(*facts.head_index);
  case BoxDecodeTensorRoleLocal::Regression:
    return "bbox_" + std::to_string(*facts.head_index);
  case BoxDecodeTensorRoleLocal::Score:
    if (facts.score_domain == BoxDecodeScoreDomainLocal::Probability) {
      return "class_prob_" + std::to_string(*facts.head_index);
    }
    if (facts.score_domain == BoxDecodeScoreDomainLocal::Logit) {
      return "class_logit_" + std::to_string(*facts.head_index);
    }
    return {};
  case BoxDecodeTensorRoleLocal::Unknown:
  default:
    return {};
  }
}

bool boxdecode_tensor_has_semantic_name_local(const BoxDecodeTensorStaticContract& tensor) {
  return classify_boxdecode_tensor_semantics_from_name_local(tensor.logical_name).has_value() ||
         classify_boxdecode_tensor_semantics_from_name_local(tensor.backend_name).has_value() ||
         classify_boxdecode_tensor_semantics_from_name_local(tensor.source_segment_name)
             .has_value();
}

void maybe_restore_boxdecode_semantic_names_from_lineage_local(
    BoxDecodeStaticContract* contract,
    const std::vector<BoxDecodeTensorLineageFactsLocal>& lineage_facts) {
  if (!contract || contract->tensors.size() != lineage_facts.size()) {
    return;
  }
  for (std::size_t i = 0; i < contract->tensors.size(); ++i) {
    auto& tensor = contract->tensors[i];
    if (boxdecode_tensor_has_semantic_name_local(tensor)) {
      continue;
    }
    const std::string synthesized =
        synthesize_boxdecode_tensor_name_from_lineage_local(lineage_facts[i]);
    if (synthesized.empty()) {
      continue;
    }
    tensor.logical_name = synthesized;
    tensor.backend_name = synthesized;
    if (i < contract->tensor_names.size()) {
      contract->tensor_names[i] = synthesized;
    }
  }
}

void maybe_restore_grouped_role_semantic_names_from_structure_local(
    BoxDecodeStaticContract* contract) {
  if (!contract ||
      (contract->decode_type != BoxDecodeType::YoloV8 &&
       !decode_type_is_yolov26_family_local(contract->decode_type)) ||
      !contract_looks_grouped_by_role_yolov8_local(*contract) || contract->tensors.empty() ||
      (contract->tensors.size() % 2U) != 0U) {
    return;
  }

  bool all_unclassified = true;
  for (const auto& tensor : contract->tensors) {
    if (boxdecode_tensor_has_semantic_name_local(tensor)) {
      all_unclassified = false;
      break;
    }
  }
  if (!all_unclassified) {
    return;
  }

  const std::size_t heads = contract->tensors.size() / 2U;
  for (std::size_t i = 0; i < heads; ++i) {
    const std::string bbox_name = "bbox_" + std::to_string(i);
    contract->tensors[i].logical_name = bbox_name;
    contract->tensors[i].backend_name = bbox_name;
    if (i < contract->tensor_names.size()) {
      contract->tensor_names[i] = bbox_name;
    }

    const bool score_is_probability =
        contract->quant_needed && !decode_type_is_yolov26_family_local(contract->decode_type);
    const std::string score_name =
        std::string(score_is_probability ? "class_prob_" : "class_logit_") + std::to_string(i);
    contract->tensors[i + heads].logical_name = score_name;
    contract->tensors[i + heads].backend_name = score_name;
    if ((i + heads) < contract->tensor_names.size()) {
      contract->tensor_names[i + heads] = score_name;
    }
  }
}

std::uint64_t output_key_local(std::size_t plugin_index, int output_index) {
  return (static_cast<std::uint64_t>(plugin_index) << 32U) |
         static_cast<std::uint32_t>(output_index + 1);
}

const MpkTensorContract* pick_stage_output_for_input_local(const MpkPluginIoContract& stage,
                                                           int input_index, int* output_index) {
  if (output_index) {
    *output_index = -1;
  }
  if (stage.output_tensors.empty()) {
    return nullptr;
  }
  if (stage.output_tensors.size() == 1U) {
    if (output_index) {
      *output_index = 0;
    }
    return &stage.output_tensors.front();
  }
  if (input_index >= 0 && static_cast<std::size_t>(input_index) < stage.output_tensors.size()) {
    if (output_index) {
      *output_index = input_index;
    }
    return &stage.output_tensors[static_cast<std::size_t>(input_index)];
  }
  if (output_index) {
    *output_index = 0;
  }
  return &stage.output_tensors.front();
}

const MpkTensorContract* pick_stage_input_for_index_local(const MpkPluginIoContract& stage,
                                                          int input_index) {
  if (stage.input_tensors.empty()) {
    return nullptr;
  }
  if (stage.input_tensors.size() == 1U) {
    return &stage.input_tensors.front();
  }
  if (input_index >= 0 && static_cast<std::size_t>(input_index) < stage.input_tensors.size()) {
    return &stage.input_tensors[static_cast<std::size_t>(input_index)];
  }
  return &stage.input_tensors.front();
}

bool assign_unique_int_local(std::optional<int>* slot, int value, std::string* error_message,
                             const std::string& message) {
  if (!slot) {
    return false;
  }
  if (!slot->has_value()) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool assign_unique_double_local(std::optional<double>* slot, double value,
                                std::string* error_message, const std::string& message) {
  if (!slot) {
    return false;
  }
  if (!slot->has_value()) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool assign_unique_int64_local(std::optional<std::int64_t>* slot, std::int64_t value,
                               std::string* error_message, const std::string& message) {
  if (!slot) {
    return false;
  }
  if (!slot->has_value()) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool assign_unique_role_local(BoxDecodeTensorRoleLocal* slot, BoxDecodeTensorRoleLocal value,
                              std::string* error_message, const std::string& message) {
  if (!slot || value == BoxDecodeTensorRoleLocal::Unknown) {
    return true;
  }
  if (*slot == BoxDecodeTensorRoleLocal::Unknown) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool assign_unique_score_domain_local(BoxDecodeScoreDomainLocal* slot,
                                      BoxDecodeScoreDomainLocal value, std::string* error_message,
                                      const std::string& message) {
  if (!slot || value == BoxDecodeScoreDomainLocal::Unknown) {
    return true;
  }
  if (*slot == BoxDecodeScoreDomainLocal::Unknown) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool maybe_record_boxdecode_score_domain_from_name_local(BoxDecodeTensorLineageFactsLocal* facts,
                                                         const std::string& raw_name,
                                                         bool sigmoid_applied,
                                                         std::string* error_message,
                                                         const std::string& conflict_prefix) {
  if (!facts || raw_name.empty()) {
    return true;
  }
  const auto semantic = classify_boxdecode_tensor_semantics_from_name_local(raw_name);
  if (!semantic.has_value() || semantic->first != BoxDecodeTensorRoleLocal::Score) {
    return true;
  }
  const bool probability = tensor_name_looks_class_prob_local(raw_name);
  const bool logit = tensor_name_looks_class_logit_local(raw_name);
  if (probability && logit) {
    set_error(error_message,
              conflict_prefix + " contains both probability and logit semantics in one name");
    return false;
  }
  if (!probability && !logit) {
    return true;
  }
  BoxDecodeScoreDomainLocal domain =
      probability ? BoxDecodeScoreDomainLocal::Probability : BoxDecodeScoreDomainLocal::Logit;
  if (sigmoid_applied) {
    if (domain != BoxDecodeScoreDomainLocal::Probability) {
      set_error(error_message,
                conflict_prefix + " exposes logit semantics after a typed Sigmoid transition");
      return false;
    }
    domain = BoxDecodeScoreDomainLocal::Logit;
  }
  return assign_unique_score_domain_local(
      &facts->score_domain, domain, error_message,
      conflict_prefix + " resolved conflicting score domains on one value-preserving MPK branch");
}

bool maybe_record_boxdecode_tensor_semantics_from_name_local(
    BoxDecodeTensorLineageFactsLocal* facts, const std::string& raw_name,
    std::string* error_message, const std::string& conflict_prefix) {
  if (!facts || raw_name.empty()) {
    return true;
  }
  const auto classified = classify_boxdecode_tensor_semantics_from_name_local(raw_name);
  if (!classified.has_value()) {
    return true;
  }
  const auto [role, head_index] = *classified;
  if (!assign_unique_role_local(&facts->role, role, error_message,
                                conflict_prefix +
                                    " resolved conflicting tensor roles on one MPK branch")) {
    return false;
  }
  if (!assign_unique_int_local(&facts->head_index, head_index, error_message,
                               conflict_prefix +
                                   " resolved conflicting tensor head indices on one MPK branch")) {
    return false;
  }
  return true;
}

bool maybe_record_boxdecode_semantics_and_domain_from_name_local(
    BoxDecodeTensorLineageFactsLocal* facts, const std::string& raw_name, bool sigmoid_applied,
    std::string* error_message, const std::string& conflict_prefix) {
  return maybe_record_boxdecode_tensor_semantics_from_name_local(facts, raw_name, error_message,
                                                                 conflict_prefix) &&
         maybe_record_boxdecode_score_domain_from_name_local(facts, raw_name, sigmoid_applied,
                                                             error_message, conflict_prefix);
}

bool assign_unique_slice_local(std::optional<std::array<int, 3>>* slot,
                               const std::array<int, 3>& value, std::string* error_message,
                               const std::string& message) {
  if (!slot) {
    return false;
  }
  if (!slot->has_value()) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool assign_unique_uint64_local(std::optional<std::uint64_t>* slot, std::uint64_t value,
                                std::string* error_message, const std::string& message) {
  if (!slot) {
    return false;
  }
  if (!slot->has_value()) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool assign_unique_source_storage_kind_local(std::optional<BoxDecodeSourceStorageKind>* slot,
                                             BoxDecodeSourceStorageKind value,
                                             std::string* error_message,
                                             const std::string& message) {
  if (!slot) {
    return false;
  }
  if (!slot->has_value()) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool assign_unique_string_local(std::optional<std::string>* slot, const std::string& value,
                                std::string* error_message, const std::string& message) {
  if (!slot || value.empty()) {
    return true;
  }
  if (!slot->has_value()) {
    *slot = value;
    return true;
  }
  if (*slot == value) {
    return true;
  }
  set_error(error_message, message);
  return false;
}

bool slice_begin_is_zero_or_empty_local(const MpkPluginIoContract& stage) {
  return stage.slice_begin.empty() ||
         std::all_of(stage.slice_begin.begin(), stage.slice_begin.end(),
                     [](std::int64_t v) { return v == 0; });
}

bool logical_slice_hwc_from_stage_local(const MpkPluginIoContract& stage,
                                        std::array<int, 3>* out_hwc, std::string* error_message,
                                        bool vector_heads = false) {
  if (!out_hwc) {
    return false;
  }
  std::vector<std::int64_t> declared_shape =
      !stage.slice_shape.empty() ? stage.slice_shape : stage.out_shape_raw;
  if (declared_shape.empty() && !stage.slice_end.empty()) {
    declared_shape = stage.slice_end;
    if (!stage.slice_begin.empty()) {
      if (stage.slice_begin.size() != declared_shape.size()) {
        set_error(error_message, "boxdecode dense slice begin/end ranks do not match");
        return false;
      }
      for (std::size_t i = 0; i < declared_shape.size(); ++i) {
        declared_shape[i] -= stage.slice_begin[i];
      }
    }
  }

  int h = 0;
  int w = 0;
  int c = 0;
  if (!dims_from_mpk_shape_local(declared_shape, &h, &w, &c, vector_heads)) {
    set_error(error_message, "boxdecode dense slice has an invalid declared output shape");
    return false;
  }
  if (!stage.slice_end.empty()) {
    if (!stage.slice_begin.empty() && stage.slice_begin.size() != stage.slice_end.size()) {
      set_error(error_message, "boxdecode dense slice begin/end ranks do not match");
      return false;
    }
    std::vector<std::int64_t> extent = stage.slice_end;
    if (!stage.slice_begin.empty()) {
      for (std::size_t i = 0; i < extent.size(); ++i) {
        extent[i] -= stage.slice_begin[i];
      }
    }
    int extent_h = 0;
    int extent_w = 0;
    int extent_c = 0;
    if (!dims_from_mpk_shape_local(extent, &extent_h, &extent_w, &extent_c, vector_heads) ||
        extent_h != h || extent_w != w || extent_c != c) {
      set_error(error_message,
                "boxdecode dense slice output shape conflicts with its begin/end extent");
      return false;
    }
  }
  *out_hwc = {h, w, c};
  return true;
}

std::string tensor_dtype_token_local(const MpkTensorContract* tensor) {
  if (!tensor) {
    return {};
  }
  if (!tensor->logical_dtype.empty()) {
    return normalize_mpk_dtype_token_local(tensor->logical_dtype);
  }
  if (!tensor->dtype.empty()) {
    return normalize_mpk_dtype_token_local(tensor->dtype);
  }
  return {};
}

bool dense_hwc_source_fact_from_mpk_tensor_local(const MpkTensorContract* tensor,
                                                 std::array<int, 3>* out_hwc,
                                                 std::uint64_t* out_size_bytes,
                                                 std::string* out_dtype,
                                                 bool vector_heads = false) {
  if (!tensor || !out_hwc) {
    return false;
  }

  // Rank-2 packed extents such as [1, 102400] are transport spans, not HWC storage.
  if (tensor->shape_semantics == MpkShapeSemantics::PackedExtent) {
    return false;
  }

  const std::string dtype = tensor_dtype_token_local(tensor);
  const int elem_bytes = dtype_size_bytes_local(dtype);
  if (elem_bytes <= 0) {
    return false;
  }

  auto try_shape = [&](const std::vector<std::int64_t>& shape, std::array<int, 3>* hwc,
                       std::uint64_t* size_bytes) -> bool {
    if ((shape.size() < 3U && !(vector_heads && shape.size() == 2U)) || !hwc || !size_bytes) {
      return false;
    }
    int h = 0;
    int w = 0;
    int c = 0;
    if (!dims_from_mpk_shape_local(shape, &h, &w, &c, vector_heads) ||
        (shape.size() == 2U && h * w != 1)) {
      return false;
    }
    const auto expected = static_cast<std::uint64_t>(h) * static_cast<std::uint64_t>(w) *
                          static_cast<std::uint64_t>(c) * static_cast<std::uint64_t>(elem_bytes);
    if (tensor->size_bytes > 0U && static_cast<std::uint64_t>(tensor->size_bytes) != expected) {
      return false;
    }
    *hwc = {h, w, c};
    *size_bytes =
        tensor->size_bytes > 0U ? static_cast<std::uint64_t>(tensor->size_bytes) : expected;
    return true;
  };

  std::array<int, 3> hwc{};
  std::uint64_t size_bytes = 0U;
  // This helper describes the physical source storage. Prefer the MPK/transport
  // shape and only fall back to logical_shape when that is the only byte-consistent
  // HWC fact. Some slice MPKs carry a smaller logical_shape on the producer tensor;
  // using it here would shrink the source byte span and make BoxDecode validate
  // against the sliced view instead of the dense physical HWC buffer.
  if (!try_shape(tensor->mpk_shape, &hwc, &size_bytes) &&
      !try_shape(tensor->logical_shape, &hwc, &size_bytes)) {
    return false;
  }

  *out_hwc = hwc;
  if (out_size_bytes) {
    *out_size_bytes = size_bytes;
  }
  if (out_dtype) {
    *out_dtype = dtype;
  }
  return true;
}

std::string detess_transport_dtype_token_local(const MpkPluginIoContract& stage,
                                               const MpkTensorContract* input_tensor) {
  if (!stage.frame_type.empty()) {
    return normalize_mpk_dtype_token_local(stage.frame_type);
  }
  if (!stage.canonical_input_dtype.empty()) {
    return normalize_mpk_dtype_token_local(stage.canonical_input_dtype);
  }
  if (input_tensor) {
    if (!input_tensor->logical_dtype.empty()) {
      return normalize_mpk_dtype_token_local(input_tensor->logical_dtype);
    }
    if (!input_tensor->dtype.empty()) {
      return normalize_mpk_dtype_token_local(input_tensor->dtype);
    }
  }
  if (!stage.canonical_output_dtype.empty()) {
    return normalize_mpk_dtype_token_local(stage.canonical_output_dtype);
  }
  return {};
}

std::optional<std::pair<std::array<int, 3>, std::uint64_t>>
detess_transport_input_hwc_from_mpk_local(const MpkPluginIoContract& stage,
                                          const MpkTensorContract* input_tensor,
                                          std::string* error_message) {
  if (!stage_is_detess_like_local(stage)) {
    return std::nullopt;
  }
  if (!input_tensor) {
    set_error(error_message,
              "boxdecode model-managed contract requires detess input tensor transport facts");
    return std::nullopt;
  }
  if (input_tensor->size_bytes == 0U) {
    set_error(error_message,
              "boxdecode model-managed contract requires non-zero detess input tensor size");
    return std::nullopt;
  }
  int h = 0;
  int w = 0;
  int logical_c = 0;
  if (!dims_from_mpk_shape_for_input_nhwc_local(detess_runtime_frame_shape(stage), &h, &w,
                                                &logical_c)) {
    set_error(error_message,
              "boxdecode model-managed contract requires detess frame_shape transport facts");
    return std::nullopt;
  }
  const std::string dtype = detess_transport_dtype_token_local(stage, input_tensor);
  const int elem_bytes = dtype_size_bytes_local(dtype);
  if (elem_bytes <= 0) {
    set_error(error_message,
              "boxdecode model-managed contract requires detess transport dtype facts");
    return std::nullopt;
  }
  std::uint64_t spatial_bytes = 0U;
  const auto h64 = static_cast<std::uint64_t>(h);
  const auto w64 = static_cast<std::uint64_t>(w);
  const auto elem64 = static_cast<std::uint64_t>(elem_bytes);
  if (h64 == 0U || w64 == 0U || elem64 == 0U ||
      h64 > (std::numeric_limits<std::uint64_t>::max() / w64)) {
    set_error(error_message,
              "boxdecode model-managed contract detess transport byte span overflow");
    return std::nullopt;
  }
  spatial_bytes = h64 * w64;
  if (spatial_bytes > (std::numeric_limits<std::uint64_t>::max() / elem64)) {
    set_error(error_message,
              "boxdecode model-managed contract detess transport byte span overflow");
    return std::nullopt;
  }
  spatial_bytes *= elem64;
  const auto declared_bytes = static_cast<std::uint64_t>(input_tensor->size_bytes);
  if (spatial_bytes == 0U || (declared_bytes % spatial_bytes) != 0U) {
    set_error(error_message,
              "boxdecode model-managed contract detess transport byte span mismatch: MPK detess "
              "input declares " +
                  std::to_string(input_tensor->size_bytes) +
                  " bytes, which is not divisible by frame_shape*dtype bytes " +
                  std::to_string(spatial_bytes));
    return std::nullopt;
  }
  const std::uint64_t physical_c = declared_bytes / spatial_bytes;
  const auto logical_c64 = static_cast<std::uint64_t>(logical_c);
  if (logical_c64 > (std::numeric_limits<std::uint64_t>::max() - 15U)) {
    set_error(error_message,
              "boxdecode model-managed contract detess C16 channel alignment overflow");
    return std::nullopt;
  }
  const std::uint64_t expected_physical_c = ((logical_c64 + 15U) / 16U) * 16U;
  if (physical_c != expected_physical_c) {
    set_error(error_message,
              "boxdecode model-managed contract detess transport byte span does not equal the "
              "exact C16-aligned frame_shape*dtype extent: physical_c=" +
                  std::to_string(physical_c) +
                  " expected_c=" + std::to_string(expected_physical_c));
    return std::nullopt;
  }
  return std::make_pair(std::array<int, 3>{h, w, logical_c}, declared_bytes);
}

std::optional<int> parse_head_index_after_token_local(const std::string& raw_name,
                                                      const char* token) {
  if (!token || !*token) {
    return std::nullopt;
  }
  const std::string lower = lower_copy_local(raw_name);
  const std::string needle = lower_copy_local(token);
  std::size_t pos = lower.find(needle);
  if (pos == std::string::npos) {
    return std::nullopt;
  }
  pos += needle.size();
  if (pos >= lower.size() || !std::isdigit(static_cast<unsigned char>(lower[pos]))) {
    return std::nullopt;
  }
  int value = 0;
  while (pos < lower.size() && std::isdigit(static_cast<unsigned char>(lower[pos]))) {
    value = value * 10 + (lower[pos] - '0');
    ++pos;
  }
  return value;
}

std::optional<std::pair<BoxDecodeTensorRoleLocal, int>>
classify_boxdecode_tensor_semantics_from_name_local(const std::string& raw_name) {
  if (const auto idx = parse_head_index_after_token_local(raw_name, "angle_"))
    return std::make_pair(BoxDecodeTensorRoleLocal::Angle, *idx);
  if (const auto idx = parse_head_index_after_token_local(raw_name, "class_prob_")) {
    return std::make_pair(BoxDecodeTensorRoleLocal::Score, *idx);
  }
  if (const auto idx = parse_head_index_after_token_local(raw_name, "class_probability_")) {
    return std::make_pair(BoxDecodeTensorRoleLocal::Score, *idx);
  }
  if (const auto idx = parse_head_index_after_token_local(raw_name, "class_logit_")) {
    return std::make_pair(BoxDecodeTensorRoleLocal::Score, *idx);
  }
  if (const auto idx = parse_head_index_after_token_local(raw_name, "class_logits_")) {
    return std::make_pair(BoxDecodeTensorRoleLocal::Score, *idx);
  }
  if (const auto idx = parse_head_index_after_token_local(raw_name, "bbox_")) {
    return std::make_pair(BoxDecodeTensorRoleLocal::Regression, *idx);
  }
  if (const auto idx = parse_head_index_after_token_local(raw_name, "reg_")) {
    return std::make_pair(BoxDecodeTensorRoleLocal::Regression, *idx);
  }
  return std::nullopt;
}

std::unordered_map<std::size_t, std::size_t>
build_execution_positions_local(const std::vector<std::size_t>& ordered) {
  std::unordered_map<std::size_t, std::size_t> out;
  out.reserve(ordered.size());
  for (std::size_t pos = 0; pos < ordered.size(); ++pos) {
    out.emplace(ordered[pos], pos);
  }
  return out;
}

std::unordered_map<std::uint64_t, std::vector<const MpkContractEdge*>>
build_outgoing_edges_local(const MpkContract& contract) {
  std::unordered_map<std::uint64_t, std::vector<const MpkContractEdge*>> outgoing;
  outgoing.reserve(contract.edges.size());
  for (const auto& edge : contract.edges) {
    outgoing[output_key_local(edge.src_plugin_index, edge.src_output_index)].push_back(&edge);
  }
  return outgoing;
}

std::optional<std::pair<std::size_t, int>> resolve_boxdecode_tensor_source_local(
    const MpkContract& contract,
    const std::unordered_map<std::size_t, std::size_t>& execution_positions,
    const MpkTensorContract& logical_output, std::size_t mla_pos, std::size_t terminal_pos) {
  const std::string want_name =
      !logical_output.name.empty() ? logical_output.name : logical_output.segment_name;
  const std::string want_segment =
      !logical_output.segment_name.empty() ? logical_output.segment_name : logical_output.name;
  auto find_best = [&](const std::string& needle) -> std::optional<std::pair<std::size_t, int>> {
    if (needle.empty()) {
      return std::nullopt;
    }
    std::optional<std::pair<std::size_t, int>> best;
    std::size_t best_pos = std::numeric_limits<std::size_t>::max();
    for (std::size_t plugin_index = 0; plugin_index < contract.plugins.size(); ++plugin_index) {
      const auto pos_it = execution_positions.find(plugin_index);
      if (pos_it == execution_positions.end()) {
        continue;
      }
      if (pos_it->second < mla_pos || pos_it->second > terminal_pos) {
        continue;
      }
      const auto& plugin = contract.plugins[plugin_index];
      for (std::size_t oi = 0; oi < plugin.output_tensors.size(); ++oi) {
        const auto& output = plugin.output_tensors[oi];
        const bool match = (!output.name.empty() && output.name == needle) ||
                           (!output.segment_name.empty() && output.segment_name == needle);
        if (!match) {
          continue;
        }
        if (!best.has_value() || pos_it->second < best_pos) {
          best = std::make_pair(plugin_index, static_cast<int>(oi));
          best_pos = pos_it->second;
        }
      }
    }
    return best;
  };

  if (const auto by_name = find_best(want_name)) {
    return by_name;
  }
  if (want_segment != want_name) {
    return find_best(want_segment);
  }
  return std::nullopt;
}

std::optional<int> resolve_boxdecode_terminal_input_index_local(
    const MpkContract& contract,
    const std::unordered_map<std::size_t, std::size_t>& execution_positions,
    const std::unordered_map<std::uint64_t, std::vector<const MpkContractEdge*>>& outgoing_edges,
    std::size_t source_plugin_index, int source_output_index, std::size_t terminal_plugin_index,
    std::size_t terminal_pos, std::string* error_message) {
  std::queue<std::pair<std::size_t, int>> pending;
  std::unordered_set<std::uint64_t> visited;
  std::optional<int> resolved_input_index;
  pending.emplace(source_plugin_index, source_output_index);

  while (!pending.empty()) {
    const auto [plugin_index, output_index] = pending.front();
    pending.pop();
    const auto visit_key = output_key_local(plugin_index, output_index);
    if (!visited.insert(visit_key).second) {
      continue;
    }
    const auto outgoing_it = outgoing_edges.find(visit_key);
    if (outgoing_it == outgoing_edges.end()) {
      continue;
    }
    for (const auto* edge : outgoing_it->second) {
      if (!edge || edge->dst_plugin_index >= contract.plugins.size()) {
        continue;
      }
      if (edge->dst_plugin_index == terminal_plugin_index) {
        if (edge->dst_input_index < 0) {
          set_error(error_message,
                    "boxdecode MPK terminal edge is missing dst_input_index routing");
          return std::nullopt;
        }
        if (resolved_input_index.has_value() && *resolved_input_index != edge->dst_input_index) {
          set_error(error_message,
                    "boxdecode MPK branch routes to multiple terminal input indices");
          return std::nullopt;
        }
        resolved_input_index = edge->dst_input_index;
        continue;
      }

      const auto pos_it = execution_positions.find(edge->dst_plugin_index);
      if (pos_it == execution_positions.end() || pos_it->second >= terminal_pos) {
        continue;
      }
      int next_output_index = -1;
      const auto& consumer = contract.plugins[edge->dst_plugin_index];
      if (pick_stage_output_for_input_local(consumer, edge->dst_input_index, &next_output_index) &&
          next_output_index >= 0) {
        pending.emplace(edge->dst_plugin_index, next_output_index);
      }
    }
  }
  return resolved_input_index;
}

std::optional<std::pair<std::vector<int>, std::vector<std::size_t>>>
resolve_boxdecode_terminal_order_local(
    const MpkContract& contract,
    const std::unordered_map<std::size_t, std::size_t>& execution_positions,
    const std::unordered_map<std::uint64_t, std::vector<const MpkContractEdge*>>& outgoing_edges,
    const std::vector<std::pair<std::size_t, int>>& roots,
    std::optional<std::size_t> terminal_plugin_index, std::size_t terminal_pos,
    std::string* error_message) {
  std::vector<int> terminal_inputs;
  std::vector<std::size_t> consumer_order;
  terminal_inputs.reserve(roots.size());
  if (!terminal_plugin_index.has_value()) {
    for (std::size_t i = 0; i < roots.size(); ++i) {
      terminal_inputs.push_back(static_cast<int>(i));
    }
    return std::make_pair(std::move(terminal_inputs), std::move(consumer_order));
  }

  consumer_order.assign(roots.size(), roots.size());
  for (std::size_t i = 0; i < roots.size(); ++i) {
    const auto input_index = resolve_boxdecode_terminal_input_index_local(
        contract, execution_positions, outgoing_edges, roots[i].first, roots[i].second,
        *terminal_plugin_index, terminal_pos, error_message);
    if (!input_index.has_value()) {
      if (error_message && error_message->empty()) {
        *error_message =
            "boxdecode MPK could not route every MLA logical output to a terminal input";
      }
      return std::nullopt;
    }
    if (*input_index < 0 || static_cast<std::size_t>(*input_index) >= consumer_order.size() ||
        consumer_order[static_cast<std::size_t>(*input_index)] != roots.size()) {
      set_error(error_message,
                "boxdecode MPK terminal input routing must be unique and contiguous");
      return std::nullopt;
    }
    terminal_inputs.push_back(*input_index);
    consumer_order[static_cast<std::size_t>(*input_index)] = i;
  }
  if (std::any_of(consumer_order.begin(), consumer_order.end(),
                  [&](std::size_t index) { return index == roots.size(); })) {
    set_error(error_message,
              "boxdecode MPK terminal input routing must cover every logical output");
    return std::nullopt;
  }
  return std::make_pair(std::move(terminal_inputs), std::move(consumer_order));
}

std::optional<BoxDecodeTensorLineageFactsLocal> collect_boxdecode_tensor_lineage_facts_local(
    const MpkContract& contract,
    const std::unordered_map<std::size_t, std::size_t>& execution_positions,
    const std::unordered_map<std::uint64_t, std::vector<const MpkContractEdge*>>& outgoing_edges,
    std::size_t source_plugin_index, int source_output_index,
    std::optional<std::size_t> terminal_plugin_index, int expected_terminal_input_index,
    std::size_t terminal_pos, std::string* error_message, bool vector_heads = false) {
  BoxDecodeTensorLineageFactsLocal facts;
  auto inspect_stage_io = [&](const MpkPluginIoContract& stage,
                              const MpkTensorContract* input_tensor,
                              const MpkTensorContract* output_tensor)
      -> std::optional<BoxDecodeTensorLineageFactsLocal> {
    auto record_dense_hwc_source = [&](const MpkTensorContract* tensor) -> bool {
      std::array<int, 3> hwc{};
      std::uint64_t size_bytes = 0U;
      std::string dtype;
      if (!dense_hwc_source_fact_from_mpk_tensor_local(tensor, &hwc, &size_bytes, &dtype,
                                                       vector_heads)) {
        return true;
      }

      if (!assign_unique_source_storage_kind_local(
              &facts.source_storage_kind, BoxDecodeSourceStorageKind::DenseHwcPhysical,
              error_message, "boxdecode MPK branch has conflicting source storage facts")) {
        return false;
      }
      if (!assign_unique_slice_local(&facts.dense_source_hwc, hwc, error_message,
                                     "boxdecode MPK branch has conflicting dense HWC source "
                                     "facts")) {
        return false;
      }
      if (!assign_unique_uint64_local(&facts.source_size_bytes, size_bytes, error_message,
                                      "boxdecode MPK branch has conflicting source byte-span "
                                      "facts")) {
        return false;
      }
      return assign_unique_string_local(&facts.source_dtype, dtype, error_message,
                                        "boxdecode MPK branch has conflicting source dtype facts");
    };

    if (stage_is_typed_detess_local(stage)) {
      if (!stage.has_cblock || !stage.has_align_c16) {
        set_error(error_message,
                  "boxdecode direct source requires explicit MPK detess cblock/align_c16 facts");
        return std::nullopt;
      }

      int frame_h = 0;
      int frame_w = 0;
      int frame_c = 0;
      if (!dims_from_mpk_shape_for_input_nhwc_local(detess_runtime_frame_shape(stage), &frame_h,
                                                    &frame_w, &frame_c)) {
        set_error(error_message, "boxdecode direct source requires MPK detess frame_shape facts");
        return std::nullopt;
      }

      int slice_h = 0;
      int slice_w = 0;
      int slice_c = 0;
      if (!dims_from_mpk_tess_slice_shape_local(stage.slice_shape, &slice_h, &slice_w, &slice_c)) {
        set_error(error_message,
                  "boxdecode tessellated route requires explicit detess slice facts for every "
                  "upstream tensor");
        return std::nullopt;
      }
      if (!assign_unique_slice_local(
              &facts.detess_slice, {slice_w, slice_h, slice_c}, error_message,
              "boxdecode model-managed contract resolved conflicting detess slice facts on one "
              "MPK branch")) {
        return std::nullopt;
      }

      if (stage.cblock) {
        if (!stage.align_c16) {
          set_error(error_message,
                    "boxdecode packed/cblock source requires MPK detess align_c16=true");
          return std::nullopt;
        }
        if (!assign_unique_source_storage_kind_local(
                &facts.source_storage_kind, BoxDecodeSourceStorageKind::PackedCBlock, error_message,
                "boxdecode MPK branch has conflicting source storage facts") ||
            !assign_unique_slice_local(&facts.packed_frame_hwc, {frame_h, frame_w, frame_c},
                                       error_message,
                                       "boxdecode MPK branch has conflicting packed frame facts")) {
          return std::nullopt;
        }
      } else {
        // cblock=false keeps pixels HWC within each MLA tile instead of
        // transposing 16-channel blocks ahead of the pixel plane. It is still
        // a tiled source, and align_c16 pads the final channel tile.
        if (!stage.align_c16) {
          set_error(error_message,
                    "boxdecode packed HWC C16 source requires MPK detess align_c16=true");
          return std::nullopt;
        }
        if (!assign_unique_source_storage_kind_local(
                &facts.source_storage_kind, BoxDecodeSourceStorageKind::PackedHwcC16, error_message,
                "boxdecode MPK branch has conflicting source storage facts") ||
            !assign_unique_slice_local(
                &facts.packed_frame_hwc, {frame_h, frame_w, frame_c}, error_message,
                "boxdecode MPK branch has conflicting packed HWC frame facts")) {
          return std::nullopt;
        }
      }
      if (input_tensor && input_tensor->size_bytes > 0U && !stage.frame_shape.empty()) {
        const auto transport =
            detess_transport_input_hwc_from_mpk_local(stage, input_tensor, error_message);
        if (!transport.has_value()) {
          return std::nullopt;
        }
        if (!assign_unique_slice_local(
                &facts.detess_transport_input_hwc, transport->first, error_message,
                "boxdecode model-managed contract resolved conflicting detess transport input "
                "shapes on one MPK branch")) {
          return std::nullopt;
        }
        if (!assign_unique_uint64_local(
                &facts.detess_transport_size_bytes, transport->second, error_message,
                "boxdecode model-managed contract resolved conflicting detess transport byte "
                "spans on one MPK branch")) {
          return std::nullopt;
        }
      }
      const std::string dtype = detess_transport_dtype_token_local(stage, input_tensor);
      if (!assign_unique_string_local(&facts.source_dtype, dtype, error_message,
                                      "boxdecode MPK branch has conflicting source dtype facts")) {
        return std::nullopt;
      }
      if (input_tensor && input_tensor->size_bytes > 0U) {
        if (!assign_unique_uint64_local(
                &facts.source_size_bytes, static_cast<std::uint64_t>(input_tensor->size_bytes),
                error_message,
                "boxdecode MPK branch has conflicting direct source byte-span facts")) {
          return std::nullopt;
        }
      }
    }

    const std::string stage_token = lower_copy_local(stage_identity_token_local(stage));
    // The kernel names the transform when it says slice or unpack. AFE names a
    // slice of an unpacked tuple item "slice_<mla>_unpack/tuple_get_item_N_slice_transform":
    // that stage is a slice of the dense MLA carrier, not an unpack whose output
    // is the carrier. The plugin name decides only when the kernel does not.
    const std::string kernel_token = lower_copy_local(stage.kernel);
    const bool kernel_slice = kernel_token.find("slice") != std::string::npos;
    const bool kernel_unpack = kernel_token.find("unpack") != std::string::npos;
    const bool kernel_names_role = kernel_slice || kernel_unpack;
    const bool unpack_stage =
        kernel_names_role ? kernel_unpack : stage_token.find("unpack") != std::string::npos;
    const bool slice_stage =
        kernel_names_role ? kernel_slice : stage_token.find("slice") != std::string::npos;
    const bool value_only_stage =
        !stage_is_detess_like_local(stage) &&
        (stage_is_dequant_like_local(stage) || stage_token.find("cast") != std::string::npos);
    const bool direct_mla_stage = lower_copy_local(stage.processor) == "mla";

    if (direct_mla_stage && !facts.source_storage_kind.has_value()) {
      // AFE can publish a dense model output directly from MLA without an
      // unpack/detess stage. In that form there is no transform in the lineage
      // from which to learn the storage kind. Accept the MLA tensor itself only
      // when its declared geometric shape, dtype, and byte count prove a tight
      // HWC buffer. Rank-2 packed extents and padded buffers are rejected by
      // record_dense_hwc_source(), so this does not reinterpret tessellated MLA
      // output as dense storage.
      if (!record_dense_hwc_source(output_tensor)) {
        return std::nullopt;
      }
    } else if (unpack_stage) {
      if (!record_dense_hwc_source(output_tensor)) {
        return std::nullopt;
      }
    } else if (slice_stage) {
      if (!slice_begin_is_zero_or_empty_local(stage)) {
        set_error(error_message,
                  "boxdecode dense slice source with non-zero slice_begin is unsupported");
        return std::nullopt;
      }
      if (!record_dense_hwc_source(input_tensor)) {
        return std::nullopt;
      }
      std::array<int, 3> slice_hwc{};
      const bool has_stage_slice_geometry =
          !stage.slice_shape.empty() || !stage.out_shape_raw.empty() || !stage.slice_end.empty();
      bool has_logical_slice = false;
      if (has_stage_slice_geometry) {
        if (!logical_slice_hwc_from_stage_local(stage, &slice_hwc, error_message, vector_heads)) {
          return std::nullopt;
        }
        has_logical_slice = true;
      } else {
        std::uint64_t ignored_size = 0U;
        std::string ignored_dtype;
        has_logical_slice = dense_hwc_source_fact_from_mpk_tensor_local(
            output_tensor, &slice_hwc, &ignored_size, &ignored_dtype, vector_heads);
      }
      if (has_logical_slice) {
        if (facts.dense_source_hwc.has_value()) {
          const auto& physical_hwc = *facts.dense_source_hwc;
          if (slice_hwc[0] > physical_hwc[0] || slice_hwc[1] > physical_hwc[1] ||
              slice_hwc[2] > physical_hwc[2]) {
            set_error(error_message,
                      "boxdecode dense slice output exceeds its physical HWC source");
            return std::nullopt;
          }
        }
        if (!assign_unique_slice_local(&facts.logical_slice_hwc, slice_hwc, error_message,
                                       "boxdecode MPK branch has conflicting logical slice "
                                       "facts")) {
          return std::nullopt;
        }
      }
    } else if (value_only_stage && !facts.source_storage_kind.has_value()) {
      if (!record_dense_hwc_source(input_tensor)) {
        return std::nullopt;
      }
    }

    if (stage_is_typed_dequant_local(stage) &&
        (!stage.quant.has_value() || stage.quant->axis != -1 || stage.quant->scales.size() != 1U ||
         stage.quant->zero_points.size() != 1U)) {
      set_error(error_message,
                "boxdecode typed Dequant stage requires exact scalar per-branch quant facts");
      return std::nullopt;
    }
    if (stage_is_typed_dequant_local(stage) && stage.quant.has_value()) {
      const double scale = stage.quant->scales.front();
      const std::int64_t zp = stage.quant->zero_points.front();
      if (!assign_unique_double_local(
              &facts.dq_scale, scale, error_message,
              "boxdecode model-managed contract resolved conflicting dq_scale facts on one MPK "
              "branch")) {
        return std::nullopt;
      }
      if (!assign_unique_int64_local(
              &facts.dq_zp, zp, error_message,
              "boxdecode model-managed contract resolved conflicting dq_zp facts on one MPK "
              "branch")) {
        return std::nullopt;
      }
    }
    return facts;
  };

  if (source_plugin_index >= contract.plugins.size()) {
    set_error(error_message, "boxdecode model-managed contract resolved an invalid source plugin");
    return std::nullopt;
  }
  int seed_output_index = source_output_index;
  const auto* seed_input =
      pick_stage_input_for_index_local(contract.plugins[source_plugin_index], source_output_index);
  const auto* seed_output = pick_stage_output_for_input_local(
      contract.plugins[source_plugin_index], source_output_index, &seed_output_index);
  if (!inspect_stage_io(contract.plugins[source_plugin_index], seed_input, seed_output)
           .has_value()) {
    return std::nullopt;
  }
  const auto& seed_stage = contract.plugins[source_plugin_index];
  const std::string seed_kernel = lower_copy_local(seed_stage.kernel);
  const bool exact_raw_boundary = lower_copy_local(seed_stage.processor) == "mla" ||
                                  seed_kernel == "ofm_unpack" || seed_kernel == "unpack" ||
                                  seed_kernel == "unpack_transform";
  if (exact_raw_boundary && seed_output &&
      (!maybe_record_boxdecode_semantics_and_domain_from_name_local(
           &facts, seed_output->name, false, error_message, "boxdecode exact raw MLA boundary") ||
       !maybe_record_boxdecode_semantics_and_domain_from_name_local(
           &facts, seed_output->segment_name, false, error_message,
           "boxdecode exact raw MLA boundary"))) {
    return std::nullopt;
  }

  std::size_t plugin_index = source_plugin_index;
  int output_index = seed_output_index;
  bool sigmoid_applied = false;
  std::unordered_set<std::uint64_t> visited;
  for (std::size_t steps = 0; steps <= contract.plugins.size(); ++steps) {
    if (!visited.insert(output_key_local(plugin_index, output_index)).second) {
      set_error(error_message,
                "boxdecode selected carrier lineage contains a cycle before its terminal head");
      return std::nullopt;
    }

    const auto outgoing_it = outgoing_edges.find(output_key_local(plugin_index, output_index));
    std::vector<const MpkContractEdge*> candidate_edges;
    if (outgoing_it != outgoing_edges.end()) {
      for (const auto* edge : outgoing_it->second) {
        if (edge && edge->dst_plugin_index < contract.plugins.size()) {
          candidate_edges.push_back(edge);
        }
      }
    }
    if (candidate_edges.empty()) {
      if (!terminal_plugin_index.has_value()) {
        return facts;
      }
      set_error(error_message,
                "boxdecode selected carrier lineage does not reach the exact terminal plugin");
      return std::nullopt;
    }
    if (candidate_edges.size() != 1U) {
      set_error(error_message,
                "boxdecode selected carrier lineage has an ambiguous post-MLA fanout");
      return std::nullopt;
    }

    const auto* edge = candidate_edges.front();
    if (terminal_plugin_index.has_value() && edge->dst_plugin_index == *terminal_plugin_index) {
      if (edge->dst_input_index != expected_terminal_input_index) {
        set_error(error_message,
                  "boxdecode selected carrier lineage has an incorrect terminal input binding");
        return std::nullopt;
      }
      return facts;
    }
    const auto consumer_pos_it = execution_positions.find(edge->dst_plugin_index);
    if (consumer_pos_it == execution_positions.end() || consumer_pos_it->second >= terminal_pos) {
      set_error(error_message,
                "boxdecode selected carrier lineage reaches a wrong terminal destination");
      return std::nullopt;
    }
    const auto& producer = contract.plugins[plugin_index];
    const bool producer_can_publish_semantics = lower_copy_local(producer.processor) == "mla" ||
                                                stage_preserves_score_domain_local(producer) ||
                                                stage_is_typed_dequant_local(producer) ||
                                                stage_is_typed_sigmoid_local(producer);
    if (producer_can_publish_semantics &&
        !maybe_record_boxdecode_semantics_and_domain_from_name_local(
            &facts, edge->tensor_name, sigmoid_applied, error_message,
            "boxdecode proven MPK lineage")) {
      return std::nullopt;
    }

    const auto& consumer = contract.plugins[edge->dst_plugin_index];
    const bool typed_sigmoid = stage_is_typed_sigmoid_local(consumer);
    const bool authorized_transform = stage_preserves_score_domain_local(consumer) ||
                                      stage_is_typed_dequant_local(consumer) ||
                                      stage_is_domain_preserving_layout_view_local(consumer) ||
                                      (typed_sigmoid && !sigmoid_applied);
    if (!authorized_transform) {
      set_error(error_message,
                "boxdecode selected carrier lineage crosses an unsupported or ambiguous "
                "post-MLA transform");
      return std::nullopt;
    }

    int next_output_index = -1;
    const auto* input_tensor = pick_stage_input_for_index_local(consumer, edge->dst_input_index);
    const auto* output_tensor =
        pick_stage_output_for_input_local(consumer, edge->dst_input_index, &next_output_index);
    if (!output_tensor || next_output_index < 0 ||
        !inspect_stage_io(consumer, input_tensor, output_tensor).has_value()) {
      return std::nullopt;
    }

    const bool next_sigmoid_applied = sigmoid_applied || typed_sigmoid;
    if (typed_sigmoid && !assign_unique_score_domain_local(
                             &facts.score_domain, BoxDecodeScoreDomainLocal::Logit, error_message,
                             "boxdecode typed Sigmoid conflicts with the raw MLA score domain")) {
      return std::nullopt;
    }
    const bool consumer_can_publish_semantics = stage_preserves_score_domain_local(consumer) ||
                                                stage_is_typed_dequant_local(consumer) ||
                                                typed_sigmoid;
    if (consumer_can_publish_semantics &&
        (!maybe_record_boxdecode_semantics_and_domain_from_name_local(
             &facts, output_tensor->name, next_sigmoid_applied, error_message,
             "boxdecode proven MPK lineage") ||
         !maybe_record_boxdecode_semantics_and_domain_from_name_local(
             &facts, output_tensor->segment_name, next_sigmoid_applied, error_message,
             "boxdecode proven MPK lineage"))) {
      return std::nullopt;
    }

    plugin_index = edge->dst_plugin_index;
    output_index = next_output_index;
    sigmoid_applied = next_sigmoid_applied;
  }

  set_error(error_message,
            "boxdecode selected carrier lineage contains a cycle before its terminal head");
  return std::nullopt;
}

bool boxdecode_has_repeated_spatial_groups_local(
    const std::vector<BoxDecodeTensorStaticContract>& tensors) {
  if (tensors.size() <= 2U) {
    return false;
  }
  std::unordered_map<std::uint64_t, std::size_t> counts;
  counts.reserve(tensors.size());
  for (const auto& tensor : tensors) {
    const int tw = tensor.input_shape.size() >= 2 ? tensor.input_shape[1] : 0;
    const int th = tensor.input_shape.size() >= 1 ? tensor.input_shape[0] : 0;
    const std::uint64_t key =
        (static_cast<std::uint64_t>(tw) << 32U) | static_cast<std::uint32_t>(th);
    ++counts[key];
  }
  for (const auto& [_, count] : counts) {
    if (count > 1U) {
      return true;
    }
  }
  return false;
}

int boxdecode_role_sort_order_local(BoxDecodeTensorRoleLocal role) {
  switch (role) {
  case BoxDecodeTensorRoleLocal::Regression:
    return 0;
  case BoxDecodeTensorRoleLocal::Score:
    return 1;
  case BoxDecodeTensorRoleLocal::Angle:
    return 2;
  case BoxDecodeTensorRoleLocal::Unknown:
  default:
    return 2;
  }
}

template <typename T>
void apply_permutation_local(std::vector<T>* values, const std::vector<std::size_t>& order) {
  if (!values || values->size() != order.size()) {
    return;
  }
  std::vector<T> reordered;
  reordered.reserve(values->size());
  for (const auto index : order) {
    reordered.push_back(std::move((*values)[index]));
  }
  *values = std::move(reordered);
}

bool tensor_name_contains_token_local(const std::string& raw_name, const char* token) {
  if (!token || !*token) {
    return false;
  }
  return lower_copy_local(raw_name).find(token) != std::string::npos;
}

bool tensor_name_has_value_preserving_wrapper_prefix_local(const std::string& raw_name) {
  if (raw_name.empty()) {
    return false;
  }
  const std::string lower = lower_copy_local(raw_name);
  const std::string prefix = lower.substr(0, lower.find('/'));
  return prefix == "cast" || prefix.rfind("cast_", 0) == 0 || prefix == "dequant" ||
         prefix.rfind("dequant_", 0) == 0 || prefix.rfind("dequantize_", 0) == 0 ||
         prefix == "pass_through" || prefix.rfind("pass_through_", 0) == 0;
}

bool tensor_name_looks_class_prob_local(const std::string& raw_name) {
  return tensor_name_contains_token_local(raw_name, "class_prob") ||
         tensor_name_contains_token_local(raw_name, "class_probability");
}

bool tensor_name_looks_class_logit_local(const std::string& raw_name) {
  return tensor_name_contains_token_local(raw_name, "class_logit") ||
         tensor_name_contains_token_local(raw_name, "class_logits");
}

bool tensor_name_looks_dequant_stage_local(const std::string& raw_name) {
  return tensor_name_contains_token_local(raw_name, "dequant");
}

bool tensor_name_declares_probability_domain_local(const std::string& raw_name) {
  if (!tensor_name_looks_class_prob_local(raw_name) ||
      tensor_name_looks_dequant_stage_local(raw_name)) {
    return false;
  }

  if (!tensor_name_has_value_preserving_wrapper_prefix_local(raw_name)) {
    return true;
  }

  // Cast/pass-through wrappers preserve the value domain.  Keep class_prob
  // semantics when the producer name is wrapped as "cast_N/class_prob_M" or
  // "pass_through_N/class_prob_M"; only dequant wrappers are filtered above.
  const std::string lower = lower_copy_local(raw_name);
  const std::size_t slash = lower.find('/');
  return slash != std::string::npos && tensor_name_looks_class_prob_local(lower.substr(slash + 1U));
}

std::optional<BoxDecodeScoreActivation>
resolve_boxdecode_score_activation_local(const MpkContract& contract, std::size_t mla_pos,
                                         std::size_t terminal_pos, bool quant_needed,
                                         std::string* error_message) {
  const auto ordered = plugins_in_execution_order(contract);
  bool saw_prob_tensor_pre_dequant = false;
  bool saw_prob_tensor_post_dequant = false;
  bool saw_logit_tensor_pre_dequant = false;
  bool saw_logit_tensor_post_dequant = false;
  bool passed_dequant_stage = false;

  for (std::size_t pos = mla_pos + 1U; pos < terminal_pos; ++pos) {
    if (ordered[pos] >= contract.plugins.size()) {
      continue;
    }
    const auto& plugin = contract.plugins[ordered[pos]];
    passed_dequant_stage = passed_dequant_stage || stage_is_dequant_like_local(plugin);
    for (const auto& tensor : plugin.output_tensors) {
      const std::string name = !tensor.name.empty() ? tensor.name : tensor.segment_name;
      if (tensor_name_declares_probability_domain_local(name)) {
        if (passed_dequant_stage) {
          saw_prob_tensor_post_dequant = true;
        } else {
          saw_prob_tensor_pre_dequant = true;
        }
      }
      if (tensor_name_looks_class_logit_local(name)) {
        if (passed_dequant_stage) {
          saw_logit_tensor_post_dequant = true;
        } else {
          saw_logit_tensor_pre_dequant = true;
        }
      }
    }
  }

  const bool saw_prob_tensor = saw_prob_tensor_pre_dequant || saw_prob_tensor_post_dequant;
  const bool saw_logit_tensor = saw_logit_tensor_pre_dequant || saw_logit_tensor_post_dequant;
  if (saw_prob_tensor && saw_logit_tensor) {
    set_error(error_message,
              "boxdecode score activation is ambiguous: MPK post chain exposes both class_prob "
              "and class_logit tensors");
    return std::nullopt;
  }
  if (saw_logit_tensor) {
    return BoxDecodeScoreActivation::Sigmoid;
  }
  if (saw_prob_tensor_pre_dequant) {
    return BoxDecodeScoreActivation::Identity;
  }
  if (quant_needed && saw_prob_tensor_post_dequant) {
    // A downstream dequant stage does not apply sigmoid. When the selected external boxdecode
    // boundary is still quantized, class_prob naming that appears only after dequant refers to the
    // dequantized view, so the quantized boundary still requires sigmoid in boxdecode.
    return BoxDecodeScoreActivation::Sigmoid;
  }
  if (saw_prob_tensor_post_dequant) {
    return BoxDecodeScoreActivation::Identity;
  }
  if (quant_needed) {
    set_error(error_message,
              "boxdecode quantized route requires explicit class score activation semantics in "
              "the MPK tensor lineage");
    return std::nullopt;
  }
  set_error(error_message,
            "boxdecode route requires explicit class score activation semantics in the MPK tensor "
            "lineage");
  return std::nullopt;
}

std::optional<BoxDecodeScoreActivation>
resolve_boxdecode_score_activation_for_selected_tensors_local(
    const std::vector<MpkTensorContract>& tensors, std::string* error_message) {
  bool saw_prob_tensor = false;
  bool saw_logit_tensor = false;
  for (const auto& tensor : tensors) {
    const std::string name = !tensor.name.empty() ? tensor.name : tensor.segment_name;
    saw_prob_tensor = saw_prob_tensor || tensor_name_declares_probability_domain_local(name);
    saw_logit_tensor = saw_logit_tensor || tensor_name_looks_class_logit_local(name);
  }
  if (saw_prob_tensor && saw_logit_tensor) {
    set_error(error_message,
              "boxdecode score activation is ambiguous: selected input tensors expose both "
              "class_prob and class_logit semantics");
    return std::nullopt;
  }
  if (saw_prob_tensor) {
    return BoxDecodeScoreActivation::Identity;
  }
  if (saw_logit_tensor) {
    return BoxDecodeScoreActivation::Sigmoid;
  }
  return std::nullopt;
}

std::optional<bool> resolve_external_boxdecode_tess_needed_local(
    const MpkContract& contract, const MpkPluginIoContract& mla_stage,
    const std::vector<MpkTensorContract>& logical_outputs,
    const ModelManagedRouteFlags& route_flags, BoxDecodeType decode_type,
    std::string* error_message) {
  const auto* unpack_stage = get_mla_unpack_stage_io_contract(contract);
  const bool superpoint_direct_packed =
      decode_type == BoxDecodeType::SuperPoint && unpack_stage &&
      mla_stage.output_tensors.size() == 1U && logical_outputs.size() > 1U &&
      !unpack_stage->output_tensors.empty() &&
      std::all_of(unpack_stage->output_tensors.begin(), unpack_stage->output_tensors.end(),
                  [](const MpkTensorContract& tensor) {
                    return tensor.shape_semantics == MpkShapeSemantics::PackedExtent;
                  });
  if (superpoint_direct_packed) {
    const bool packed_single_physical_mla =
        mla_stage.output_tensors.size() == 1U && logical_outputs.size() > 1U;
    if (!packed_single_physical_mla) {
      set_error(error_message,
                "external/raw boxdecode bypass requires one packed MLA parent and multiple "
                "logical outputs");
      return std::nullopt;
    }
    return true;
  }
  if (unpack_stage) {
    if (unpack_stage->output_tensors.empty()) {
      set_error(error_message,
                "external boxdecode requires explicit unpacked MLA logical outputs; unpack stage "
                "has no outputs");
      return std::nullopt;
    }
    if (logical_outputs.size() != unpack_stage->output_tensors.size()) {
      set_error(error_message,
                "external boxdecode requires one boundary tensor per MLA unpack output");
      return std::nullopt;
    }
    for (std::size_t i = 0; i < logical_outputs.size(); ++i) {
      int h = 0;
      int w = 0;
      int c = 0;
      const auto& tensor = logical_outputs[i];
      const std::vector<std::int64_t>& shape =
          !tensor.logical_shape.empty() ? tensor.logical_shape : tensor.mpk_shape;
      if (!dims_from_mpk_shape_for_input_nhwc_local(shape, &h, &w, &c)) {
        set_error(error_message,
                  "external boxdecode requires structured unpacked MLA tensor geometry for every "
                  "selected input");
        return std::nullopt;
      }
      if (h <= 0 || w <= 0 || c <= 0) {
        set_error(error_message,
                  "external boxdecode requires non-zero unpacked MLA tensor geometry");
        return std::nullopt;
      }
    }
    // Preserve the typed route flags here. An explicit unpack boundary does not authorize
    // external boxdecode to reinterpret downstream detess lineage; unsupported MLA unpack
    // publication must fail in the MLA runtime instead of being masked by decode-mode coercion.
    return route_flags.tess_needed;
  }

  const bool packed_single_physical_mla =
      mla_stage.output_tensors.size() == 1U && logical_outputs.size() > 1U;
  if (packed_single_physical_mla || route_flags.tess_needed) {
    set_error(error_message,
              "external boxdecode requires explicit unpacked MLA logical outputs; raw "
              "tessellated/picked MLA exports are unsupported");
    return std::nullopt;
  }
  return false;
}

bool quant_contract_complete(const std::optional<MpkQuantContract>& quant) {
  return quant.has_value() && !quant->scales.empty() && !quant->zero_points.empty();
}

std::optional<std::size_t> plugin_index_from_pointer(const MpkContract& contract,
                                                     const MpkPluginIoContract* stage) {
  if (!stage) {
    return std::nullopt;
  }
  for (std::size_t i = 0; i < contract.plugins.size(); ++i) {
    if (&contract.plugins[i] == stage) {
      return i;
    }
  }
  return std::nullopt;
}

std::optional<std::pair<std::size_t, std::size_t>>
mla_and_terminal_positions(const MpkContract& contract, const MpkPluginIoContract* terminal_stage,
                           std::string* error_message) {
  const auto* mla_stage = get_last_mla_stage_io_contract(contract);
  if (!mla_stage) {
    set_error(error_message,
              "boxdecode model-managed facts require an upstream MLA stage contract");
    return std::nullopt;
  }
  const auto mla_index = plugin_index_from_pointer(contract, mla_stage);
  if (!mla_index.has_value()) {
    set_error(error_message, "boxdecode model-managed facts could not resolve MLA stage index");
    return std::nullopt;
  }

  const auto ordered = plugins_in_execution_order(contract);
  auto find_position = [&](std::size_t plugin_index) -> std::optional<std::size_t> {
    for (std::size_t pos = 0; pos < ordered.size(); ++pos) {
      if (ordered[pos] == plugin_index) {
        return pos;
      }
    }
    return std::nullopt;
  };

  const auto mla_pos = find_position(*mla_index);
  if (!mla_pos.has_value()) {
    set_error(error_message, "boxdecode model-managed facts could not resolve MLA execution order");
    return std::nullopt;
  }

  if (!terminal_stage) {
    return std::make_pair(*mla_pos, ordered.size());
  }

  const auto terminal_index = plugin_index_from_pointer(contract, terminal_stage);
  if (!terminal_index.has_value()) {
    set_error(error_message,
              "boxdecode model-managed facts could not resolve terminal stage index");
    return std::nullopt;
  }
  const auto terminal_pos = find_position(*terminal_index);
  if (!terminal_pos.has_value()) {
    set_error(error_message,
              "boxdecode model-managed facts could not resolve terminal stage execution order");
    return std::nullopt;
  }
  if (*terminal_pos <= *mla_pos) {
    set_error(error_message, "boxdecode model-managed facts require a terminal stage after MLA");
    return std::nullopt;
  }
  return std::make_pair(*mla_pos, *terminal_pos);
}

struct BoxDecodeSelectedLineagesLocal {
  std::vector<std::pair<std::size_t, int>> roots;
  bool explicit_unpack_boundary = false;
  bool preserve_raw_packed_parent_source = false;
};

std::optional<BoxDecodeSelectedLineagesLocal> select_boxdecode_lineages_local(
    const MpkContract& contract, const MpkPluginIoContract& mla_stage, std::size_t mla_index,
    const std::vector<MpkTensorContract>& logical_outputs,
    const std::unordered_map<std::size_t, std::size_t>& execution_positions, std::size_t mla_pos,
    std::size_t terminal_pos, BoxDecodeType decode_type, bool external_route,
    std::string* error_message) {
  BoxDecodeSelectedLineagesLocal selection;
  const auto* unpack_stage = get_mla_unpack_stage_io_contract(contract);
  const bool unpack_outputs_are_packed =
      unpack_stage && !unpack_stage->output_tensors.empty() &&
      std::all_of(unpack_stage->output_tensors.begin(), unpack_stage->output_tensors.end(),
                  [](const auto& tensor) {
                    return tensor.shape_semantics == MpkShapeSemantics::PackedExtent;
                  });
  const bool superpoint_direct_packed =
      decode_type == BoxDecodeType::SuperPoint && unpack_stage && unpack_outputs_are_packed &&
      mla_stage.output_tensors.size() == 1U && logical_outputs.size() > 1U;
  const bool bypass_unpack_boundary = external_route && superpoint_direct_packed;
  selection.explicit_unpack_boundary =
      !bypass_unpack_boundary && unpack_stage && !unpack_stage->output_tensors.empty() &&
      unpack_stage->output_tensors.size() == logical_outputs.size();
  selection.preserve_raw_packed_parent_source =
      bypass_unpack_boundary || !selection.explicit_unpack_boundary;

  const MpkContractEdge* mla_fanout_edge = nullptr;
  std::size_t best_order = std::numeric_limits<std::size_t>::max();
  for (const auto& edge : contract.edges) {
    if (edge.src_plugin_index != mla_index || edge.src_output_index != 0 ||
        edge.dst_plugin_index >= contract.plugins.size()) {
      continue;
    }
    const std::size_t order = execution_positions.count(edge.dst_plugin_index)
                                  ? execution_positions.at(edge.dst_plugin_index)
                                  : std::numeric_limits<std::size_t>::max();
    if (!mla_fanout_edge || order < best_order) {
      mla_fanout_edge = &edge;
      best_order = order;
    }
  }

  if (!bypass_unpack_boundary && mla_fanout_edge) {
    const auto& downstream = contract.plugins[mla_fanout_edge->dst_plugin_index];
    const std::string kernel = lower_copy_local(downstream.kernel);
    if ((kernel == "ofm_unpack" || kernel == "unpack" || kernel == "unpack_transform") &&
        downstream.output_tensors.size() == logical_outputs.size()) {
      for (std::size_t i = 0; i < logical_outputs.size(); ++i) {
        selection.roots.emplace_back(mla_fanout_edge->dst_plugin_index, static_cast<int>(i));
      }
    }
  }
  if (selection.roots.size() != logical_outputs.size()) {
    selection.roots.clear();
    if (mla_stage.output_tensors.empty()) {
      set_error(error_message,
                "boxdecode selected MLA lineages require at least one physical MLA output");
      return std::nullopt;
    }
    if (mla_stage.output_tensors.size() < logical_outputs.size() &&
        decode_type != BoxDecodeType::SuperPoint) {
      set_error(error_message,
                "boxdecode selected MLA lineages do not have one exact raw root per logical "
                "input");
      return std::nullopt;
    }
    for (std::size_t i = 0; i < logical_outputs.size(); ++i) {
      const auto raw_index = std::min<std::size_t>(i, mla_stage.output_tensors.size() - 1U);
      selection.roots.emplace_back(mla_index, static_cast<int>(raw_index));
    }
  }
  if (!selection.explicit_unpack_boundary && decode_type == BoxDecodeType::SuperPoint) {
    for (std::size_t i = 0; i < logical_outputs.size(); ++i) {
      if (const auto resolved = resolve_boxdecode_tensor_source_local(
              contract, execution_positions, logical_outputs[i], mla_pos, terminal_pos)) {
        selection.roots[i] = *resolved;
      }
    }
  }
  return selection;
}

std::vector<int>
selected_lineage_source_slots_local(const MpkContract& contract,
                                    const MpkPluginIoContract& mla_stage,
                                    const std::vector<MpkTensorContract>& logical_outputs,
                                    const BoxDecodeSelectedLineagesLocal& selection) {
  std::vector<int> slots;
  slots.reserve(logical_outputs.size());
  const bool roots_own_exact_slots = selection.explicit_unpack_boundary ||
                                     mla_stage.output_tensors.size() == logical_outputs.size();
  for (std::size_t i = 0; i < logical_outputs.size(); ++i) {
    int slot = logical_outputs[i].tensor_index >= 0 ? logical_outputs[i].tensor_index
                                                    : static_cast<int>(i);
    if (roots_own_exact_slots && i < selection.roots.size()) {
      const auto [plugin_index, output_index] = selection.roots[i];
      if (plugin_index < contract.plugins.size() && output_index >= 0 &&
          static_cast<std::size_t>(output_index) <
              contract.plugins[plugin_index].output_tensors.size()) {
        const int authored_slot = contract.plugins[plugin_index]
                                      .output_tensors[static_cast<std::size_t>(output_index)]
                                      .tensor_index;
        slot = authored_slot >= 0 ? authored_slot : output_index;
      }
    }
    slots.push_back(slot);
  }
  return slots;
}

BoxDecodeType selected_boxdecode_decode_type_local(const MpkContract& contract,
                                                   const MpkPluginIoContract* terminal_stage) {
  const MpkPluginIoContract* boxdecode_stage = terminal_stage;
  if (!boxdecode_stage) {
    for (const auto& plugin : contract.plugins) {
      if (stage_is_boxdecode_like_local(plugin)) {
        boxdecode_stage = &plugin;
        break;
      }
    }
  }
  if (boxdecode_stage) {
    if (const auto parsed_type = parse_box_decode_type_token(boxdecode_stage->decode_type);
        parsed_type.has_value() &&
        (box_decode_type_is_ssd_family(*parsed_type) || *parsed_type == BoxDecodeType::SuperPoint ||
         *parsed_type == BoxDecodeType::YoloV5 || *parsed_type == BoxDecodeType::YoloXSegPose ||
         *parsed_type == BoxDecodeType::Detr || *parsed_type == BoxDecodeType::DetrFocal ||
         box_decode_type_is_oriented(*parsed_type) || box_decode_type_is_sam(*parsed_type))) {
      return *parsed_type;
    }
  }
  return BoxDecodeType::Unspecified;
}

bool validate_selected_scalar_quant_local(double scale, std::int64_t zero_point,
                                          const std::string& carrier_dtype,
                                          std::string* error_message) {
  const auto qmin = quant_min_code_for_dtype_local(carrier_dtype);
  const auto qmax = quant_max_code_for_dtype_local(carrier_dtype);
  if (!qmin.has_value() || !qmax.has_value()) {
    set_error(error_message,
              "boxdecode selected qparams require a uniform quantized carrier dtype");
    return false;
  }
  if (!std::isfinite(scale) || scale <= 0.0 || zero_point < *qmin || zero_point > *qmax) {
    set_error(error_message,
              "boxdecode selected qparams require finite positive scales and zero-points "
              "within the carrier dtype");
    return false;
  }
  return true;
}

// Dtypes that may differ between the ports of one per-port-dtype decoder.
bool dtype_is_per_port_mixable_local(const std::string& dtype) {
  return dtype == "INT8" || dtype == "BF16" || dtype == "FP32";
}

// MLA qparams are indexed by logical source slot across every output, so the arity and slot
// bijection cover all ports. Values are read only for quantized ports; a float port's slot
// may hold a placeholder.
bool exact_selected_quant_contract_local(const std::optional<MpkQuantContract>& quant,
                                         const std::vector<int>& selected_slots,
                                         const std::vector<std::string>& carrier_dtypes,
                                         std::string* error_message) {
  if (!quant.has_value() || selected_slots.empty() || quant->axis != -1 ||
      quant->scales.size() != selected_slots.size() ||
      quant->zero_points.size() != selected_slots.size()) {
    set_error(error_message,
              "boxdecode selected quantized carrier requires exact per-logical-source-slot MLA "
              "qparam arity and axis=-1");
    return false;
  }
  std::vector<bool> seen(selected_slots.size(), false);
  for (std::size_t i = 0; i < selected_slots.size(); ++i) {
    const int slot = selected_slots[i];
    if (slot < 0 || static_cast<std::size_t>(slot) >= selected_slots.size() ||
        seen[static_cast<std::size_t>(slot)]) {
      set_error(error_message,
                "boxdecode selected MLA qparams require a bijection over logical source slots");
      return false;
    }
    seen[static_cast<std::size_t>(slot)] = true;
    if (!dtype_is_quantized_like_local(carrier_dtypes[i])) {
      continue;
    }
    const double scale = quant->scales[static_cast<std::size_t>(slot)];
    const std::int64_t zp = quant->zero_points[static_cast<std::size_t>(slot)];
    if (!validate_selected_scalar_quant_local(scale, zp, carrier_dtypes[i], error_message)) {
      return false;
    }
  }
  return true;
}

void set_error(std::string* error_message, const std::string& message) {
  if (error_message) {
    *error_message = message;
  }
}

} // namespace

std::optional<BoxDecodeLinearStorage>
boxdecode_linear_storage(const std::vector<std::int64_t>& shape,
                         const std::vector<std::int64_t>& authored, const std::string& layout,
                         std::size_t scalar_bytes) {
  if (scalar_bytes == 0 || scalar_bytes > 8 || shape.size() < 2 || shape.size() > 4 ||
      (shape.size() == 4 && shape.front() != 1) ||
      (!authored.empty() && authored.size() != shape.size()))
    return std::nullopt;
  std::vector<std::int64_t> strides = authored;
  if (strides.empty()) {
    strides.resize(shape.size());
    std::uint64_t next = scalar_bytes;
    for (std::size_t i = shape.size(); i-- > 0;) {
      if (shape[i] < 1 || next > std::uint64_t(INT64_MAX) / std::uint64_t(shape[i]))
        return std::nullopt;
      strides[i] = static_cast<std::int64_t>(next);
      next *= static_cast<std::uint64_t>(shape[i]);
    }
  }
  std::uint64_t span = scalar_bytes;
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] < 1 || strides[i] < 0 || strides[i] % scalar_bytes != 0 ||
        (shape[i] > 1 && strides[i] == 0))
      return std::nullopt;
    const auto steps = static_cast<std::uint64_t>(shape[i] - 1);
    const auto stride = static_cast<std::uint64_t>(strides[i]);
    if (steps && stride > (std::uint64_t(INT64_MAX) - span) / steps)
      return std::nullopt;
    span += steps * stride;
  }
  if (shape.size() == 4)
    strides.erase(strides.begin());
  const auto token = lower_copy_local(layout);
  if (strides.size() == 2) {
    strides.push_back(static_cast<std::int64_t>(scalar_bytes));
  } else if (token == "chw" || token == "nchw") {
    strides = {strides[1], strides[2], strides[0]};
  } else if (token != "hwc" && token != "nhwc" && !token.empty()) {
    return std::nullopt;
  }
  return BoxDecodeLinearStorage{std::move(strides), span};
}

ModelManagedRouteFlags
model_route_flags_from_boxdecode_contract(const BoxDecodeStaticContract& contract) {
  ModelManagedRouteFlags flags;
  flags.quant_needed = contract.quant_needed;
  flags.tess_needed = contract.tess_needed;
  flags.quant_contract_required = contract.quant_needed;
  flags.boxdecode_selected = true;
  flags.terminal_consumer_owns_tensor_tail = true;
  return flags;
}

ModelManagedRouteFlags
model_route_flags_from_boxdecode_semantics(const ModelBoxdecodeSemantics& semantics) {
  ModelManagedRouteFlags flags;
  flags.quant_needed = semantics.quant_needed;
  flags.tess_needed = semantics.tess_needed;
  flags.quant_contract_required = semantics.quant_contract_required;
  flags.boxdecode_selected = true;
  flags.terminal_consumer_owns_tensor_tail = true;
  return flags;
}

ModelManagedRouteFlags
reconcile_exact_boxdecode_route_flags(const ModelManagedRouteFlags& planner_flags,
                                      const ModelManagedRouteFlags& exact_boxdecode_flags) {
  ModelManagedRouteFlags out = exact_boxdecode_flags;
  // The planner owns only pre-MLA composition. Selected post-MLA carrier storage, dtype,
  // detess/dequant needs, qparam requirements, and BoxDecode selection are exact MPK lineage
  // facts and must never be overwritten by broad MLA/output capability summaries.
  out.pre_cast_needed = planner_flags.pre_cast_needed;
  out.include_pre_stage = planner_flags.include_pre_stage;
  return out;
}

std::optional<ModelManagedRouteFlags> resolve_model_managed_boxdecode_route_flags_from_mpk(
    const MpkContract& contract, const MpkPluginIoContract* terminal_stage,
    std::string* error_message, BoxDecodeType requested_decode_type) {
  set_error(error_message, {});
  const auto positions = mla_and_terminal_positions(contract, terminal_stage, error_message);
  if (!positions.has_value()) {
    return std::nullopt;
  }

  const auto ordered = plugins_in_execution_order(contract);
  const auto [mla_pos, terminal_pos] = *positions;
  const auto* mla_stage = get_last_mla_stage_io_contract(contract);
  if (!mla_stage) {
    set_error(error_message,
              "boxdecode model-managed facts require an upstream MLA stage contract");
    return std::nullopt;
  }
  const auto mla_index = plugin_index_from_pointer(contract, mla_stage);
  if (!mla_index.has_value()) {
    set_error(error_message, "boxdecode model-managed facts could not resolve MLA stage index");
    return std::nullopt;
  }

  const auto logical_outputs = get_mla_logical_outputs_contract(contract);
  if (logical_outputs.empty()) {
    set_error(error_message, "boxdecode model-managed facts require upstream MLA logical outputs");
    return std::nullopt;
  }
  const auto execution_positions = build_execution_positions_local(ordered);
  const auto outgoing_edges = build_outgoing_edges_local(contract);
  const auto authored_decode_type = selected_boxdecode_decode_type_local(contract, terminal_stage);
  const bool vector_heads =
      box_decode_type_is_sam(requested_decode_type) || box_decode_type_is_sam(authored_decode_type);
  const bool per_port_dtype = box_decode_type_uses_per_port_dtype(requested_decode_type) ||
                              box_decode_type_uses_per_port_dtype(authored_decode_type);
  const auto selection = select_boxdecode_lineages_local(
      contract, *mla_stage, *mla_index, logical_outputs, execution_positions, mla_pos, terminal_pos,
      authored_decode_type, terminal_stage == nullptr, error_message);
  if (!selection.has_value()) {
    return std::nullopt;
  }
  const auto terminal_plugin_index = plugin_index_from_pointer(contract, terminal_stage);
  if (terminal_stage && (!terminal_plugin_index.has_value() ||
                         terminal_stage->input_tensors.size() != logical_outputs.size())) {
    set_error(error_message,
              "boxdecode terminal plugin requires one exact input binding per selected head");
    return std::nullopt;
  }
  const auto terminal_order = resolve_boxdecode_terminal_order_local(
      contract, execution_positions, outgoing_edges, selection->roots, terminal_plugin_index,
      terminal_pos, error_message);
  if (!terminal_order.has_value()) {
    return std::nullopt;
  }
  const auto& terminal_inputs = terminal_order->first;

  bool saw_packed_source = false;
  bool saw_dense_source = false;
  bool saw_quantized_source = false;
  bool saw_float_source = false;
  bool float_branch_quant_any = false;
  bool branch_quant_any = false;
  bool branch_quant_all = true;
  std::vector<std::string> carrier_dtypes;
  const auto selected_slots =
      selected_lineage_source_slots_local(contract, *mla_stage, logical_outputs, *selection);

  for (std::size_t i = 0; i < selection->roots.size(); ++i) {
    const auto facts = collect_boxdecode_tensor_lineage_facts_local(
        contract, execution_positions, outgoing_edges, selection->roots[i].first,
        selection->roots[i].second, terminal_plugin_index, terminal_inputs[i], terminal_pos,
        error_message, vector_heads);
    if (!facts.has_value()) {
      return std::nullopt;
    }
    if (!facts->source_storage_kind.has_value() ||
        *facts->source_storage_kind == BoxDecodeSourceStorageKind::Unknown ||
        !facts->source_dtype.has_value()) {
      set_error(error_message,
                "boxdecode selected carrier lineage requires exact storage and dtype facts");
      return std::nullopt;
    }
    const bool packed = *facts->source_storage_kind == BoxDecodeSourceStorageKind::PackedCBlock ||
                        *facts->source_storage_kind == BoxDecodeSourceStorageKind::PackedHwcC16;
    saw_packed_source = saw_packed_source || packed;
    saw_dense_source = saw_dense_source || !packed;

    const std::string dtype = normalize_mpk_dtype_token_local(*facts->source_dtype);
    if (!carrier_dtypes.empty() && carrier_dtypes.front() != dtype &&
        !(per_port_dtype && dtype_is_per_port_mixable_local(carrier_dtypes.front()) &&
          dtype_is_per_port_mixable_local(dtype))) {
      set_error(error_message,
                "boxdecode selected carrier lineages mix incompatible source dtypes");
      return std::nullopt;
    }
    carrier_dtypes.push_back(dtype);
    const bool quantized = dtype_is_quantized_like_local(dtype);
    saw_quantized_source = saw_quantized_source || quantized;
    saw_float_source = saw_float_source || dtype_is_float_like_local(dtype);
    if (!quantized && !dtype_is_float_like_local(dtype)) {
      set_error(error_message,
                "boxdecode selected carrier lineage has an unsupported source dtype");
      return std::nullopt;
    }

    const bool has_scale = facts->dq_scale.has_value();
    const bool has_zp = facts->dq_zp.has_value();
    if (has_scale != has_zp) {
      set_error(error_message,
                "boxdecode selected carrier lineage has partial typed Dequant qparams");
      return std::nullopt;
    }
    if (quantized) {
      branch_quant_any = branch_quant_any || has_scale;
      branch_quant_all = branch_quant_all && has_scale;
    } else {
      float_branch_quant_any = float_branch_quant_any || has_scale;
    }
    if (has_scale && quantized &&
        !validate_selected_scalar_quant_local(*facts->dq_scale, *facts->dq_zp, dtype,
                                              error_message)) {
      return std::nullopt;
    }
  }

  if (!per_port_dtype && saw_packed_source && saw_dense_source) {
    set_error(error_message,
              "boxdecode selected carrier lineages mix packed and dense storage domains");
    return std::nullopt;
  }
  if (!per_port_dtype && saw_quantized_source && saw_float_source) {
    set_error(error_message,
              "boxdecode selected carrier lineages mix quantized and BF16/float source domains");
    return std::nullopt;
  }

  ModelManagedRouteFlags flags;
  flags.boxdecode_selected = true;
  flags.terminal_consumer_owns_tensor_tail = true;
  flags.tess_needed = saw_packed_source;
  flags.quant_needed = saw_quantized_source;
  // Compiler-derived MLA quant metadata can survive on a BF16 publication. It does not
  // describe the selected carrier and must not turn a BF16 port into a quantized one.
  if (float_branch_quant_any) {
    set_error(error_message,
              "boxdecode selected BF16/float carrier lineage contradicts typed Dequant "
              "qparams");
    return std::nullopt;
  }
  if (saw_quantized_source) {
    if (branch_quant_any && !branch_quant_all) {
      set_error(error_message,
                "boxdecode selected quantized carrier requires typed Dequant qparams for every "
                "selected lineage");
      return std::nullopt;
    }
    if (!branch_quant_any && !exact_selected_quant_contract_local(mla_stage->quant, selected_slots,
                                                                  carrier_dtypes, error_message)) {
      return std::nullopt;
    }
  }
  flags.quant_contract_required = flags.quant_needed;
  return flags;
}

namespace {
// Used extents in HWC order: dense storage exposes its logical slice.
std::array<int, 3> sam_used_hwc_local(const BoxDecodeTensorStaticContract& tensor) {
  const bool packed = tensor.source_storage_kind == BoxDecodeSourceStorageKind::PackedCBlock ||
                      tensor.source_storage_kind == BoxDecodeSourceStorageKind::PackedHwcC16;
  const auto& shape =
      !packed && tensor.slice_shape.size() == 3U ? tensor.slice_shape : tensor.input_shape;
  if (shape.size() != 3U)
    return {0, 0, 0};
  if (tensor.layout == "CHW" || tensor.layout == "NCHW")
    return {shape[1], shape[2], shape[0]};
  return {shape[0], shape[1], shape[2]};
}

std::int64_t sam_used_values_local(const BoxDecodeTensorStaticContract& tensor) {
  const auto [h, w, c] = sam_used_hwc_local(tensor);
  return std::int64_t(h) * w * c;
}

// A compact HWC vector stored as one row or column holds the same contiguous
// values as one pixel of that many channels; relabel only that storage.
bool relabel_sam_vector_local(BoxDecodeTensorStaticContract* tensor, int values) {
  if (sam_used_hwc_local(*tensor) == std::array<int, 3>{1, 1, values})
    return true;
  const int elem = dtype_size_bytes_local(tensor->data_type);
  const bool compact =
      tensor->layout != "CHW" && tensor->layout != "NCHW" &&
      tensor->source_storage_kind == BoxDecodeSourceStorageKind::DenseHwcPhysical &&
      (tensor->slice_shape.empty() || tensor->slice_shape == tensor->input_shape);
  const bool contiguous =
      tensor->stride_bytes.empty() ||
      (tensor->input_shape == std::vector<int>{1, values, 1} && tensor->stride_bytes[1] == elem) ||
      (tensor->input_shape == std::vector<int>{values, 1, 1} && tensor->stride_bytes[0] == elem);
  if (!compact || elem <= 0 || !contiguous)
    return false;
  tensor->input_shape = {1, 1, values};
  tensor->slice_shape = {1, 1, values};
  if (!tensor->stride_bytes.empty())
    tensor->stride_bytes = {std::int64_t(values) * elem, std::int64_t(values) * elem, elem};
  return true;
}

bool bind_sam_concept_tensor_roles_local(BoxDecodeStaticContract* contract,
                                         std::string* error_message) {
  // SAM3 concept heads: detections [Q,6] (canvas xyxy, score, unused) and
  // query-innermost mask logits [h,w,Q]. Q links them; order does not matter.
  int detections = -1;
  for (std::size_t i = 0; i < contract->tensors.size(); ++i) {
    const auto [h, w, c] = sam_used_hwc_local(contract->tensors[i]);
    if (c == 6 && h == 1 && w > 1) {
      if (detections >= 0) {
        set_error(error_message,
                  "boxdecode EfficientSAM3 concept has more than one detections candidate");
        return false;
      }
      detections = static_cast<int>(i);
    }
  }
  if (detections < 0) {
    set_error(error_message, "boxdecode EfficientSAM3 concept requires detections [Q,6]");
    return false;
  }
  const int queries = sam_used_hwc_local(contract->tensors[std::size_t(detections)])[1];
  int logits = -1;
  for (std::size_t i = 0; i < contract->tensors.size(); ++i) {
    const auto [h, w, c] = sam_used_hwc_local(contract->tensors[i]);
    if (int(i) != detections && h > 1 && w > 1 && c == queries) {
      if (logits >= 0) {
        set_error(error_message,
                  "boxdecode EfficientSAM3 concept has more than one mask-logit candidate");
        return false;
      }
      logits = static_cast<int>(i);
    }
  }
  if (logits < 0) {
    set_error(error_message,
              "boxdecode EfficientSAM3 concept requires mask logits [h,w,Q] with Q = " +
                  std::to_string(queries) + " channels, one per detection query");
    return false;
  }
  contract->tensors[std::size_t(detections)].role = BoxDecodeTensorRole::SamConceptDetections;
  contract->tensors[std::size_t(logits)].role = BoxDecodeTensorRole::SamMaskLogits;
  contract->score_activation = BoxDecodeScoreActivation::Identity;
  contract->decode_type_option = BoxDecodeTypeOption::Auto;
  contract->num_classes = 1;
  return true;
}
} // namespace

bool bind_sam_tensor_roles(BoxDecodeStaticContract* contract, std::string* error_message) {
  if (!contract) {
    set_error(error_message, "boxdecode Segment Anything binding requires a contract");
    return false;
  }
  for (auto& tensor : contract->tensors)
    tensor.role = BoxDecodeTensorRole::Unknown;
  // EfficientSAM3 ships a concept image model (detections and per-query
  // logits) and an interactive prompt decoder; its outputs say which one.
  if (contract->decode_type == BoxDecodeType::EfficientSam3) {
    auto concept_contract = *contract;
    if (bind_sam_concept_tensor_roles_local(&concept_contract, nullptr)) {
      *contract = std::move(concept_contract);
      return true;
    }
  }
  const std::string model =
      std::string("boxdecode ") + box_decode_type_sam_model_name(contract->decode_type);
  // Prompt decoder heads, by position and shape, never by name: the logits
  // are the one output with H,W > 1 and C = 1, 3 or 4 masks; the IoU is the
  // next output with exactly C values; an output with one value after it is
  // the object score. Other outputs (EdgeTAM object pointers) are not heads.
  int logits = -1;
  for (std::size_t i = 0; i < contract->tensors.size(); ++i) {
    const auto [h, w, c] = sam_used_hwc_local(contract->tensors[i]);
    if (h > 1 && w > 1 && (c == 1 || c == 3 || c == 4)) {
      if (logits >= 0) {
        set_error(error_message, model + " has more than one mask-logit candidate");
        return false;
      }
      logits = static_cast<int>(i);
    }
  }
  if (logits < 0) {
    set_error(error_message,
              model + " requires mask logits [H,W,C] with H,W > 1 and C = 1, 3 or 4 masks");
    return false;
  }
  const int masks = sam_used_hwc_local(contract->tensors[std::size_t(logits)])[2];
  int iou = -1;
  int object = -1;
  for (std::size_t i = 0; i < contract->tensors.size(); ++i) {
    if (int(i) == logits)
      continue;
    const auto values = sam_used_values_local(contract->tensors[i]);
    if (iou < 0 && values == masks) {
      iou = static_cast<int>(i);
    } else if (iou >= 0 && object < 0 && values == 1) {
      object = static_cast<int>(i);
    } else if (values == masks || values == 1) {
      set_error(error_message, model + " has more than one IoU or object-score candidate");
      return false;
    }
  }
  if (iou < 0) {
    set_error(error_message, model + " requires IoU predictions with exactly " +
                                 std::to_string(masks) + " values, one per mask");
    return false;
  }
  if (!relabel_sam_vector_local(&contract->tensors[std::size_t(iou)], masks)) {
    set_error(error_message,
              model + " IoU predictions must be one pixel of C channels or a compact vector");
    return false;
  }
  if (object >= 0 && !relabel_sam_vector_local(&contract->tensors[std::size_t(object)], 1)) {
    set_error(error_message, model + " object score must be one compact value");
    return false;
  }
  contract->tensors[std::size_t(logits)].role = BoxDecodeTensorRole::SamMaskLogits;
  contract->tensors[std::size_t(iou)].role = BoxDecodeTensorRole::SamIouPredictions;
  if (object >= 0)
    contract->tensors[std::size_t(object)].role = BoxDecodeTensorRole::SamObjectScore;
  // The IoU is published as-is: no class activation, layout option or NMS.
  contract->score_activation = BoxDecodeScoreActivation::Identity;
  contract->decode_type_option = BoxDecodeTypeOption::Auto;
  contract->num_classes = masks;
  return true;
}

std::optional<BoxDecodeStaticContract>
build_boxdecode_static_contract_from_mpk(const MpkContract& contract,
                                         const ModelManagedRouteFlags& route_flags,
                                         std::string* error_message) {
  return build_boxdecode_static_contract_from_mpk(contract, route_flags, nullptr, error_message);
}

std::optional<BoxDecodeStaticContract> build_boxdecode_static_contract_from_mpk(
    const MpkContract& contract, const ModelManagedRouteFlags& route_flags,
    const MpkPluginIoContract* terminal_stage, std::string* error_message,
    BoxDecodeType requested_decode_type) {
  auto fail = [&](std::string message) -> std::optional<BoxDecodeStaticContract> {
    set_error(error_message, message);
    return std::nullopt;
  };
  set_error(error_message, {});

  const auto* mla_stage = get_last_mla_stage_io_contract(contract);
  if (!mla_stage) {
    return fail("boxdecode model-managed contract requires an upstream MLA stage contract");
  }
  const auto positions = mla_and_terminal_positions(contract, terminal_stage, error_message);
  if (!positions.has_value()) {
    return std::nullopt;
  }
  const auto ordered = plugins_in_execution_order(contract);
  const auto [mla_pos, terminal_pos] = *positions;
  const auto mla_index = plugin_index_from_pointer(contract, mla_stage);
  if (!mla_index.has_value()) {
    return fail("boxdecode model-managed contract could not resolve MLA stage index");
  }
  const auto execution_positions = build_execution_positions_local(ordered);
  const auto outgoing_edges = build_outgoing_edges_local(contract);

  std::vector<MpkTensorContract> logical_outputs = get_mla_logical_outputs_contract(contract);
  if (logical_outputs.empty()) {
    return fail("boxdecode model-managed contract requires upstream MLA logical outputs");
  }

  BoxDecodeStaticContract out;
  out.decode_type = requested_decode_type;
  out.score_activation = BoxDecodeScoreActivation::Unknown;
  // Source an explicitly authored decode type from the MPK BoxDecode stage. Prefer the explicit
  // terminal stage; otherwise fall back to the BoxDecode plugin in the chain.
  const MpkPluginIoContract* boxdecode_stage = terminal_stage;
  if (!boxdecode_stage) {
    for (const auto& plugin : contract.plugins) {
      if (stage_is_boxdecode_like_local(plugin)) {
        boxdecode_stage = &plugin;
        break;
      }
    }
  }
  if (boxdecode_stage) {
    if (const auto declared = parse_box_decode_type_token(boxdecode_stage->decode_type);
        declared && !box_decode_type_matches_requested_contract(*declared, requested_decode_type))
      return fail("boxdecode requested family conflicts with the MPK decoder contract");
    if (const auto parsed_type = parse_box_decode_type_token(boxdecode_stage->decode_type);
        parsed_type.has_value() &&
        (box_decode_type_is_ssd_family(*parsed_type) || *parsed_type == BoxDecodeType::SuperPoint ||
         *parsed_type == BoxDecodeType::YoloV5 || *parsed_type == BoxDecodeType::YoloXSegPose ||
         *parsed_type == BoxDecodeType::Detr || *parsed_type == BoxDecodeType::DetrFocal ||
         box_decode_type_is_oriented(*parsed_type) || box_decode_type_is_sam(*parsed_type))) {
      out.decode_type = *parsed_type;
    }
    if (const auto parsed_option =
            parse_box_decode_type_option_token(boxdecode_stage->decode_type_option);
        parsed_option.has_value()) {
      out.decode_type_option = *parsed_option;
    }
    if (out.decode_type == BoxDecodeType::SuperPoint) {
      const auto& mpk_sp = boxdecode_stage->superpoint;
      if (!mpk_sp.validation_error.empty()) {
        return fail("boxdecode SuperPoint MPK metadata is invalid: " + mpk_sp.validation_error);
      }
      out.superpoint.schema_version = mpk_sp.schema_version;
      out.superpoint.profile_fingerprint = mpk_sp.profile_fingerprint;
      out.superpoint.detector_tensor_id = mpk_sp.detector_tensor_id;
      out.superpoint.descriptor_tensor_id = mpk_sp.descriptor_tensor_id;
      out.superpoint.detector_representation = mpk_sp.detector_representation;
      out.superpoint.descriptor_representation = mpk_sp.descriptor_representation;
      out.superpoint.nms_radius = mpk_sp.nms_radius;
      out.superpoint.border_margin = mpk_sp.border_margin;
      out.superpoint.nms_radius_from_mpk = mpk_sp.nms_radius >= 0;
      out.superpoint.border_margin_from_mpk = mpk_sp.border_margin >= 0;
      if (mpk_sp.cell_stride > 0) {
        out.superpoint.cell_stride = mpk_sp.cell_stride;
      }
      if (mpk_sp.descriptor_stride > 0) {
        out.superpoint.descriptor_stride = mpk_sp.descriptor_stride;
      }
      out.superpoint.descriptor_dim = mpk_sp.descriptor_dim;
      if (!mpk_sp.profile.empty()) {
        const auto profile = parse_superpoint_profile_token(mpk_sp.profile);
        if (!profile.has_value()) {
          return fail("boxdecode SuperPoint MPK declares unknown profile '" + mpk_sp.profile + "'");
        }
        out.superpoint.profile = *profile;
        out.superpoint.profile_from_mpk = *profile != SuperPointProfile::Auto;
        out.superpoint.fingerprint_profile =
            mpk_sp.profile_fingerprint.empty() ? SuperPointProfile::Auto : *profile;
      }
      if (!mpk_sp.output_format.empty()) {
        const auto output_format = parse_superpoint_output_format_token(mpk_sp.output_format);
        if (!output_format.has_value()) {
          return fail("boxdecode SuperPoint MPK declares unknown output format '" +
                      mpk_sp.output_format + "'");
        }
        out.superpoint.output_format = *output_format;
      }
      const std::string output_dtype = lower_copy_local(mpk_sp.descriptor_output_dtype);
      if (!output_dtype.empty()) {
        if (output_dtype == "int8") {
          out.superpoint.descriptor_output_dtype = TensorDType::Int8;
        } else if (output_dtype == "bf16" || output_dtype == "bfloat16") {
          out.superpoint.descriptor_output_dtype = TensorDType::BFloat16;
        } else if (output_dtype == "fp32" || output_dtype == "float32") {
          out.superpoint.descriptor_output_dtype = TensorDType::Float32;
        } else {
          return fail("boxdecode SuperPoint MPK descriptor_output_dtype must be INT8, BF16, or "
                      "FP32");
        }
      }
      canonicalize_schema0_superpoint_representations(&out.superpoint);
      if (const auto metadata_error = validate_superpoint_static_metadata(
              out.superpoint, /*require_resolved_profile=*/false)) {
        return fail("boxdecode SuperPoint MPK metadata is invalid: " + *metadata_error);
      }
    }
  }
  const auto tess_needed = terminal_stage ? std::optional<bool>(route_flags.tess_needed)
                                          : resolve_external_boxdecode_tess_needed_local(
                                                contract, *mla_stage, logical_outputs, route_flags,
                                                out.decode_type, error_message);
  if (!tess_needed.has_value()) {
    return std::nullopt;
  }
  out.tess_needed = *tess_needed;
  out.quant_needed = route_flags.quant_needed;
  out.topk = 0;
  out.detection_threshold = 0.0;
  out.nms_iou_threshold = 0.0;
  out.input_dtype = normalize_mpk_dtype_token_local(mla_stage->canonical_output_dtype);
  if (out.input_dtype.empty()) {
    out.input_dtype = normalize_mpk_dtype_token_local(mla_stage->frame_type);
  }
  const auto effective_terminal_plugin_index = plugin_index_from_pointer(contract, boxdecode_stage);
  std::size_t effective_terminal_pos = terminal_pos;
  if (effective_terminal_plugin_index.has_value()) {
    const auto pos_it = execution_positions.find(*effective_terminal_plugin_index);
    if (pos_it == execution_positions.end() || pos_it->second <= mla_pos) {
      return fail("boxdecode model-managed facts require a terminal stage after MLA");
    }
    effective_terminal_pos = pos_it->second;
  }
  const auto selected_lineages = select_boxdecode_lineages_local(
      contract, *mla_stage, *mla_index, logical_outputs, execution_positions, mla_pos,
      effective_terminal_pos, out.decode_type, terminal_stage == nullptr, error_message);
  if (!selected_lineages.has_value()) {
    return std::nullopt;
  }
  const auto& lineage_roots = selected_lineages->roots;
  const auto selected_source_slots = selected_lineage_source_slots_local(
      contract, *mla_stage, logical_outputs, *selected_lineages);
  const bool explicit_unpack_boundary = selected_lineages->explicit_unpack_boundary;
  const bool preserve_raw_packed_parent_source =
      terminal_stage == nullptr && selected_lineages->preserve_raw_packed_parent_source &&
      mla_stage->output_tensors.size() == 1U;
  // Several MLA outputs and no unpack plugin (EfficientSAM3: detections in MLA_0_0, sliced by
  // "slice_MLA_0_unpack/tuple_get_item_0_slice_transform"; logits in MLA_0_1): a head binds the
  // MLA output segment the MLA stage publishes, not the name of the plugin BoxDecode replaces,
  // which no stage publishes in this route.
  const bool direct_multi_output_parent_source = terminal_stage == nullptr &&
                                                 !explicit_unpack_boundary &&
                                                 mla_stage->output_tensors.size() > 1U;
  const auto terminal_plugin_index = effective_terminal_plugin_index;
  if (boxdecode_stage && (!terminal_plugin_index.has_value() ||
                          boxdecode_stage->input_tensors.size() != logical_outputs.size())) {
    return fail("boxdecode terminal plugin requires one exact input binding per selected head");
  }
  const auto terminal_order = resolve_boxdecode_terminal_order_local(
      contract, execution_positions, outgoing_edges, lineage_roots, terminal_plugin_index,
      effective_terminal_pos, error_message);
  if (!terminal_order.has_value()) {
    return std::nullopt;
  }
  const auto& terminal_inputs = terminal_order->first;
  const auto& terminal_consumer_order = terminal_order->second;
  out.tensors.reserve(logical_outputs.size());
  out.tensor_names.reserve(logical_outputs.size());
  for (std::size_t i = 0; i < logical_outputs.size(); ++i) {
    const auto& tensor = logical_outputs[i];
    const std::vector<std::int64_t> logical_shape =
        !tensor.logical_shape.empty() ? tensor.logical_shape : tensor.mpk_shape;
    int h = 0;
    int w = 0;
    int c = 0;
    if (!dims_from_mpk_shape_local(logical_shape, &h, &w, &c,
                                   box_decode_type_is_sam(out.decode_type))) {
      return fail("boxdecode model-managed contract requires explicit upstream tensor geometry");
    }
    const std::string entry_dtype = normalize_mpk_dtype_token_local(
        !tensor.logical_dtype.empty() ? tensor.logical_dtype : tensor.dtype);
    const int elem_bytes = dtype_size_bytes_local(entry_dtype);

    int physical_h = h;
    int physical_w = w;
    int physical_c = c;
    if (elem_bytes > 0 && tensor.stride_bytes.size() == logical_shape.size() &&
        tensor.stride_bytes.size() >= 3U) {
      // MLA boundary views published after an unpack+slice keep the logical shape
      // (for example [1,80,80,4]) but preserve the parent storage strides
      // (for example [102400,1280,16,2] for BF16 [1,80,80,8]).  Reuse those
      // existing MPK stride facts: input_shape is the physical/storage HWC view
      // consumed by objectdecode, slice_shape is the logical region to decode.
      const std::size_t rank = tensor.stride_bytes.size();
      const std::int64_t stride_w = tensor.stride_bytes[rank - 2U];
      const std::int64_t stride_c = tensor.stride_bytes[rank - 1U];
      if (stride_c == elem_bytes && stride_w > 0 &&
          (stride_w % static_cast<std::int64_t>(elem_bytes)) == 0) {
        const auto inferred_physical_c =
            static_cast<int>(stride_w / static_cast<std::int64_t>(elem_bytes));
        if (inferred_physical_c >= c) {
          physical_c = inferred_physical_c;
        }
      }
    }
    const std::uint64_t physical_size_bytes =
        elem_bytes > 0
            ? static_cast<std::uint64_t>(physical_h) * static_cast<std::uint64_t>(physical_w) *
                  static_cast<std::uint64_t>(physical_c) * static_cast<std::uint64_t>(elem_bytes)
            : tensor.size_bytes;

    BoxDecodeTensorStaticContract entry;
    entry.input_shape = {physical_h, physical_w, physical_c};
    entry.slice_shape = {h, w, c};
    entry.data_type = entry_dtype;
    entry.layout = "HWC";
    if (entry.data_type.empty()) {
      return fail("boxdecode model-managed contract requires explicit upstream tensor dtype");
    }
    if (tensor.name.empty() && tensor.segment_name.empty()) {
      return fail("boxdecode model-managed contract requires explicit upstream tensor name");
    }
    entry.logical_name = !tensor.name.empty() ? tensor.name : tensor.segment_name;
    entry.backend_name = entry.logical_name;
    entry.source_logical_output_index =
        tensor.tensor_index >= 0 ? tensor.tensor_index : static_cast<int>(i);
    entry.source_output_slot = selected_source_slots[i];
    const bool published_segment_distinct =
        !tensor.name.empty() && !tensor.segment_name.empty() && tensor.name != tensor.segment_name;
    const int source_physical_index =
        tensor.source_physical_index >= 0 ? tensor.source_physical_index : tensor.physical_index;
    std::string source_parent_segment_name;
    if (source_physical_index >= 0 && mla_index.has_value() &&
        static_cast<std::size_t>(source_physical_index) <
            contract.plugins[*mla_index].output_tensors.size()) {
      const auto& source_tensor =
          contract.plugins[*mla_index]
              .output_tensors[static_cast<std::size_t>(source_physical_index)];
      source_parent_segment_name =
          !source_tensor.segment_name.empty()
              ? source_tensor.segment_name
              : (!source_tensor.name.empty() ? source_tensor.name : std::string());
    }
    // Boxdecode consumes logical tensor views from the runtime TensorBuffer contract. The
    // byte offset that matters here is therefore the published view offset within the bound
    // source segment, not the parent-carrier base offset. Preserving the logical view offset is
    // what allows grouped MLA heads that share one parent segment to resolve each sub-view at the
    // correct position instead of re-reading every head from byte offset 0 of the parent.
    std::int64_t source_byte_offset = tensor.source_byte_offset;
    if (source_byte_offset == 0 && tensor.byte_offset > 0) {
      source_byte_offset = tensor.byte_offset;
    }
    if ((preserve_raw_packed_parent_source || explicit_unpack_boundary ||
         direct_multi_output_parent_source) &&
        !source_parent_segment_name.empty()) {
      entry.source_segment_name = source_parent_segment_name;
    } else {
      entry.source_segment_name =
          published_segment_distinct
              ? tensor.name
              : (!tensor.segment_name.empty() ? tensor.segment_name : entry.logical_name);
    }
    entry.source_physical_index = source_physical_index;
    entry.source_byte_offset = source_byte_offset;
    entry.source_size_bytes = physical_size_bytes > 0U ? physical_size_bytes : tensor.size_bytes;
    out.tensors.push_back(std::move(entry));
    out.tensor_names.push_back(out.tensors.back().logical_name);
    BoxDecodePhysicalInputStaticContract physical_input;
    if ((preserve_raw_packed_parent_source || explicit_unpack_boundary ||
         direct_multi_output_parent_source) &&
        !source_parent_segment_name.empty()) {
      physical_input.name = source_parent_segment_name;
    }
    if (physical_input.name.empty()) {
      physical_input.name =
          explicit_unpack_boundary
              ? out.tensors.back().source_segment_name
              : (!tensor.segment_name.empty() ? tensor.segment_name
                                              : out.tensors.back().source_segment_name);
    }
    physical_input.physical_index = out.tensors.back().source_physical_index;
    physical_input.byte_offset = out.tensors.back().source_byte_offset;
    physical_input.size_bytes = out.tensors.back().source_size_bytes;
    out.physical_inputs.push_back(std::move(physical_input));
  }

  if (out.tensors.empty()) {
    return fail("boxdecode model-managed contract resolved no upstream tensors");
  }
  if (out.input_dtype.empty()) {
    out.input_dtype = out.tensors.front().data_type;
  }

  std::vector<BoxDecodeTensorLineageFactsLocal> lineage_facts;
  lineage_facts.reserve(out.tensors.size());
  for (std::size_t i = 0; i < lineage_roots.size(); ++i) {
    const auto facts = collect_boxdecode_tensor_lineage_facts_local(
        contract, execution_positions, outgoing_edges, lineage_roots[i].first,
        lineage_roots[i].second, terminal_plugin_index, terminal_inputs[i], effective_terminal_pos,
        error_message, box_decode_type_is_sam(out.decode_type));
    if (!facts.has_value()) {
      return std::nullopt;
    }
    lineage_facts.push_back(*facts);
  }

  bool saw_packed_source = false;
  bool saw_dense_source = false;
  bool saw_quantized_source = false;
  bool saw_float_source = false;
  const bool per_port_dtype = box_decode_type_uses_per_port_dtype(out.decode_type);
  bool mixed_dtypes = false;
  std::string selected_carrier_dtype;
  for (std::size_t i = 0; i < out.tensors.size(); ++i) {
    const auto& facts = lineage_facts[i];
    auto& tensor = out.tensors[i];

    // A per-port decoder may read a dense port beside packed ones; only packed ports are tiled.
    const bool dense_port =
        facts.source_storage_kind == BoxDecodeSourceStorageKind::DenseHwcPhysical;
    if (out.tess_needed && !facts.detess_slice.has_value() && !(per_port_dtype && dense_port)) {
      return fail("boxdecode tessellated route requires upstream detess slice facts for every "
                  "input tensor");
    }

    if (!facts.source_storage_kind.has_value() ||
        *facts.source_storage_kind == BoxDecodeSourceStorageKind::Unknown) {
      return fail("boxdecode MPK contract could not resolve source storage kind");
    }

    tensor.source_storage_kind = *facts.source_storage_kind;

    if (tensor.source_storage_kind == BoxDecodeSourceStorageKind::PackedCBlock ||
        tensor.source_storage_kind == BoxDecodeSourceStorageKind::PackedHwcC16) {
      saw_packed_source = true;
      if (!facts.packed_frame_hwc.has_value() || !facts.detess_slice.has_value() ||
          !facts.source_size_bytes.has_value() || !facts.source_dtype.has_value()) {
        return fail("boxdecode packed/cblock source missing MPK detess source facts");
      }

      const auto& hwc = *facts.packed_frame_hwc;
      tensor.input_shape = {hwc[0], hwc[1], hwc[2]};
      // detess_slice is {w, h, c}; slice_shape convention is {h, w, c}.
      tensor.slice_shape = {(*facts.detess_slice)[1], (*facts.detess_slice)[0],
                            (*facts.detess_slice)[2]};
      tensor.data_type = *facts.source_dtype;
      tensor.source_size_bytes = *facts.source_size_bytes;
    } else if (tensor.source_storage_kind == BoxDecodeSourceStorageKind::DenseHwcPhysical) {
      saw_dense_source = true;
      if (!facts.dense_source_hwc.has_value()) {
        return fail("boxdecode dense HWC source missing MPK physical HWC facts");
      }

      const auto& hwc = *facts.dense_source_hwc;
      tensor.input_shape = {hwc[0], hwc[1], hwc[2]};
      if (facts.logical_slice_hwc.has_value()) {
        const auto& slice_hwc = *facts.logical_slice_hwc;
        tensor.slice_shape = {slice_hwc[0], slice_hwc[1], slice_hwc[2]};
      }
      if (facts.source_dtype.has_value()) {
        tensor.data_type = *facts.source_dtype;
      }
      if (facts.source_size_bytes.has_value()) {
        tensor.source_size_bytes = *facts.source_size_bytes;
      }
    }

    if (i < out.physical_inputs.size()) {
      out.physical_inputs[i].size_bytes = tensor.source_size_bytes;
    }

    const std::string carrier_dtype = normalize_mpk_dtype_token_local(tensor.data_type);
    if (selected_carrier_dtype.empty()) {
      selected_carrier_dtype = carrier_dtype;
    } else if (selected_carrier_dtype != carrier_dtype) {
      if (!per_port_dtype || !dtype_is_per_port_mixable_local(selected_carrier_dtype) ||
          !dtype_is_per_port_mixable_local(carrier_dtype)) {
        return fail("boxdecode selected carrier lineages mix incompatible source dtypes");
      }
      mixed_dtypes = true;
    }
    if (dtype_is_quantized_like_local(carrier_dtype)) {
      saw_quantized_source = true;
    } else if (dtype_is_float_like_local(carrier_dtype)) {
      saw_float_source = true;
    } else {
      return fail("boxdecode selected carrier lineage has an unsupported source dtype at tensor " +
                  std::to_string(i));
    }
    if (dtype_is_float_like_local(tensor.data_type) &&
        (facts.dq_scale.has_value() || facts.dq_zp.has_value())) {
      return fail("boxdecode selected BF16/float carrier lineage contradicts typed Dequant "
                  "qparams");
    }
  }
  if (!per_port_dtype && saw_quantized_source && saw_float_source) {
    return fail("boxdecode selected carrier lineages mix quantized and BF16/float source "
                "domains");
  }
  if (route_flags.quant_needed && !saw_quantized_source) {
    return fail("boxdecode quantized route contradicts the exact selected BF16/float carrier "
                "lineage");
  }
  if (!route_flags.quant_needed && saw_quantized_source) {
    return fail("boxdecode quantized carrier lineage requires exact typed Dequant qparams or "
                "complete per-port MLA quant facts");
  }
  if (!per_port_dtype && saw_packed_source && saw_dense_source) {
    return fail("boxdecode typed input boundary mixes packed and dense source storage");
  }
  if (saw_packed_source) {
    // BoxDecode owns the post-MLA detess operation. Once the selected typed
    // source views are packed/cblock, their compiler-authored storage kind is
    // the boundary authority even when the route planner has retargeted the
    // separate Detess/Dequant stages away. Do not normalize their slice/tile
    // geometry to dense or require an environment-controlled bypass.
    out.tess_needed = true;
  } else if (out.tess_needed) {
    return fail("boxdecode tessellated route contradicts its typed dense source storage");
  }
  out.input_dtype = mixed_dtypes ? "MIXED" : out.tensors.front().data_type;

  const bool segmented_single_mla_parent =
      preserve_raw_packed_parent_source && mla_stage->output_tensors.size() == 1U &&
      out.tensors.size() > 1U &&
      std::all_of(out.tensors.begin(), out.tensors.end(),
                  [](const auto& tensor) { return tensor.source_byte_offset == 0; });
  if (segmented_single_mla_parent) {
    std::uint64_t source_byte_offset = 0U;
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      if (source_byte_offset >
          static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return fail("boxdecode segmented tensor source byte offset overflows int64");
      }
      out.tensors[i].source_byte_offset = static_cast<std::int64_t>(source_byte_offset);
      if (i < out.physical_inputs.size()) {
        out.physical_inputs[i].byte_offset = out.tensors[i].source_byte_offset;
      }
      source_byte_offset += out.tensors[i].source_size_bytes;
    }

    const auto parent_size =
        static_cast<std::uint64_t>(mla_stage->output_tensors.front().size_bytes);
    if (parent_size > 0U && source_byte_offset != parent_size) {
      return fail("boxdecode segmented tensor byte spans do not sum to MPK MLA output size: sum=" +
                  std::to_string(source_byte_offset) + " parent=" + std::to_string(parent_size));
    }
  }

  if (!terminal_consumer_order.empty()) {
    apply_permutation_local(&out.tensors, terminal_consumer_order);
    apply_permutation_local(&out.tensor_names, terminal_consumer_order);
    apply_permutation_local(&out.physical_inputs, terminal_consumer_order);
    apply_permutation_local(&lineage_facts, terminal_consumer_order);
    if (!mixed_dtypes) {
      out.input_dtype = out.tensors.front().data_type;
    }
  }

  // Float ports of a per-port decoder keep the identity (1.0, 0).
  out.dq_scale.assign(out.tensors.size(), 1.0);
  out.dq_zp.assign(out.tensors.size(), 0);
  if (route_flags.quant_needed) {
    std::vector<std::string> carrier_dtypes;
    std::vector<int> selected_slots;
    bool branch_quant_complete = true;
    bool branch_quant_any = false;
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      const auto& tensor = out.tensors[i];
      carrier_dtypes.push_back(normalize_mpk_dtype_token_local(tensor.data_type));
      selected_slots.push_back(tensor.source_output_slot >= 0 ? tensor.source_output_slot
                                                              : tensor.source_logical_output_index);
      if (dtype_is_quantized_like_local(carrier_dtypes.back())) {
        const bool has_scale = lineage_facts[i].dq_scale.has_value();
        const bool has_zp = lineage_facts[i].dq_zp.has_value();
        branch_quant_complete = branch_quant_complete && has_scale && has_zp;
        branch_quant_any = branch_quant_any || has_scale || has_zp;
      }
    }
    if (branch_quant_any && !branch_quant_complete) {
      return fail("boxdecode quantized route requires explicit per-branch quant facts for every "
                  "quantized input tensor");
    }
    if (!branch_quant_any && !exact_selected_quant_contract_local(mla_stage->quant, selected_slots,
                                                                  carrier_dtypes, error_message)) {
      return std::nullopt;
    }
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      if (!dtype_is_quantized_like_local(carrier_dtypes[i])) {
        continue;
      }
      const auto slot = static_cast<std::size_t>(selected_slots[i]);
      out.dq_scale[i] =
          branch_quant_any ? *lineage_facts[i].dq_scale : mla_stage->quant->scales[slot];
      out.dq_zp[i] =
          branch_quant_any ? *lineage_facts[i].dq_zp : mla_stage->quant->zero_points[slot];
      if (!validate_selected_scalar_quant_local(out.dq_scale[i], out.dq_zp[i], carrier_dtypes[i],
                                                error_message)) {
        return std::nullopt;
      }
    }
  }

  if (out.decode_type == BoxDecodeType::SuperPoint) {
    if (out.tensors.size() != 2U) {
      return fail("boxdecode SuperPoint contract requires exactly two logical inputs "
                  "(detector logits and descriptor grid)");
    }
    auto logical_shape =
        [](const BoxDecodeTensorStaticContract& tensor) -> const std::vector<int>& {
      // Packed input_shape is the full logical frame while slice_shape is the
      // MLA tessellation tile. Dense HWC uses
      // slice_shape for its logical (unpadded) view.
      if (tensor.source_storage_kind == BoxDecodeSourceStorageKind::PackedCBlock ||
          tensor.source_storage_kind == BoxDecodeSourceStorageKind::PackedHwcC16) {
        return tensor.input_shape;
      }
      return tensor.slice_shape.size() >= 3U ? tensor.slice_shape : tensor.input_shape;
    };
    auto logical_channels = [&](const BoxDecodeTensorStaticContract& tensor) {
      const auto& shape = logical_shape(tensor);
      return shape.size() >= 3U ? shape.back() : 0;
    };
    auto name_matches = [](const BoxDecodeTensorStaticContract& tensor, const std::string& id) {
      return !id.empty() && (tensor.logical_name == id || tensor.backend_name == id ||
                             tensor.source_segment_name == id);
    };
    int detector_index = -1;
    int descriptor_index = -1;
    int detector_id_matches = 0;
    int descriptor_id_matches = 0;
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      if (name_matches(out.tensors[i], out.superpoint.detector_tensor_id)) {
        detector_index = static_cast<int>(i);
        ++detector_id_matches;
      }
      if (name_matches(out.tensors[i], out.superpoint.descriptor_tensor_id)) {
        descriptor_index = static_cast<int>(i);
        ++descriptor_id_matches;
      }
    }
    if (!out.superpoint.detector_tensor_id.empty() && detector_id_matches != 1) {
      return fail("boxdecode SuperPoint detector_tensor_id '" + out.superpoint.detector_tensor_id +
                  "' must match exactly one logical input tensor");
    }
    if (!out.superpoint.descriptor_tensor_id.empty() && descriptor_id_matches != 1) {
      return fail("boxdecode SuperPoint descriptor_tensor_id '" +
                  out.superpoint.descriptor_tensor_id +
                  "' must match exactly one logical input tensor");
    }
    // Once SuperPoint is selected, the uniquely-shaped 65-channel tensor is an unambiguous role
    // binding. This never selects the numerical profile.
    if (detector_index < 0) {
      for (std::size_t i = 0; i < out.tensors.size(); ++i) {
        if (logical_channels(out.tensors[i]) == 65) {
          if (detector_index >= 0) {
            return fail("boxdecode SuperPoint has multiple 65-channel detector candidates; "
                        "declare detector_tensor_id in the MPK");
          }
          detector_index = static_cast<int>(i);
        }
      }
    }
    if (detector_index >= 0 && descriptor_index < 0) {
      descriptor_index = 1 - detector_index;
    }
    if (detector_index < 0 || descriptor_index < 0 || detector_index == descriptor_index) {
      return fail("boxdecode SuperPoint could not bind unique detector/descriptor tensor roles; "
                  "declare detector_tensor_id and descriptor_tensor_id in the MPK");
    }
    auto& detector = out.tensors[static_cast<std::size_t>(detector_index)];
    auto& descriptor = out.tensors[static_cast<std::size_t>(descriptor_index)];
    detector.role = BoxDecodeTensorRole::DetectorLogits;
    descriptor.role = BoxDecodeTensorRole::DescriptorGrid;
    if (logical_channels(detector) != 65) {
      return fail("boxdecode SuperPoint detector tensor must have 65 logical channels");
    }
    const int descriptor_dim = logical_channels(descriptor);
    if (descriptor_dim <= 0 ||
        (out.superpoint.descriptor_dim > 0 && descriptor_dim != out.superpoint.descriptor_dim)) {
      return fail("boxdecode SuperPoint descriptor tensor dimension conflicts with the MPK");
    }
    out.superpoint.descriptor_dim = descriptor_dim;
    const auto& detector_shape = logical_shape(detector);
    const auto& descriptor_shape = logical_shape(descriptor);
    const int detector_h = detector_shape[0];
    const int detector_w = detector_shape[1];
    const int descriptor_h = descriptor_shape[0];
    const int descriptor_w = descriptor_shape[1];
    if (detector_h != descriptor_h || detector_w != descriptor_w) {
      return fail("boxdecode SuperPoint detector and descriptor coarse geometry must match");
    }
  }

  if (route_flags.quant_needed && !mixed_dtypes && !out.tensors.empty()) {
    std::string quant_tensor_dtype;
    for (const auto& tensor : out.tensors) {
      if (dtype_is_quantized_like_local(tensor.data_type)) {
        quant_tensor_dtype = normalize_mpk_dtype_token_local(tensor.data_type);
        break;
      }
    }
    if (quant_tensor_dtype.empty()) {
      if (dtype_is_quantized_like_local(out.input_dtype)) {
        quant_tensor_dtype = normalize_mpk_dtype_token_local(out.input_dtype);
      } else {
        return fail("boxdecode quantized route requires explicit upstream quantized tensor dtype");
      }
    }
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      if (!dtype_is_quantized_like_local(out.tensors[i].data_type)) {
        return fail("boxdecode quantized route requires quantized upstream tensor dtype for tensor "
                    "index " +
                    std::to_string(i));
      }
    }
    if (!dtype_is_quantized_like_local(out.input_dtype)) {
      out.input_dtype = quant_tensor_dtype;
    }
  }

  if (box_decode_type_is_sam(out.decode_type)) {
    // SAM MPKs pack or cast their heads behind unpack/slice/cast plugins; the
    // names carry no role. Bind them by position and geometry instead.
    if (!bind_sam_tensor_roles(&out, error_message)) {
      return std::nullopt;
    }
    return out;
  }

  const bool grouped_geometry = contract_looks_grouped_by_role_yolov8_local(out);
  bool grouped_lineage_evidence = false;
  bool grouped_lineage_conflict = false;
  if (grouped_geometry) {
    const std::size_t heads = out.tensors.size() / 2U;
    for (std::size_t i = 0; i < lineage_facts.size(); ++i) {
      const bool score_port = i >= heads;
      const int expected_head = static_cast<int>(score_port ? i - heads : i);
      const auto expected_role =
          score_port ? BoxDecodeTensorRoleLocal::Score : BoxDecodeTensorRoleLocal::Regression;
      const auto& facts = lineage_facts[i];
      if (facts.role != BoxDecodeTensorRoleLocal::Unknown || facts.head_index.has_value()) {
        grouped_lineage_evidence = true;
        grouped_lineage_conflict = grouped_lineage_conflict || facts.role != expected_role ||
                                   !facts.head_index.has_value() ||
                                   *facts.head_index != expected_head;
      }
      if (score_port && facts.score_domain != BoxDecodeScoreDomainLocal::Unknown) {
        grouped_lineage_evidence = true;
      }
    }
  }
  const bool explicit_grouped_yolo_family = decode_type_is_yolov8_family_local(out.decode_type) ||
                                            decode_type_is_yolov26_family_local(out.decode_type);
  const bool compatible_unspecified_grouped_lineage =
      out.decode_type == BoxDecodeType::Unspecified && grouped_lineage_evidence &&
      !grouped_lineage_conflict;
  const bool strict_grouped_yolo_lineage =
      grouped_geometry && (explicit_grouped_yolo_family || compatible_unspecified_grouped_lineage);
  if (strict_grouped_yolo_lineage) {
    const std::size_t heads = out.tensors.size() / 2U;
    BoxDecodeScoreDomainLocal uniform_domain = BoxDecodeScoreDomainLocal::Unknown;
    bool complete_score_domain = heads > 0U;
    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      auto& facts = lineage_facts[i];
      const bool score_port = i >= heads;
      const int expected_head = static_cast<int>(score_port ? i - heads : i);
      const auto expected_role =
          score_port ? BoxDecodeTensorRoleLocal::Score : BoxDecodeTensorRoleLocal::Regression;
      if (facts.role != BoxDecodeTensorRoleLocal::Unknown && facts.role != expected_role) {
        return fail("boxdecode grouped-YOLO semantic role conflicts with exact MLA port order");
      }
      if (facts.head_index.has_value() && *facts.head_index != expected_head) {
        return fail("boxdecode grouped-YOLO head index conflicts with exact MLA port order");
      }
      if (facts.role != BoxDecodeTensorRoleLocal::Unknown ||
          facts.score_domain != BoxDecodeScoreDomainLocal::Unknown) {
        facts.role = expected_role;
        facts.head_index = expected_head;
      }
      if (!score_port) {
        continue;
      }
      if (facts.score_domain == BoxDecodeScoreDomainLocal::Unknown) {
        complete_score_domain = false;
        continue;
      }
      if (uniform_domain == BoxDecodeScoreDomainLocal::Unknown) {
        uniform_domain = facts.score_domain;
      } else if (uniform_domain != facts.score_domain) {
        return fail("boxdecode grouped-YOLO score heads expose mixed probability/logit domains");
      }
    }

    for (std::size_t i = 0; i < out.tensors.size(); ++i) {
      const std::string semantic_name =
          synthesize_boxdecode_tensor_name_from_lineage_local(lineage_facts[i]);
      if (!semantic_name.empty()) {
        out.tensors[i].logical_name = semantic_name;
        out.tensors[i].backend_name = semantic_name;
        if (i < out.tensor_names.size()) {
          out.tensor_names[i] = semantic_name;
        }
      } else if (boxdecode_tensor_has_semantic_name_local(out.tensors[i])) {
        const std::string neutral_name = "input_tensor_" + std::to_string(i);
        out.tensors[i].logical_name = neutral_name;
        out.tensors[i].backend_name = neutral_name;
        if (i < out.tensor_names.size()) {
          out.tensor_names[i] = neutral_name;
        }
      }
    }

    out.score_activation = BoxDecodeScoreActivation::Unknown;
    out.decode_type_option = BoxDecodeTypeOption::Auto;
    if (complete_score_domain && uniform_domain == BoxDecodeScoreDomainLocal::Probability) {
      out.score_activation = BoxDecodeScoreActivation::Identity;
      out.decode_type_option = BoxDecodeTypeOption::GroupedByRoleProbability;
    } else if (complete_score_domain && uniform_domain == BoxDecodeScoreDomainLocal::Logit) {
      out.score_activation = BoxDecodeScoreActivation::Sigmoid;
      out.decode_type_option = BoxDecodeTypeOption::GroupedByRoleLogit;
    }
  } else {
    maybe_restore_boxdecode_semantic_names_from_lineage_local(&out, lineage_facts);
    maybe_restore_grouped_role_semantic_names_from_structure_local(&out);
    maybe_infer_score_activation_from_boxdecode_contract_local(&out);
    maybe_override_quantized_yolov8_score_activation_local(&out);
    maybe_default_float_yolo_score_activation_local(&out);
    maybe_infer_yolov8_decode_type_option_local(&out);
  }
  apply_raw_yolov6_yolox_contract_overrides_local(&out);

  return out;
}

std::optional<BoxDecodeStaticContract> build_boxdecode_static_contract_from_compiled_upstream(
    const simaai::neat::CompiledNodeContract& upstream_stage, BoxDecodeType decode_type,
    const BoxDecodeStandaloneContractOverrides& overrides, std::string* error_message) {
  auto fail = [&](std::string message) -> std::optional<BoxDecodeStaticContract> {
    set_error(error_message, std::move(message));
    return std::nullopt;
  };
  set_error(error_message, {});

  const auto* runtime = compiled_runtime_contract_from_stage(&upstream_stage);
  if (!runtime) {
    return fail("boxdecode inferred contract requires typed upstream runtime contract");
  }
  if (runtime->logical_outputs.empty()) {
    return fail("boxdecode inferred contract requires upstream logical output tensors");
  }

  const auto ordered = ordered_logical_outputs_from_runtime_contract_local(*runtime);
  if (ordered.empty()) {
    return fail("boxdecode inferred contract requires ordered upstream logical outputs");
  }

  BoxDecodeStaticContract out;
  out.decode_type = decode_type;
  out.score_activation = BoxDecodeScoreActivation::Unknown;

  out.input_dtype = normalize_mpk_dtype_token_local(ordered.front()->dtype);
  if (out.input_dtype.empty()) {
    return fail("boxdecode inferred contract requires explicit upstream tensor dtype");
  }
  out.quant_needed = dtype_is_quantized_like_local(out.input_dtype);
  out.tess_needed = false;
  // Hand-built graphs carry no model-pack packing facts: apply caller-supplied overrides.
  if (overrides.tess_needed.has_value()) {
    out.tess_needed = *overrides.tess_needed;
  }
  if (overrides.quant_needed.has_value()) {
    out.quant_needed = *overrides.quant_needed;
  }

  out.tensors.reserve(ordered.size());
  out.tensor_names.reserve(ordered.size());
  out.physical_inputs.reserve(ordered.size());
  out.dq_scale.reserve(ordered.size());
  out.dq_zp.reserve(ordered.size());

  for (std::size_t i = 0; i < ordered.size(); ++i) {
    const auto& logical = *ordered[i];
    int h = 0;
    int w = 0;
    int c = 0;
    if (!dims_from_logical_output_local(logical, &h, &w, &c)) {
      return fail("boxdecode inferred contract requires explicit upstream tensor geometry for "
                  "tensor index " +
                  std::to_string(i));
    }

    const std::string tensor_name = tensor_name_from_logical_output_local(logical, i);
    const std::string dtype = normalize_mpk_dtype_token_local(logical.dtype);
    if (dtype.empty()) {
      return fail("boxdecode inferred contract requires explicit upstream tensor dtype for tensor "
                  "index " +
                  std::to_string(i));
    }

    int output_slot = static_cast<int>(i);
    for (const auto& route : runtime->output_order) {
      if (route.logical_output_index == logical.logical_index) {
        output_slot = route.output_slot;
        break;
      }
    }
    if (logical.output_slot >= 0) {
      output_slot = logical.output_slot;
    }

    BoxDecodeTensorStaticContract entry;
    entry.input_shape = {h, w, c};
    entry.slice_shape = {h, w, c};
    entry.data_type = dtype;
    // input_shape is canonical HWC, independently of upstream logical axes.
    entry.layout = "HWC";
    entry.logical_name = !logical.logical_name.empty() ? logical.logical_name : tensor_name;
    entry.backend_name = !logical.backend_name.empty() ? logical.backend_name : tensor_name;
    entry.source_segment_name = !logical.segment_name.empty() ? logical.segment_name : tensor_name;
    entry.source_logical_output_index =
        logical.logical_index >= 0 ? logical.logical_index : static_cast<int>(i);
    entry.source_output_slot = output_slot;
    entry.source_physical_index = logical.physical_index;
    entry.source_byte_offset = logical.byte_offset;
    entry.source_size_bytes = logical.size_bytes;
    // No model pack here, so the byte layout is not inferable: take it from the caller override if
    // supplied, otherwise leave Unknown and let subset extraction fail fast.
    if (overrides.source_storage_kind.has_value()) {
      entry.source_storage_kind = *overrides.source_storage_kind;
    }
    if ((entry.source_storage_kind == BoxDecodeSourceStorageKind::DenseHwcPhysical ||
         entry.source_storage_kind == BoxDecodeSourceStorageKind::Unknown) &&
        !logical.stride_bytes.empty()) {
      const auto linear = boxdecode_linear_storage(logical.shape, logical.stride_bytes,
                                                   logical.layout, dtype_size_bytes_local(dtype));
      if (!linear)
        return fail("boxdecode upstream linear strides have invalid geometry at tensor index " +
                    std::to_string(i));
      entry.stride_bytes = linear->stride_bytes;
    }
    out.tensors.push_back(entry);
    out.tensor_names.push_back(entry.logical_name);

    BoxDecodePhysicalInputStaticContract physical;
    physical.name = entry.source_segment_name;
    physical.physical_index = entry.source_physical_index;
    physical.byte_offset = entry.source_byte_offset;
    physical.size_bytes = entry.source_size_bytes;
    out.physical_inputs.push_back(std::move(physical));

    const bool needs_quant = box_decode_type_uses_per_port_dtype(decode_type)
                                 ? dtype_is_quantized_like_local(dtype)
                                 : out.quant_needed;
    if (box_decode_type_uses_per_port_dtype(decode_type)) {
      out.quant_needed = out.quant_needed || needs_quant;
      if (needs_quant && logical.quant &&
          (logical.quant->granularity != QuantGranularity::PerTensor || logical.quant->axis != -1 ||
           logical.quant->scales.size() != 1 || logical.quant->zero_points.size() != 1))
        return fail("BoxDecode requires one authored per-tensor quantization value per INT8 port");
    }
    if (logical.quant.has_value() && !logical.quant->scales.empty() &&
        !logical.quant->zero_points.empty()) {
      out.dq_scale.push_back(logical.quant->scales.front());
      out.dq_zp.push_back(logical.quant->zero_points.front());
    } else if (!needs_quant) {
      out.dq_scale.push_back(1.0);
      out.dq_zp.push_back(0);
    } else {
      return fail("boxdecode inferred quantized contract requires upstream q_scale/q_zp for "
                  "tensor index " +
                  std::to_string(i));
    }
  }

  maybe_infer_score_activation_from_boxdecode_contract_local(&out);
  maybe_override_quantized_yolov8_score_activation_local(&out);
  maybe_default_float_yolo_score_activation_local(&out);
  maybe_infer_yolov8_decode_type_option_local(&out);
  apply_raw_yolov6_yolox_contract_overrides_local(&out);

  return out;
}

std::optional<BoxDecodeStaticContract>
build_boxdecode_static_contract_from_sample(const Sample& sample, BoxDecodeType decode_type,
                                            const std::optional<InputContract>& input_contract,
                                            const BoxDecodeStandaloneContractOverrides& overrides,
                                            std::string* error_message) {
  auto fail = [&](std::string message) -> std::optional<BoxDecodeStaticContract> {
    set_error(error_message, std::move(message));
    return std::nullopt;
  };
  set_error(error_message, {});

  TensorList tensors = tensors_from_sample(sample, true);
  if (tensors.empty()) {
    return fail("boxdecode inferred contract requires at least one tensor input sample");
  }
  maybe_reorder_tensors_by_logical_index_local(&tensors);

  BoxDecodeStaticContract out;
  out.decode_type = decode_type;
  out.score_activation = BoxDecodeScoreActivation::Unknown;

  std::string input_dtype = input_contract.has_value()
                                ? normalize_mpk_dtype_token_local(input_contract->dtype)
                                : std::string();
  if (input_dtype.empty()) {
    input_dtype =
        normalize_mpk_dtype_token_local(dtype_token_from_tensor_local(tensors.front().dtype));
  }
  if (input_dtype.empty()) {
    return fail("boxdecode inferred contract requires explicit tensor dtype");
  }
  out.input_dtype = input_dtype;
  out.quant_needed = dtype_is_quantized_like_local(input_dtype);
  out.tess_needed = false;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const std::string tensor_name = tensor_name_from_sample_local(tensors[i], i);
    // Standalone boxdecode samples can carry stale tess lineage after detess/dequant boundaries.
    // Keep the tess route only when the published sample still looks like a raw MLA head export.
    const auto tensor_dtype =
        box_decode_type_uses_per_port_dtype(decode_type)
            ? normalize_mpk_dtype_token_local(dtype_token_from_tensor_local(tensors[i].dtype))
            : input_dtype;
    if (sample_tensor_semantics_require_tess_local(tensors[i], tensor_name, tensor_dtype,
                                                   input_contract)) {
      out.tess_needed = true;
      break;
    }
  }
  // Hand-built graphs carry no model-pack packing facts: apply caller-supplied overrides.
  if (overrides.tess_needed.has_value()) {
    out.tess_needed = *overrides.tess_needed;
  }
  if (overrides.quant_needed.has_value()) {
    out.quant_needed = *overrides.quant_needed;
  }

  out.tensors.reserve(tensors.size());
  out.tensor_names.reserve(tensors.size());
  out.physical_inputs.reserve(tensors.size());
  out.dq_scale.reserve(tensors.size());
  out.dq_zp.reserve(tensors.size());

  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto& tensor = tensors[i];
    int h = 0;
    int w = 0;
    int c = 0;
    if (!dims_from_tensor_local(tensor, input_contract, &h, &w, &c)) {
      return fail(
          "boxdecode inferred contract requires explicit tensor geometry for tensor index " +
          std::to_string(i));
    }

    const std::string tensor_name = tensor_name_from_sample_local(tensor, i);
    const std::string dtype =
        box_decode_type_uses_per_port_dtype(decode_type) || input_dtype.empty()
            ? normalize_mpk_dtype_token_local(dtype_token_from_tensor_local(tensor.dtype))
            : input_dtype;
    if (dtype.empty()) {
      return fail("boxdecode inferred contract requires explicit tensor dtype for tensor index " +
                  std::to_string(i));
    }
    std::uint64_t tensor_bytes = dense_tensor_bytes_local(tensor, dtype);
    if (tensor_bytes == 0U) {
      return fail("boxdecode inferred contract requires non-zero tensor span for tensor index " +
                  std::to_string(i));
    }

    BoxDecodeTensorStaticContract entry;
    entry.input_shape = {h, w, c};
    entry.slice_shape = {h, w, c};
    entry.data_type = dtype;
    // The extractor has already normalized input_shape to HWC above.
    entry.layout = "HWC";
    entry.logical_name = tensor_name;
    entry.backend_name = tensor_name;
    entry.source_segment_name = tensor_name;
    entry.source_logical_output_index =
        tensor.route.logical_index >= 0 ? tensor.route.logical_index : static_cast<int>(i);
    entry.source_output_slot =
        tensor.route.route_slot >= 0 ? tensor.route.route_slot : static_cast<int>(i);
    entry.source_physical_index =
        tensor.route.physical_index >= 0 ? tensor.route.physical_index : static_cast<int>(i);
    entry.source_byte_offset = tensor.route.physical_byte_offset;
    entry.source_size_bytes = tensor_bytes;
    // Unlike the compiled-upstream path, from_sample has the actual tensor layout. Source storage
    // follows the (sample-derived or overridden) tess decision so it always agrees with
    // tess_needed: tessellated heads are channel-block packed; linear heads retain
    // the sample's actual strides independently of their logical axis order.
    // An explicit caller override still wins.
    if (overrides.source_storage_kind.has_value()) {
      entry.source_storage_kind = *overrides.source_storage_kind;
    } else {
      entry.source_storage_kind = out.tess_needed ? BoxDecodeSourceStorageKind::PackedCBlock
                                                  : BoxDecodeSourceStorageKind::DenseHwcPhysical;
    }
    if (entry.source_storage_kind == BoxDecodeSourceStorageKind::DenseHwcPhysical) {
      const auto linear =
          boxdecode_linear_storage(tensor.shape, tensor.strides_bytes,
                                   layout_token_from_tensor_layout_local(
                                       resolve_tensor_layout_local(tensor, input_contract)),
                                   dtype_size_bytes_local(dtype));
      if (!linear)
        return fail("boxdecode sample linear strides have invalid geometry at tensor index " +
                    std::to_string(i));
      entry.stride_bytes = linear->stride_bytes;
      entry.source_size_bytes = tensor_bytes = linear->span_bytes;
    }
    out.tensors.push_back(entry);
    out.tensor_names.push_back(tensor_name);

    BoxDecodePhysicalInputStaticContract physical;
    physical.name = tensor_name;
    physical.physical_index = entry.source_physical_index;
    physical.byte_offset = entry.source_byte_offset;
    physical.size_bytes = entry.source_size_bytes;
    out.physical_inputs.push_back(std::move(physical));

    const bool needs_quant = box_decode_type_uses_per_port_dtype(decode_type)
                                 ? dtype_is_quantized_like_local(dtype)
                                 : out.quant_needed;
    if (box_decode_type_uses_per_port_dtype(decode_type)) {
      out.quant_needed = out.quant_needed || needs_quant;
      if (needs_quant && tensor.semantic.quant &&
          (tensor.semantic.quant->axis != -1 || tensor.semantic.quant->scales.size() > 1 ||
           tensor.semantic.quant->zero_points.size() > 1 ||
           tensor.semantic.quant->scales.empty() != tensor.semantic.quant->zero_points.empty()))
        return fail("BoxDecode requires one authored per-tensor quantization value per INT8 port");
    }
    // Scalar QuantSpec.scale has multiplier semantics; it must not be copied
    // into this legacy authored-vector divisor contract without conversion.
    // An explicit InputContract q_scale/q_zp remains an authoritative fallback.
    if (tensor.semantic.quant.has_value() && !tensor.semantic.quant->scales.empty() &&
        !tensor.semantic.quant->zero_points.empty()) {
      out.dq_scale.push_back(tensor.semantic.quant->scales.front());
      out.dq_zp.push_back(tensor.semantic.quant->zero_points.front());
    } else if (input_contract.has_value() && input_contract->q_scale.has_value() &&
               input_contract->q_zp.has_value()) {
      out.dq_scale.push_back(*input_contract->q_scale);
      out.dq_zp.push_back(*input_contract->q_zp);
    } else if (!needs_quant) {
      out.dq_scale.push_back(1.0);
      out.dq_zp.push_back(0);
    } else {
      return fail("boxdecode inferred quantized contract requires q_scale/q_zp for tensor index " +
                  std::to_string(i));
    }
  }

  if (const auto inferred = resolve_boxdecode_score_activation_from_sample_local(
          tensors, decode_type, input_contract, error_message);
      inferred.has_value()) {
    out.score_activation = *inferred;
  } else if (error_message && !error_message->empty()) {
    return std::nullopt;
  }

  maybe_infer_score_activation_from_boxdecode_contract_local(&out);
  maybe_override_quantized_yolov8_score_activation_local(&out);
  maybe_default_float_yolo_score_activation_local(&out);
  maybe_infer_yolov8_decode_type_option_local(&out);
  apply_raw_yolov6_yolox_contract_overrides_local(&out);

  return out;
}

} // namespace simaai::neat::pipeline_internal::sima
