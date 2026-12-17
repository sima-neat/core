#define SIMA_NEAT_INTERNAL 1
#include "pipeline/internal/sima/static_contract/MpkDecoder.h"

#include "pipeline/internal/Utf8Path.h"
#include "pipeline/internal/sima/static_contract/AfePublicationLedger.h"
#include "pipeline/internal/sima/static_contract/KernelRegistry.h"
#include "pipeline/internal/sima/static_contract/TvmHostModuleGraph.h"

#include <glib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace simaai::neat::pipeline_internal::sima::static_contract {
namespace {

using Json = nlohmann::json;

struct DecodeAbort final {
  MpkDecodeErrorCode code;
  std::string path;
  std::string detail;
};

std::string sha256_text(const std::string_view text) {
  gchar* digest = g_compute_checksum_for_data(
      G_CHECKSUM_SHA256, reinterpret_cast<const guchar*>(text.data()), text.size());
  if (!digest) {
    return {};
  }
  std::string result(digest);
  g_free(digest);
  return result;
}

std::filesystem::path mpk_package_root(const std::filesystem::path& mpk_manifest) {
  auto root = mpk_manifest.parent_path();
  if (root.filename() == "etc") {
    root = root.parent_path();
  }
  return root;
}

std::filesystem::path first_existing(const std::vector<std::filesystem::path>& candidates) {
  for (const auto& candidate : candidates) {
    std::error_code ec;
    if (!candidate.empty() && std::filesystem::is_regular_file(candidate, ec) && !ec) {
      return candidate;
    }
  }
  return candidates.front();
}

bool is_processor(const MpkPluginIoContract& stage, const std::string_view processor) {
  return std::equal(stage.processor.begin(), stage.processor.end(), processor.begin(),
                    processor.end(), [](const char lhs, const char rhs) {
                      return std::toupper(static_cast<unsigned char>(lhs)) == rhs;
                    });
}

[[noreturn]] void reject(const MpkDecodeErrorCode code, std::string path, std::string detail) {
  throw DecodeAbort{code, std::move(path), std::move(detail)};
}

const Json* required_member_ptr(const Json& object, const char* key, std::string path) {
  if (!object.is_object() || !object.contains(key)) {
    reject(MpkDecodeErrorCode::MissingRequiredField, path + "." + key,
           "required MPK member is absent");
  }
  return &object.at(key);
}

std::string required_string(const Json& object, const char* key, const std::string& path) {
  const auto& value = *required_member_ptr(object, key, path);
  if (!value.is_string() || value.get_ref<const std::string&>().empty()) {
    reject(MpkDecodeErrorCode::InvalidField, path + "." + key, "expected a non-empty string");
  }
  return value.get<std::string>();
}

std::uint64_t positive_u64(const Json& value, const std::string& path) {
  std::uint64_t result = 0;
  if (value.is_number_unsigned()) {
    result = value.get<std::uint64_t>();
  } else if (value.is_number_integer()) {
    const auto signed_value = value.get<std::int64_t>();
    if (signed_value > 0) {
      result = static_cast<std::uint64_t>(signed_value);
    }
  }
  if (result == 0U) {
    reject(MpkDecodeErrorCode::InvalidField, path, "expected a positive integer");
  }
  return result;
}

std::int64_t integer(const Json& value, const std::string& path) {
  if (!value.is_number_integer()) {
    reject(MpkDecodeErrorCode::InvalidField, path, "expected an integer");
  }
  return value.get<std::int64_t>();
}

bool required_bool(const Json& object, const char* key, const std::string& path) {
  const auto& value = *required_member_ptr(object, key, path);
  if (!value.is_boolean()) {
    reject(MpkDecodeErrorCode::InvalidField, path + "." + key, "expected a boolean");
  }
  return value.get<bool>();
}

void require_exact_keys(const Json& object, const std::initializer_list<const char*> keys,
                        const std::string& path) {
  std::unordered_set<std::string> expected;
  for (const char* key : keys) {
    expected.emplace(key);
  }
  if (!object.is_object() || object.size() != expected.size()) {
    reject(MpkDecodeErrorCode::InvalidField, path,
           "object members do not match the exact legacy typed contract");
  }
  for (const auto& [key, value] : object.items()) {
    (void)value;
    if (!expected.contains(key)) {
      reject(MpkDecodeErrorCode::InvalidField, path + "." + key,
             "member is not part of the exact legacy typed contract");
    }
  }
}

TensorShape shape(const Json& value, const std::string& path, const bool allow_zero = false) {
  if (!value.is_array() || value.empty()) {
    reject(MpkDecodeErrorCode::InvalidField, path, "expected a non-empty integer shape array");
  }
  TensorShape result;
  result.reserve(value.size());
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto dimension = integer(value[index], path + "[" + std::to_string(index) + "]");
    if (dimension < 0 || (!allow_zero && dimension == 0)) {
      reject(MpkDecodeErrorCode::InvalidField, path + "[" + std::to_string(index) + "]",
             allow_zero ? "shape element must be non-negative"
                        : "shape dimension must be positive");
    }
    result.push_back(dimension);
  }
  return result;
}

std::vector<TensorShape> shapes(const Json& object, const char* key, const std::string& path,
                                const bool required) {
  if (!object.contains(key)) {
    if (required) {
      reject(MpkDecodeErrorCode::MissingRequiredField, path + "." + key,
             "required shape list is absent");
    }
    return {};
  }
  const auto& value = object.at(key);
  if (!value.is_array()) {
    reject(MpkDecodeErrorCode::InvalidField, path + "." + key, "expected an array of shapes");
  }
  std::vector<TensorShape> result;
  result.reserve(value.size());
  for (std::size_t index = 0; index < value.size(); ++index) {
    result.push_back(shape(value[index], path + "." + key + "[" + std::to_string(index) + "]"));
  }
  return result;
}

std::optional<std::uint64_t> element_width(const std::string& dtype);

std::vector<HostTensorTypeSpec> host_tensor_types(const Json& object, const char* key,
                                                  const std::string& path) {
  const auto& value = *required_member_ptr(object, key, path);
  if (!value.is_array() || value.empty()) {
    reject(MpkDecodeErrorCode::InvalidField, path + "." + key,
           "expected a non-empty host tensor type array");
  }
  std::vector<HostTensorTypeSpec> result;
  result.reserve(value.size());
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto item_path = path + "." + key + "[" + std::to_string(index) + "]";
    const auto& item = value[index];
    require_exact_keys(item, {"scalar", "shape"}, item_path);
    HostTensorTypeSpec type{
        required_string(item, "scalar", item_path),
        shape(*required_member_ptr(item, "shape", item_path), item_path + ".shape")};
    if (!element_width(type.scalar).has_value()) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, item_path + ".scalar",
             "host tensor scalar type has no exact registered DLPack mapping");
    }
    result.push_back(std::move(type));
  }
  return result;
}

std::vector<std::string> non_empty_strings(const Json& object, const char* key,
                                           const std::string& path) {
  const auto& value = *required_member_ptr(object, key, path);
  if (!value.is_array() || value.empty()) {
    reject(MpkDecodeErrorCode::InvalidField, path + "." + key, "expected a non-empty string array");
  }
  std::vector<std::string> result;
  result.reserve(value.size());
  std::unordered_set<std::string> unique;
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto item_path = path + "." + key + "[" + std::to_string(index) + "]";
    if (!value[index].is_string() || value[index].get_ref<const std::string&>().empty()) {
      reject(MpkDecodeErrorCode::InvalidField, item_path, "expected a non-empty string");
    }
    auto item = value[index].get<std::string>();
    if (!unique.emplace(item).second) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, item_path, "host input name is duplicated");
    }
    result.push_back(std::move(item));
  }
  return result;
}

std::vector<QuantizationSpec> quantization(const Json& object, const char* key,
                                           const std::string& path) {
  const auto& value = *required_member_ptr(object, key, path);
  if (!value.is_array() || value.empty()) {
    reject(MpkDecodeErrorCode::InvalidField, path + "." + key,
           "expected a non-empty channel-parameter array");
  }
  std::vector<QuantizationSpec> result;
  result.reserve(value.size());
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto& pair = value[index];
    const std::string pair_path = path + "." + key + "[" + std::to_string(index) + "]";
    if (!pair.is_array() || pair.size() != 2U || !pair[0].is_number() ||
        !pair[1].is_number_integer()) {
      reject(MpkDecodeErrorCode::InvalidField, pair_path,
             "expected [positive scale, integer zero-point]");
    }
    const double scale_value = pair[0].get<double>();
    if (!std::isfinite(scale_value) || scale_value <= 0.0) {
      reject(MpkDecodeErrorCode::InvalidField, pair_path + "[0]",
             "quantization scale must be finite and positive");
    }
    result.push_back({scale_value, pair[1].get<std::int64_t>()});
  }
  return result;
}

struct Node {
  std::string name;
  std::uint64_t bytes = 0;
};

std::vector<Node> nodes(const Json& object, const char* key, const std::string& path) {
  const auto& value = *required_member_ptr(object, key, path);
  if (!value.is_array() || value.empty()) {
    reject(MpkDecodeErrorCode::InvalidField, path + "." + key, "expected a non-empty node array");
  }
  std::vector<Node> result;
  result.reserve(value.size());
  for (std::size_t index = 0; index < value.size(); ++index) {
    const auto& node = value[index];
    const std::string node_path = path + "." + key + "[" + std::to_string(index) + "]";
    if (!node.is_object()) {
      reject(MpkDecodeErrorCode::InvalidField, node_path, "expected a node object");
    }
    result.push_back(
        {required_string(node, "name", node_path),
         positive_u64(*required_member_ptr(node, "size", node_path), node_path + ".size")});
  }
  return result;
}

std::optional<std::uint64_t> element_width(const std::string& dtype) {
  if (dtype == "bool" || dtype == "int8" || dtype == "uint8") {
    return 1U;
  }
  if (dtype == "int16" || dtype == "uint16" || dtype == "float16" || dtype == "bfloat16") {
    return 2U;
  }
  if (dtype == "int32" || dtype == "uint32" || dtype == "float32") {
    return 4U;
  }
  if (dtype == "int64" || dtype == "uint64" || dtype == "float64") {
    return 8U;
  }
  return std::nullopt;
}

std::optional<std::uint64_t> dense_bytes(const TensorShape& value_shape, const std::string& dtype) {
  const auto width = element_width(dtype);
  if (!width.has_value()) {
    return std::nullopt;
  }
  std::uint64_t product = *width;
  for (const auto dimension : value_shape) {
    if (dimension <= 0 || product > std::numeric_limits<std::uint64_t>::max() /
                                        static_cast<std::uint64_t>(dimension)) {
      return std::nullopt;
    }
    product *= static_cast<std::uint64_t>(dimension);
  }
  return product;
}

std::optional<std::vector<std::int64_t>>
contiguous_stride_bytes(const TensorShape& value_shape, const std::uint64_t element_bytes) {
  if (value_shape.empty() || element_bytes == 0U ||
      element_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
    return std::nullopt;
  }
  std::vector<std::int64_t> result(value_shape.size(), 0);
  std::uint64_t stride = element_bytes;
  for (std::size_t reverse = value_shape.size(); reverse > 0U; --reverse) {
    const std::size_t axis = reverse - 1U;
    if (value_shape[axis] <= 0 ||
        stride > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      return std::nullopt;
    }
    result[axis] = static_cast<std::int64_t>(stride);
    if (axis != 0U && stride > std::numeric_limits<std::uint64_t>::max() /
                                   static_cast<std::uint64_t>(value_shape[axis])) {
      return std::nullopt;
    }
    stride *= static_cast<std::uint64_t>(value_shape[axis]);
  }
  return result;
}

bool matches_contiguous_strides(const TensorShape& shape, const std::vector<std::int64_t>& actual,
                                const std::vector<std::int64_t>& dense) {
  if (actual.size() != shape.size() || dense.size() != shape.size()) {
    return false;
  }
  for (std::size_t axis = 0; axis < shape.size(); ++axis) {
    // A singleton axis never advances the address, even in a padded MLA crop.
    if (shape[axis] > 1 && actual[axis] != dense[axis]) {
      return false;
    }
  }
  return true;
}

std::optional<std::uint64_t> exact_element_width(const std::uint64_t bytes,
                                                 const TensorShape& value_shape) {
  std::uint64_t elements = 1U;
  for (const auto dimension : value_shape) {
    if (dimension <= 0 || elements > std::numeric_limits<std::uint64_t>::max() /
                                         static_cast<std::uint64_t>(dimension)) {
      return std::nullopt;
    }
    elements *= static_cast<std::uint64_t>(dimension);
  }
  if (elements == 0U || bytes % elements != 0U || bytes / elements == 0U) {
    return std::nullopt;
  }
  return bytes / elements;
}

std::optional<std::uint64_t> align_up_16(const std::uint64_t value) {
  if (value > std::numeric_limits<std::uint64_t>::max() - 15U) {
    return std::nullopt;
  }
  return (value + 15U) & ~std::uint64_t{15U};
}

bool is_qmla_dense_output_symbol(const std::string& symbol) {
  return symbol.rfind("data.ofm.persistent.afe_mla_output_", 0U) == 0U && symbol.ends_with(".b0");
}

std::optional<std::vector<std::int64_t>>
qmla_dense_last_axis_strides(const ValueSpec& value, const std::uint64_t physical_extent) {
  if (!value.logical_dtype || !value.logical_shape || value.logical_shape->empty()) {
    return std::nullopt;
  }
  if (value.representation != ValueRepresentation::Dense ||
      value.logical_layout != std::optional<std::string>{"normal"}) {
    return std::nullopt;
  }
  const auto width = element_width(*value.logical_dtype);
  const auto logical_bytes = dense_bytes(*value.logical_shape, *value.logical_dtype);
  if (!width || !logical_bytes || *logical_bytes != value.required_bytes) {
    return std::nullopt;
  }
  const auto last = value.logical_shape->back();
  if (last <= 0 ||
      static_cast<std::uint64_t>(last) > std::numeric_limits<std::uint64_t>::max() / *width) {
    return std::nullopt;
  }
  const auto padded_row = align_up_16(static_cast<std::uint64_t>(last) * *width);
  if (!padded_row) {
    return std::nullopt;
  }
  std::uint64_t prefix = 1U;
  for (std::size_t axis = 0U; axis + 1U < value.logical_shape->size(); ++axis) {
    const auto dimension = value.logical_shape->at(axis);
    if (dimension <= 0 || prefix > std::numeric_limits<std::uint64_t>::max() /
                                       static_cast<std::uint64_t>(dimension)) {
      return std::nullopt;
    }
    prefix *= static_cast<std::uint64_t>(dimension);
  }
  if (prefix > std::numeric_limits<std::uint64_t>::max() / *padded_row ||
      prefix * *padded_row != physical_extent) {
    return std::nullopt;
  }
  std::vector<std::int64_t> strides(value.logical_shape->size(), 0);
  std::uint64_t stride = *width;
  for (std::size_t reverse = value.logical_shape->size(); reverse > 0U; --reverse) {
    const auto axis = reverse - 1U;
    if (axis + 1U == value.logical_shape->size()) {
      stride = *width;
    } else if (axis + 2U == value.logical_shape->size()) {
      stride = *padded_row;
    } else {
      const auto inner = value.logical_shape->at(axis + 1U);
      if (inner <= 0 ||
          stride > std::numeric_limits<std::uint64_t>::max() / static_cast<std::uint64_t>(inner)) {
        return std::nullopt;
      }
      stride *= static_cast<std::uint64_t>(inner);
    }
    if (stride > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
      return std::nullopt;
    }
    strides[axis] = static_cast<std::int64_t>(stride);
  }
  return strides;
}

std::optional<std::uint64_t> affine_touched_span(const ValueSpec& value,
                                                 const std::vector<std::int64_t>& strides) {
  const auto width = value.logical_dtype ? element_width(*value.logical_dtype) : std::nullopt;
  if (!width || !value.logical_shape || value.logical_shape->size() != strides.size()) {
    return std::nullopt;
  }
  std::uint64_t span = *width;
  for (std::size_t axis = 0U; axis < strides.size(); ++axis) {
    const auto dimension = value.logical_shape->at(axis);
    if (dimension <= 0 || strides[axis] <= 0 ||
        static_cast<std::uint64_t>(dimension - 1) >
            (std::numeric_limits<std::uint64_t>::max() - span) /
                static_cast<std::uint64_t>(strides[axis])) {
      return std::nullopt;
    }
    span += static_cast<std::uint64_t>(dimension - 1) * static_cast<std::uint64_t>(strides[axis]);
  }
  return span;
}

bool mla_input_extent_matches(const ValueSpec& value, const std::uint64_t physical_extent,
                              const bool batch_one) {
  const auto transfer_bytes = value.storage_binding && value.storage_binding->channel_alignment > 1U
                                  ? value.storage_binding->physical_span
                                  : value.required_bytes;
  if (physical_extent == transfer_bytes) {
    return true;
  }
  const auto logical_bytes = value.logical_shape && value.logical_dtype
                                 ? dense_bytes(*value.logical_shape, *value.logical_dtype)
                                 : std::nullopt;
  const auto aligned_bytes = align_up_16(value.required_bytes);
  // Allocation tail padding does not enlarge the logical tensor payload.
  return transfer_bytes == value.required_bytes &&
         value.representation == ValueRepresentation::Dense && !value.read_expression &&
         value.logical_shape && !value.logical_shape->empty() &&
         value.logical_shape->front() == 1 && batch_one && logical_bytes &&
         *logical_bytes == value.required_bytes && aligned_bytes &&
         *aligned_bytes == physical_extent;
}

// Preserve a valid positional contract; otherwise prove a unique complete assignment.
template <typename Compatible>
std::vector<std::size_t>
resolve_mla_port_order(const std::size_t count, const Compatible& compatible,
                       const bool allow_permutation, const std::string& path) {
  std::vector<std::size_t> order(count);
  std::iota(order.begin(), order.end(), 0U);
  if (std::all_of(order.begin(), order.end(), [&](const auto i) { return compatible(i, i); }) ||
      !allow_permutation) {
    return order;
  }
  std::vector<std::vector<std::size_t>> candidates(count);
  for (std::size_t physical = 0U; physical < count; ++physical) {
    for (std::size_t logical = 0U; logical < count; ++logical) {
      if (compatible(physical, logical)) {
        candidates[physical].push_back(logical);
      }
    }
  }
  const auto match = [&](const std::size_t excluded_physical, const std::size_t excluded_logical) {
    std::vector<std::size_t> owners(count, count);
    const auto augment = [&](const auto& self, const std::size_t physical,
                             std::vector<bool>& visited) -> bool {
      for (const auto logical : candidates[physical]) {
        if (visited[logical] || (physical == excluded_physical && logical == excluded_logical)) {
          continue;
        }
        visited[logical] = true;
        if (owners[logical] == count || self(self, owners[logical], visited)) {
          owners[logical] = physical;
          return true;
        }
      }
      return false;
    };
    for (std::size_t physical = 0U; physical < count; ++physical) {
      std::vector<bool> visited(count, false);
      if (!augment(augment, physical, visited)) {
        return std::vector<std::size_t>{};
      }
    }
    std::vector<std::size_t> assignment(count);
    for (std::size_t logical = 0U; logical < count; ++logical) {
      assignment[owners[logical]] = logical;
    }
    return assignment;
  };
  order = match(count, count);
  if (order.empty()) {
    reject(MpkDecodeErrorCode::ValueSizeMismatch, path,
           "MLA port extents have no complete compatible tensor assignment");
  }
  for (std::size_t physical = 0U; physical < count; ++physical) {
    if (!match(physical, order[physical]).empty()) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
             "MLA port extents have more than one compatible tensor assignment");
    }
  }
  return order;
}

void author_mla_output_storage(ValueSpec& value, const MlaOpConfig& mla,
                               const std::size_t mla_op_index, const std::size_t output_index,
                               const std::string& symbol, const std::uint64_t physical_extent,
                               std::vector<MpkProofFact>* proof) {
  const std::string path = "$.plugins[" + std::to_string(mla_op_index) + "].output_nodes[" +
                           std::to_string(output_index) + "]";
  if (physical_extent < value.required_bytes) {
    reject(MpkDecodeErrorCode::ValueSizeMismatch, path + ".size",
           "QMLA OFM physical extent is smaller than its logical tensor");
  }
  if (physical_extent == value.required_bytes) {
    return;
  }
  if (!is_qmla_dense_output_symbol(symbol)) {
    reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
           "larger MLA output carrier has no registered QMLA dense layout ABI");
  }
  if (output_index >= mla.output_types.size() || !value.logical_dtype || !value.logical_shape ||
      *value.logical_dtype != mla.output_types[output_index].scalar ||
      *value.logical_shape != mla.output_types[output_index].shape) {
    reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
           "larger MLA output carrier has no exact typed dense QMLA contract");
  }
  value.representation = ValueRepresentation::Dense;
  value.logical_layout = "normal";
  StorageBinding binding;
  binding.kind = StorageBindingKind::Root;
  binding.carrier_id = value.id;
  binding.access = StorageAccess::ReadWrite;
  if (const auto strides = qmla_dense_last_axis_strides(value, physical_extent)) {
    const auto touched = affine_touched_span(value, *strides);
    if (!touched || *touched > physical_extent) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
             "QMLA row-padded output has an invalid affine span");
    }
    binding.physical_span = *touched;
    binding.stride_bytes = *strides;
    if (proof) {
      proof->push_back({"MLA.OFM[" + std::to_string(output_index) + "].layout",
                        "QMLA SHT_DATA extent exactly proves a 16-byte dense-last-axis pitch"});
    }
  } else {
    reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
           "larger MLA output carrier does not match the exact dense-last-axis QMLA ABI");
  }
  value.storage_binding = std::move(binding);
}

void author_mla_output_storage(ModelExecutionPlanData& data, const std::size_t mla_op_index,
                               const std::size_t output_index, const std::string& symbol,
                               const std::uint64_t physical_extent,
                               std::vector<MpkProofFact>* proof) {
  auto& op = data.ops.at(mla_op_index);
  author_mla_output_storage(data.values.at(op.outputs.at(output_index)),
                            std::get<MlaOpConfig>(op.config), mla_op_index, output_index, symbol,
                            physical_extent, proof);
}

void merge_dtype(ValueSpec& value, const std::string& dtype, const std::string& path) {
  if (value.logical_dtype.has_value() && *value.logical_dtype != dtype) {
    reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
           "conflicting exact dtype evidence for value '" + value.name + "'");
  }
  value.logical_dtype = dtype;
}

void merge_shape(ValueSpec& value, const TensorShape& value_shape, const std::string& path) {
  if (value.logical_shape.has_value() && *value.logical_shape != value_shape) {
    reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
           "conflicting exact shape evidence for value '" + value.name + "'");
  }
  value.logical_shape = value_shape;
}

void merge_public_tensor_type(ValueSpec& value, const Json& node, const std::string& path) {
  if (!node.contains("shape") || !node.contains("scalar")) {
    return;
  }
  const auto dtype = required_string(node, "scalar", path);
  const auto dimensions = shape(node.at("shape"), path + ".shape");
  const auto bytes = dense_bytes(dimensions, dtype);
  if (!bytes || *bytes != value.required_bytes) {
    reject(MpkDecodeErrorCode::ValueSizeMismatch, path,
           "public tensor shape and scalar disagree with the graph tensor's byte size");
  }
  merge_shape(value, dimensions, path + ".shape");
  merge_dtype(value, dtype, path + ".scalar");
}

void merge_layout(ValueSpec& value, const std::string& layout, const std::string& path) {
  if (value.logical_layout.has_value() && *value.logical_layout != layout) {
    reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
           "conflicting exact layout evidence for value '" + value.name + "'");
  }
  value.logical_layout = layout;
}

void merge_quantization(ValueSpec& value, const std::vector<QuantizationSpec>& q,
                        const std::string& path) {
  if (!value.quantization.empty()) {
    if (value.quantization.size() != q.size()) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path, "conflicting quantization evidence");
    }
    for (std::size_t index = 0; index < q.size(); ++index) {
      if (value.quantization[index].scale != q[index].scale ||
          value.quantization[index].zero_point != q[index].zero_point) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
               "conflicting quantization evidence");
      }
    }
  }
  value.quantization = q;
}

std::string topology_error_detail(const MlaElfIoTopologyValidation& validation) {
  std::string detail = validation.detail;
  if (validation.expected != validation.actual) {
    detail += " (expected " + std::to_string(validation.expected) + ", actual " +
              std::to_string(validation.actual) + ")";
  }
  return detail;
}

struct PluginRef {
  std::uint64_t sequence = 0;
  const Json* plugin = nullptr;
  std::size_t manifest_index = 0;
};

OpConfig parse_typed_config(const OpKind kind, const std::string_view kernel, const Json& plugin,
                            const Json& config, const Json& params, const std::string& path) {
  switch (kind) {
  case OpKind::Cast: {
    if (params.contains("in_dtype")) {
      require_exact_keys(params, {"in_dtype", "out_dtype", "input_shapes", "output_shapes"},
                         path + ".config_params.params");
    } else {
      require_exact_keys(params, {"out_dtype", "input_shapes", "output_shapes"},
                         path + ".config_params.params");
    }
    CastOpConfig result{required_string(params, "out_dtype", path + ".params")};
    if (result.output_dtype != "bfloat16" && result.output_dtype != "float32") {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params.out_dtype",
             "legacy cast has no exact registered transition for this dtype");
    }
    if (params.contains("in_dtype")) {
      const auto input_dtype = required_string(params, "in_dtype", path + ".config_params.params");
      const auto expected_input_dtype = result.output_dtype == "bfloat16" ? "float32" : "bfloat16";
      if (input_dtype != expected_input_dtype) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params.in_dtype",
               "explicit cast input dtype contradicts the registered FP32/BF16 transition");
      }
    }
    return result;
  }
  case OpKind::Quantize: {
    require_exact_keys(params,
                       {"channel_params", "num_bits", "rounding", "output_data_type",
                        "input_shapes", "output_shapes"},
                       path + ".config_params.params");
    QuantizeOpConfig result{required_string(params, "output_data_type", path + ".params"),
                            integer(*required_member_ptr(params, "num_bits", path + ".params"),
                                    path + ".params.num_bits"),
                            required_string(params, "rounding", path + ".params"),
                            quantization(params, "channel_params", path + ".params")};
    if (result.output_dtype != "int8" || result.num_bits != 8 || result.rounding != "TONEAREST") {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params",
             "legacy quantization must be exact signed INT8/TONEAREST");
    }
    return result;
  }
  case OpKind::Tessellate: {
    require_exact_keys(
        params,
        {"slice_shape", "align_c16", "cblock", "frame_type", "input_shapes", "output_shapes"},
        path + ".config_params.params");
    TessellateOpConfig result{shape(*required_member_ptr(params, "slice_shape", path + ".params"),
                                    path + ".params.slice_shape"),
                              required_bool(params, "align_c16", path + ".params"),
                              required_bool(params, "cblock", path + ".params"),
                              required_string(params, "frame_type", path + ".params")};
    if (result.frame_type != "int8" && result.frame_type != "bfloat16") {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params.frame_type",
             "legacy tessellation frame type is not registered");
    }
    return result;
  }
  case OpKind::Pack:
    require_exact_keys(params, {"input_shapes", "output_shapes"}, path + ".config_params.params");
    return PackOpConfig{};
  case OpKind::Mla: {
    const auto& resources = *required_member_ptr(plugin, "resources", path);
    if (!resources.is_object()) {
      reject(MpkDecodeErrorCode::InvalidField, path + ".resources", "expected an object");
    }
    const auto quads =
        integer(*required_member_ptr(config, "number_of_quads_to_user", path + ".config_params"),
                path + ".config_params.number_of_quads_to_user");
    if (quads <= 0) {
      reject(MpkDecodeErrorCode::InvalidField, path + ".config_params.number_of_quads_to_user",
             "number of MLA quads must be positive");
    }
    MlaOpConfig result;
    result.executable = required_string(resources, "executable", path + ".resources");
    result.number_of_quads = quads;
    if (config.contains("input_types") || config.contains("output_types")) {
      if (!config.contains("input_types") || !config.contains("output_types")) {
        reject(MpkDecodeErrorCode::MissingRequiredField, path + ".config_params",
               "typed MLA grammar requires both input_types and output_types");
      }
      result.input_types = host_tensor_types(config, "input_types", path + ".config_params");
      result.output_types = host_tensor_types(config, "output_types", path + ".config_params");
    }
    return result;
  }
  case OpKind::Unpack: {
    require_exact_keys(params, {"tensor_types", "tensor_shapes", "input_shapes", "output_shapes"},
                       path + ".config_params.params");
    const auto& types = *required_member_ptr(params, "tensor_types", path + ".params");
    if (!types.is_array() || types.empty()) {
      reject(MpkDecodeErrorCode::InvalidField, path + ".params.tensor_types",
             "expected a non-empty tensor type array");
    }
    std::vector<std::string> tensor_types;
    tensor_types.reserve(types.size());
    for (std::size_t index = 0; index < types.size(); ++index) {
      if (!types[index].is_string() || types[index].get_ref<const std::string&>().empty()) {
        reject(MpkDecodeErrorCode::InvalidField,
               path + ".params.tensor_types[" + std::to_string(index) + "]",
               "expected a non-empty tensor dtype");
      }
      const std::string tensor_type = types[index].get<std::string>();
      if (tensor_type != "int8" && tensor_type != "bfloat16") {
        reject(MpkDecodeErrorCode::ConfigurationMismatch,
               path + ".params.tensor_types[" + std::to_string(index) + "]",
               "legacy unpack carrier type is not registered");
      }
      tensor_types.push_back(tensor_type);
    }
    return UnpackOpConfig{std::move(tensor_types),
                          shapes(params, "tensor_shapes", path + ".params", true)};
  }
  case OpKind::Slice: {
    require_exact_keys(
        params, {"begin", "end", "input_shape", "output_shape", "input_shapes", "output_shapes"},
        path + ".config_params.params");
    SliceOpConfig result{
        shape(*required_member_ptr(params, "begin", path + ".params"), path + ".params.begin",
              true),
        shape(*required_member_ptr(params, "end", path + ".params"), path + ".params.end"),
        shape(*required_member_ptr(params, "input_shape", path + ".params"),
              path + ".params.input_shape"),
        shape(*required_member_ptr(params, "output_shape", path + ".params"),
              path + ".params.output_shape")};
    if (result.begin.size() != result.end.size() ||
        result.begin.size() != result.input_shape.size() ||
        result.begin.size() != result.output_shape.size()) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params",
             "slice ranks disagree");
    }
    for (std::size_t index = 0; index < result.begin.size(); ++index) {
      if (result.begin[index] > result.end[index] ||
          result.end[index] > result.input_shape[index] ||
          result.end[index] - result.begin[index] != result.output_shape[index]) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params",
               "slice bounds do not prove output shape");
      }
    }
    return result;
  }
  case OpKind::Reshape: {
    if (kernel == "batch_flatten_transform") {
      require_exact_keys(params, {"input_shapes", "output_shapes"}, path + ".config_params.params");
      auto output_shapes = shapes(params, "output_shapes", path + ".params", true);
      if (output_shapes.size() != 1U) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch,
               path + ".config_params.params.output_shapes",
               "batch flatten requires exactly one output shape");
      }
      return ReshapeOpConfig{std::move(output_shapes.front())};
    }
    if (kernel != "reshape_transform") {
      reject(MpkDecodeErrorCode::UnsupportedKernel, path + ".config_params.kernel",
             "reshape operation has no exact typed grammar for kernel '" + std::string(kernel) +
                 "'");
    }
    require_exact_keys(params, {"newshape", "input_shapes", "output_shapes"},
                       path + ".config_params.params");
    return ReshapeOpConfig{shape(*required_member_ptr(params, "newshape", path + ".params"),
                                 path + ".params.newshape")};
  }
  case OpKind::Detessellate: {
    require_exact_keys(params,
                       {"slice_shape", "frame_shape", "align_c16", "cblock", "frame_type",
                        "input_shapes", "output_shapes"},
                       path + ".config_params.params");
    DetessellateOpConfig result{shape(*required_member_ptr(params, "slice_shape", path + ".params"),
                                      path + ".params.slice_shape"),
                                shape(*required_member_ptr(params, "frame_shape", path + ".params"),
                                      path + ".params.frame_shape"),
                                required_bool(params, "align_c16", path + ".params"),
                                required_bool(params, "cblock", path + ".params"),
                                required_string(params, "frame_type", path + ".params"),
                                DetessFrameShapeSemantics::LegacyMpk};
    if (result.frame_type != "int8" && result.frame_type != "bfloat16") {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params.frame_type",
             "legacy detessellation frame type is not registered");
    }
    return result;
  }
  case OpKind::Dequantize: {
    require_exact_keys(params,
                       {"channel_params", "input_data_type", "input_shapes", "output_shapes"},
                       path + ".config_params.params");
    DequantizeOpConfig result{required_string(params, "input_data_type", path + ".params"),
                              quantization(params, "channel_params", path + ".params")};
    if (result.input_dtype != "int8") {
      reject(MpkDecodeErrorCode::ConfigurationMismatch,
             path + ".config_params.params.input_data_type",
             "legacy dequantization input must be exact int8");
    }
    return result;
  }
  case OpKind::HostTvm: {
    require_exact_keys(config, {"input_names", "input_types", "output_types"},
                       path + ".config_params");
    const auto& resources = *required_member_ptr(plugin, "resources", path);
    require_exact_keys(resources, {"executable"}, path + ".resources");
    return HostTvmOpConfig{required_string(resources, "executable", path + ".resources"),
                           non_empty_strings(config, "input_names", path + ".config_params"),
                           host_tensor_types(config, "input_types", path + ".config_params"),
                           host_tensor_types(config, "output_types", path + ".config_params"),
                           {}};
  }
  case OpKind::PassThrough:
    require_exact_keys(params, {}, path + ".config_params.params");
    return PassThroughOpConfig{};
  }
  reject(MpkDecodeErrorCode::ConfigurationMismatch, path, "unhandled exact operation kind");
}

void apply_input_evidence(ModelExecutionPlanData& data, const OpSpec& op, const std::string& path) {
  // Pack and Unpack describe their physical carriers with input_shapes. Their
  // component values retain the semantic shapes established by surrounding
  // transforms (for example, Tessellate keeps N/H/W/C while Pack names the
  // flattened byte carrier).
  if (!op.input_shapes.empty() && op.kind != OpKind::Pack && op.kind != OpKind::Unpack &&
      op.kind != OpKind::Detessellate) {
    if (op.input_shapes.size() != op.inputs.size()) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params.input_shapes",
             "input shape count does not equal input node count");
    }
    for (std::size_t index = 0; index < op.inputs.size(); ++index) {
      merge_shape(data.values[op.inputs[index]], op.input_shapes[index], path);
    }
  }

  switch (op.kind) {
  case OpKind::Cast: {
    const auto& config = std::get<CastOpConfig>(op.config);
    if (config.output_dtype == "bfloat16") {
      merge_dtype(data.values[op.inputs.front()], "float32", path);
    } else if (config.output_dtype == "float32") {
      merge_dtype(data.values[op.inputs.front()], "bfloat16", path);
    } else {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
             "legacy cast_transform has an unsupported exact dtype transition");
    }
    // Cast preserves proven axis order; scalar conversion does not establish image layout.
    break;
  }
  case OpKind::Mla: {
    const auto& config = std::get<MlaOpConfig>(op.config);
    for (std::size_t index = 0; index < config.input_types.size(); ++index) {
      merge_dtype(data.values[op.inputs[index]], config.input_types[index].scalar, path);
      merge_shape(data.values[op.inputs[index]], config.input_types[index].shape, path);
    }
    break;
  }
  case OpKind::Quantize: {
    auto& input = data.values[op.inputs.front()];
    merge_dtype(input, "float32", path);
    // Preserve graph 222's legacy image axis labels for shapes up to NHWC.
    if (input.logical_shape && input.logical_shape->size() <= 4U)
      merge_layout(input, "HWC", path);
    break;
  }
  case OpKind::Tessellate:
    merge_dtype(data.values[op.inputs.front()], std::get<TessellateOpConfig>(op.config).frame_type,
                path);
    // Graph 2's registered tensor-transform ABI consumes canonical HWC
    // geometry. This is target ABI evidence, not a shape/name heuristic.
    merge_layout(data.values[op.inputs.front()], "HWC", path);
    break;
  case OpKind::Detessellate: {
    const auto& config = std::get<DetessellateOpConfig>(op.config);
    auto& input = data.values[op.inputs.front()];
    // Byte carriers describe storage; frame_shape supplies the tensor geometry.
    const auto& carrier = op.input_shapes.front();
    const bool byte_carrier = carrier.size() == 2U && carrier[0] > 0 && carrier[1] > 0 &&
                              !config.frame_shape.empty() &&
                              (carrier[0] == 1 || carrier[0] == config.frame_shape.front()) &&
                              input.required_bytes % static_cast<std::uint64_t>(carrier[0]) == 0U &&
                              input.required_bytes / static_cast<std::uint64_t>(carrier[0]) ==
                                  static_cast<std::uint64_t>(carrier[1]);
    if (op.input_shapes != std::vector<TensorShape>{config.frame_shape} && !byte_carrier) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params.input_shapes",
             "detessellation input shape is neither its exact frame nor byte carrier");
    }
    merge_shape(input, config.frame_shape, path);
    merge_dtype(input, config.frame_type, path);
    // Graph 3 is the inverse of the same canonical HWC transform.
    merge_layout(input, "HWC", path);
    break;
  }
  case OpKind::Dequantize: {
    const auto& config = std::get<DequantizeOpConfig>(op.config);
    merge_dtype(data.values[op.inputs.front()], config.input_dtype, path);
    merge_quantization(data.values[op.inputs.front()], config.channel_params, path);
    break;
  }
  case OpKind::Unpack: {
    if (op.input_shapes.size() != 1U || op.input_shapes.front().empty() ||
        (op.batch_count > 1U && op.input_shapes.front().front() != op.batch_count) ||
        dense_bytes(op.input_shapes.front(), "int8") !=
            data.values[op.inputs.front()].required_bytes) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
             "Unpack parent must declare an exact byte carrier");
    }
    auto& input = data.values[op.inputs.front()];
    merge_shape(input, op.input_shapes.front(), path);
    merge_dtype(input, "int8", path);
    input.representation = ValueRepresentation::Packed;
    break;
  }
  case OpKind::HostTvm: {
    const auto& config = std::get<HostTvmOpConfig>(op.config);
    for (std::size_t index = 0; index < op.inputs.size(); ++index) {
      merge_dtype(data.values[op.inputs[index]], config.input_types[index].scalar, path);
      merge_shape(data.values[op.inputs[index]], config.input_types[index].shape, path);
    }
    break;
  }
  default:
    break;
  }
}

ValueSpec make_output_value(const ValueId id, const Node& node, const OpSpec& op,
                            const std::size_t output_index, const ModelExecutionPlanData& data) {
  ValueSpec value;
  value.id = id;
  value.name = node.name;
  value.required_bytes = node.bytes;
  if (!op.output_shapes.empty()) {
    value.logical_shape = op.output_shapes.at(output_index);
  }

  switch (op.kind) {
  case OpKind::Cast:
    value.logical_dtype = std::get<CastOpConfig>(op.config).output_dtype;
    value.logical_layout = data.values[op.inputs.front()].logical_layout;
    break;
  case OpKind::Quantize: {
    const auto& config = std::get<QuantizeOpConfig>(op.config);
    value.logical_dtype = config.output_dtype;
    value.logical_layout = data.values[op.inputs.front()].logical_layout;
    value.quantization = config.channel_params;
    break;
  }
  case OpKind::Tessellate:
    // AFE's tessellate output_shapes field describes the flattened packed
    // carrier (for example [1, 1228800]), not a new logical tensor geometry.
    // Graph 2/226 preserves the exact semantic frame authored on its input;
    // keep that N/H/W/C shape on the materialized ValueSpec while the output
    // node byte extent and Tessellated representation remain the independent
    // physical-storage authority.
    value.logical_shape = op.input_shapes.front();
    value.logical_dtype = std::get<TessellateOpConfig>(op.config).frame_type;
    value.logical_layout = "HWC";
    value.representation = ValueRepresentation::Tessellated;
    break;
  case OpKind::Pack:
    value.representation = ValueRepresentation::Packed;
    break;
  case OpKind::Mla: {
    const auto& config = std::get<MlaOpConfig>(op.config);
    if (!config.output_types.empty()) {
      value.logical_dtype = config.output_types.at(output_index).scalar;
      value.logical_shape = config.output_types.at(output_index).shape;
    }
    // Neither output count nor ELF topology proves a logical representation.
    // Exact physical-layout admission may refine a typed QMLA output later.
    value.representation = ValueRepresentation::BackendNative;
    break;
  }
  case OpKind::Unpack: {
    // Legacy `tensor_types` describes the unpack carrier units, not always the
    // logical MLA tensor precision (BF16 EV-tess packages legitimately label
    // these byte carriers int8). Preserve it in UnpackOpConfig and let the
    // exact downstream detess/slice/precision operation prove logical facts.
    value.logical_shape.reset();
    value.representation = ValueRepresentation::BackendNative;
    break;
  }
  case OpKind::Slice:
    value.logical_shape = std::get<SliceOpConfig>(op.config).output_shape;
    if (const auto& input = data.values[op.inputs.front()]; input.logical_dtype.has_value()) {
      value.logical_dtype = input.logical_dtype;
      value.quantization = input.quantization;
      value.logical_layout = input.logical_layout;
    }
    break;
  case OpKind::Reshape: {
    const auto& input = data.values[op.inputs.front()];
    value.logical_shape = std::get<ReshapeOpConfig>(op.config).new_shape;
    value.logical_dtype = input.logical_dtype;
    value.quantization = input.quantization;
    value.representation = input.representation;
    break;
  }
  case OpKind::Detessellate:
    value.logical_dtype = std::get<DetessellateOpConfig>(op.config).frame_type;
    value.logical_layout = "HWC";
    break;
  case OpKind::Dequantize:
    value.logical_dtype = "float32";
    value.logical_layout = data.values[op.inputs.front()].logical_layout;
    break;
  case OpKind::HostTvm: {
    const auto& type = std::get<HostTvmOpConfig>(op.config).output_types.at(output_index);
    value.logical_dtype = type.scalar;
    value.logical_shape = type.shape;
    break;
  }
  case OpKind::PassThrough: {
    const auto& input = data.values[op.inputs.at(output_index)];
    value.logical_dtype = input.logical_dtype;
    value.logical_shape = input.logical_shape;
    value.logical_layout = input.logical_layout;
    value.quantization = input.quantization;
    value.representation = input.representation;
    break;
  }
  }
  return value;
}

void propagate_identity_evidence(ModelExecutionPlanData& data) {
  // Slice and PassThrough preserve dtype/quantization. Cast, Quantize, and
  // Dequantize preserve semantic axes only when both exact endpoint shapes
  // prove that the edge is shape-preserving. Later operations often provide
  // the only exact evidence, so converge these facts in both directions.
  bool changed = true;
  while (changed) {
    changed = false;
    for (const auto& op : data.ops) {
      if (op.kind == OpKind::Cast || op.kind == OpKind::Quantize || op.kind == OpKind::Dequantize) {
        if (op.inputs.size() != 1U || op.outputs.size() != 1U) {
          continue;
        }
        auto& input = data.values[op.inputs.front()];
        auto& output = data.values[op.outputs.front()];
        if (!input.logical_shape.has_value() || !output.logical_shape.has_value()) {
          continue;
        }
        if (*input.logical_shape != *output.logical_shape) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "shape-preserving transform '" + op.name +
                     "' has contradictory exact endpoint shapes");
        }
        if (input.logical_layout.has_value() && output.logical_layout.has_value() &&
            *input.logical_layout != *output.logical_layout) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "shape-preserving transform '" + op.name +
                     "' has contradictory exact endpoint layouts");
        }
        if (!input.logical_layout.has_value() && output.logical_layout.has_value()) {
          input.logical_layout = output.logical_layout;
          changed = true;
        }
        if (!output.logical_layout.has_value() && input.logical_layout.has_value()) {
          output.logical_layout = input.logical_layout;
          changed = true;
        }
        continue;
      }
      if (op.kind != OpKind::Slice && op.kind != OpKind::Reshape &&
          op.kind != OpKind::PassThrough) {
        continue;
      }
      for (std::size_t index = 0; index < op.outputs.size(); ++index) {
        auto& input = data.values[op.inputs[op.kind == OpKind::PassThrough ? index : 0U]];
        auto& output = data.values[op.outputs[index]];
        if (!input.logical_dtype.has_value() && output.logical_dtype.has_value()) {
          input.logical_dtype = output.logical_dtype;
          changed = true;
        }
        if (!output.logical_dtype.has_value() && input.logical_dtype.has_value()) {
          output.logical_dtype = input.logical_dtype;
          changed = true;
        }
        if (input.quantization.empty() && !output.quantization.empty()) {
          input.quantization = output.quantization;
          changed = true;
        }
        if (output.quantization.empty() && !input.quantization.empty()) {
          output.quantization = input.quantization;
          changed = true;
        }
        // Slice and publication retain axis meaning. Reshape is deliberately
        // excluded: a byte-preserving reshape does not by itself prove how a
        // changed rank maps to semantic axes.
        if (op.kind != OpKind::Reshape) {
          if (!input.logical_layout.has_value() && output.logical_layout.has_value()) {
            input.logical_layout = output.logical_layout;
            changed = true;
          }
          if (!output.logical_layout.has_value() && input.logical_layout.has_value()) {
            output.logical_layout = input.logical_layout;
            changed = true;
          }
        }
      }
    }
  }
}

void validate_dense_byte_equations(const ModelExecutionPlanData& data) {
  for (const auto& value : data.values) {
    if (value.representation != ValueRepresentation::Dense || !value.logical_dtype.has_value() ||
        !value.logical_shape.has_value()) {
      continue;
    }
    const auto expected = dense_bytes(*value.logical_shape, *value.logical_dtype);
    if (!expected.has_value()) {
      reject(MpkDecodeErrorCode::ConfigurationMismatch,
             "$.values[" + std::to_string(value.id) + "]",
             "unsupported or overflowing dense byte equation for value '" + value.name + "'");
    }
    if (*expected != value.required_bytes) {
      reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.values[" + std::to_string(value.id) + "]",
             "dense byte equation disagrees for value '" + value.name + "': expected " +
                 std::to_string(*expected) + ", MPK declares " +
                 std::to_string(value.required_bytes));
    }
  }
}

void lower_read_expressions(ModelExecutionPlanData& data, std::vector<MpkProofFact>* proof) {
  for (const auto& op : data.ops) {
    if (op.kind == OpKind::Unpack) {
      if (op.inputs.size() != 1U || op.outputs.empty()) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "unpack read expression requires one carrier and at least one view");
      }
      const auto& source = data.values[op.inputs.front()];
      if (source.read_expression.has_value()) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "unpack carrier must already be a materialized root buffer");
      }
      const auto& config = std::get<UnpackOpConfig>(op.config);
      if (config.tensor_types.size() != op.outputs.size() ||
          config.tensor_shapes.size() != op.outputs.size()) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "unpack read-expression arity is inconsistent");
      }

      if (source.required_bytes % op.batch_count != 0U) {
        reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.ops",
               "Unpack parent is not batch divisible");
      }
      const auto parent_sample_bytes = source.required_bytes / op.batch_count;
      std::uint64_t offset = 0U;
      for (std::size_t index = 0; index < op.outputs.size(); ++index) {
        auto& output = data.values[op.outputs[index]];
        const auto width = element_width(config.tensor_types[index]);
        auto strides = width.has_value()
                           ? contiguous_stride_bytes(config.tensor_shapes[index], *width)
                           : std::nullopt;
        if (!strides || config.tensor_shapes[index].empty() ||
            (op.batch_count > 1U && config.tensor_shapes[index].front() != op.batch_count) ||
            output.required_bytes % op.batch_count != 0U || offset > parent_sample_bytes ||
            output.required_bytes / op.batch_count > parent_sample_bytes - offset ||
            parent_sample_bytes >
                static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
          reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "unpack view does not fit its exact packed carrier");
        }
        if (op.batch_count > 1U) {
          strides->front() = static_cast<std::int64_t>(parent_sample_bytes);
        }
        output.read_expression = ReadExpression{source.id, offset, *strides};
        if (output.logical_shape != config.tensor_shapes[index]) {
          output.read_expression->storage_shape = config.tensor_shapes[index];
        }
        if (proof) {
          proof->push_back({"read[" + std::to_string(output.id) + "]",
                            "unpack lowers to root value '" + source.name + "' + " +
                                std::to_string(offset) +
                                " bytes; no runtime operation is scheduled"});
        }
        offset += output.required_bytes / op.batch_count;
      }
      if (offset != parent_sample_bytes) {
        reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "unpack views do not partition the exact packed carrier");
      }
      continue;
    }

    if (op.kind == OpKind::Slice) {
      if (op.inputs.size() != 1U || op.outputs.size() != 1U) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "slice read expression requires one input and one output");
      }
      const auto& input = data.values[op.inputs.front()];
      auto& output = data.values[op.outputs.front()];
      const auto& config = std::get<SliceOpConfig>(op.config);

      ValueId root = input.id;
      std::uint64_t base_offset = 0U;
      std::vector<std::int64_t> strides;
      if (input.read_expression.has_value()) {
        root = input.read_expression->source_value_id;
        base_offset = input.read_expression->byte_offset;
        strides = input.read_expression->stride_bytes;
      } else if (input.storage_binding && !input.storage_binding->stride_bytes.empty()) {
        strides = input.storage_binding->stride_bytes;
      } else {
        const auto width = exact_element_width(input.required_bytes, config.input_shape);
        const auto dense_strides =
            width.has_value() ? contiguous_stride_bytes(config.input_shape, *width) : std::nullopt;
        if (!dense_strides.has_value()) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "slice input has no exact dense carrier stride");
        }
        strides = *dense_strides;
      }
      if (strides.size() != config.begin.size()) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "slice input view rank disagrees with its byte strides");
      }
      for (std::size_t axis = 0; axis < config.begin.size(); ++axis) {
        const auto begin = static_cast<std::uint64_t>(config.begin[axis]);
        const auto stride = static_cast<std::uint64_t>(strides[axis]);
        if (begin != 0U && stride > std::numeric_limits<std::uint64_t>::max() / begin) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "slice read-expression offset overflows");
        }
        const auto axis_offset = begin * stride;
        if (base_offset > std::numeric_limits<std::uint64_t>::max() - axis_offset) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "slice read-expression offset overflows");
        }
        base_offset += axis_offset;
      }
      output.read_expression = ReadExpression{root, base_offset, std::move(strides)};
      if (proof) {
        proof->push_back({"read[" + std::to_string(output.id) + "]",
                          "slice composes to root value '" + data.values[root].name + "' + " +
                              std::to_string(base_offset) +
                              " bytes; no runtime operation is scheduled"});
      }
      continue;
    }

    if (op.kind == OpKind::Reshape) {
      if (op.inputs.size() != 1U || op.outputs.size() != 1U) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "reshape address view requires one input and one output");
      }
      const auto& input = data.values[op.inputs.front()];
      auto& output = data.values[op.outputs.front()];
      if (input.required_bytes != output.required_bytes || !output.logical_shape.has_value()) {
        reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "reshape does not preserve the exact byte extent");
      }
      const auto width = exact_element_width(output.required_bytes, *output.logical_shape);
      const auto strides =
          width ? contiguous_stride_bytes(*output.logical_shape, *width) : std::nullopt;
      if (!strides) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
               "reshape output has no exact contiguous byte equation");
      }
      if (input.read_expression.has_value()) {
        if (!input.logical_shape.has_value()) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "reshape input view has no exact logical shape");
        }
        const auto input_width = exact_element_width(input.required_bytes, *input.logical_shape);
        const auto input_dense = input_width
                                     ? contiguous_stride_bytes(*input.logical_shape, *input_width)
                                     : std::nullopt;
        if (!input_dense ||
            !matches_contiguous_strides(*input.logical_shape, input.read_expression->stride_bytes,
                                        *input_dense)) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "reshape cannot reinterpret a non-contiguous input view");
        }
      }
      const auto root = input.read_expression ? input.read_expression->source_value_id : input.id;
      const auto offset = input.read_expression ? input.read_expression->byte_offset : 0U;
      output.read_expression = ReadExpression{root, offset, *strides};
      if (proof) {
        proof->push_back(
            {"read[" + std::to_string(output.id) + "]",
             "reshape lowers to an exact address view; no runtime operation is scheduled"});
      }
      continue;
    }

    if (op.kind == OpKind::HostTvm) {
      const auto& host = std::get<HostTvmOpConfig>(op.config);
      for (std::size_t output_index = 0; output_index < op.outputs.size(); ++output_index) {
        const auto input_index = host.output_alias_input[output_index];
        if (input_index < 0) {
          continue;
        }
        const auto& input = data.values[op.inputs[static_cast<std::size_t>(input_index)]];
        auto& output = data.values[op.outputs[output_index]];
        const auto width =
            exact_element_width(output.required_bytes, host.output_types[output_index].shape);
        const auto output_dense_strides =
            width ? contiguous_stride_bytes(host.output_types[output_index].shape, *width)
                  : std::nullopt;
        if (!output_dense_strides || input.required_bytes != output.required_bytes) {
          reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "TVM alias output does not preserve an exact dense byte extent");
        }
        const auto& input_shape = host.input_types[static_cast<std::size_t>(input_index)].shape;
        const auto input_width = exact_element_width(input.required_bytes, input_shape);
        const auto input_dense_strides =
            input_width ? contiguous_stride_bytes(input_shape, *input_width) : std::nullopt;
        if (!input_dense_strides) {
          reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.ops[" + std::to_string(op.id) + "]",
                 "TVM alias input has no exact byte equation");
        }
        ReadExpression expression{input.id, 0U, *input_dense_strides};
        if (input.read_expression) {
          expression = *input.read_expression;
        } else if (input.storage_binding && !input.storage_binding->stride_bytes.empty()) {
          expression.stride_bytes = input.storage_binding->stride_bytes;
          expression.storage_shape = input.storage_binding->storage_shape;
        }
        // An identity preserves row pitch and slice offsets. A shape-changing
        // nop may use dense output strides only when its input is truly dense.
        if (input_shape != host.output_types[output_index].shape) {
          if (!expression.storage_shape.empty() ||
              !matches_contiguous_strides(input_shape, expression.stride_bytes,
                                          *input_dense_strides)) {
            reject(MpkDecodeErrorCode::ConfigurationMismatch,
                   "$.ops[" + std::to_string(op.id) + "]",
                   "TVM alias cannot reshape a non-contiguous input view");
          }
          expression.stride_bytes = *output_dense_strides;
        }
        output.read_expression = std::move(expression);
        if (proof) {
          proof->push_back({"read[" + std::to_string(output.id) + "]",
                            "structurally verified TVM GraphExecutor alias lowers to an "
                            "exact address view"});
        }
      }
      continue;
    }

    // PassThrough is publication metadata.  Preserve an already-compiled view
    // without turning that metadata edge into work for any backend.
    if (op.kind == OpKind::PassThrough) {
      for (std::size_t index = 0; index < op.outputs.size(); ++index) {
        const auto& input = data.values[op.inputs[index]];
        if (input.read_expression.has_value()) {
          data.values[op.outputs[index]].read_expression = input.read_expression;
        } else if (input.storage_binding.has_value() &&
                   input.storage_binding->physical_span > input.required_bytes &&
                   input.logical_shape.has_value() && input.logical_dtype.has_value()) {
          auto strides = input.storage_binding->stride_bytes;
          if (strides.empty()) {
            const auto width = element_width(*input.logical_dtype);
            const auto dense =
                width ? contiguous_stride_bytes(*input.logical_shape, *width) : std::nullopt;
            if (!dense) {
              reject(MpkDecodeErrorCode::ConfigurationMismatch,
                     "$.ops[" + std::to_string(op.id) + "]",
                     "padded MLA publication has no exact logical stride");
            }
            strides = *dense;
          }
          data.values[op.outputs[index]].read_expression = ReadExpression{
              input.id, 0U, std::move(strides), input.storage_binding->storage_shape};
        }
      }
    }
  }
}

void validate_view_consumers(const ModelExecutionPlanData& data) {
  for (const auto& value : data.values) {
    if (!value.read_expression.has_value()) {
      continue;
    }
    bool contiguous = false;
    bool sample_contiguous = false;
    const auto* shape = !value.read_expression->storage_shape.empty()
                            ? &value.read_expression->storage_shape
                            : (value.logical_shape ? &*value.logical_shape : nullptr);
    if (shape) {
      const auto width = exact_element_width(value.required_bytes, *shape);
      const auto dense = width ? contiguous_stride_bytes(*shape, *width) : std::nullopt;
      contiguous =
          dense && matches_contiguous_strides(*shape, value.read_expression->stride_bytes, *dense);
      const auto& strides = value.read_expression->stride_bytes;
      sample_contiguous = dense && !shape->empty() && shape->front() > 1 &&
                          strides.size() == dense->size() && strides.front() >= dense->front() &&
                          std::equal(strides.begin() + 1, strides.end(), dense->begin() + 1);
    }
    const bool explicit_storage = !value.read_expression->storage_shape.empty();
    if (contiguous && !explicit_storage) {
      continue;
    }
    for (const auto& consumer : data.ops) {
      if (std::find(consumer.inputs.begin(), consumer.inputs.end(), value.id) ==
          consumer.inputs.end()) {
        continue;
      }
      // A contiguous tiled carrier is not a dense semantic tensor. Detess
      // consumes its explicit storage using frame/tile descriptors; publication
      // only forwards the same address relation.
      if (explicit_storage) {
        if ((contiguous || (sample_contiguous && consumer.batch_count == shape->front())) &&
            (consumer.kind == OpKind::Detessellate || consumer.kind == OpKind::PassThrough)) {
          continue;
        }
        reject(
            MpkDecodeErrorCode::ConfigurationMismatch, "$.values[" + std::to_string(value.id) + "]",
            "storage view '" + value.name + "' has incompatible consumer '" + consumer.name + "'");
      }
      // Strided kernel ABIs and address-only consumers can forward this view.
      // Materializing GraphExecutor jobs and MLA inputs remain dense-only.
      if (consumer.kind == OpKind::Cast || consumer.kind == OpKind::Dequantize ||
          consumer.kind == OpKind::Slice || consumer.kind == OpKind::PassThrough ||
          is_alias_only_host_op(consumer)) {
        continue;
      }
      reject(MpkDecodeErrorCode::ConfigurationMismatch,
             "$.values[" + std::to_string(value.id) + "]",
             "non-contiguous view '" + value.name + "' is consumed by dense-only operation '" +
                 consumer.name + "'");
    }
  }
}

void author_single_input_channel_storage(ModelExecutionPlanData& data, const OpSpec& mla,
                                         const MlaElfIoTopology& topology,
                                         std::vector<MpkProofFact>& proof) {
  if (!topology.monolithic_ifm || mla.inputs.size() != 1U || mla.batch_count != 1U)
    return;
  auto& value = data.values[mla.inputs.front()];
  if (!value.logical_shape || value.logical_shape->size() != 4U ||
      value.logical_shape->front() != 1 || !value.logical_dtype ||
      value.representation != ValueRepresentation::Dense || value.read_expression ||
      value.storage_binding)
    return;
  const auto logical_bytes = dense_bytes(*value.logical_shape, *value.logical_dtype);
  const auto dense_extent = align_up_16(value.required_bytes);
  const auto extent = topology.monolithic_ifm_extent_bytes;
  if (!logical_bytes || *logical_bytes != value.required_bytes || !dense_extent ||
      extent == value.required_bytes || extent == *dense_extent)
    return;
  const auto producer = std::find_if(data.ops.begin(), data.ops.end(), [&](const auto& op) {
    return op.outputs == std::vector<ValueId>{value.id};
  });
  if (producer == data.ops.end() || producer->inputs.size() != 1U ||
      !((producer->kind == OpKind::Cast && *value.logical_dtype == "bfloat16") ||
        (producer->kind == OpKind::Quantize && *value.logical_dtype == "int8")) ||
      std::find(data.model_inputs.begin(), data.model_inputs.end(), producer->inputs.front()) ==
          data.model_inputs.end() ||
      std::count_if(data.ops.begin(), data.ops.end(), [&](const auto& op) {
        return std::find(op.inputs.begin(), op.inputs.end(), value.id) != op.inputs.end();
      }) != 1)
    return;

  // Resolve normal spatial storage; custom spatial pitches require explicit metadata.
  const auto width = *element_width(*value.logical_dtype);
  const auto channel_alignment = static_cast<std::int64_t>(16U / width);
  auto storage_shape = *value.logical_shape;
  const auto channels = storage_shape.back();
  if (channels > std::numeric_limits<std::int64_t>::max() - channel_alignment + 1)
    return;
  storage_shape.back() =
      ((channels + channel_alignment - 1) / channel_alignment) * channel_alignment;
  const auto padded_bytes = dense_bytes(storage_shape, *value.logical_dtype);
  const auto strides = contiguous_stride_bytes(storage_shape, width);
  if (!padded_bytes || *padded_bytes != extent || !strides)
    return;
  StorageBinding binding;
  binding.carrier_id = value.id;
  binding.physical_span = *padded_bytes;
  binding.stride_bytes = *strides;
  binding.channel_alignment = static_cast<std::uint32_t>(channel_alignment);
  value.storage_binding = std::move(binding);
  value.logical_layout = "HWC";
  proof.push_back({"MLA.IFM[0].storage",
                   "single converted NHWC input matches 16-byte channel storage; "
                   "logical tensor geometry is unchanged"});
}

MpkDecodeResult decode_impl(const std::string_view text,
                            const std::span<const MlaStageExecutableEvidence> executable_evidence,
                            const std::span<const HostTvmExecutableEvidence> host_evidence,
                            const std::string& source) {
  MpkDecodeResult result;
  try {
    Json root = Json::parse(text.begin(), text.end(), nullptr, false);
    if (root.is_discarded() || !root.is_object()) {
      reject(MpkDecodeErrorCode::InvalidJson, "$", "manifest is not valid JSON object syntax");
    }
    if (root.contains("execution_contract")) {
      reject(MpkDecodeErrorCode::InvalidField, "$.execution_contract",
             "stock-AFE admission does not accept a second execution authority");
    }
    const std::string manifest_sha256 = sha256_text(text);
    if (manifest_sha256.empty()) {
      reject(MpkDecodeErrorCode::IoError, "$", "cannot hash the exact MPK manifest bytes");
    }

    ModelExecutionPlanData data;
    if (const auto version = root.find("model_sdk_version");
        version != root.end() && version->is_string()) {
      data.contract_version = version->get<std::string>();
    }

    const auto& input_array = *required_member_ptr(root, "input_nodes", "$");
    if (!input_array.is_array() || input_array.empty()) {
      reject(MpkDecodeErrorCode::InvalidField, "$.input_nodes",
             "expected at least one model input");
    }

    std::unordered_map<std::string, ValueId> value_by_name;
    for (std::size_t index = 0; index < input_array.size(); ++index) {
      const auto& input = input_array[index];
      const std::string path = "$.input_nodes[" + std::to_string(index) + "]";
      if (!input.is_object()) {
        reject(MpkDecodeErrorCode::InvalidField, path, "expected a node object");
      }
      ValueSpec value;
      value.id = static_cast<ValueId>(data.values.size());
      value.name = required_string(input, "name", path);
      value.required_bytes =
          positive_u64(*required_member_ptr(input, "size", path), path + ".size");
      merge_public_tensor_type(value, input, path);
      if (!value_by_name.emplace(value.name, value.id).second) {
        reject(MpkDecodeErrorCode::DuplicateProducer, path + ".name",
               "model input name has a duplicate producer");
      }
      data.model_inputs.push_back(value.id);
      result.proof.push_back({"model.input[" + std::to_string(index) + "]",
                              "MPK input node '" + value.name + "' declares " +
                                  std::to_string(value.required_bytes) + " bytes"});
      data.values.push_back(std::move(value));
    }

    const auto& plugins = *required_member_ptr(root, "plugins", "$");
    if (!plugins.is_array() || plugins.empty()) {
      reject(MpkDecodeErrorCode::InvalidField, "$.plugins", "expected a non-empty plugin array");
    }
    std::vector<PluginRef> ordered;
    ordered.reserve(plugins.size());
    std::unordered_set<std::uint64_t> sequences;
    for (std::size_t index = 0; index < plugins.size(); ++index) {
      const auto& plugin = plugins[index];
      const std::string path = "$.plugins[" + std::to_string(index) + "]";
      if (!plugin.is_object()) {
        reject(MpkDecodeErrorCode::InvalidField, path, "expected a plugin object");
      }
      const auto sequence =
          positive_u64(*required_member_ptr(plugin, "sequence", path), path + ".sequence");
      if (!sequences.emplace(sequence).second) {
        reject(MpkDecodeErrorCode::DuplicateSequence, path + ".sequence",
               "plugin sequence is duplicated");
      }
      ordered.push_back({sequence, &plugin, index});
    }
    std::sort(ordered.begin(), ordered.end(), [](const PluginRef& left, const PluginRef& right) {
      return left.sequence < right.sequence;
    });
    for (std::size_t index = 0; index < ordered.size(); ++index) {
      if (ordered[index].sequence != index + 1U) {
        reject(MpkDecodeErrorCode::InvalidField,
               "$.plugins[" + std::to_string(ordered[index].manifest_index) + "].sequence",
               "plugin sequences must be contiguous starting at one");
      }
    }

    std::size_t mla_count = 0U;
    std::size_t pass_count = 0U;
    std::vector<std::size_t> mla_op_indices;
    std::vector<std::size_t> host_op_indices;
    std::size_t pass_op_index = 0U;
    std::unordered_set<std::string> operation_names;
    for (const auto& ordered_plugin : ordered) {
      const Json& plugin = *ordered_plugin.plugin;
      const std::string path = "$.plugins[" + std::to_string(ordered_plugin.manifest_index) + "]";
      const std::string name = required_string(plugin, "name", path);
      if (!operation_names.emplace(name).second) {
        reject(MpkDecodeErrorCode::InvalidField, path + ".name", "operation name is duplicated");
      }
      const std::string processor = required_string(plugin, "processor", path);
      if (required_string(plugin, "type", path) != "sgpProcess") {
        reject(MpkDecodeErrorCode::InvalidField, path + ".type",
               "legacy static-plan plugin must be exactly 'sgpProcess'");
      }
      const auto& config = *required_member_ptr(plugin, "config_params", path);
      if (!config.is_object()) {
        reject(MpkDecodeErrorCode::InvalidField, path + ".config_params", "expected an object");
      }
      if (processor == "MLA") {
        const bool typed_mla = config.contains("input_types") || config.contains("output_types");
        if (typed_mla) {
          require_exact_keys(config,
                             {"desired_batch_size", "actual_batch_size", "number_of_quads_to_user",
                              "input_types", "output_types"},
                             path + ".config_params");
        } else {
          require_exact_keys(config,
                             {"desired_batch_size", "actual_batch_size", "number_of_quads_to_user"},
                             path + ".config_params");
        }
      } else if (processor == "A65") {
        require_exact_keys(config, {"input_names", "input_types", "output_types"},
                           path + ".config_params");
      } else {
        require_exact_keys(config, {"desired_batch_size", "actual_batch_size", "kernel", "params"},
                           path + ".config_params");
      }
      std::uint64_t actual_batch = 1U;
      if (processor != "A65") {
        const auto desired_batch = positive_u64(
            *required_member_ptr(config, "desired_batch_size", path + ".config_params"),
            path + ".config_params.desired_batch_size");
        actual_batch =
            positive_u64(*required_member_ptr(config, "actual_batch_size", path + ".config_params"),
                         path + ".config_params.actual_batch_size");
        if (desired_batch != actual_batch) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params",
                 "desired and actual batch sizes disagree");
        }
      }

      std::string kernel;
      if (config.contains("kernel")) {
        if (!config.at("kernel").is_string()) {
          reject(MpkDecodeErrorCode::InvalidField, path + ".config_params.kernel",
                 "expected a string");
        }
        kernel = config.at("kernel").get<std::string>();
      } else if (processor != "MLA" && processor != "A65") {
        reject(MpkDecodeErrorCode::MissingRequiredField, path + ".config_params.kernel",
               "non-MLA plugin has no exact kernel token");
      }
      const auto descriptor = lookup_exact_kernel(processor, kernel);
      if (!descriptor.has_value()) {
        reject(MpkDecodeErrorCode::UnsupportedKernel, path + ".config_params.kernel",
               "no exact registry entry for ('" + processor + "', '" + kernel + "')");
      }

      const auto input_nodes = nodes(plugin, "input_nodes", path);
      const auto output_nodes = nodes(plugin, "output_nodes", path);
      if (!exact_kernel_arity_is_valid(*descriptor, input_nodes.size(), output_nodes.size())) {
        reject(MpkDecodeErrorCode::InvalidKernelArity, path,
               "node arity violates the exact kernel registry entry");
      }

      if (actual_batch > std::numeric_limits<std::uint32_t>::max()) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.actual_batch_size",
               "batch size exceeds the runtime descriptor limit");
      }
      OpSpec op;
      op.batch_count = static_cast<std::uint32_t>(actual_batch);
      op.id = static_cast<OpId>(data.ops.size());
      op.sequence = ordered_plugin.sequence;
      op.name = name;
      op.kind = descriptor->kind;
      op.processor = processor;
      op.kernel = kernel;
      for (std::size_t index = 0; index < input_nodes.size(); ++index) {
        const auto found = value_by_name.find(input_nodes[index].name);
        if (found == value_by_name.end()) {
          reject(MpkDecodeErrorCode::MissingProducer,
                 path + ".input_nodes[" + std::to_string(index) + "].name",
                 "no earlier exact producer for tensor '" + input_nodes[index].name + "'");
        }
        if (data.values[found->second].required_bytes != input_nodes[index].bytes) {
          reject(MpkDecodeErrorCode::ValueSizeMismatch,
                 path + ".input_nodes[" + std::to_string(index) + "].size",
                 "consumer byte extent disagrees with exact producer for tensor '" +
                     input_nodes[index].name + "'");
        }
        op.inputs.push_back(found->second);
      }

      Json empty_params = Json::object();
      const Json* params = &empty_params;
      if (op.kind != OpKind::Mla && op.kind != OpKind::HostTvm) {
        const auto& params_member = *required_member_ptr(config, "params", path + ".config_params");
        if (!params_member.is_object()) {
          reject(MpkDecodeErrorCode::InvalidField, path + ".config_params.params",
                 "expected an object");
        }
        params = &params_member;
      }
      op.config = parse_typed_config(op.kind, op.kernel, plugin, config, *params, path);
      if (op.kind == OpKind::Mla) {
        const auto& mla = std::get<MlaOpConfig>(op.config);
        for (const auto& type : mla.input_types) {
          op.input_shapes.push_back(type.shape);
        }
        for (const auto& type : mla.output_types) {
          op.output_shapes.push_back(type.shape);
        }
      } else if (op.kind == OpKind::HostTvm) {
        const auto& host = std::get<HostTvmOpConfig>(op.config);
        for (const auto& type : host.input_types) {
          op.input_shapes.push_back(type.shape);
        }
        for (const auto& type : host.output_types) {
          op.output_shapes.push_back(type.shape);
        }
      } else {
        const bool shape_lists_required = op.kind != OpKind::Mla && op.kind != OpKind::PassThrough;
        op.input_shapes =
            shapes(*params, "input_shapes", path + ".config_params.params", shape_lists_required);
        op.output_shapes =
            shapes(*params, "output_shapes", path + ".config_params.params", shape_lists_required);
      }
      if ((!op.input_shapes.empty() && op.input_shapes.size() != input_nodes.size()) ||
          (!op.output_shapes.empty() && op.output_shapes.size() != output_nodes.size())) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params",
               "typed shape-list arity disagrees with MPK node arity");
      }
      if (op.kind == OpKind::HostTvm) {
        const auto& host = std::get<HostTvmOpConfig>(op.config);
        if (host.input_names.size() != input_nodes.size() ||
            host.input_types.size() != input_nodes.size() ||
            host.output_types.size() != output_nodes.size()) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params",
                 "host-module typed port arity disagrees with MPK nodes");
        }
        for (std::size_t index = 0; index < input_nodes.size(); ++index) {
          const auto bytes =
              dense_bytes(host.input_types[index].shape, host.input_types[index].scalar);
          if (!bytes || *bytes != input_nodes[index].bytes) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch,
                   path + ".config_params.input_types[" + std::to_string(index) + "]",
                   "host input dense byte equation disagrees with its MPK node");
          }
        }
        for (std::size_t index = 0; index < output_nodes.size(); ++index) {
          const auto bytes =
              dense_bytes(host.output_types[index].shape, host.output_types[index].scalar);
          if (!bytes || *bytes != output_nodes[index].bytes) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch,
                   path + ".config_params.output_types[" + std::to_string(index) + "]",
                   "host output dense byte equation disagrees with its MPK node");
          }
        }
      }
      if (op.kind == OpKind::Mla) {
        const auto& mla = std::get<MlaOpConfig>(op.config);
        if ((!mla.input_types.empty() && mla.input_types.size() != input_nodes.size()) ||
            (!mla.output_types.empty() && mla.output_types.size() != output_nodes.size())) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params",
                 "typed MLA port arity disagrees with MPK nodes");
        }
        for (std::size_t index = 0; index < mla.input_types.size(); ++index) {
          const auto bytes =
              dense_bytes(mla.input_types[index].shape, mla.input_types[index].scalar);
          if (!bytes || *bytes != input_nodes[index].bytes) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch,
                   path + ".config_params.input_types[" + std::to_string(index) + "]",
                   "typed MLA input byte equation disagrees with its MPK node");
          }
        }
        for (std::size_t index = 0; index < mla.output_types.size(); ++index) {
          const auto bytes =
              dense_bytes(mla.output_types[index].shape, mla.output_types[index].scalar);
          if (!bytes || *bytes != output_nodes[index].bytes) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch,
                   path + ".config_params.output_types[" + std::to_string(index) + "]",
                   "typed MLA output byte equation disagrees with its MPK node");
          }
        }
      }
      if (op.kind == OpKind::Pack) {
        auto& pack = std::get<PackOpConfig>(op.config);
        std::uint64_t parent_offset = 0U;
        pack.components.reserve(op.inputs.size());
        for (const auto input_id : op.inputs) {
          const auto full_bytes = data.values[input_id].required_bytes;
          if (full_bytes % actual_batch != 0U) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch, path,
                   "Pack input is not batch divisible");
          }
          const auto input_bytes = full_bytes / actual_batch;
          if (input_bytes > std::numeric_limits<std::uint64_t>::max() - 15U) {
            reject(MpkDecodeErrorCode::ConfigurationMismatch,
                   path + ".config_params.params.input_shapes",
                   "legacy Pack component alignment overflows");
          }
          const auto stored_bytes = (input_bytes + 15U) & ~std::uint64_t{15U};
          if (parent_offset > std::numeric_limits<std::uint64_t>::max() - stored_bytes) {
            reject(MpkDecodeErrorCode::ConfigurationMismatch,
                   path + ".config_params.params.input_shapes",
                   "legacy Pack parent placement overflows");
          }
          if (actual_batch > 1U && stored_bytes != input_bytes) {
            reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
                   "Pack sample padding requires an explicit materializing operation");
          }
          pack.components.push_back({input_id, parent_offset, stored_bytes});
          parent_offset += stored_bytes;
        }
        if (actual_batch > 1U) {
          if (output_nodes.size() != 1U || output_nodes.front().bytes % actual_batch != 0U ||
              parent_offset != output_nodes.front().bytes / actual_batch ||
              parent_offset >
                  static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch, path,
                   "Pack samples do not partition the declared parent");
          }
          pack.batch_count = op.batch_count;
          pack.parent_required_bytes = output_nodes.front().bytes;
          const auto parent_id = static_cast<ValueId>(data.values.size());
          for (const auto& component : pack.components) {
            auto& child = data.values[component.value_id];
            const auto producer =
                std::find_if(data.ops.begin(), data.ops.end(), [&](const auto& candidate) {
                  return std::find(candidate.outputs.begin(), candidate.outputs.end(), child.id) !=
                         candidate.outputs.end();
                });
            if (component.stored_bytes >
                    static_cast<std::uint64_t>(std::numeric_limits<int>::max()) ||
                child.storage_binding || child.read_expression || producer == data.ops.end() ||
                producer->processor != "EV74" || !child.logical_shape ||
                child.logical_shape->empty() || child.logical_shape->front() != actual_batch) {
              reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
                     "Pack sample has no movable CVU producer");
            }
            StorageBinding binding;
            binding.carrier_id = parent_id;
            binding.byte_offset = component.parent_offset;
            binding.physical_span = (actual_batch - 1U) * parent_offset + component.stored_bytes;
            if (child.representation == ValueRepresentation::Dense && child.logical_dtype) {
              const auto width = element_width(*child.logical_dtype);
              const auto strides =
                  width ? contiguous_stride_bytes(*child.logical_shape, *width) : std::nullopt;
              if (!strides)
                reject(MpkDecodeErrorCode::ConfigurationMismatch, path,
                       "Pack dense strides overflow");
              binding.stride_bytes = *strides;
              binding.stride_bytes.front() = static_cast<std::int64_t>(parent_offset);
            } else {
              binding.stride_bytes = {static_cast<std::int64_t>(parent_offset), 1};
              binding.storage_shape = {static_cast<int>(actual_batch),
                                       static_cast<int>(component.stored_bytes)};
            }
            child.storage_binding = std::move(binding);
            for (std::uint32_t batch = 0; batch < op.batch_count; ++batch) {
              pack.spans.push_back({child.id, batch, batch * component.stored_bytes,
                                    batch * parent_offset + component.parent_offset,
                                    component.stored_bytes, component.stored_bytes, "none"});
            }
          }
          pack.components.clear();
        }
      }
      if (op.kind == OpKind::Unpack) {
        const auto& unpack = std::get<UnpackOpConfig>(op.config);
        if (unpack.tensor_types.size() != output_nodes.size() ||
            unpack.tensor_shapes.size() != output_nodes.size() ||
            unpack.tensor_shapes != op.output_shapes) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params",
                 "unpack tensor metadata disagrees with output nodes/shapes");
        }
        for (std::size_t index = 0; index < output_nodes.size(); ++index) {
          const auto expected =
              dense_bytes(unpack.tensor_shapes[index], unpack.tensor_types[index]);
          if (!expected.has_value() || *expected != output_nodes[index].bytes) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch,
                   path + ".output_nodes[" + std::to_string(index) + "].size",
                   "unpack carrier byte equation disagrees with MPK output size");
          }
        }
      }
      if (op.kind == OpKind::Slice) {
        const auto& slice_config = std::get<SliceOpConfig>(op.config);
        if (slice_config.input_shape != op.input_shapes.front() ||
            slice_config.output_shape != op.output_shapes.front() ||
            slice_config.begin.size() != slice_config.end.size() ||
            slice_config.begin.size() != slice_config.input_shape.size() ||
            slice_config.end.size() != slice_config.output_shape.size()) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch, path + ".config_params.params",
                 "slice typed fields are internally inconsistent");
        }
      }
      if (op.kind == OpKind::PassThrough) {
        for (std::size_t index = 0; index < input_nodes.size(); ++index) {
          if (input_nodes[index].bytes != output_nodes[index].bytes) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch,
                   path + ".output_nodes[" + std::to_string(index) + "].size",
                   "PassThrough must preserve each exact byte extent");
          }
        }
      }

      apply_input_evidence(data, op, path);
      std::unordered_set<std::string> pending_output_names;
      for (std::size_t index = 0; index < output_nodes.size(); ++index) {
        const ValueId value_id = static_cast<ValueId>(data.values.size() + index);
        if (value_by_name.contains(output_nodes[index].name) ||
            !pending_output_names.emplace(output_nodes[index].name).second) {
          reject(MpkDecodeErrorCode::DuplicateProducer,
                 path + ".output_nodes[" + std::to_string(index) + "].name",
                 "tensor '" + output_nodes[index].name + "' has duplicate producers");
        }
        op.outputs.push_back(value_id);
        // make_output_value needs the complete ordered output-id list for MLA
        // representation classification, which is why ids are prepared first.
      }
      for (std::size_t index = 0; index < output_nodes.size(); ++index) {
        auto value = make_output_value(op.outputs[index], output_nodes[index], op, index, data);
        value_by_name.emplace(value.name, value.id);
        data.values.push_back(std::move(value));
      }

      result.proof.push_back(
          {"op[" + std::to_string(op.id) + "]", "exact registry key ('" + processor + "', '" +
                                                    kernel + "') resolves plugin '" + name + "'"});
      if (op.kind == OpKind::Mla) {
        ++mla_count;
        mla_op_indices.push_back(data.ops.size());
      }
      if (op.kind == OpKind::PassThrough) {
        ++pass_count;
        pass_op_index = data.ops.size();
      }
      if (op.kind == OpKind::HostTvm) {
        host_op_indices.push_back(data.ops.size());
      }
      data.ops.push_back(std::move(op));
    }

    if (mla_count == 0U) {
      reject(MpkDecodeErrorCode::MissingMlaStage, "$.plugins", "no exact MLA operation exists");
    }
    if (pass_count > 1U || (pass_count == 1U && pass_op_index + 1U != data.ops.size())) {
      reject(MpkDecodeErrorCode::InvalidPublicationStage, "$.plugins",
             "PassThrough, when present, must be the unique terminal publication operation");
    }

    if (pass_count == 1U) {
      const auto publication_inputs = data.ops[pass_op_index].inputs;
      for (std::size_t index = 0; index < publication_inputs.size(); ++index) {
        const auto value_id = publication_inputs[index];
        data.model_outputs.push_back({index, data.values[value_id].name, value_id});
        result.proof.push_back(
            {"model.output[" + std::to_string(index) + "]",
             "terminal PassThrough is removed as zero work; ordered input value '" +
                 data.values[value_id].name + "' is published directly"});
      }
    } else {
      std::unordered_set<ValueId> consumed;
      for (const auto& op : data.ops) {
        consumed.insert(op.inputs.begin(), op.inputs.end());
      }
      std::vector<ValueId> terminal_values;
      for (const auto& op : data.ops) {
        for (const auto output : op.outputs) {
          if (!consumed.contains(output)) {
            terminal_values.push_back(output);
          }
        }
      }
      if (terminal_values.empty()) {
        reject(MpkDecodeErrorCode::MissingPublicationStage, "$.plugins",
               "stock graph has no terminal produced value to publish");
      }

      if (terminal_values.size() == 1U) {
        const auto value_id = terminal_values.front();
        data.model_outputs.push_back({0U, data.values[value_id].name, value_id});
        result.proof.push_back(
            {"model.output[0]", "the unique unconsumed terminal produced value '" +
                                    data.values[value_id].name + "' is published directly"});
      } else {
        const auto contract = lookup_afe_publication_contract(manifest_sha256);
        if (!contract) {
          reject(MpkDecodeErrorCode::MissingPublicationStage, "$.plugins",
                 "multiple terminal values require an exact digest-bound ordered output contract; "
                 "manifest sha256=" +
                     manifest_sha256);
        }
        std::unordered_set<ValueId> terminal_set(terminal_values.begin(), terminal_values.end());
        std::unordered_set<ValueId> selected;
        for (std::size_t index = 0; index < contract->ordered_value_names.size(); ++index) {
          const std::string wanted(contract->ordered_value_names[index]);
          const auto found = value_by_name.find(wanted);
          if (found == value_by_name.end() || !terminal_set.contains(found->second) ||
              !selected.emplace(found->second).second) {
            reject(MpkDecodeErrorCode::InvalidPublicationStage, "$.plugins",
                   "digest-bound output contract contains a missing, nonterminal, or duplicate "
                   "value '" +
                       wanted + "'");
          }
          data.model_outputs.push_back({index, wanted, found->second});
          result.proof.push_back({"model.output[" + std::to_string(index) + "]",
                                  "exact MPK sha256 " + manifest_sha256 +
                                      " publishes terminal value '" + wanted + "'"});
        }
        if (selected.size() != terminal_set.size()) {
          reject(MpkDecodeErrorCode::InvalidPublicationStage, "$.plugins",
                 "digest-bound output contract does not enumerate every terminal value exactly "
                 "once");
        }
      }
    }

    if (const auto declared = root.find("output_nodes"); declared != root.end()) {
      if (!declared->is_array() || declared->size() != data.model_outputs.size()) {
        reject(MpkDecodeErrorCode::InvalidPublicationStage, "$.output_nodes",
               "public output count disagrees with graph publication");
      }
      for (std::size_t index = 0; index < declared->size(); ++index) {
        const auto& node = declared->at(index);
        if (!node.contains("shape") || !node.contains("scalar")) {
          continue;
        }
        const auto path = "$.output_nodes[" + std::to_string(index) + "]";
        auto& value = data.values[data.model_outputs[index].value_id];
        const auto& published_name = pass_count == 1U
                                         ? data.values[data.ops[pass_op_index].outputs[index]].name
                                         : value.name;
        if (required_string(node, "name", path) != published_name) {
          reject(MpkDecodeErrorCode::InvalidPublicationStage, path + ".name",
                 "public output name disagrees with graph publication");
        }
        if (positive_u64(*required_member_ptr(node, "size", path), path + ".size") !=
            value.required_bytes) {
          reject(MpkDecodeErrorCode::ValueSizeMismatch, path + ".size",
                 "public output size disagrees with graph publication");
        }
        merge_public_tensor_type(value, node, path);
      }
      // A public slice can supply the scalar for a padded MLA output. Propagate
      // that type before validating ELF extents without copying the cropped shape.
      propagate_identity_evidence(data);
    }

    if (pass_count == 1U) {
      const auto publication_output_count = data.ops[pass_op_index].outputs.size();
      // PassThrough is publication metadata, not a physical operation and not
      // a second set of output carriers.  It is terminal, so its values form a
      // suffix and can be removed without renumbering any retained identity.
      data.ops.pop_back();
      if (publication_output_count > data.values.size()) {
        reject(MpkDecodeErrorCode::InvalidPublicationStage, "$.plugins",
               "terminal PassThrough output suffix is malformed");
      }
      data.values.resize(data.values.size() - publication_output_count);
    }

    if (executable_evidence.size() != mla_op_indices.size()) {
      reject(executable_evidence.size() < mla_op_indices.size()
                 ? MpkDecodeErrorCode::MissingMlaExecutableEvidence
                 : MpkDecodeErrorCode::UnexpectedMlaExecutableEvidence,
             "$.plugins",
             "MLA executable evidence cardinality does not equal exact MLA operation count");
    }
    std::vector<bool> evidence_used(executable_evidence.size(), false);
    for (std::size_t stage_index = 0; stage_index < mla_op_indices.size(); ++stage_index) {
      const auto mla_op_index = mla_op_indices[stage_index];
      const auto& mla = data.ops[mla_op_index];
      auto& config = std::get<MlaOpConfig>(data.ops[mla_op_index].config);
      const MlaStageExecutableEvidence* evidence = nullptr;
      std::size_t evidence_index = 0U;
      for (std::size_t index = 0; index < executable_evidence.size(); ++index) {
        const auto& candidate = executable_evidence[index];
        if (candidate.logical_stage_id != mla.name || candidate.executable != config.executable) {
          continue;
        }
        if (evidence != nullptr) {
          reject(MpkDecodeErrorCode::AmbiguousMlaExecutableEvidence,
                 "$.plugins[" + std::to_string(mla_op_index) + "].resources.executable",
                 "more than one ELF evidence item matches MLA stage '" + mla.name + "'");
        }
        evidence = &candidate;
        evidence_index = index;
      }
      if (!evidence) {
        reject(MpkDecodeErrorCode::MissingMlaExecutableEvidence,
               "$.plugins[" + std::to_string(mla_op_index) + "].resources.executable",
               "no ELF evidence matches both logical stage '" + mla.name + "' and executable '" +
                   config.executable + "'");
      }
      evidence_used[evidence_index] = true;
      config.executable_bytes = evidence->byte_length;
      config.executable_sha256 = evidence->sha256;
      const auto& topology = evidence->topology;
      const auto topology_validation =
          reconcile_mla_elf_io_topology_strict(topology, mla.inputs.size(), mla.outputs.size());
      if (!topology_validation.ok) {
        const bool mismatch =
            topology_validation.code == MlaElfIoTopologyError::IfmPortCountMismatch ||
            topology_validation.code == MlaElfIoTopologyError::OfmPortCountMismatch;
        reject(mismatch ? MpkDecodeErrorCode::ElfTopologyMismatch
                        : MpkDecodeErrorCode::ElfTopologyInvalid,
               "$.plugins[" + std::to_string(mla_op_index) + "]",
               topology_error_detail(topology_validation));
      }

      author_single_input_channel_storage(data, mla, topology, result.proof);

      result.proof.push_back(
          {"MLA[" + std::to_string(stage_index) + "].identity",
           "MPK logical stage '" + mla.name + "' and executable '" + config.executable +
               "' exactly select one ELF topology; no filename/order inference"});
      // An admitted bare data.{ifm,ofm}.b0 port is native when its siblings are.
      const auto native_ports = [](const auto& symbols, const std::string_view prefix,
                                   const std::string_view bare) {
        return !symbols.empty() &&
               std::all_of(symbols.begin(), symbols.end(), [&](const auto& symbol) {
                 return symbol.starts_with(prefix) || symbol == bare;
               });
      };
      if (mla.batch_count > 1U) {
        config.batch_count = mla.batch_count;
        const auto batch = static_cast<std::uint64_t>(mla.batch_count);
        const auto lower_ports = [&](const BackendPortDirection direction,
                                     const std::vector<ValueId>& values,
                                     const std::vector<MlaElfPhysicalSlot>& slots) {
          if (values.size() > std::numeric_limits<std::size_t>::max() / batch ||
              slots.size() != values.size() * batch) {
            reject(MpkDecodeErrorCode::ElfTopologyMismatch,
                   "$.plugins[" + std::to_string(mla_op_index) + "]",
                   "ELF batch slots do not cover every MPK tensor and sample");
          }
          std::vector<const MlaElfPhysicalSlot*> groups(values.size());
          for (std::size_t group = 0; group < values.size(); ++group) {
            const auto first = std::find_if(slots.begin(), slots.end(), [&](const auto& slot) {
              return slot.logical_index == group && slot.batch_index == 0U;
            });
            if (first == slots.end()) {
              reject(MpkDecodeErrorCode::ElfTopologyMismatch, "$.plugins",
                     "ELF has no sample-zero slot for an MPK tensor");
            }
            std::vector<bool> seen(mla.batch_count, false);
            for (const auto& slot : slots) {
              if (slot.logical_index != group)
                continue;
              if (slot.batch_index >= batch || seen[slot.batch_index] ||
                  slot.extent_bytes != first->extent_bytes) {
                reject(MpkDecodeErrorCode::ElfTopologyMismatch, "$.plugins",
                       "ELF tensor samples have missing, duplicated or unequal extents");
              }
              seen[slot.batch_index] = true;
            }
            if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
              reject(MpkDecodeErrorCode::ElfTopologyMismatch, "$.plugins",
                     "ELF does not provide every declared sample");
            }
            groups[group] = &*first;
          }
          const auto prepare_value = [&](ValueSpec& value, const std::size_t logical,
                                         const MlaElfPhysicalSlot& first,
                                         std::vector<MpkProofFact>* proof) {
            if (!value.logical_shape || value.logical_shape->empty() ||
                value.logical_shape->front() != mla.batch_count ||
                value.required_bytes % batch != 0U) {
              reject(MpkDecodeErrorCode::ConfigurationMismatch,
                     "$.plugins[" + std::to_string(mla_op_index) + "]",
                     "MLA tensor shape and bytes do not describe the declared full batch");
            }
            const bool padded_channels =
                value.storage_binding && value.storage_binding->channel_alignment > 1U;
            const auto bytes = padded_channels ? value.storage_binding->physical_span / batch
                                               : value.required_bytes / batch;
            if (direction == BackendPortDirection::Input) {
              const auto logical_bytes =
                  value.logical_dtype ? dense_bytes(*value.logical_shape, *value.logical_dtype)
                                      : std::nullopt;
              const auto aligned = align_up_16(bytes);
              const bool dense_tail = !padded_channels &&
                                      value.representation == ValueRepresentation::Dense &&
                                      !value.read_expression && logical_bytes &&
                                      *logical_bytes == value.required_bytes && aligned &&
                                      *aligned == first.extent_bytes;
              if (first.extent_bytes != bytes && !dense_tail) {
                reject(
                    MpkDecodeErrorCode::ValueSizeMismatch,
                    "$.plugins[" + std::to_string(mla_op_index) + "].input_nodes[" +
                        std::to_string(logical) + "].size",
                    "MLA sample extent is neither the MPK payload nor its dense allocation tail");
              }
              if (!padded_channels && dense_tail && *aligned != bytes) {
                const auto width = element_width(*value.logical_dtype);
                auto strides =
                    width ? contiguous_stride_bytes(*value.logical_shape, *width) : std::nullopt;
                if (!strides || value.storage_binding ||
                    *aligned >
                        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
                    batch - 1U > (std::numeric_limits<std::uint64_t>::max() - bytes) / *aligned) {
                  reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.plugins",
                         "MLA sample padding has no exact writable dense placement");
                }
                strides->front() = static_cast<std::int64_t>(*aligned);
                StorageBinding binding;
                binding.kind = std::find(data.model_inputs.begin(), data.model_inputs.end(),
                                         value.id) != data.model_inputs.end()
                                   ? StorageBindingKind::External
                                   : StorageBindingKind::Root;
                binding.carrier_id = value.id;
                binding.physical_span = (batch - 1U) * *aligned + bytes;
                binding.stride_bytes = std::move(*strides);
                binding.access = binding.kind == StorageBindingKind::External
                                     ? StorageAccess::ReadOnly
                                     : StorageAccess::ReadWrite;
                value.storage_binding = std::move(binding);
              }
            } else {
              if (first.extent_bytes > std::numeric_limits<std::uint64_t>::max() / batch) {
                reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.plugins",
                       "MLA batch extent overflows");
              }
              author_mla_output_storage(value, config, mla_op_index, logical, first.symbol,
                                        first.extent_bytes * batch, proof);
            }
            const auto& binding = value.storage_binding;
            const auto stride = binding && !binding->stride_bytes.empty()
                                    ? static_cast<std::uint64_t>(binding->stride_bytes.front())
                                    : bytes;
            return std::pair{bytes, stride};
          };
          const bool input = direction == BackendPortDirection::Input;
          const auto order = resolve_mla_port_order(
              values.size(),
              [&](const auto group, const auto logical) {
                auto candidate = data.values[values[logical]];
                try {
                  prepare_value(candidate, logical, *groups[group], nullptr);
                  return true;
                } catch (const DecodeAbort&) {
                  return false;
                }
              },
              input ? native_ports(topology.ifm_symbol_names, "data.ifm.persistent.MLA_",
                                   "data.ifm.b0")
                    : native_ports(topology.ofm_symbol_names, "data.ofm.persistent.MLA_",
                                   "data.ofm.b0"),
              "$.plugins[" + std::to_string(mla_op_index) + "]" +
                  (input ? ".input_nodes" : ".output_nodes"));
          std::vector<std::uint64_t> sample_bytes(values.size());
          std::vector<std::uint64_t> sample_strides(values.size());
          for (std::size_t group = 0; group < values.size(); ++group) {
            const auto logical = order[group];
            const auto [bytes, stride] =
                prepare_value(data.values[values[logical]], logical, *groups[group], &result.proof);
            sample_bytes[logical] = bytes;
            sample_strides[logical] = stride;
          }
          for (std::size_t physical = 0; physical < slots.size(); ++physical) {
            const auto& slot = slots[physical];
            if (slot.logical_index >= values.size() || slot.batch_index >= batch) {
              reject(MpkDecodeErrorCode::ElfTopologyMismatch, "$.plugins",
                     "ELF sample references an unknown logical tensor");
            }
            const auto logical = order[slot.logical_index];
            const auto stride = sample_strides[logical];
            if (slot.batch_index > std::numeric_limits<std::uint64_t>::max() / stride) {
              reject(MpkDecodeErrorCode::ValueSizeMismatch, "$.plugins",
                     "MLA sample offset overflows");
            }
            const auto offset = slot.batch_index * stride;
            // Allocate carriers on the legacy boundary; sample addresses retain their proved pitch.
            const auto alignment =
                std::gcd<std::uint64_t>(kLegacyEvoCmaRegionAlignmentBytes, offset);
            if (alignment < 16U) {
              reject(MpkDecodeErrorCode::ConfigurationMismatch, "$.plugins",
                     "MLA sample offset is not 16-byte aligned");
            }
            BackendPortSpec port{stage_index,
                                 direction,
                                 physical,
                                 slot.symbol,
                                 values[logical],
                                 direction == BackendPortDirection::Input ? sample_bytes[logical]
                                                                          : slot.extent_bytes,
                                 static_cast<std::size_t>(alignment),
                                 BackendPortAlignmentAuthority::LegacyPolicy,
                                 direction == BackendPortDirection::Input
                                     ? BackendPortAccess::ReadOnly
                                     : BackendPortAccess::WriteOnly};
            port.logical_port_index = logical;
            port.batch_index = static_cast<std::uint32_t>(slot.batch_index);
            port.value_byte_offset = offset;
            data.backend_ports.push_back(std::move(port));
          }
        };
        lower_ports(BackendPortDirection::Input, mla.inputs, topology.ifm_slots);
        lower_ports(BackendPortDirection::Output, mla.outputs, topology.ofm_slots);
        result.proof.push_back(
            {"MLA[" + std::to_string(stage_index) + "].batch",
             "every ELF sample binds its MPK logical tensor with an explicit byte offset"});
        continue;
      }
      const bool batch_one =
          ordered[mla_op_index].plugin->at("config_params").at("actual_batch_size") == 1;
      const auto input_order = resolve_mla_port_order(
          mla.inputs.size(),
          [&](const auto physical, const auto logical) {
            return mla_input_extent_matches(data.values[mla.inputs[logical]],
                                            mla_elf_ifm_extent_bytes(topology, physical),
                                            batch_one);
          },
          native_ports(topology.ifm_symbol_names, "data.ifm.persistent.MLA_", "data.ifm.b0"),
          "$.plugins[" + std::to_string(mla_op_index) + "].input_nodes");
      const auto output_order = resolve_mla_port_order(
          mla.outputs.size(),
          [&](const auto physical, const auto logical) {
            auto candidate = data.values[mla.outputs[logical]];
            const auto symbol =
                topology.monolithic_ofm ? "data.ofm.b0" : topology.ofm_symbol_names.at(physical);
            try {
              author_mla_output_storage(candidate, config, mla_op_index, logical, symbol,
                                        mla_elf_ofm_extent_bytes(topology, physical), nullptr);
              return true;
            } catch (const DecodeAbort&) {
              return false;
            }
          },
          native_ports(topology.ofm_symbol_names, "data.ofm.persistent.MLA_", "data.ofm.b0"),
          "$.plugins[" + std::to_string(mla_op_index) + "].output_nodes");
      for (std::size_t index = 0; index < mla.inputs.size(); ++index) {
        const std::string symbol =
            topology.monolithic_ifm ? "data.ifm.b0" : topology.ifm_symbol_names.at(index);
        auto& value = data.values[mla.inputs[input_order[index]]];
        const auto physical_extent = mla_elf_ifm_extent_bytes(topology, index);
        const auto transfer_bytes =
            value.storage_binding && value.storage_binding->channel_alignment > 1U
                ? value.storage_binding->physical_span
                : value.required_bytes;
        if (physical_extent != transfer_bytes) {
          if (!mla_input_extent_matches(value, physical_extent, batch_one)) {
            reject(MpkDecodeErrorCode::ValueSizeMismatch,
                   "$.plugins[" + std::to_string(mla_op_index) + "].input_nodes[" +
                       std::to_string(input_order[index]) + "].size",
                   "QMLA IFM extent is neither exact logical bytes nor registered batch-one dense "
                   "tail padding");
          }
          result.proof.push_back({"MLA.IFM[" + std::to_string(index) + "].layout",
                                  "typed dense logical bytes and ELF extent prove exact 16-byte "
                                  "allocation tail padding"});
          if (!value.storage_binding &&
              std::find(data.model_inputs.begin(), data.model_inputs.end(), value.id) !=
                  data.model_inputs.end()) {
            StorageBinding binding;
            binding.kind = StorageBindingKind::External;
            binding.carrier_id = value.id;
            binding.physical_span = physical_extent;
            binding.access = StorageAccess::ReadOnly;
            value.storage_binding = std::move(binding);
          }
        }
        // MLA-RT can access the full ELF reservation, including a proved dense
        // allocation tail. Keep the MPK value logical, but reserve and project
        // that complete readable range through the producer's frame carrier.
        data.backend_ports.push_back({stage_index, BackendPortDirection::Input, index, symbol,
                                      value.id, physical_extent, kLegacyEvoCmaRegionAlignmentBytes,
                                      BackendPortAlignmentAuthority::LegacyPolicy,
                                      BackendPortAccess::ReadOnly});
        data.backend_ports.back().logical_port_index = input_order[index];
        result.proof.push_back(
            {"MLA[" + std::to_string(stage_index) + "].IFM[" + std::to_string(index) + "]",
             "ELF symbol '" + symbol + "' and exact stage MPK input agree"});
      }
      for (std::size_t index = 0; index < mla.outputs.size(); ++index) {
        const std::string symbol =
            topology.monolithic_ofm ? "data.ofm.b0" : topology.ofm_symbol_names.at(index);
        const auto physical_extent = mla_elf_ofm_extent_bytes(topology, index);
        author_mla_output_storage(data, mla_op_index, output_order[index], symbol, physical_extent,
                                  &result.proof);
        const auto& value = data.values[mla.outputs[output_order[index]]];
        data.backend_ports.push_back({stage_index, BackendPortDirection::Output, index, symbol,
                                      value.id, physical_extent, kLegacyEvoCmaRegionAlignmentBytes,
                                      BackendPortAlignmentAuthority::LegacyPolicy,
                                      BackendPortAccess::WriteOnly});
        data.backend_ports.back().logical_port_index = output_order[index];
        result.proof.push_back(
            {"MLA[" + std::to_string(stage_index) + "].OFM[" + std::to_string(index) + "]",
             "ELF symbol '" + symbol + "' and exact stage MPK output agree"});
      }
    }
    if (std::find(evidence_used.begin(), evidence_used.end(), false) != evidence_used.end()) {
      reject(MpkDecodeErrorCode::UnexpectedMlaExecutableEvidence, "$.plugins",
             "an ELF evidence item is not selected by any exact MLA stage identity");
    }

    if (host_evidence.size() != host_op_indices.size()) {
      reject(MpkDecodeErrorCode::UnsupportedHostModule, "$.plugins",
             "A65 host-module evidence cardinality does not equal exact A65 operation count");
    }
    std::vector<bool> host_evidence_used(host_evidence.size(), false);
    for (const auto host_op_index : host_op_indices) {
      auto& op = data.ops[host_op_index];
      auto& config = std::get<HostTvmOpConfig>(op.config);
      const HostTvmExecutableEvidence* evidence = nullptr;
      std::size_t evidence_index = 0U;
      for (std::size_t index = 0; index < host_evidence.size(); ++index) {
        const auto& candidate = host_evidence[index];
        if (candidate.logical_stage_id != op.name || candidate.executable != config.executable) {
          continue;
        }
        if (evidence != nullptr) {
          reject(MpkDecodeErrorCode::UnsupportedHostModule,
                 "$.plugins[" + std::to_string(host_op_index) + "].resources.executable",
                 "more than one A65 module evidence item matches the exact stage");
        }
        evidence = &candidate;
        evidence_index = index;
      }
      if (!evidence) {
        reject(MpkDecodeErrorCode::UnsupportedHostModule,
               "$.plugins[" + std::to_string(host_op_index) + "].resources.executable",
               "no structural A65 module evidence matches logical identity and executable");
      }
      auto external_input_names = evidence->input_names;
      auto external_input_types = evidence->input_types;
      auto output_alias_input = evidence->output_alias_input;
      std::vector<std::string> linked_parameter_names;
      if (!evidence->argument_names.empty()) {
        if (evidence->argument_names.size() != evidence->argument_types.size()) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch,
                 "$.plugins[" + std::to_string(host_op_index) + "].config_params",
                 "embedded TVM graph argument names and types disagree in cardinality");
        }
        std::unordered_map<std::string, std::size_t> argument_by_name;
        for (std::size_t index = 0; index < evidence->argument_names.size(); ++index) {
          if (!argument_by_name.emplace(evidence->argument_names[index], index).second) {
            reject(MpkDecodeErrorCode::ConfigurationMismatch,
                   "$.plugins[" + std::to_string(host_op_index) + "].config_params",
                   "embedded TVM graph argument names are duplicated");
          }
        }
        external_input_names.clear();
        external_input_types.clear();
        std::vector<std::int32_t> external_index_by_argument(evidence->argument_names.size(), -1);
        for (std::size_t index = 0; index < config.input_names.size(); ++index) {
          const auto found = argument_by_name.find(config.input_names[index]);
          if (found == argument_by_name.end()) {
            reject(MpkDecodeErrorCode::ConfigurationMismatch,
                   "$.plugins[" + std::to_string(host_op_index) + "].config_params.input_names[" +
                       std::to_string(index) + "]",
                   "MPK external input is absent from the embedded TVM argument table");
          }
          external_input_names.push_back(found->first);
          external_input_types.push_back(evidence->argument_types[found->second]);
          external_index_by_argument[found->second] = static_cast<std::int32_t>(index);
        }
        for (std::size_t index = 0; index < evidence->argument_names.size(); ++index) {
          if (external_index_by_argument[index] < 0) {
            linked_parameter_names.push_back(evidence->argument_names[index]);
          }
        }
        for (auto& alias : output_alias_input) {
          if (alias < 0) {
            continue;
          }
          if (static_cast<std::size_t>(alias) >= external_index_by_argument.size() ||
              external_index_by_argument[static_cast<std::size_t>(alias)] < 0) {
            reject(MpkDecodeErrorCode::ConfigurationMismatch,
                   "$.plugins[" + std::to_string(host_op_index) + "].config_params",
                   "embedded TVM graph output aliases a linked parameter");
          }
          alias = external_index_by_argument[static_cast<std::size_t>(alias)];
        }
      }
      if (external_input_names != config.input_names ||
          external_input_types.size() != config.input_types.size() ||
          evidence->output_types.size() != config.output_types.size() ||
          output_alias_input.size() != config.output_types.size()) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch,
               "$.plugins[" + std::to_string(host_op_index) + "].config_params",
               "embedded TVM graph port contract disagrees with the MPK host contract");
      }
      const auto types_equal = [](const auto& left, const auto& right) {
        return left.scalar == right.scalar && left.shape == right.shape;
      };
      for (std::size_t index = 0; index < config.input_types.size(); ++index) {
        if (!types_equal(config.input_types[index], external_input_types[index])) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch,
                 "$.plugins[" + std::to_string(host_op_index) + "].config_params.input_types[" +
                     std::to_string(index) + "]",
                 "embedded TVM graph input type disagrees with the MPK");
        }
      }
      for (std::size_t index = 0; index < config.output_types.size(); ++index) {
        if (!types_equal(config.output_types[index], evidence->output_types[index])) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch,
                 "$.plugins[" + std::to_string(host_op_index) + "].config_params.output_types[" +
                     std::to_string(index) + "]",
                 "embedded TVM graph output type disagrees with the MPK");
        }
        const auto alias = output_alias_input[index];
        if (alias >= 0 && static_cast<std::size_t>(alias) >= config.input_types.size()) {
          reject(MpkDecodeErrorCode::ConfigurationMismatch,
                 "$.plugins[" + std::to_string(host_op_index) + "]",
                 "embedded TVM graph output alias index is out of range");
        }
      }
      config.output_alias_input = std::move(output_alias_input);
      config.linked_parameter_names = std::move(linked_parameter_names);
      config.executable_bytes = evidence->byte_length;
      config.executable_sha256 = evidence->sha256;
      host_evidence_used[evidence_index] = true;
      result.proof.push_back({"A65[" + std::to_string(host_op_index) + "].identity",
                              "MPK logical stage and executable exactly match embedded "
                              "GraphExecutor JSON; model code was not loaded during admission"});
    }
    if (std::find(host_evidence_used.begin(), host_evidence_used.end(), false) !=
        host_evidence_used.end()) {
      reject(MpkDecodeErrorCode::UnsupportedHostModule, "$.plugins",
             "an A65 module evidence item is not selected by any exact host stage identity");
    }

    std::unordered_set<ValueId> consumed_values;
    for (const auto& op : data.ops) {
      consumed_values.insert(op.inputs.begin(), op.inputs.end());
    }
    std::unordered_set<ValueId> public_values;
    for (const auto& output : data.model_outputs) {
      public_values.emplace(output.value_id);
    }
    for (const auto& value : data.values) {
      if (!consumed_values.contains(value.id) && !public_values.contains(value.id)) {
        reject(MpkDecodeErrorCode::ConfigurationMismatch,
               "$.values[" + std::to_string(value.id) + "]",
               "value '" + value.name + "' is neither consumed nor publicly published");
      }
    }

    propagate_identity_evidence(data);
    validate_dense_byte_equations(data);
    lower_read_expressions(data, &result.proof);
    validate_view_consumers(data);

    std::string plan_error;
    result.plan = ModelExecutionPlan::create(std::move(data), &plan_error);
    if (!result.plan.has_value()) {
      reject(MpkDecodeErrorCode::PlanValidationFailed, "$", plan_error);
    }
    return result;
  } catch (const DecodeAbort& failure) {
    result.plan.reset();
    result.error = MpkDecodeError{failure.code, source, failure.path, failure.detail};
    return result;
  } catch (const std::exception& failure) {
    result.plan.reset();
    result.error = MpkDecodeError{MpkDecodeErrorCode::InvalidJson, source, "$", failure.what()};
    return result;
  } catch (...) {
    result.plan.reset();
    result.error =
        MpkDecodeError{MpkDecodeErrorCode::InvalidJson, source, "$", "unknown decoder failure"};
    return result;
  }
}

} // namespace

MpkDecodeResult MpkDecoder::decode_json(const std::string_view mpk_json,
                                        const MlaElfIoTopology& elf_topology,
                                        std::string source_label) const noexcept {
  // Compatibility is intentionally unambiguous: discover the sole MLA identity
  // from the manifest, then route through the exact multi-evidence decoder.
  try {
    const Json root = Json::parse(mpk_json.begin(), mpk_json.end());
    const auto& plugins = root.at("plugins");
    std::vector<MlaStageExecutableEvidence> evidence;
    for (const auto& plugin : plugins) {
      if (plugin.value("processor", std::string{}) != "MLA") {
        continue;
      }
      evidence.push_back({plugin.at("name").get<std::string>(),
                          plugin.at("resources").at("executable").get<std::string>(),
                          elf_topology});
    }
    if (evidence.size() != 1U) {
      MpkDecodeResult result;
      result.error = MpkDecodeError{
          MpkDecodeErrorCode::MultipleMlaStages, std::move(source_label), "$.plugins",
          "single-topology compatibility overload requires exactly one MLA stage"};
      return result;
    }
    return decode_impl(mpk_json, evidence, {}, source_label);
  } catch (const std::exception& failure) {
    MpkDecodeResult result;
    result.error = MpkDecodeError{MpkDecodeErrorCode::InvalidJson, std::move(source_label), "$",
                                  failure.what()};
    return result;
  }
}

MpkDecodeResult
MpkDecoder::decode_json(const std::string_view mpk_json,
                        const std::span<const MlaStageExecutableEvidence> executable_evidence,
                        std::string source_label) const noexcept {
  return decode_impl(mpk_json, executable_evidence, {}, source_label);
}

MpkDecodeResult
MpkDecoder::decode_json(const std::string_view mpk_json,
                        const std::span<const MlaStageExecutableEvidence> executable_evidence,
                        const std::span<const HostTvmExecutableEvidence> host_evidence,
                        std::string source_label) const noexcept {
  return decode_impl(mpk_json, executable_evidence, host_evidence, source_label);
}

MpkDecodeResult MpkDecoder::decode_file(const std::filesystem::path& mpk_manifest,
                                        const MlaElfIoTopology& elf_topology) const noexcept {
  std::ifstream input(mpk_manifest, std::ios::binary);
  if (!input.is_open()) {
    MpkDecodeResult result;
    result.error = MpkDecodeError{MpkDecodeErrorCode::IoError, utf8_string(mpk_manifest), "$",
                                  "cannot open MPK manifest"};
    return result;
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  if (!input.good() && !input.eof()) {
    MpkDecodeResult result;
    result.error = MpkDecodeError{MpkDecodeErrorCode::IoError, utf8_string(mpk_manifest), "$",
                                  "cannot read MPK manifest"};
    return result;
  }
  return decode_json(contents.str(), elf_topology, utf8_string(mpk_manifest));
}

MpkDecodeResult MpkDecoder::decode_file(
    const std::filesystem::path& mpk_manifest,
    const std::span<const MlaStageExecutableEvidence> executable_evidence) const noexcept {
  return decode_file(mpk_manifest, executable_evidence,
                     std::span<const HostTvmExecutableEvidence>{});
}

MpkDecodeResult MpkDecoder::decode_file(
    const std::filesystem::path& mpk_manifest,
    const std::span<const MlaStageExecutableEvidence> executable_evidence,
    const std::span<const HostTvmExecutableEvidence> host_evidence) const noexcept {
  std::ifstream input(mpk_manifest, std::ios::binary);
  if (!input.is_open()) {
    MpkDecodeResult result;
    result.error = MpkDecodeError{MpkDecodeErrorCode::IoError, utf8_string(mpk_manifest), "$",
                                  "cannot open MPK manifest"};
    return result;
  }
  std::ostringstream contents;
  contents << input.rdbuf();
  if (!input.good() && !input.eof()) {
    MpkDecodeResult result;
    result.error = MpkDecodeError{MpkDecodeErrorCode::IoError, utf8_string(mpk_manifest), "$",
                                  "cannot read MPK manifest"};
    return result;
  }
  return decode_impl(contents.str(), executable_evidence, host_evidence, utf8_string(mpk_manifest));
}

std::optional<std::string> sha256_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    return std::nullopt;
  }
  GChecksum* checksum = g_checksum_new(G_CHECKSUM_SHA256);
  if (!checksum) {
    return std::nullopt;
  }
  std::array<char, 64U * 1024U> buffer{};
  while (input) {
    input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto count = input.gcount();
    if (count > 0) {
      g_checksum_update(checksum, reinterpret_cast<const guchar*>(buffer.data()),
                        static_cast<gsize>(count));
    }
  }
  if (!input.eof()) {
    g_checksum_free(checksum);
    return std::nullopt;
  }
  const gchar* digest = g_checksum_get_string(checksum);
  std::string result = digest ? digest : "";
  g_checksum_free(checksum);
  return result.empty() ? std::nullopt : std::optional<std::string>(std::move(result));
}

std::filesystem::path resolve_mla_executable(const std::filesystem::path& mpk_manifest,
                                             const std::string& executable) {
  if (executable.empty()) {
    return {};
  }
  const auto raw = utf8_path(executable);
  if (raw.is_absolute()) {
    return raw;
  }
  const auto root = mpk_package_root(mpk_manifest);
  if (root.empty()) {
    return raw;
  }
  return first_existing({root / "share" / raw, root / "lib" / raw, root / raw, raw});
}

std::filesystem::path resolve_host_executable(const std::filesystem::path& mpk_manifest,
                                              const std::string& executable) {
  const auto raw = utf8_path(executable);
  if (raw.is_absolute()) {
    return raw;
  }
  const auto root = mpk_package_root(mpk_manifest);
  return first_existing({root / "lib" / raw, root / raw, root / "share" / raw, raw});
}

std::optional<LoadedMpk> MpkDecoder::load(const std::filesystem::path& mpk_manifest,
                                          std::string* error) {
  const auto fail = [&](std::string detail) -> std::optional<LoadedMpk> {
    if (error) {
      *error = std::move(detail);
    }
    return std::nullopt;
  };
  if (error) {
    error->clear();
  }
  std::ifstream input(mpk_manifest, std::ios::binary);
  if (!input.is_open()) {
    return fail("cannot open MPK manifest");
  }
  std::ostringstream contents;
  contents << input.rdbuf();

  LoadedMpk loaded;
  loaded.package.manifest_path = mpk_manifest;
  loaded.package.manifest_bytes = contents.str();
  std::string contract_error;
  auto contract = load_mpk_contract_from_json(loaded.package.manifest_bytes,
                                              utf8_string(mpk_manifest), &contract_error);
  if (!contract) {
    return fail(std::move(contract_error));
  }
  loaded.contract = std::move(*contract);

  for (const auto* stage : get_mla_stage_io_contracts(loaded.contract)) {
    if (stage->executable.empty()) {
      // Without every MLA executable there is no evidence set; admission rejects the package.
      loaded.package.mla_executables.clear();
      return loaded;
    }
    loaded.package.mla_executables.push_back(
        {stage->name, stage->executable, resolve_mla_executable(mpk_manifest, stage->executable)});
  }
  for (const auto& stage : loaded.contract.plugins) {
    if (is_processor(stage, "A65")) {
      loaded.package.host_executables.push_back(
          {stage.name, stage.executable, resolve_host_executable(mpk_manifest, stage.executable)});
    }
  }
  return loaded;
}

std::optional<LoadedMpk> MpkDecoder::load_package_root(const std::filesystem::path& package_root,
                                                       std::string* error) {
  std::error_code ec;
  if (package_root.empty() || !std::filesystem::is_directory(package_root, ec) || ec) {
    if (error) {
      *error = "invalid package root";
    }
    return std::nullopt;
  }
  const auto manifest = find_mpk_manifest(package_root);
  if (!manifest) {
    if (error) {
      *error = "no *_mpk.json found";
    }
    return std::nullopt;
  }
  return load(*manifest, error);
}

MpkExecutableEvidence MpkDecoder::read_executable_evidence(const MpkPackage& package) {
  using Kind = MpkEvidenceError::Kind;
  MpkExecutableEvidence out;
  out.artifact_identity = "mpk=" + sha256_text(package.manifest_bytes);
  const auto fail = [&](const Kind kind, const bool host_module,
                        const MpkExecutableArtifact& artifact, std::string detail,
                        std::string identity = {}) {
    out.error = MpkEvidenceError{kind, host_module, artifact.resolved_path, std::move(detail),
                                 std::move(identity)};
    return out;
  };
  const auto readable = [](const std::filesystem::path& path) {
    std::error_code ec;
    return !path.empty() && std::filesystem::is_regular_file(path, ec) && !ec;
  };

  for (const auto& artifact : package.mla_executables) {
    const auto& stage = artifact.logical_stage_id;
    if (stage.empty() || artifact.manifest_executable.empty()) {
      return fail(Kind::MissingIdentity, false, artifact,
                  "MLA evidence has an empty logical stage or manifest executable identity");
    }
    if (!readable(artifact.resolved_path)) {
      return fail(Kind::MissingFile, false, artifact,
                  "exact MLA executable for stage '" + stage + "' is missing or unreadable");
    }
    const auto digest = sha256_file(artifact.resolved_path);
    if (!digest) {
      return fail(Kind::DigestFailed, false, artifact,
                  "failed to hash exact MLA executable for stage '" + stage + "'");
    }
    MlaElfIoTopology topology;
    if (!read_mla_elf_io_topology(artifact.resolved_path, &topology)) {
      return fail(Kind::UnreadableStructure, false, artifact,
                  topology.error.empty() ? "failed to read MLA ELF topology" : topology.error,
                  out.artifact_identity + ";elf=" + *digest);
    }
    out.artifact_identity +=
        ";stage=" + stage + ";executable=" + artifact.manifest_executable + ";elf=" + *digest;
    out.mla.push_back(
        {stage, artifact.manifest_executable, std::move(topology),
         static_cast<std::uint64_t>(std::filesystem::file_size(artifact.resolved_path)), *digest});
  }

  for (const auto& artifact : package.host_executables) {
    const auto& stage = artifact.logical_stage_id;
    if (stage.empty() || artifact.manifest_executable.empty()) {
      return fail(Kind::MissingIdentity, true, artifact,
                  "A65 evidence has an empty logical stage or executable identity");
    }
    if (!readable(artifact.resolved_path)) {
      return fail(Kind::MissingFile, true, artifact,
                  "exact A65 host module for stage '" + stage + "' is missing or unreadable");
    }
    const auto digest = sha256_file(artifact.resolved_path);
    if (!digest) {
      return fail(Kind::DigestFailed, true, artifact,
                  "failed to hash exact A65 host module for stage '" + stage + "'");
    }
    std::string graph_error;
    auto graph = read_tvm_host_module_graph(artifact.resolved_path, &graph_error);
    if (!graph) {
      return fail(Kind::UnreadableStructure, true, artifact,
                  graph_error.empty() ? "A65 host module has no valid GraphExecutor contract"
                                      : graph_error);
    }
    out.artifact_identity +=
        ";host-stage=" + stage + ";executable=" + artifact.manifest_executable + ";so=" + *digest;
    HostTvmExecutableEvidence item{
        stage,
        artifact.manifest_executable,
        graph->input_names,
        graph->input_types,
        std::move(graph->output_types),
        std::move(graph->output_alias_input),
        static_cast<std::uint64_t>(std::filesystem::file_size(artifact.resolved_path)),
        *digest};
    item.argument_names = std::move(graph->input_names);
    item.argument_types = std::move(graph->input_types);
    out.host.push_back(std::move(item));
  }
  return out;
}

MpkDecodeResult MpkDecoder::decode(const MpkPackage& package) const noexcept {
  const auto failed = [&](const MpkDecodeErrorCode code, std::string path, std::string detail) {
    MpkDecodeResult result;
    result.error = MpkDecodeError{code, utf8_string(package.manifest_path), std::move(path),
                                  std::move(detail)};
    return result;
  };
  try {
    auto evidence = read_executable_evidence(package);
    if (const auto& error = evidence.error) {
      using Kind = MpkEvidenceError::Kind;
      const auto code = error->kind == Kind::DigestFailed ? MpkDecodeErrorCode::IoError
                        : error->host_module ? MpkDecodeErrorCode::UnsupportedHostModule
                        : error->kind == Kind::UnreadableStructure
                            ? MpkDecodeErrorCode::ElfTopologyInvalid
                            : MpkDecodeErrorCode::MissingMlaExecutableEvidence;
      return failed(code,
                    error->host_module ? "$.plugins[processor=A65].resources.executable"
                                       : "$.plugins[processor=MLA].resources.executable",
                    error->detail);
    }
    return decode_json(package.manifest_bytes, evidence.mla, evidence.host,
                       utf8_string(package.manifest_path));
  } catch (const std::exception& error) {
    return failed(MpkDecodeErrorCode::IoError, "$", error.what());
  }
}

} // namespace simaai::neat::pipeline_internal::sima::static_contract
