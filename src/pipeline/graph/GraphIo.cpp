/**
 * @file SessionIo.cpp
 * @brief Graph save/load and JSON helpers.
 *
 * This is a mechanical split from the original monolithic Graph.cpp.
 * No behavior is intended to change.
 */
#include "pipeline/Graph.h"
#include "GraphDetail.h"
#include "internal/GraphBuildInternal.h"

#include "gst/GstInit.h"
#include "gst/GstParseLaunch.h"
#include "gst/GstBusWatch.h"
#include "gst/GstHelpers.h"

#include "pipeline/NeatError.h"
#include "pipeline/GraphReport.h"
#include "pipeline/ErrorCodes.h"
#include "internal/InputStream.h"
#include "internal/InputStreamUtil.h"
#include "pipeline/internal/Diagnostics.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/internal/GstErrorNormalizer.h"
#include "pipeline/internal/SimaaiGuard.h"
#include "pipeline/internal/SyncBuild.h"
#include "pipeline/internal/TensorUtil.h"
#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "model/internal/InputPlanner.h"
#include "builder/Node.h"
#include "builder/OutputSpec.h"
#include "builder/GraphPrinter.h"
#include "graph/Node.h"
#include "contracts/ContractRegistry.h"
#include "contracts/Validators.h"
#include "pipeline/Tensor.h"
#include "pipeline/TensorAdapters.h"
#include "nodes/groups/internal/VideoSenderRawIngress.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/io/internal/InputMemoryTarget.h"
#include "nodes/rtp/H264CapsFixup.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/internal/ImageTransformPolicy.h"
#include "model/internal/ModelRouteRetarget.h"

#include <gst/gst.h>
#include <gst/gstdebugutils.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/rtsp-server/rtsp-server.h>
#include <gst/sdp/sdp.h>
#include <gst/video/video.h>
#include <glib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <limits>
#include <locale>
#include <cstddef>
#include <cstdint>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <fstream>
#include <iterator>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace simaai::neat {

using simaai::neat::pipeline_internal::DiagCtx;

// =====================================================================================
// Simple JSON helpers for pipeline save/load (schema is controlled by us).
// =====================================================================================

namespace {

[[noreturn]] void throw_io_error(const std::string& code, const std::string& where,
                                 const std::string& path, const std::string& detail,
                                 const std::string& hint = {}) {
  std::ostringstream oss;
  oss << where << ": " << detail;
  if (!path.empty()) {
    oss << " (path='" << path << "')";
  }
  if (!hint.empty()) {
    oss << "\nHint: " << hint;
  }

  GraphReport rep = pipeline_internal::error_util::make_report(code, oss.str());
  const std::string message =
      pipeline_internal::error_util::decorate_error(rep.error_code, rep.repro_note);
  throw NeatError(message, std::move(rep));
}

[[noreturn]] void rethrow_model_load_error(const NeatError& error, const std::string& path,
                                           std::size_t index, const std::string& source_path) {
  GraphReport report = error.report();
  if (report.error_code.empty())
    report.error_code = error_codes::kIoParse;
  if (report.repro_note.empty())
    report.repro_note = "could not restore the model fragment";
  const std::string context = pipeline_internal::redact_gst_credentials(
      "Graph::load: model_fragments entry (index=" + std::to_string(index) + ") (path='" + path +
      "', source_path='" + source_path + "'): ");
  report.repro_note.insert(0, context);
  const std::string message =
      pipeline_internal::error_util::decorate_error(report.error_code, report.repro_note);
  throw NeatError(message, std::move(report));
}

struct JsonValue {
  struct JsonArray;
  struct JsonObject;

  enum class Type {
    Null,
    Bool,
    Number,
    String,
    Array,
    Object,
  };

  Type type = Type::Null;
  bool b = false;
  double num = 0.0;
  std::string str; // String value or original number token for exact integer reads.
  std::unique_ptr<JsonArray> arr;
  std::unique_ptr<JsonObject> obj;

  JsonValue() = default;
  JsonValue(const JsonValue& other);
  JsonValue& operator=(const JsonValue& other);
  JsonValue(JsonValue&&) noexcept = default;
  JsonValue& operator=(JsonValue&&) noexcept = default;
  ~JsonValue() = default;
};

struct JsonValue::JsonArray : std::vector<JsonValue> {
  using std::vector<JsonValue>::vector;
};

struct JsonValue::JsonObject : std::unordered_map<std::string, JsonValue> {
  using std::unordered_map<std::string, JsonValue>::unordered_map;
};

JsonValue::JsonValue(const JsonValue& other)
    : type(other.type), b(other.b), num(other.num), str(other.str),
      arr(other.arr ? std::make_unique<JsonArray>(*other.arr) : nullptr),
      obj(other.obj ? std::make_unique<JsonObject>(*other.obj) : nullptr) {}

JsonValue& JsonValue::operator=(const JsonValue& other) {
  if (this == &other)
    return *this;
  type = other.type;
  b = other.b;
  num = other.num;
  str = other.str;
  arr = other.arr ? std::make_unique<JsonArray>(*other.arr) : nullptr;
  obj = other.obj ? std::make_unique<JsonObject>(*other.obj) : nullptr;
  return *this;
}

class JsonParser {
public:
  explicit JsonParser(const std::string& s) : s_(s) {}

  JsonValue parse() {
    skip_ws();
    JsonValue v = parse_value();
    skip_ws();
    if (pos_ != s_.size()) {
      fail_here("trailing characters after JSON value");
    }
    return v;
  }

private:
  const std::string& s_;
  size_t pos_ = 0;

  static std::string render_char(char c) {
    switch (c) {
    case '\0':
      return "<eof>";
    case '\n':
      return "\\n";
    case '\r':
      return "\\r";
    case '\t':
      return "\\t";
    default:
      return std::string(1, c);
    }
  }

  std::string near_token(size_t at) const {
    if (at >= s_.size())
      return "<eof>";
    const size_t kPreview = 24;
    const size_t end = std::min(s_.size(), at + kPreview);
    std::string token = s_.substr(at, end - at);
    for (char& c : token) {
      if (c == '\n' || c == '\r' || c == '\t')
        c = ' ';
    }
    if (end < s_.size())
      token += "...";
    return token;
  }

  [[noreturn]] void fail_at(size_t at, const std::string& detail) const {
    std::ostringstream oss;
    oss << "JSON parse error: offset=" << at << " near='" << near_token(at) << "'"
        << " detail=" << detail;
    throw std::runtime_error(oss.str());
  }

  [[noreturn]] void fail_here(const std::string& detail) const {
    fail_at(pos_, detail);
  }

  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\n' || s_[pos_] == '\r' || s_[pos_] == '\t')) {
      ++pos_;
    }
  }

  char peek() const {
    if (pos_ >= s_.size())
      return '\0';
    return s_[pos_];
  }

  char get() {
    if (pos_ >= s_.size()) {
      fail_here("unexpected end of input");
    }
    return s_[pos_++];
  }

  void expect(char c) {
    if (pos_ >= s_.size()) {
      fail_here("expected '" + render_char(c) + "' but found <eof>");
    }
    const char got = s_[pos_];
    if (got != c) {
      fail_here("expected '" + render_char(c) + "' but found '" + render_char(got) + "'");
    }
    ++pos_;
  }

  JsonValue parse_value() {
    skip_ws();
    const char c = peek();
    if (c == '"')
      return parse_string();
    if (c == '{')
      return parse_object();
    if (c == '[')
      return parse_array();
    if (c == 't' || c == 'f')
      return parse_bool();
    if (c == 'n')
      return parse_null();
    if ((c >= '0' && c <= '9') || c == '-')
      return parse_number();
    fail_here("invalid JSON value starting with '" + render_char(c) + "'");
  }

  JsonValue parse_string() {
    JsonValue v;
    v.type = JsonValue::Type::String;
    expect('"');
    std::string out;
    bool terminated = false;
    while (pos_ < s_.size()) {
      char c = get();
      if (c == '"') {
        terminated = true;
        break;
      }
      if (c == '\\') {
        char esc = get();
        switch (esc) {
        case '"':
          out.push_back('"');
          break;
        case '\\':
          out.push_back('\\');
          break;
        case '/':
          out.push_back('/');
          break;
        case 'b':
          out.push_back('\b');
          break;
        case 'f':
          out.push_back('\f');
          break;
        case 'n':
          out.push_back('\n');
          break;
        case 'r':
          out.push_back('\r');
          break;
        case 't':
          out.push_back('\t');
          break;
        default:
          fail_at(pos_ - 1, "unsupported escape sequence '\\" + render_char(esc) + "'");
        }
      } else {
        if (static_cast<unsigned char>(c) < 0x20) {
          fail_at(pos_ - 1, "control character in string");
        }
        out.push_back(c);
      }
    }
    if (!terminated) {
      fail_here("unterminated string literal");
    }
    v.str = std::move(out);
    return v;
  }

  JsonValue parse_number() {
    JsonValue v;
    v.type = JsonValue::Type::Number;
    size_t start = pos_;
    if (peek() == '-')
      ++pos_;
    bool has_int_digits = false;
    while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
      has_int_digits = true;
      ++pos_;
    }
    if (!has_int_digits) {
      fail_at(start, "invalid number: expected digits");
    }
    if (pos_ < s_.size() && s_[pos_] == '.') {
      ++pos_;
      bool has_fraction_digits = false;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        has_fraction_digits = true;
        ++pos_;
      }
      if (!has_fraction_digits) {
        fail_here("invalid number: expected digits after decimal point");
      }
    }
    if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-'))
        ++pos_;
      bool has_exponent_digits = false;
      while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
        has_exponent_digits = true;
        ++pos_;
      }
      if (!has_exponent_digits) {
        fail_here("invalid number: expected exponent digits");
      }
    }
    v.str = s_.substr(start, pos_ - start);
    const char* end = v.str.data() + v.str.size();
    const auto [ptr, ec] = std::from_chars(v.str.data(), end, v.num);
    if (ec != std::errc{} || ptr != end)
      fail_at(start, "invalid numeric token '" + v.str + "'");
    return v;
  }

  JsonValue parse_bool() {
    JsonValue v;
    v.type = JsonValue::Type::Bool;
    if (s_.compare(pos_, 4, "true") == 0) {
      v.b = true;
      pos_ += 4;
      return v;
    }
    if (s_.compare(pos_, 5, "false") == 0) {
      v.b = false;
      pos_ += 5;
      return v;
    }
    fail_here("invalid boolean token");
  }

  JsonValue parse_null() {
    if (s_.compare(pos_, 4, "null") != 0) {
      fail_here("invalid null token");
    }
    pos_ += 4;
    JsonValue v;
    v.type = JsonValue::Type::Null;
    return v;
  }

  JsonValue parse_array() {
    JsonValue v;
    v.type = JsonValue::Type::Array;
    v.arr = std::make_unique<JsonValue::JsonArray>();
    expect('[');
    skip_ws();
    if (peek() == ']') {
      get();
      return v;
    }
    while (true) {
      v.arr->push_back(parse_value());
      skip_ws();
      char c = get();
      if (c == ']')
        break;
      if (c != ',') {
        fail_at(pos_ - 1, "expected ',' or ']' after array item, got '" + render_char(c) + "'");
      }
      skip_ws();
    }
    return v;
  }

  JsonValue parse_object() {
    JsonValue v;
    v.type = JsonValue::Type::Object;
    v.obj = std::make_unique<JsonValue::JsonObject>();
    expect('{');
    skip_ws();
    if (peek() == '}') {
      get();
      return v;
    }
    while (true) {
      JsonValue key = parse_string();
      skip_ws();
      expect(':');
      JsonValue val = parse_value();
      v.obj->emplace(key.str, std::move(val));
      skip_ws();
      char c = get();
      if (c == '}')
        break;
      if (c != ',') {
        fail_at(pos_ - 1, "expected ',' or '}' after object field, got '" + render_char(c) + "'");
      }
      skip_ws();
    }
    return v;
  }
};

static std::string json_escape(const std::string& in) {
  std::ostringstream oss;
  for (char c : in) {
    switch (c) {
    case '"':
      oss << "\\\"";
      break;
    case '\\':
      oss << "\\\\";
      break;
    case '\b':
      oss << "\\b";
      break;
    case '\f':
      oss << "\\f";
      break;
    case '\n':
      oss << "\\n";
      break;
    case '\r':
      oss << "\\r";
      break;
    case '\t':
      oss << "\\t";
      break;
    default:
      oss << c;
      break;
    }
  }
  return oss.str();
}

const JsonValue* object_field(const JsonValue::JsonObject& obj, const char* key) {
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it->second;
}

std::string string_field(const JsonValue::JsonObject& obj, const char* key,
                         const std::string& fallback = {}) {
  const JsonValue* value = object_field(obj, key);
  return value && value->type == JsonValue::Type::String ? value->str : fallback;
}

int int_field(const JsonValue::JsonObject& obj, const char* key, int fallback = 0) {
  const JsonValue* value = object_field(obj, key);
  return value && value->type == JsonValue::Type::Number ? static_cast<int>(value->num) : fallback;
}

std::uint64_t uint64_field(const JsonValue::JsonObject& obj, const char* key,
                           std::uint64_t fallback) {
  const auto* field = object_field(obj, key);
  if (!field)
    return fallback;
  std::uint64_t value = 0;
  const char* end = field->str.data() + field->str.size();
  const auto [ptr, ec] = std::from_chars(field->str.data(), end, value);
  if (field->type != JsonValue::Type::Number || ec != std::errc{} || ptr != end)
    throw std::invalid_argument(std::string(key) + " requires an unsigned 64-bit integer");
  return value;
}

bool bool_field(const JsonValue::JsonObject& obj, const char* key, bool fallback = false) {
  const JsonValue* value = object_field(obj, key);
  return value && value->type == JsonValue::Type::Bool ? value->b : fallback;
}

// Graph JSON has no field for an explicit YUYV color interpretation; refuse to drop it.
void reject_unsaved_source_color(const std::shared_ptr<Node>& node, const std::string& path) {
  const auto* pre = dynamic_cast<const Preproc*>(node.get());
  if (!pre)
    return;
  const auto* policy = internal::ImageTransformAccess::policy(*pre);
  if (pre->options().input_color || (policy && !policy->colorimetry.empty()))
    throw_io_error(error_codes::kPipelineShape, "Graph::save", path,
                   "Graph JSON does not store PreprocOptions::input_color or "
                   "ColorConvertOptions::input_colorimetry.",
                   "Build this Graph in code from usb_camera_info(...) instead of saving it.");
}

void write_video_sender_raw_ingress_json(std::ostream& out, const Node* node) {
  if (!node) {
    return;
  }
  const auto config = nodes::groups::internal::video_sender_raw_ingress_config(*node);
  if (!config.has_value()) {
    return;
  }
  out << "\"video_sender_raw_ingress\":{\"width\":" << config->width
      << ",\"height\":" << config->height << ",\"fps\":" << config->fps
      << ",\"require_direct\":" << (config->require_direct ? "true" : "false") << "},";
}

std::optional<nodes::groups::internal::VideoSenderRawIngressConfig>
parse_video_sender_raw_ingress_json(const JsonValue::JsonObject& node, const std::string& path,
                                    std::size_t node_index) {
  const JsonValue* value = object_field(node, "video_sender_raw_ingress");
  if (!value) {
    return std::nullopt;
  }
  if (value->type != JsonValue::Type::Object || !value->obj) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path,
                   "video_sender_raw_ingress must be an object (node_index=" +
                       std::to_string(node_index) + ")");
  }

  nodes::groups::internal::VideoSenderRawIngressConfig config{
      .width = int_field(*value->obj, "width", -1),
      .height = int_field(*value->obj, "height", -1),
      .fps = int_field(*value->obj, "fps", -1),
      .fallback_element_names = {},
      .require_direct = bool_field(*value->obj, "require_direct", false),
  };
  const bool valid_geometry =
      (config.width == 0 && config.height == 0) || (config.width > 0 && config.height > 0);
  if (!valid_geometry || config.fps <= 0) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path,
                   "video_sender_raw_ingress requires paired zero or positive dimensions and "
                   "positive fps (node_index=" +
                       std::to_string(node_index) + ")");
  }

  // Typed rehydration must retain the names already baked into the serialized
  // fragment. Graph::load clears its name transform because generic loaded
  // Nodes do the same; regenerating nX_* here would silently lose that suffix.
  if (const JsonValue* elements = object_field(node, "elements"); elements) {
    if (elements->type != JsonValue::Type::Array || !elements->arr) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node 'elements' must be array (node_index=" + std::to_string(node_index) +
                         ")");
    }
    if (elements->arr->size() != 3U) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "video_sender_raw_ingress 'elements' must contain exactly three fallback "
                     "element names (node_index=" +
                         std::to_string(node_index) + ")");
    }
    config.fallback_element_names.reserve(3U);
    for (std::size_t element_index = 0; element_index < elements->arr->size(); ++element_index) {
      const auto& element = (*elements->arr)[element_index];
      if (element.type != JsonValue::Type::String || element.str.empty()) {
        throw_io_error(error_codes::kIoParse, "Graph::load", path,
                       "video_sender_raw_ingress 'elements' entries must be non-empty strings "
                       "(node_index=" +
                           std::to_string(node_index) +
                           ", element_index=" + std::to_string(element_index) + ")");
      }
      config.fallback_element_names.push_back(element.str);
    }
  }
  return config;
}

void warn_deprecated_use_simaai_pool_json_once() {
  static std::once_flag warned;
  std::call_once(warned, []() {
    std::fprintf(stderr, "[WARN] Graph JSON field 'use_simaai_pool' is deprecated. "
                         "Leave input allocation to Core in new graphs.\n");
  });
}

InputMemoryPolicy effective_input_memory_policy(const InputOptions& opt) {
  if (!opt.use_simaai_pool && opt.memory_policy == InputMemoryPolicy::Auto) {
    return pipeline_internal::legacy_input_memory_policy(
        pipeline_internal::InputMemoryTarget::SystemMemory);
  }
  return opt.memory_policy;
}

const char* combine_policy_name(CombinePolicy policy) {
  switch (policy) {
  case CombinePolicy::None:
    return "None";
  case CombinePolicy::ByFrame:
    return "ByFrame";
  case CombinePolicy::ByPts:
    return "ByPts";
  case CombinePolicy::RoundRobin:
    return "RoundRobin";
  }
  return "None";
}

CombinePolicy parse_combine_policy(const std::string& value) {
  if (value == "ByFrame") {
    return CombinePolicy::ByFrame;
  }
  if (value == "ByPts") {
    return CombinePolicy::ByPts;
  }
  if (value == "RoundRobin") {
    return CombinePolicy::RoundRobin;
  }
  return CombinePolicy::None;
}

void write_int_vector_json(std::ostream& oss, const std::vector<int>& values) {
  oss << "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i) {
      oss << ",";
    }
    oss << values[i];
  }
  oss << "]";
}

void write_preprocess_meta_json(std::ostream& oss, const PreprocessMetaTemplate& meta) {
  oss << "{\"enabled\":" << (meta.enabled ? "true" : "false")
      << ",\"target_width\":" << meta.target_width << ",\"target_height\":" << meta.target_height
      << ",\"scaled_width\":" << meta.scaled_width << ",\"scaled_height\":" << meta.scaled_height
      << ",\"resize_mode\":\"" << json_escape(meta.resize_mode)
      << "\",\"pad_value\":" << meta.pad_value << ",\"color_in\":\"" << json_escape(meta.color_in)
      << "\",\"color_out\":\"" << json_escape(meta.color_out) << "\",\"axis_perm\":";
  write_int_vector_json(oss, meta.axis_perm);
  oss << ",\"normalize\":" << (meta.normalize ? "true" : "false")
      << ",\"quantize\":" << (meta.quantize ? "true" : "false")
      << ",\"tessellate\":" << (meta.tessellate ? "true" : "false")
      << ",\"roi_list_enabled\":" << (meta.roi_list_enabled ? "true" : "false")
      << ",\"roi_input_batch_size\":" << meta.roi_input_batch_size
      << ",\"roi_source_width\":" << meta.roi_source_width
      << ",\"roi_source_height\":" << meta.roi_source_height
      << ",\"roi_source_stride_bytes\":" << meta.roi_source_stride_bytes
      << ",\"roi_pad_value\":" << meta.roi_pad_value << ",\"rois\":[";
  for (std::size_t i = 0; i < meta.rois.size(); ++i) {
    const auto& roi = meta.rois[i];
    if (i)
      oss << ",";
    oss << "{\"batch_index\":" << roi.batch_index << ",\"x\":" << roi.x << ",\"y\":" << roi.y
        << ",\"width\":" << roi.width << ",\"height\":" << roi.height << "}";
  }
  oss << "]}";
}

template <typename Int = int>
Int checked_json_integer(const JsonValue& v, const std::string& field) {
  Int result = 0;
  const char* end = v.str.data() + v.str.size();
  const auto [ptr, ec] = std::from_chars(v.str.data(), end, result);
  if (v.type != JsonValue::Type::Number || ec != std::errc{} || ptr != end)
    throw std::invalid_argument(field + " requires an integer in range");
  return result;
}

template <typename T> T checked_scalar(const JsonValue& v, const std::string& field) {
  if constexpr (std::is_same_v<T, std::string>) {
    if (v.type != JsonValue::Type::String)
      throw std::invalid_argument(field + " requires a string");
    return v.str;
  } else if constexpr (std::is_same_v<T, bool>) {
    if (v.type != JsonValue::Type::Bool)
      throw std::invalid_argument(field + " requires a boolean");
    return v.b;
  } else if constexpr (std::is_integral_v<T>) {
    return checked_json_integer<T>(v, field);
  } else {
    static_assert(std::is_floating_point_v<T>);
    if (v.type != JsonValue::Type::Number || !std::isfinite(v.num) ||
        std::abs(v.num) > std::numeric_limits<T>::max())
      throw std::invalid_argument(field + " requires a finite number in range");
    const T result = static_cast<T>(v.num);
    if (result == 0 && v.num != 0)
      throw std::invalid_argument(field + " is too small to represent");
    return result;
  }
}

template <typename T>
T scalar_field(const JsonValue::JsonObject& obj, const char* key, T fallback) {
  if (const auto* value = object_field(obj, key))
    return checked_scalar<T>(*value, key);
  return fallback;
}

template <typename T>
std::optional<T> optional_field(const JsonValue::JsonObject& obj, const char* key,
                                bool nullable = false) {
  const auto* value = object_field(obj, key);
  if (!value || (nullable && value->type == JsonValue::Type::Null))
    return std::nullopt;
  return checked_scalar<T>(*value, key);
}

int size_field(const JsonValue::JsonObject& obj, const char* key, int fallback) {
  const int size = scalar_field(obj, key, fallback);
  if (size < 0)
    throw std::invalid_argument(std::string(key) + " cannot be negative");
  return size;
}

template <typename Enum>
Enum enum_field(const JsonValue::JsonObject& obj, const char* key, Enum fallback, Enum last,
                Enum first = static_cast<Enum>(0)) {
  const int value = scalar_field(obj, key, static_cast<int>(fallback));
  if (value < static_cast<int>(first) || value > static_cast<int>(last))
    throw std::invalid_argument(std::string(key) + " has unknown enum value " +
                                std::to_string(value));
  return static_cast<Enum>(value);
}

const JsonValue::JsonObject& checked_object(const JsonValue& v, const char* field) {
  if (!v.obj)
    throw std::invalid_argument(std::string(field) + " requires an object");
  return *v.obj;
}

const JsonValue::JsonObject* optional_object(const JsonValue::JsonObject& obj, const char* key) {
  const auto* value = object_field(obj, key);
  return value ? &checked_object(*value, key) : nullptr;
}

const JsonValue::JsonArray* optional_array(const JsonValue::JsonObject& obj, const char* key) {
  const auto* value = object_field(obj, key);
  if (!value)
    return nullptr;
  if (!value->arr)
    throw std::invalid_argument(std::string(key) + " requires an array");
  return value->arr.get();
}

std::vector<int> int_array_field(const JsonValue::JsonObject& obj, const char* key) {
  std::vector<int> out;
  if (const auto* array = optional_array(obj, key)) {
    out.reserve(array->size());
    for (const auto& item : *array) {
      const auto value = checked_json_integer(item, key);
      if (value < 0)
        throw std::invalid_argument(std::string(key) + " requires non-negative integers");
      out.push_back(value);
    }
  }
  return out;
}

std::array<float, 3> float3_field(const JsonValue::JsonObject& obj, const char* key,
                                  std::array<float, 3> fallback) {
  if (const auto* array = optional_array(obj, key)) {
    if (array->size() != fallback.size())
      throw std::invalid_argument(std::string(key) + " requires three values");
    for (std::size_t i = 0; i < fallback.size(); ++i)
      fallback[i] = checked_scalar<float>((*array)[i], key);
  }
  return fallback;
}

PreprocessMetaTemplate parse_preprocess_meta(const JsonValue::JsonObject& obj) {
  PreprocessMetaTemplate meta;
  const auto number = [&](const char* key) {
    const auto* v = object_field(obj, key);
    return v ? checked_json_integer(*v, std::string("preprocess_meta.") + key) : 0;
  };
  for (const char* key : {"enabled", "normalize", "quantize", "tessellate", "roi_list_enabled"}) {
    if (const auto* v = object_field(obj, key); v && v->type != JsonValue::Type::Bool)
      throw std::invalid_argument(std::string("preprocess_meta.") + key + " requires a boolean");
  }
  for (const char* key : {"resize_mode", "color_in", "color_out"}) {
    if (const auto* v = object_field(obj, key); v && v->type != JsonValue::Type::String)
      throw std::invalid_argument(std::string("preprocess_meta.") + key + " requires a string");
  }
  meta.enabled = bool_field(obj, "enabled");
  meta.target_width = number("target_width");
  meta.target_height = number("target_height");
  meta.scaled_width = number("scaled_width");
  meta.scaled_height = number("scaled_height");
  meta.resize_mode = string_field(obj, "resize_mode", meta.resize_mode);
  meta.pad_value = number("pad_value");
  meta.color_in = string_field(obj, "color_in");
  meta.color_out = string_field(obj, "color_out");
  if (const auto* axes = object_field(obj, "axis_perm")) {
    if (!axes->arr)
      throw std::invalid_argument("preprocess_meta.axis_perm requires an array");
    for (const auto& axis : *axes->arr)
      meta.axis_perm.push_back(checked_json_integer(axis, "preprocess_meta.axis_perm"));
  }
  meta.normalize = bool_field(obj, "normalize");
  meta.quantize = bool_field(obj, "quantize");
  meta.tessellate = bool_field(obj, "tessellate");
  meta.roi_list_enabled = bool_field(obj, "roi_list_enabled");
  meta.roi_input_batch_size = number("roi_input_batch_size");
  meta.roi_source_width = number("roi_source_width");
  meta.roi_source_height = number("roi_source_height");
  meta.roi_source_stride_bytes = number("roi_source_stride_bytes");
  meta.roi_pad_value = number("roi_pad_value");
  if (const auto* rois = object_field(obj, "rois")) {
    if (!rois->arr)
      throw std::invalid_argument("preprocess_meta.rois requires an array");
    for (const auto& roi : *rois->arr) {
      if (!roi.obj)
        throw std::invalid_argument("preprocess_meta.rois requires ROI objects");
      const auto roi_number = [&](const char* key, bool positive = false) {
        const std::string field =
            "preprocess_meta.rois[" + std::to_string(meta.rois.size()) + "]." + key;
        const auto* v = object_field(*roi.obj, key);
        const int value = v ? checked_json_integer(*v, field) : 0;
        if (positive && value <= 0)
          throw std::invalid_argument(field + " must be positive");
        return value;
      };
      meta.rois.push_back({.batch_index = roi_number("batch_index"),
                           .x = roi_number("x"),
                           .y = roi_number("y"),
                           .width = roi_number("width", meta.enabled),
                           .height = roi_number("height", meta.enabled)});
    }
  }
  return meta;
}

void write_input_options_json(std::ostream& oss, const InputOptions& opt,
                              pipeline_internal::InputMemoryTarget allocation) {
  const auto requested = effective_input_memory_policy(opt);
  const auto saved_policy = requested == InputMemoryPolicy::Auto
                                ? pipeline_internal::legacy_input_memory_policy(allocation)
                                : requested;
  oss << "{\"payload_type\":" << static_cast<int>(opt.payload_type) << "," << "\"format\":\""
      << json_escape(opt.format.str()) << "\"," << "\"width\":" << opt.width << ","
      << "\"height\":" << opt.height << "," << "\"depth\":" << opt.depth << ","
      << "\"max_width\":" << opt.max_width << "," << "\"max_height\":" << opt.max_height << ","
      << "\"max_depth\":" << opt.max_depth << "," << "\"fps_n\":" << opt.fps_n << ","
      << "\"fps_d\":" << opt.fps_d << "," << "\"caps_override\":\""
      << json_escape(opt.caps_override) << "\","
      << "\"is_live\":" << (opt.is_live ? "true" : "false") << ","
      << "\"do_timestamp\":" << (opt.do_timestamp ? "true" : "false") << ","
      << "\"block\":" << (opt.block ? "true" : "false") << ","
      << "\"stream_type\":" << opt.stream_type << "," << "\"max_bytes\":" << opt.max_bytes << ","
      << "\"memory_policy\":" << static_cast<int>(saved_policy) << ","
      << "\"pool_min_buffers\":" << opt.pool_min_buffers << ","
      << "\"pool_max_buffers\":" << opt.pool_max_buffers << "," << "\"buffer_name\":\""
      << json_escape(opt.buffer_name) << '"';
  if (opt.preprocess_meta) {
    oss << ",\"preprocess_meta\":";
    write_preprocess_meta_json(oss, *opt.preprocess_meta);
  }
  oss << "}";
}

InputOptions parse_input_options(const JsonValue::JsonObject& obj) {
  InputOptions opt;
  const int payload_type = int_field(obj, "payload_type", int_field(obj, "input_type", -1));
  if (payload_type >= 0) {
    opt.payload_type = static_cast<PayloadType>(payload_type);
  } else {
    opt.payload_type = input_type_from_media_type(string_field(obj, "media_type", ""));
  }
  opt.format = string_field(obj, "format", opt.format.str());
  if (const auto* v = object_field(obj, "width"))
    opt.width = checked_json_integer(*v, "input_options.width");
  if (const auto* v = object_field(obj, "height"))
    opt.height = checked_json_integer(*v, "input_options.height");
  if (const auto* v = object_field(obj, "depth"))
    opt.depth = checked_json_integer(*v, "input_options.depth");
  if (const auto* v = object_field(obj, "max_width"))
    opt.max_width = checked_json_integer(*v, "input_options.max_width");
  if (const auto* v = object_field(obj, "max_height"))
    opt.max_height = checked_json_integer(*v, "input_options.max_height");
  if (const auto* v = object_field(obj, "max_depth"))
    opt.max_depth = checked_json_integer(*v, "input_options.max_depth");
  if (const auto* v = object_field(obj, "fps_n"))
    opt.fps_n = checked_json_integer(*v, "input_options.fps_n");
  if (const auto* v = object_field(obj, "fps_d"))
    opt.fps_d = checked_json_integer(*v, "input_options.fps_d");
  opt.caps_override = string_field(obj, "caps_override", opt.caps_override);
  opt.is_live = bool_field(obj, "is_live", opt.is_live);
  opt.do_timestamp = bool_field(obj, "do_timestamp", opt.do_timestamp);
  opt.block = bool_field(obj, "block", opt.block);
  opt.stream_type = int_field(obj, "stream_type", opt.stream_type);
  opt.max_bytes = uint64_field(obj, "max_bytes", opt.max_bytes);
  if (const auto* meta = object_field(obj, "preprocess_meta");
      meta && meta->type != JsonValue::Type::Null) {
    if (!meta->obj)
      throw std::invalid_argument("preprocess_meta requires an object");
    opt.preprocess_meta = parse_preprocess_meta(*meta->obj);
  }
  const JsonValue* memory_policy_value = object_field(obj, "memory_policy");
  if (const JsonValue* deprecated_pool = object_field(obj, "use_simaai_pool")) {
    warn_deprecated_use_simaai_pool_json_once();
    if (deprecated_pool->type == JsonValue::Type::Bool) {
      opt.use_simaai_pool = deprecated_pool->b;
      if (!opt.use_simaai_pool && !memory_policy_value) {
        opt.memory_policy = pipeline_internal::legacy_input_memory_policy(
            pipeline_internal::InputMemoryTarget::SystemMemory);
      }
    }
  }
  if (memory_policy_value && memory_policy_value->type == JsonValue::Type::Number) {
    opt.memory_policy = static_cast<InputMemoryPolicy>(static_cast<int>(memory_policy_value->num));
  }
  opt.pool_min_buffers = int_field(obj, "pool_min_buffers", opt.pool_min_buffers);
  opt.pool_max_buffers = int_field(obj, "pool_max_buffers", opt.pool_max_buffers);
  opt.buffer_name = string_field(obj, "buffer_name", opt.buffer_name);
  return opt;
}

void write_output_options_json(std::ostream& oss, const OutputOptions& opt) {
  oss << "{\"max_buffers\":" << opt.max_buffers << ","
      << "\"drop\":" << (opt.drop ? "true" : "false") << ","
      << "\"sync\":" << (opt.sync ? "true" : "false") << "," << "\"combine_policy\":\""
      << combine_policy_name(opt.combine_policy)
      << "\",\"placement\":" << static_cast<int>(opt.placement) << "}";
}

OutputOptions parse_output_options(const JsonValue::JsonObject& obj, bool strict = false) {
  OutputOptions opt;
  opt.max_buffers = strict ? size_field(obj, "max_buffers", opt.max_buffers)
                           : int_field(obj, "max_buffers", opt.max_buffers);
  opt.drop = strict ? scalar_field(obj, "drop", opt.drop) : bool_field(obj, "drop", opt.drop);
  opt.sync = strict ? scalar_field(obj, "sync", opt.sync) : bool_field(obj, "sync", opt.sync);
  if (const auto* placement = object_field(obj, "placement")) {
    if (placement->type != JsonValue::Type::Number ||
        (placement->num != static_cast<int>(OutputPlacement::Auto) &&
         placement->num != static_cast<int>(OutputPlacement::DSP))) {
      if (strict)
        throw std::invalid_argument("unknown Output placement");
      throw_io_error(error_codes::kIoParse, "Graph::load", "", "unknown Output placement");
    }
    if (strict)
      (void)checked_json_integer(*placement, "Output placement");
    opt.placement = static_cast<OutputPlacement>(static_cast<int>(placement->num));
  }
  const std::string fallback = combine_policy_name(opt.combine_policy);
  const std::string policy = strict ? scalar_field(obj, "combine_policy", fallback)
                                    : string_field(obj, "combine_policy", fallback);
  opt.combine_policy = parse_combine_policy(policy);
  if (strict && policy != combine_policy_name(opt.combine_policy))
    throw std::invalid_argument("unknown combine_policy '" + policy + "'");
  return opt;
}

template <typename EnumT> int enum_int(EnumT value) {
  return static_cast<int>(value);
}

template <typename Real> void write_model_number(std::ostream& oss, Real value) {
  // Provenance can be captured before save; validation at save names the offending option.
  if (!std::isfinite(value))
    oss << "\"non-finite\"";
  else
    oss << value;
}

void write_float3_json(std::ostream& oss, const std::array<float, 3>& values) {
  oss << '[';
  write_model_number(oss, values[0]);
  oss << ',';
  write_model_number(oss, values[1]);
  oss << ',';
  write_model_number(oss, values[2]);
  oss << ']';
}

void write_resize_json(std::ostream& oss, const ResizeSpec& spec) {
  oss << "{\"enable\":" << enum_int(spec.enable) << "," << "\"width\":" << spec.width << ","
      << "\"height\":" << spec.height << "," << "\"mode\":" << enum_int(spec.mode) << ","
      << "\"pad_value\":" << spec.pad_value << "," << "\"scaling_type\":\""
      << json_escape(spec.scaling_type) << "\"";
  if (spec.placement != LetterboxPlacement::Center)
    oss << ",\"placement\":" << enum_int(spec.placement);
  if (spec.interpolation)
    oss << ",\"interpolation\":" << enum_int(*spec.interpolation);
  if (spec.shorter_side)
    oss << ",\"shorter_side\":" << *spec.shorter_side;
  oss << "}";
}

ResizeSpec parse_resize_json(const JsonValue::JsonObject& obj) {
  ResizeSpec spec;
  spec.enable = enum_field(obj, "enable", spec.enable, AutoFlag::Off);
  spec.width = size_field(obj, "width", spec.width);
  spec.height = size_field(obj, "height", spec.height);
  spec.mode = enum_field(obj, "mode", spec.mode, ResizeMode::Crop);
  spec.pad_value = scalar_field(obj, "pad_value", spec.pad_value);
  spec.scaling_type = scalar_field(obj, "scaling_type", spec.scaling_type);
  spec.placement = enum_field(obj, "placement", spec.placement, LetterboxPlacement::TopLeft);
  if (const auto* value = object_field(obj, "interpolation");
      value && value->type != JsonValue::Type::Null) {
    spec.interpolation = enum_field(obj, "interpolation", ResizeInterpolation::Nearest,
                                    ResizeInterpolation::BilinearAntialiased);
    try {
      (void)internal::resolve_resize_scaling_type(spec);
    } catch (const NeatError& e) {
      // The file boundary supplies the save/load error code, not the planner.
      throw std::invalid_argument(e.report().repro_note);
    }
  }
  if (const auto* value = object_field(obj, "shorter_side");
      value && value->type != JsonValue::Type::Null) {
    spec.shorter_side = size_field(obj, "shorter_side", 0);
    if (*spec.shorter_side <= 0 || *spec.shorter_side > 4096 || spec.mode != ResizeMode::Crop)
      throw std::invalid_argument(
          "preprocess.resize.shorter_side requires Crop and a size in 1..4096");
  }
  return spec;
}

void write_color_convert_json(std::ostream& oss, const ColorConvertSpec& spec) {
  oss << "{\"enable\":" << enum_int(spec.enable) << ","
      << "\"input_format\":" << enum_int(spec.input_format) << ","
      << "\"output_format\":" << enum_int(spec.output_format) << "}";
}

ColorConvertSpec parse_color_convert_json(const JsonValue::JsonObject& obj) {
  ColorConvertSpec spec;
  spec.enable = enum_field(obj, "enable", spec.enable, AutoFlag::Off);
  spec.input_format =
      enum_field(obj, "input_format", spec.input_format, PreprocessColorFormat::YUYV);
  spec.output_format =
      enum_field(obj, "output_format", spec.output_format, PreprocessColorFormat::YUYV);
  return spec;
}

void write_layout_convert_json(std::ostream& oss, const LayoutConvertSpec& spec) {
  oss << "{\"enable\":" << enum_int(spec.enable) << ",\"perm\":";
  write_int_vector_json(oss, spec.perm);
  oss << "}";
}

LayoutConvertSpec parse_layout_convert_json(const JsonValue::JsonObject& obj) {
  LayoutConvertSpec spec;
  spec.enable = enum_field(obj, "enable", spec.enable, AutoFlag::Off);
  spec.perm = int_array_field(obj, "perm");
  return spec;
}

void write_normalize_json(std::ostream& oss, const NormalizeSpec& spec) {
  oss << "{\"enable\":" << enum_int(spec.enable) << ",\"mean\":";
  write_float3_json(oss, spec.mean);
  oss << ",\"stddev\":";
  write_float3_json(oss, spec.stddev);
  oss << ",\"has_explicit_stats\":" << (spec.has_explicit_stats ? "true" : "false") << "}";
}

NormalizeSpec parse_normalize_json(const JsonValue::JsonObject& obj) {
  NormalizeSpec spec;
  spec.enable = enum_field(obj, "enable", spec.enable, AutoFlag::Off);
  spec.mean = float3_field(obj, "mean", spec.mean);
  spec.stddev = float3_field(obj, "stddev", spec.stddev);
  spec.has_explicit_stats = scalar_field(obj, "has_explicit_stats", spec.has_explicit_stats);
  return spec;
}

void write_quantize_json(std::ostream& oss, const QuantizeSpec& spec) {
  oss << "{\"enable\":" << enum_int(spec.enable) << "," << "\"zero_point\":" << spec.zero_point
      << ",\"scale\":";
  write_model_number(oss, spec.scale);
  oss << ",\"output_dtype\":\"" << json_escape(spec.output_dtype) << "\"}";
}

QuantizeSpec parse_quantize_json(const JsonValue::JsonObject& obj) {
  QuantizeSpec spec;
  spec.enable = enum_field(obj, "enable", spec.enable, AutoFlag::Off);
  spec.zero_point = scalar_field(obj, "zero_point", spec.zero_point);
  spec.scale = scalar_field(obj, "scale", spec.scale);
  spec.output_dtype = scalar_field(obj, "output_dtype", spec.output_dtype);
  return spec;
}

void write_tessellate_json(std::ostream& oss, const TessellateSpec& spec) {
  oss << "{\"enable\":" << enum_int(spec.enable) << ",\"slice_shape\":";
  write_int_vector_json(oss, spec.slice_shape);
  oss << "}";
}

TessellateSpec parse_tessellate_json(const JsonValue::JsonObject& obj) {
  TessellateSpec spec;
  spec.enable = enum_field(obj, "enable", spec.enable, AutoFlag::Off);
  spec.slice_shape = int_array_field(obj, "slice_shape");
  return spec;
}

void write_transform_json(std::ostream& oss, const Transform& transform) {
  oss << "{\"type\":" << enum_int(transform.type) << ",\"resize\":";
  write_resize_json(oss, transform.resize);
  oss << ",\"color_convert\":";
  write_color_convert_json(oss, transform.color_convert);
  oss << ",\"layout_convert\":";
  write_layout_convert_json(oss, transform.layout_convert);
  oss << ",\"normalize\":";
  write_normalize_json(oss, transform.normalize);
  oss << ",\"quantize\":";
  write_quantize_json(oss, transform.quantize);
  oss << ",\"tessellate\":";
  write_tessellate_json(oss, transform.tessellate);
  oss << "}";
}

Transform parse_transform_json(const JsonValue::JsonObject& obj) {
  Transform transform;
  transform.type = enum_field(obj, "type", transform.type, TransformType::Tessellate);
  if (const auto* v = optional_object(obj, "resize")) {
    transform.resize = parse_resize_json(*v);
  }
  if (const auto* v = optional_object(obj, "color_convert")) {
    transform.color_convert = parse_color_convert_json(*v);
  }
  if (const auto* v = optional_object(obj, "layout_convert")) {
    transform.layout_convert = parse_layout_convert_json(*v);
  }
  if (const auto* v = optional_object(obj, "normalize")) {
    transform.normalize = parse_normalize_json(*v);
  }
  if (const auto* v = optional_object(obj, "quantize")) {
    transform.quantize = parse_quantize_json(*v);
  }
  if (const auto* v = optional_object(obj, "tessellate")) {
    transform.tessellate = parse_tessellate_json(*v);
  }
  return transform;
}

void write_preprocess_options_json(std::ostream& oss, const PreprocessOptions& opt) {
  oss << "{\"kind\":" << enum_int(opt.kind) << "," << "\"enable\":" << enum_int(opt.enable) << ","
      << "\"input_max_width\":" << opt.input_max_width << ","
      << "\"input_max_height\":" << opt.input_max_height << ","
      << "\"input_max_depth\":" << opt.input_max_depth << ",\"resize\":";
  write_resize_json(oss, opt.resize);
  oss << ",\"color_convert\":";
  write_color_convert_json(oss, opt.color_convert);
  oss << ",\"layout_convert\":";
  write_layout_convert_json(oss, opt.layout_convert);
  oss << ",\"normalize\":";
  write_normalize_json(oss, opt.normalize);
  oss << ",\"quantize\":";
  write_quantize_json(oss, opt.quantize);
  oss << ",\"tessellate\":";
  write_tessellate_json(oss, opt.tessellate);
  oss << ",\"transforms\":[";
  for (std::size_t i = 0; i < opt.transforms.size(); ++i) {
    if (i) {
      oss << ",";
    }
    write_transform_json(oss, opt.transforms[i]);
  }
  oss << "],\"preset\":" << enum_int(opt.preset);
  if (opt.rescale_factor) {
    oss << ",\"rescale_factor\":";
    write_model_number(oss, *opt.rescale_factor);
  }
  if (opt.quantization_step) {
    oss << ",\"quantization_step\":";
    write_model_number(oss, *opt.quantization_step);
  }
  if (opt.color_conversion_placement != PreprocColorConversionPlacement::AfterResize)
    oss << ",\"color_conversion_placement\":" << enum_int(opt.color_conversion_placement);
  if (opt.floating_conversion != PreprocFloatingConversion::Legacy)
    oss << ",\"floating_conversion\":" << enum_int(opt.floating_conversion);
  oss << "}";
}

PreprocessOptions parse_preprocess_options_json(const JsonValue::JsonObject& obj) {
  PreprocessOptions opt;
  opt.kind = enum_field(obj, "kind", opt.kind, InputKind::Tensor);
  opt.enable = enum_field(obj, "enable", opt.enable, AutoFlag::Off);
  opt.input_max_width = size_field(obj, "input_max_width", opt.input_max_width);
  opt.input_max_height = size_field(obj, "input_max_height", opt.input_max_height);
  opt.input_max_depth = size_field(obj, "input_max_depth", opt.input_max_depth);
  if (const auto* v = optional_object(obj, "resize")) {
    opt.resize = parse_resize_json(*v);
  }
  if (const auto* v = optional_object(obj, "color_convert")) {
    opt.color_convert = parse_color_convert_json(*v);
  }
  if (const auto* v = optional_object(obj, "layout_convert")) {
    opt.layout_convert = parse_layout_convert_json(*v);
  }
  if (const auto* v = optional_object(obj, "normalize")) {
    opt.normalize = parse_normalize_json(*v);
  }
  if (const auto* v = optional_object(obj, "quantize")) {
    opt.quantize = parse_quantize_json(*v);
  }
  if (const auto* v = optional_object(obj, "tessellate")) {
    opt.tessellate = parse_tessellate_json(*v);
  }
  if (const auto* transforms = optional_array(obj, "transforms")) {
    for (const auto& item : *transforms)
      opt.transforms.push_back(parse_transform_json(checked_object(item, "transforms entry")));
  }
  opt.preset = enum_field(obj, "preset", opt.preset, NormalizePreset::COCO_YOLO);
  opt.rescale_factor = optional_field<float>(obj, "rescale_factor", true);
  opt.quantization_step = optional_field<float>(obj, "quantization_step", true);
  opt.color_conversion_placement =
      enum_field(obj, "color_conversion_placement", opt.color_conversion_placement,
                 PreprocColorConversionPlacement::BeforeResize);
  opt.floating_conversion = enum_field(obj, "floating_conversion", opt.floating_conversion,
                                       PreprocFloatingConversion::NearestEven);
  return opt;
}

void write_processcvu_options_json(std::ostream& oss, const ProcessCvuOptions& opt) {
  oss << "{\"pre_run_target\":\"" << json_escape(opt.pre_run_target) << "\","
      << "\"post_run_target\":\"" << json_escape(opt.post_run_target) << "\","
      << "\"async\":" << (opt.async ? "true" : "false") << "}";
}

ProcessCvuOptions parse_processcvu_options_json(const JsonValue::JsonObject& obj) {
  ProcessCvuOptions opt;
  opt.pre_run_target = scalar_field(obj, "pre_run_target", opt.pre_run_target);
  opt.post_run_target = scalar_field(obj, "post_run_target", opt.post_run_target);
  opt.async = scalar_field(obj, "async", opt.async);
  return opt;
}

void write_processmla_options_json(std::ostream& oss, const ProcessMlaOptions& opt) {
  oss << "{\"async\":" << (opt.async ? "true" : "false") << ","
      << "\"output_pool_buffers\":" << opt.output_pool_buffers << ","
      << "\"defer_output_invalidate\":" << (opt.defer_output_invalidate ? "true" : "false") << "}";
}

ProcessMlaOptions parse_processmla_options_json(const JsonValue::JsonObject& obj) {
  ProcessMlaOptions opt;
  opt.async = scalar_field(obj, "async", opt.async);
  opt.output_pool_buffers = size_field(obj, "output_pool_buffers", opt.output_pool_buffers);
  opt.defer_output_invalidate =
      scalar_field(obj, "defer_output_invalidate", opt.defer_output_invalidate);
  return opt;
}

void write_prepared_runner_options_json(std::ostream& oss, const PreparedRunnerOptions& opt) {
  oss << "{\"mode\":\"" << json_escape(opt.mode) << "\"," << "\"ring_depth\":" << opt.ring_depth
      << "," << "\"profile\":" << (opt.profile ? "true" : "false") << "," << "\"dequant_flags\":\""
      << json_escape(opt.dequant_flags) << "\"}";
}

PreparedRunnerOptions parse_prepared_runner_options_json(const JsonValue::JsonObject& obj) {
  PreparedRunnerOptions opt;
  opt.mode = scalar_field(obj, "mode", opt.mode);
  opt.ring_depth = size_field(obj, "ring_depth", opt.ring_depth);
  opt.profile = scalar_field(obj, "profile", opt.profile);
  opt.dequant_flags = scalar_field(obj, "dequant_flags", opt.dequant_flags);
  return opt;
}

constexpr const char* kA65WorkersField = "kernel_runner_a65_workers";

int checked_a65_workers(int workers) {
  if (workers < 1 || workers > 64)
    throw std::invalid_argument(std::string(kA65WorkersField) + " must be between 1 and 64, got " +
                                std::to_string(workers));
  return workers;
}

void write_execution_json(std::ostream& oss, const AdvancedExecutionOptions& opt,
                          const std::string& coarse_target = "AUTO",
                          std::optional<int> a65_workers = std::nullopt) {
  const char* separator = "";
  const auto key = [&](const char* name) {
    oss << separator << '"' << name << "\":";
    separator = ",";
  };
  oss << '{';
  if (coarse_target != "AUTO") {
    key("processcvu_requested_run_target");
    oss << '"' << json_escape(coarse_target) << '"';
  }
  if (opt.preprocess_target) {
    key("preprocess_target");
    oss << '"' << json_escape(*opt.preprocess_target) << '"';
  }
  if (opt.postprocess_target) {
    key("postprocess_target");
    oss << '"' << json_escape(*opt.postprocess_target) << '"';
  }
  if (opt.preprocess_async) {
    key("preprocess_async");
    oss << (*opt.preprocess_async ? "true" : "false");
  }
  if (opt.inference_async) {
    key("inference_async");
    oss << (*opt.inference_async ? "true" : "false");
  }
  if (opt.inference_output_buffers) {
    key("inference_output_buffers");
    oss << *opt.inference_output_buffers;
  }
  if (opt.defer_output_cache_sync) {
    key("defer_output_cache_sync");
    oss << (*opt.defer_output_cache_sync ? "true" : "false");
  }
  if (opt.prepared_runner) {
    key("prepared_runner");
    write_prepared_runner_options_json(oss, *opt.prepared_runner);
  }
  if (opt.internal_queue_depth) {
    key("internal_queue_depth");
    oss << *opt.internal_queue_depth;
  }
  if (a65_workers) {
    key(kA65WorkersField);
    oss << *a65_workers;
  }
  oss << '}';
}

bool has_execution_options(const AdvancedExecutionOptions& opt) {
  return opt.preprocess_target || opt.postprocess_target || opt.preprocess_async ||
         opt.inference_async || opt.inference_output_buffers || opt.defer_output_cache_sync ||
         opt.prepared_runner || opt.internal_queue_depth;
}

AdvancedExecutionOptions parse_execution_json(const JsonValue::JsonObject& obj) {
  AdvancedExecutionOptions opt;
  opt.preprocess_target = optional_field<std::string>(obj, "preprocess_target");
  opt.postprocess_target = optional_field<std::string>(obj, "postprocess_target");
  opt.preprocess_async = optional_field<bool>(obj, "preprocess_async");
  opt.inference_async = optional_field<bool>(obj, "inference_async");
  if (object_field(obj, "inference_output_buffers"))
    opt.inference_output_buffers = size_field(obj, "inference_output_buffers", 0);
  opt.defer_output_cache_sync = optional_field<bool>(obj, "defer_output_cache_sync");
  if (const auto* runner = optional_object(obj, "prepared_runner"))
    opt.prepared_runner = parse_prepared_runner_options_json(*runner);
  if (object_field(obj, "internal_queue_depth"))
    opt.internal_queue_depth = size_field(obj, "internal_queue_depth", 0);
  return opt;
}

// A wrapper's settings are independent of any fragment it imports.
std::string graph_execution_json(const GraphOptions& opt) {
  AdvancedExecutionOptions execution = opt.advanced_execution;
  const GraphOptions defaults;
  const int workers = checked_a65_workers(opt.kernel_runner_a65_workers);
  const bool has_worker_override = workers != defaults.kernel_runner_a65_workers;
  if (opt.processcvu.pre_run_target != defaults.processcvu.pre_run_target)
    execution.preprocess_target = opt.processcvu.pre_run_target;
  if (opt.processcvu.post_run_target != defaults.processcvu.post_run_target)
    execution.postprocess_target = opt.processcvu.post_run_target;
  if (opt.processcvu.async != defaults.processcvu.async)
    execution.preprocess_async = opt.processcvu.async;
  if (opt.processmla.async != defaults.processmla.async)
    execution.inference_async = opt.processmla.async;
  if (opt.processmla.output_pool_buffers != defaults.processmla.output_pool_buffers)
    execution.inference_output_buffers = opt.processmla.output_pool_buffers;
  if (opt.processmla.defer_output_invalidate != defaults.processmla.defer_output_invalidate)
    execution.defer_output_cache_sync = opt.processmla.defer_output_invalidate;
  if (!opt.prepared_runner.mode.empty() || opt.prepared_runner.ring_depth ||
      opt.prepared_runner.profile || !opt.prepared_runner.dequant_flags.empty())
    execution.prepared_runner = opt.prepared_runner;
  if (opt.async_queue_depth != defaults.async_queue_depth)
    execution.internal_queue_depth = opt.async_queue_depth;
  if (!has_worker_override && !has_execution_options(execution) &&
      opt.processcvu_requested_run_target == defaults.processcvu_requested_run_target)
    return {};
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  write_execution_json(oss, execution, opt.processcvu_requested_run_target,
                       has_worker_override ? std::optional{workers} : std::nullopt);
  (void)parse_execution_json(*JsonParser(oss.str()).parse().obj);
  return oss.str();
}

void write_model_route_options_json(std::ostream& oss,
                                    const runtime::ModelRouteOptionsProvenance& opt) {
  oss << "{\"upstream_name\":\"" << json_escape(opt.upstream_name) << "\"," << "\"name_suffix\":\""
      << json_escape(opt.name_suffix) << "\"," << "\"buffer_name\":\""
      << json_escape(opt.buffer_name) << "\"," << "\"processcvu_requested_run_target\":\""
      << json_escape(opt.processcvu_requested_run_target) << "\"," << "\"processcvu\":";
  write_processcvu_options_json(oss, opt.processcvu);
  oss << ",\"processmla\":";
  write_processmla_options_json(oss, opt.processmla);
  oss << ",\"prepared_runner\":";
  write_prepared_runner_options_json(oss, opt.prepared_runner);
  oss << ",\"async_queue_depth\":" << opt.async_queue_depth
      << ",\"expose_all_outputs\":" << (opt.expose_all_outputs ? "true" : "false")
      << ",\"output\":";
  write_output_options_json(oss, opt.output);
  if (has_execution_options(opt.advanced_execution)) {
    oss << ",\"advanced_execution\":";
    write_execution_json(oss, opt.advanced_execution);
  }
  oss << "}";
}

std::string model_route_options_json_string(const runtime::ModelRouteOptionsProvenance& opt) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  write_model_route_options_json(oss, opt);
  return oss.str();
}

Model::RouteOptions parse_model_route_options_json(const JsonValue::JsonObject& obj) {
  Model::RouteOptions opt;
  opt.upstream_name = scalar_field(obj, "upstream_name", opt.upstream_name);
  opt.name_suffix = scalar_field(obj, "name_suffix", opt.name_suffix);
  opt.buffer_name = scalar_field(obj, "buffer_name", opt.buffer_name);
  opt.processcvu_requested_run_target =
      scalar_field(obj, "processcvu_requested_run_target", opt.processcvu_requested_run_target);
  if (const auto* v = optional_object(obj, "processcvu")) {
    opt.processcvu = parse_processcvu_options_json(*v);
  }
  if (const auto* v = optional_object(obj, "processmla")) {
    opt.processmla = parse_processmla_options_json(*v);
  }
  if (const auto* v = optional_object(obj, "prepared_runner")) {
    opt.prepared_runner = parse_prepared_runner_options_json(*v);
  }
  opt.async_queue_depth = size_field(obj, "async_queue_depth", opt.async_queue_depth);
  opt.expose_all_outputs = scalar_field(obj, "expose_all_outputs", opt.expose_all_outputs);
  if (const auto* output = optional_object(obj, "output"))
    opt.output = parse_output_options(*output, true);
  if (const auto* execution = optional_object(obj, "advanced_execution"))
    opt.advanced_execution = parse_execution_json(*execution);
  return opt;
}

void write_model_options_json(std::ostream& oss, const Model::Options& opt) {
  oss << "{\"preprocess\":";
  write_preprocess_options_json(oss, opt.preprocess);
  oss << ",\"decode_type\":" << enum_int(opt.decode_type);
  if (opt.decode_type_option != BoxDecodeTypeOption::Auto)
    oss << ",\"decode_type_option\":" << enum_int(opt.decode_type_option);
  if (opt.num_classes != 0)
    oss << ",\"num_classes\":" << opt.num_classes;
  const auto& seg = opt.semantic_segmentation;
  if (seg.enable || seg.output_width || seg.output_height || seg.align_corners)
    oss << ",\"semantic_segmentation\":{\"enable\":" << (seg.enable ? "true" : "false")
        << ",\"output_width\":" << seg.output_width << ",\"output_height\":" << seg.output_height
        << ",\"align_corners\":" << (seg.align_corners ? "true" : "false") << '}';
  oss << ",\"score_threshold\":";
  write_model_number(oss, opt.score_threshold);
  oss << ",\"nms_iou_threshold\":";
  write_model_number(oss, opt.nms_iou_threshold);
  oss << ",\"top_k\":" << opt.top_k << ",\"superpoint\":{"
      << "\"profile\":" << enum_int(opt.superpoint.profile) << ","
      << "\"nms_radius\":" << opt.superpoint.nms_radius << ","
      << "\"border_margin\":" << opt.superpoint.border_margin << ","
      << "\"descriptor_output_dtype\":" << enum_int(opt.superpoint.descriptor_output_dtype)
      << ",\"output_format\":" << enum_int(opt.superpoint.output_format) << "},"
      << "\"yolox_seg_pose\":{\"pose_classes\":[";
  for (std::size_t i = 0; i < opt.yolox_seg_pose.pose_classes.size(); ++i) {
    oss << (i == 0 ? "" : ",") << opt.yolox_seg_pose.pose_classes[i];
  }
  oss << "]}," << "\"boxdecode_original_width\":" << opt.boxdecode_original_width << ","
      << "\"boxdecode_original_height\":" << opt.boxdecode_original_height << ","
      << "\"boxdecode_resize_mode\":";
  if (opt.boxdecode_resize_mode.has_value()) {
    oss << enum_int(*opt.boxdecode_resize_mode);
  } else {
    oss << "null";
  }
  oss << "," << "\"upstream_name\":\"" << json_escape(opt.upstream_name) << "\","
      << "\"name_suffix\":\"" << json_escape(opt.name_suffix) << "\","
      << "\"cleanup_extracted_model_data\":"
      << (opt.cleanup_extracted_model_data ? "true" : "false") << ","
      << "\"inference_terminal\":{\"mla_only\":"
      << (opt.inference_terminal.mla_only ? "true" : "false");
  if (opt.inference_terminal.last_stage_index.has_value()) {
    oss << ",\"last_stage_index\":" << *opt.inference_terminal.last_stage_index;
  }
  if (opt.inference_terminal.last_stage_name.has_value()) {
    oss << ",\"last_stage_name\":\"" << json_escape(*opt.inference_terminal.last_stage_name)
        << "\"";
  }
  if (opt.inference_terminal.last_plugin_id.has_value()) {
    oss << ",\"last_plugin_id\":\"" << json_escape(*opt.inference_terminal.last_plugin_id) << "\"";
  }
  if (opt.inference_terminal.last_processor.has_value()) {
    oss << ",\"last_processor\":\"" << json_escape(*opt.inference_terminal.last_processor) << "\"";
  }
  oss << "},\"processcvu\":";
  write_processcvu_options_json(oss, opt.processcvu);
  oss << ",\"processmla\":";
  write_processmla_options_json(oss, opt.processmla);
  oss << ",\"prepared_runner\":";
  write_prepared_runner_options_json(oss, opt.prepared_runner);
  oss << ",\"async_queue_depth\":" << opt.async_queue_depth;
  if (has_execution_options(opt.advanced_execution)) {
    oss << ",\"advanced_execution\":";
    write_execution_json(oss, opt.advanced_execution);
  }
  // Written only when set, so existing graphs keep their established text.
  if (!opt.multimask_output)
    oss << ",\"multimask_output\":false";
  oss << "}";
}

std::string model_options_json_string(const Model::Options& opt) {
  std::ostringstream oss;
  oss.imbue(std::locale::classic());
  oss << std::setprecision(std::numeric_limits<double>::max_digits10);
  write_model_options_json(oss, opt);
  return oss.str();
}

Model::Options parse_model_options_json(const JsonValue::JsonObject& obj) {
  Model::Options opt;
  if (const auto* v = optional_object(obj, "preprocess")) {
    opt.preprocess = parse_preprocess_options_json(*v);
  }
  opt.decode_type = enum_field(obj, "decode_type", opt.decode_type, BoxDecodeType::EdgeTamTrack);
  opt.decode_type_option = enum_field(obj, "decode_type_option", opt.decode_type_option,
                                      BoxDecodeTypeOption::GroupedByRoleLogit);
  opt.score_threshold = scalar_field(obj, "score_threshold", opt.score_threshold);
  opt.nms_iou_threshold = scalar_field(obj, "nms_iou_threshold", opt.nms_iou_threshold);
  opt.top_k = size_field(obj, "top_k", opt.top_k);
  opt.num_classes = size_field(obj, "num_classes", opt.num_classes);
  if (const auto* v = optional_object(obj, "semantic_segmentation")) {
    auto& seg = opt.semantic_segmentation;
    seg.enable = scalar_field(*v, "enable", seg.enable);
    seg.output_width = size_field(*v, "output_width", seg.output_width);
    seg.output_height = size_field(*v, "output_height", seg.output_height);
    seg.align_corners = scalar_field(*v, "align_corners", seg.align_corners);
  }
  if (const auto* v = optional_object(obj, "superpoint")) {
    auto& sp = opt.superpoint;
    sp.profile = enum_field(*v, "profile", sp.profile, SuperPointProfile::A65V1);
    sp.nms_radius = scalar_field(*v, "nms_radius", sp.nms_radius);
    sp.border_margin = scalar_field(*v, "border_margin", sp.border_margin);
    sp.descriptor_output_dtype =
        enum_field(*v, "descriptor_output_dtype", sp.descriptor_output_dtype, TensorDType::Float64);
    sp.output_format = enum_field(*v, "output_format", sp.output_format,
                                  SuperPointOutputFormat::LegacyA65InterleavedV0,
                                  SuperPointOutputFormat::FeaturePointsV1);
  }
  const auto* pose = optional_object(obj, "yolox_seg_pose");
  opt.yolox_seg_pose.pose_classes = int_array_field(pose ? *pose : obj, "pose_classes");
  if (pose && object_field(obj, "pose_classes") &&
      int_array_field(obj, "pose_classes") != opt.yolox_seg_pose.pose_classes)
    throw std::invalid_argument("conflicting pose_classes and yolox_seg_pose.pose_classes");
  opt.boxdecode_original_width =
      size_field(obj, "boxdecode_original_width", opt.boxdecode_original_width);
  opt.boxdecode_original_height =
      size_field(obj, "boxdecode_original_height", opt.boxdecode_original_height);
  if (const auto* v = object_field(obj, "boxdecode_resize_mode");
      v && v->type != JsonValue::Type::Null)
    opt.boxdecode_resize_mode =
        enum_field(obj, "boxdecode_resize_mode", ResizeMode::Stretch, ResizeMode::Crop);
  opt.multimask_output = scalar_field(obj, "multimask_output", opt.multimask_output);
  opt.upstream_name = scalar_field(obj, "upstream_name", opt.upstream_name);
  opt.name_suffix = scalar_field(obj, "name_suffix", opt.name_suffix);
  opt.cleanup_extracted_model_data =
      scalar_field(obj, "cleanup_extracted_model_data", opt.cleanup_extracted_model_data);
  if (const auto* v = optional_object(obj, "inference_terminal")) {
    auto& terminal = opt.inference_terminal;
    terminal.mla_only = scalar_field(*v, "mla_only", terminal.mla_only);
    terminal.last_stage_index = optional_field<std::size_t>(*v, "last_stage_index", true);
    terminal.last_stage_name = optional_field<std::string>(*v, "last_stage_name", true);
    terminal.last_plugin_id = optional_field<std::string>(*v, "last_plugin_id", true);
    terminal.last_processor = optional_field<std::string>(*v, "last_processor", true);
  }
  if (const auto* v = optional_object(obj, "processcvu")) {
    opt.processcvu = parse_processcvu_options_json(*v);
  }
  if (const auto* v = optional_object(obj, "processmla")) {
    opt.processmla = parse_processmla_options_json(*v);
  }
  if (const auto* v = optional_object(obj, "prepared_runner")) {
    opt.prepared_runner = parse_prepared_runner_options_json(*v);
  }
  opt.async_queue_depth = size_field(obj, "async_queue_depth", opt.async_queue_depth);
  if (const auto* execution = optional_object(obj, "advanced_execution"))
    opt.advanced_execution = parse_execution_json(*execution);
  return opt;
}

template <typename Vertices>
const internal::ModelLineageBinding*
lineage_for_fragment_range(const Vertices& vertices, const runtime::FragmentPlan& fragment) {
  for (std::size_t i = fragment.graph_start; i < fragment.graph_end && i < vertices.size(); ++i) {
    if (const auto* binding = internal::node_model_lineage_binding(vertices[i])) {
      return binding;
    }
  }
  return nullptr;
}

bool has_model_fragment_provenance(const runtime::FragmentPlan& fragment) {
  return fragment.boundary_hints.has_value() && !fragment.provenance.model_source_path.empty();
}

bool has_any_model_fragment_provenance(const std::vector<runtime::FragmentPlan>& fragments) {
  return std::any_of(fragments.begin(), fragments.end(), has_model_fragment_provenance);
}

std::optional<Model::Stage> saved_model_stage(std::string_view role) {
  if (role == "preprocess")
    return Model::Stage::Preprocess;
  if (role == "inference")
    return Model::Stage::Inference;
  if (role == "postprocess")
    return Model::Stage::Postprocess;
  if (role == "full")
    return Model::Stage::Full;
  return std::nullopt;
}

bool advancing_model_stages(std::string_view from, std::string_view to) {
  return (from == "preprocess" && (to == "inference" || to == "postprocess")) ||
         (from == "inference" && to == "postprocess");
}

bool model_stage_kind(std::string_view kind) {
  return kind == "Input" || kind == "Output" || kind == "ModelFragment" || kind == "Preproc" ||
         kind == "Quant" || kind == "Tess" || kind == "QuantTess" || kind == "Cast" ||
         kind == "CastTess" || kind == "Detess" || kind == "DetessCast" || kind == "Dequant" ||
         kind == "DetessDequant" || kind == "SimaBoxDecode" || kind == "ResizeArgMax";
}

constexpr const char* kModelLoadHint = "Restore the original model archive, or rebuild the Graph "
                                       "from Model objects and save it again.";

struct SavedModelFragment {
  runtime::FragmentPlan plan;
  Model::Options model_options;
  Model::RouteOptions route_options;
  std::optional<Model::Stage> stage;
  std::optional<bool> continues_stage;
  bool typed = false;
  bool is_route() const {
    return plan.provenance.model_stage_role == "route";
  }
};

runtime::ModelRouteOptionsProvenance route_provenance(const Model::RouteOptions& opt) {
  return {
      .present = true,
      .upstream_name = opt.upstream_name,
      .name_suffix = opt.name_suffix,
      .buffer_name = opt.buffer_name,
      .processcvu_requested_run_target = opt.processcvu_requested_run_target,
      .processcvu = opt.processcvu,
      .processmla = opt.processmla,
      .prepared_runner = opt.prepared_runner,
      .async_queue_depth = opt.async_queue_depth,
      .expose_all_outputs = opt.expose_all_outputs,
      .output = opt.output,
      .advanced_execution = opt.advanced_execution,
  };
}

std::pair<std::size_t, std::size_t> saved_model_range(const JsonValue::JsonObject& obj,
                                                      std::size_t node_count) {
  std::size_t start, end;
  try {
    start = scalar_field(obj, "start", node_count);
    end = scalar_field(obj, "end", node_count);
  } catch (const std::invalid_argument& e) {
    throw std::invalid_argument(std::string("model_fragments entry has invalid range: ") +
                                e.what());
  }
  if (!object_field(obj, "end") || start >= end || end > node_count)
    throw std::invalid_argument("model_fragments entry has invalid range (start/end)");
  return {start, end};
}

bool claims_typed_model(const JsonValue::JsonObject& obj, const JsonValue::JsonArray& nodes,
                        std::size_t start, std::size_t end) {
  if (object_field(obj, "continues_model_stage"))
    return true;
  for (std::size_t i = start; i < end; ++i) {
    const auto& node = checked_object(nodes[i], "model node");
    if (model_stage_kind(scalar_field(node, "kind", std::string("Gst"))))
      return true;
  }
  return false;
}

SavedModelFragment parse_saved_model_fragment(const JsonValue& item,
                                              const JsonValue::JsonArray& nodes) {
  const auto& obj = checked_object(item, "model_fragments entry");
  SavedModelFragment fragment;
  auto& plan = fragment.plan;
  auto& provenance = plan.provenance;
  const auto [start, end] = saved_model_range(obj, nodes.size());
  plan.graph_start = start;
  plan.graph_end = end;
  provenance.model_source_path = scalar_field(obj, "source_path", std::string{});
  if (provenance.model_source_path.empty())
    throw std::invalid_argument("model_fragments entry is missing source_path");
  provenance.model_id = scalar_field(obj, "model_id", std::string{});
  // Older files use an absent or empty role for a route, not Model::Stage::Full.
  provenance.model_stage_role = scalar_field(obj, "stage_role", std::string{});
  if (provenance.model_stage_role.empty())
    provenance.model_stage_role = "route";
  fragment.continues_stage = optional_field<bool>(obj, "continues_model_stage");
  fragment.typed = claims_typed_model(obj, nodes, start, end);
  fragment.stage = saved_model_stage(provenance.model_stage_role);
  if (!fragment.is_route() && !fragment.stage &&
      (fragment.typed || provenance.model_stage_role != "infer"))
    throw std::invalid_argument("unknown stage_role '" + provenance.model_stage_role + "'");

  if (const auto* options = optional_object(obj, "model_options"))
    fragment.model_options = parse_model_options_json(*options);
  provenance.model_options_json = model_options_json_string(fragment.model_options);
  if (const auto* options = optional_object(obj, "route_options")) {
    fragment.route_options = parse_model_route_options_json(*options);
    provenance.model_route = route_provenance(fragment.route_options);
    // The old loader could re-save a Full stage with default route_options.
    if (fragment.typed && !fragment.is_route() &&
        (fragment.stage != Model::Stage::Full ||
         model_route_options_json_string(provenance.model_route) !=
             model_route_options_json_string(route_provenance({}))))
      throw std::invalid_argument("route_options cannot be used with this stage_role");
  }
  if ((fragment.is_route() || (!fragment.typed && fragment.stage == Model::Stage::Full)) &&
      !provenance.model_route.present)
    provenance.model_route = route_provenance(fragment.route_options);
  return fragment;
}

// Sparse files need only agree on the fields they actually recorded.
void match_boundary_options(const JsonValue& saved, const JsonValue& expected,
                            const std::string& field) {
  if (saved.type == expected.type) {
    switch (saved.type) {
    case JsonValue::Type::Null:
      return;
    case JsonValue::Type::Bool:
      if (saved.b == expected.b)
        return;
      break;
    case JsonValue::Type::Number:
    case JsonValue::Type::String:
      if (saved.str == expected.str)
        return;
      break;
    case JsonValue::Type::Object:
      for (const auto& [name, value] : *expected.obj) {
        if (const auto* present = object_field(*saved.obj, name.c_str()))
          match_boundary_options(*present, value, field + "." + name);
      }
      return;
    case JsonValue::Type::Array:
      if (saved.arr->size() == expected.arr->size()) {
        for (std::size_t i = 0; i < saved.arr->size(); ++i)
          match_boundary_options((*saved.arr)[i], (*expected.arr)[i], field);
        return;
      }
      break;
    }
  }
  throw std::invalid_argument(field + " does not match the generated boundary");
}

std::shared_ptr<Node> checked_model_node(const JsonValue::JsonObject& saved,
                                         std::shared_ptr<Node> generated,
                                         pipeline_internal::InputMemoryTarget allocation, int index,
                                         const NameTransform& transform) {
  const auto kind = scalar_field(saved, "kind", std::string{});
  if (kind != generated->kind())
    throw std::invalid_argument("kind mismatch: expected '" + generated->kind() + "', saved '" +
                                kind + "'");
  const auto endpoint = scalar_field(saved, "endpoint", std::string{});
  const auto label = scalar_field(saved, "label", generated->user_label());
  const bool boundary_alias =
      (kind == "Input" || kind == "Output") && !endpoint.empty() && label == endpoint;
  if (label != generated->user_label() && !boundary_alias)
    throw std::invalid_argument("label mismatch: expected '" + generated->user_label() +
                                "', saved '" + label + "'");
  (void)optional_field<std::string>(saved, "fragment");
  if (object_field(saved, "video_sender_raw_ingress"))
    throw std::invalid_argument("unexpected video_sender_raw_ingress in model range");
  if (const auto* elements = optional_array(saved, "elements")) {
    const auto expected = make_node_fragment(generated, index, transform).element_names;
    if (expected.size() != elements->size())
      throw std::invalid_argument("elements count mismatch: expected " +
                                  std::to_string(expected.size()) + ", saved " +
                                  std::to_string(elements->size()));
    for (std::size_t i = 0; i < expected.size(); ++i) {
      const auto name = checked_scalar<std::string>((*elements)[i], "elements entry");
      if (name != expected[i])
        throw std::invalid_argument("elements mismatch: expected '" + expected[i] + "', saved '" +
                                    name + "'");
    }
  }

  if (const auto* input = dynamic_cast<const Input*>(generated.get())) {
    if (object_field(saved, "output_options"))
      throw std::invalid_argument("output_options cannot be used on Input");
    if (const auto* options = object_field(saved, "input_options")) {
      auto checked = checked_object(*options, "input_options");
      if (const auto* legacy = object_field(checked, "input_type");
          legacy && !object_field(checked, "payload_type"))
        checked.emplace("payload_type", *legacy);
      if (const auto* legacy = object_field(checked, "media_type");
          legacy && !object_field(checked, "payload_type") &&
          input_type_from_media_type(checked_scalar<std::string>(*legacy, "media_type")) !=
              input->options().payload_type)
        throw std::invalid_argument("input_options.media_type does not match the generated Input");
      if (const auto* legacy = object_field(checked, "use_simaai_pool")) {
        const bool use_pool = checked_scalar<bool>(*legacy, "use_simaai_pool");
        if (!object_field(checked, "memory_policy") && use_pool != input->options().use_simaai_pool)
          throw std::invalid_argument("input_options.use_simaai_pool does not match the route");
      }
      if (const auto* policy = object_field(checked, "memory_policy");
          policy &&
          checked_json_integer(*policy, "memory_policy") == enum_int(InputMemoryPolicy::Auto) &&
          input->options().memory_policy == InputMemoryPolicy::Auto)
        checked.erase("memory_policy");
      const bool has_meta = input->options().preprocess_meta.has_value();
      if (const auto* meta = object_field(checked, "preprocess_meta");
          meta && (meta->type != JsonValue::Type::Null) != has_meta)
        throw std::invalid_argument("input_options.preprocess_meta does not match the route");
      std::ostringstream canonical;
      canonical.imbue(std::locale::classic());
      write_input_options_json(canonical, input->options(), allocation);
      JsonValue normalized;
      normalized.type = JsonValue::Type::Object;
      normalized.obj = std::make_unique<JsonValue::JsonObject>(std::move(checked));
      match_boundary_options(normalized, JsonParser(canonical.str()).parse(), "input_options");
    }
    if (!endpoint.empty() && endpoint != input->endpoint_name())
      return nodes::Input(endpoint, input->options());
  } else if (const auto* output = dynamic_cast<const Output*>(generated.get())) {
    if (object_field(saved, "input_options"))
      throw std::invalid_argument("input_options cannot be used on Output");
    if (const auto* options = object_field(saved, "output_options")) {
      std::ostringstream canonical;
      canonical.imbue(std::locale::classic());
      write_output_options_json(canonical, output->options());
      match_boundary_options(*options, JsonParser(canonical.str()).parse(), "output_options");
    }
    if (!endpoint.empty() && endpoint != output->endpoint_name())
      return nodes::Output(endpoint, output->options());
  } else if (!endpoint.empty() || object_field(saved, "input_options") ||
             object_field(saved, "output_options")) {
    throw std::invalid_argument("endpoint options on a non-boundary model node");
  }
  return generated;
}

struct BoundaryAdjacency {
  std::size_t predecessor = 0;
  std::size_t inputs = 0;
  std::size_t outputs = 0;
};

template <typename Edges>
std::vector<BoundaryAdjacency> boundary_adjacency(std::size_t size, const Edges& edges) {
  std::vector<BoundaryAdjacency> adjacency(size);
  for (const auto& edge : edges) {
    auto& to = adjacency[edge.to];
    ++to.inputs;
    ++adjacency[edge.from].outputs;
    using Kind = decltype(edge.kind);
    to.predecessor =
        edge.kind != Kind::RuntimePort && edge.link_options.policy == GraphLinkPolicy::Default
            ? edge.from
            : size;
  }
  return adjacency;
}

const runtime::FragmentPlan*
linked_model_predecessor(const runtime::FragmentPlan& fragment,
                         const std::vector<BoundaryAdjacency>& adjacency,
                         const std::vector<const runtime::FragmentPlan*>& by_tail) {
  const auto& head = adjacency[fragment.graph_start];
  if (head.inputs != 1 || head.predecessor >= by_tail.size() ||
      adjacency[head.predecessor].outputs != 1)
    return nullptr;
  const auto* from = by_tail[head.predecessor];
  return from && advancing_model_stages(from->provenance.model_stage_role,
                                        fragment.provenance.model_stage_role)
             ? from
             : nullptr;
}

template <typename Vertices, typename Edges>
void write_model_fragments_json(std::ostream& oss,
                                const std::vector<runtime::FragmentPlan>& fragments,
                                const Vertices& vertices, const Edges& edges) {
  oss << "  \"model_fragments\": [\n";
  if (!has_any_model_fragment_provenance(fragments)) {
    oss << "\n  ]";
    return;
  }
  const auto adjacency = boundary_adjacency(vertices.size(), edges);
  std::vector<const runtime::FragmentPlan*> by_tail(vertices.size());
  for (const auto& fragment : fragments)
    if (fragment.provenance.model_plan_source)
      by_tail[fragment.graph_end - 1] = &fragment;

  bool first = true;
  for (const auto& fragment : fragments) {
    if (!has_model_fragment_provenance(fragment)) {
      continue;
    }
    if (!first) {
      oss << ",\n";
    }
    first = false;
    oss << "    {\"start\":" << fragment.graph_start << "," << "\"end\":" << fragment.graph_end
        << "," << "\"model_id\":\"" << json_escape(fragment.provenance.model_id) << "\","
        << "\"source_path\":\"" << json_escape(fragment.provenance.model_source_path) << "\","
        << "\"stage_role\":\"" << json_escape(fragment.provenance.model_stage_role) << "\"";
    const auto* binding = lineage_for_fragment_range(vertices, fragment);
    const auto options = binding ? model_options_json_string(binding->base_options)
                                 : fragment.provenance.model_options_json;
    if (!options.empty()) {
      (void)parse_model_options_json(*JsonParser(options).parse().obj);
      oss << ",\"model_options\":" << options;
    }
    if (fragment.provenance.model_plan_source) {
      const auto* from = linked_model_predecessor(fragment, adjacency, by_tail);
      // A local edge relationship, not a serialized model ID or a path-based identity.
      oss << ",\"continues_model_stage\":"
          << (from && from->provenance.model_plan_source == fragment.provenance.model_plan_source
                  ? "true"
                  : "false");
    }
    if (fragment.provenance.model_route.present) {
      const auto& route = fragment.provenance.model_route;
      if (route.output.combine_policy !=
          parse_combine_policy(combine_policy_name(route.output.combine_policy)))
        throw std::invalid_argument("route_options.output.combine_policy is invalid");
      const auto route_json = model_route_options_json_string(route);
      (void)parse_model_route_options_json(*JsonParser(route_json).parse().obj);
      oss << ",\"route_options\":" << route_json;
    }
    oss << "}";
  }
  oss << "\n  ]";
}

// Node wrapper used for load() when only the fragment is available.
class ConfiguredNode final : public Node, public SerializedElementNames {
public:
  ConfiguredNode(std::string kind, std::string label, std::string fragment,
                 std::vector<std::string> elements)
      : kind_(std::move(kind)), label_(std::move(label)), fragment_(std::move(fragment)),
        elements_(std::move(elements)) {}

  std::string kind() const override {
    return kind_;
  }
  std::string user_label() const override {
    return label_;
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Dynamic;
  }
  std::string backend_fragment(int /*node_index*/) const override {
    return fragment_;
  }
  std::vector<std::string> element_names(int /*node_index*/) const override {
    return elements_;
  }

private:
  std::string kind_;
  std::string label_;
  std::string fragment_;
  std::vector<std::string> elements_;
};

std::shared_ptr<Node> load_unowned_node(const JsonValue::JsonObject& nobj, const std::string& path,
                                        std::size_t idx, const NameTransform& transform) {
  const std::string kind = string_field(nobj, "kind", "Gst");
  const std::string label = string_field(nobj, "label");
  const std::string endpoint = string_field(nobj, "endpoint");
  const std::string fragment = string_field(nobj, "fragment");

  std::shared_ptr<Node> node;
  if (const auto raw_ingress = parse_video_sender_raw_ingress_json(nobj, path, idx);
      raw_ingress.has_value()) {
    node = nodes::groups::internal::VideoSenderRawIngress(*raw_ingress);
  } else if (kind == "Input") {
    InputOptions opt;
    if (const JsonValue* input_opt = object_field(nobj, "input_options");
        input_opt && input_opt->type == JsonValue::Type::Object && input_opt->obj) {
      try {
        opt = parse_input_options(*input_opt->obj);
      } catch (const std::invalid_argument& error) {
        throw_io_error(error_codes::kIoParse, "Graph::load", path, error.what());
      }
    }
    node = endpoint.empty() ? simaai::neat::nodes::Input(std::move(opt))
                            : simaai::neat::nodes::Input(endpoint, std::move(opt));
  } else if (kind == "Output") {
    OutputOptions opt;
    if (const JsonValue* output_opt = object_field(nobj, "output_options");
        output_opt && output_opt->type == JsonValue::Type::Object && output_opt->obj) {
      opt = parse_output_options(*output_opt->obj);
    }
    node = endpoint.empty() ? simaai::neat::nodes::Output(std::move(opt))
                            : simaai::neat::nodes::Output(endpoint, std::move(opt));
  } else {
    std::vector<std::string> elements;
    if (const JsonValue* elems_value = object_field(nobj, "elements");
        elems_value && elems_value->type == JsonValue::Type::Array && elems_value->arr) {
      for (std::size_t eidx = 0; eidx < elems_value->arr->size(); ++eidx) {
        const auto& e = (*elems_value->arr)[eidx];
        if (e.type != JsonValue::Type::String) {
          throw_io_error(error_codes::kIoParse, "Graph::load", path,
                         "node 'elements' entry must be string (node_index=" + std::to_string(idx) +
                             ", element_index=" + std::to_string(eidx) + ")");
        }
        elements.push_back(e.str);
      }
    }
    if (fragment.empty()) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node fragment is empty (node_index=" + std::to_string(idx) + ", kind='" +
                         kind + "')",
                     "Only built-in Input/Output endpoint nodes can omit generic fragments.");
    }
    node = std::make_shared<ConfiguredNode>(kind, label, fragment, std::move(elements));
  }

  if (auto* saved = dynamic_cast<SerializedElementNames*>(node.get());
      saved && object_field(nobj, "elements")) {
    saved->applied_name_transform = transform;
  }
  return node;
}

} // namespace

std::string internal::model_options_json_for_graph_io(const Model::Options& options) {
  return model_options_json_string(options);
}

std::string Graph::describe(const GraphPrinter::Options& opt) const {
  if (composition_ && !composition_->is_linear()) {
    (void)opt;
    std::ostringstream oss;
    oss << "Graph";
    if (!endpoint_name_.empty()) {
      oss << " \"" << endpoint_name_ << "\"";
    }
    oss << " {\n";
    oss << "  nodes:\n";
    for (std::size_t i = 0; i < composition_->vertices.size(); ++i) {
      const auto& node = composition_->vertices[i];
      const auto runtime_node = composition_->runtime_node(i);
      oss << "    n" << i << ": "
          << (node ? node->kind() : (runtime_node ? runtime_node->kind() : std::string("<null>")));
      if (node && !node->user_label().empty()) {
        oss << " label=\"" << node->user_label() << "\"";
      } else if (runtime_node && !runtime_node->user_label().empty()) {
        oss << " label=\"" << runtime_node->user_label() << "\"";
      }
      if (const auto* input = dynamic_cast<const Input*>(node.get())) {
        if (!input->endpoint_name().empty()) {
          oss << " input=\"" << input->endpoint_name() << "\"";
        }
      }
      if (const auto* output = dynamic_cast<const Output*>(node.get())) {
        if (!output->endpoint_name().empty()) {
          oss << " output=\"" << output->endpoint_name() << "\"";
        }
        if (output->options().combine_policy != CombinePolicy::None) {
          oss << " combine=";
          switch (output->options().combine_policy) {
          case CombinePolicy::ByFrame:
            oss << "ByFrame";
            break;
          case CombinePolicy::ByPts:
            oss << "ByPts";
            break;
          case CombinePolicy::RoundRobin:
            oss << "RoundRobin";
            break;
          case CombinePolicy::None:
            oss << "None";
            break;
          }
        }
      }
      oss << "\n";
    }
    oss << "  edges:\n";
    for (const auto& edge : composition_->edges) {
      oss << "    n" << edge.from << " -> n" << edge.to << " ";
      switch (edge.kind) {
      case CompositionEdgeKind::ImplicitLinear:
        oss << "(implicit)";
        break;
      case CompositionEdgeKind::RuntimePort:
        oss << "(runtime-port " << edge.from_port << " -> " << edge.to_port << ")";
        break;
      case CompositionEdgeKind::PublicEndpoint:
        oss << "(endpoint";
        if (edge.endpoint.has_value()) {
          oss << " " << edge.endpoint->from_endpoint << " -> " << edge.endpoint->to_endpoint;
        }
        oss << ")";
        break;
      }
      oss << "\n";
    }
    oss << "}\n";
    return oss.str();
  }

  const NameTransform name_transform = make_name_transform(opt_);
  const auto nodes = linear_nodes_snapshot("Graph::describe");
  const std::vector<std::shared_ptr<Node>> describe_nodes =
      session_build_materialize_model_bound_nodes(nodes, false);
  if (!name_transform_enabled(name_transform)) {
    return GraphPrinter::to_text(describe_nodes, opt);
  }

  std::vector<std::shared_ptr<Node>> renamed;
  renamed.reserve(describe_nodes.size());
  for (size_t i = 0; i < describe_nodes.size(); ++i) {
    const auto& node = describe_nodes[i];
    if (!node) {
      renamed.push_back(nullptr);
      continue;
    }
    NodeFragment frag = make_node_fragment(node, static_cast<int>(i), name_transform);
    renamed.push_back(std::make_shared<ConfiguredNode>(node->kind(), node->user_label(),
                                                       frag.fragment, frag.element_names));
  }
  return GraphPrinter::to_text(renamed, opt);
}

void Graph::save(const std::string& path) const {
  const bool model_bearing =
      composition_ && has_any_model_fragment_provenance(composition_->fragments);
  if (composition_) {
    for (const auto& vertex : composition_->vertices)
      reject_unsaved_source_color(vertex.pipeline_node, path);
  }
  if (composition_ &&
      (!composition_->is_linear() || model_bearing ||
       std::any_of(composition_->vertices.begin(), composition_->vertices.end(), [](const auto& n) {
         return dynamic_cast<const Input*>(n.get()) || dynamic_cast<const Output*>(n.get());
       }))) {
    if (composition_->has_runtime_vertices()) {
      throw std::runtime_error(
          "Graph::save does not serialize runtime-stage Graph fragments yet; rebuild this Graph "
          "from the original factory (for example genai::graphs::VisionLanguage(...)) before "
          "saving, or export a built Run with save_run_json(...) for visualization/metrics.");
    }

    std::ostringstream oss;
    if (model_bearing)
      oss.imbue(std::locale::classic());
    oss << "{\n  \"version\": 2,\n";
    oss << "  \"graph_name\":\"" << json_escape(endpoint_name_) << "\",\n";
    oss << "  \"element_name_prefix\":\"" << json_escape(opt_.element_name_prefix) << "\",\n";
    oss << "  \"element_name_suffix\":\"" << json_escape(opt_.element_name_suffix) << "\",\n";
    if (model_bearing) {
      try {
        const auto execution = graph_execution_json(opt_);
        if (!execution.empty())
          oss << "  \"model_execution\":" << execution << ",\n";
      } catch (const std::invalid_argument& e) {
        throw_io_error(error_codes::kPipelineShape, "Graph::save", path, e.what(),
                       "Use representable Graph execution settings or rebuild the Graph in code.");
      }
    }
    // Keep wrapper order and precedence instead of promoting fallback names to explicit aliases.
    std::vector<const NamedFragment*> input_wrappers;
    bool has_input_fallback = false;
    for (const auto& named : composition_->named_fragments) {
      if (named.name.empty() || !composition_->is_input_only_range(named.start, named.end))
        continue;
      input_wrappers.push_back(&named);
      if (!has_input_fallback) {
        for (auto vertex = named.start; vertex < named.end; ++vertex) {
          const auto* input = static_cast<const Input*>(composition_->vertices[vertex].get());
          if (input->endpoint_name().empty() &&
              std::none_of(composition_->edges.begin(), composition_->edges.end(),
                           [vertex](const auto& edge) {
                             return edge.kind == CompositionEdgeKind::PublicEndpoint &&
                                    edge.to == vertex;
                           })) {
            has_input_fallback = true;
            break;
          }
        }
      }
    }
    if (has_input_fallback) {
      oss << "  \"input_wrappers\":[";
      for (std::size_t i = 0; i < input_wrappers.size(); ++i) {
        const auto& named = *input_wrappers[i];
        if (i)
          oss << ",";
        oss << "{\"start\":" << named.start << ",\"end\":" << named.end << ",\"name\":\""
            << json_escape(named.name)
            << "\",\"user_named\":" << (named.user_named ? "true" : "false") << "}";
      }
      oss << "],\n";
    }
    oss << "  \"nodes\": [\n";

    const bool plan_linear = composition_->is_linear() && !model_bearing;
    const auto planned = plan_linear ? session_build_materialize_model_bound_nodes(
                                           linear_nodes_snapshot("Graph::save"), false)
                                     : std::vector<std::shared_ptr<Node>>{};
    if (plan_linear && planned.size() != composition_->vertices.size()) {
      throw_io_error(error_codes::kPipelineShape, "Graph::save", path,
                     "The manual model route changes the number of serialized nodes.",
                     "Use a Model fragment to preserve its route and endpoints.");
    }
    // The saved topology omits fragment labels. Preserve the resolved endpoint on each Output
    // so a reload cannot silently route a name to another branch.
    std::unordered_map<std::size_t, std::string> output_names;
    if (composition_->endpoint_mode) {
      for (auto& [name, vertex] : output_names_()) {
        if (vertex != CompositionGraph::kInvalid) {
          output_names.emplace(vertex, std::move(name));
        }
      }
    }
    const NameTransform name_transform = make_name_transform(opt_);
    for (std::size_t i = 0; i < composition_->vertices.size(); ++i) {
      const auto& n = plan_linear ? planned[i] : composition_->vertices[i].pipeline_node;
      if (i) {
        oss << ",\n";
      }
      const std::string kind = n ? n->kind() : "<null>";
      const std::string label = n ? n->user_label() : "";
      NodeFragment frag = make_node_fragment(n, static_cast<int>(i), name_transform);

      oss << "    {\"kind\":\"" << json_escape(kind) << "\"," << "\"label\":\""
          << json_escape(label) << "\",";
      if (const auto* input = dynamic_cast<const Input*>(n.get())) {
        oss << "\"endpoint\":\"" << json_escape(input->endpoint_name()) << "\",";
        oss << "\"input_options\":";
        write_input_options_json(oss, input->options(), composition_->vertices[i].input_allocation);
        oss << ",";
      }
      if (const auto* output = dynamic_cast<const Output*>(n.get())) {
        const auto name = output_names.find(i);
        const auto& endpoint = name == output_names.end() ? output->endpoint_name() : name->second;
        oss << "\"endpoint\":\"" << json_escape(endpoint) << "\",";
        oss << "\"output_options\":";
        write_output_options_json(oss, output->options());
        oss << ",";
      }
      write_video_sender_raw_ingress_json(oss, n.get());
      oss << "\"fragment\":\"" << json_escape(frag.fragment) << "\"," << "\"elements\":[";
      for (std::size_t e = 0; e < frag.element_names.size(); ++e) {
        if (e) {
          oss << ",";
        }
        oss << "\"" << json_escape(frag.element_names[e]) << "\"";
      }
      oss << "]}";
    }

    auto edge_kind_name = [](CompositionEdgeKind kind) -> const char* {
      switch (kind) {
      case CompositionEdgeKind::ImplicitLinear:
        return "implicit";
      case CompositionEdgeKind::RuntimePort:
        return "runtime_port";
      case CompositionEdgeKind::PublicEndpoint:
        return "public_endpoint";
      }
      return "implicit";
    };
    auto link_policy_name = [](GraphLinkPolicy policy) -> const char* {
      switch (policy) {
      case GraphLinkPolicy::Default:
        return "default";
      case GraphLinkPolicy::RealtimeLatestByStream:
        return "realtime_latest_by_stream";
      }
      return "default";
    };

    oss << "\n  ],\n  \"edges\": [\n";
    for (std::size_t i = 0; i < composition_->edges.size(); ++i) {
      const auto& edge = composition_->edges[i];
      if (i) {
        oss << ",\n";
      }
      oss << "    {\"from\":" << edge.from << "," << "\"to\":" << edge.to << "," << "\"kind\":\""
          << edge_kind_name(edge.kind) << "\"," << "\"from_port\":\"" << json_escape(edge.from_port)
          << "\"," << "\"to_port\":\"" << json_escape(edge.to_port) << "\"";
      if (edge.endpoint.has_value()) {
        oss << ",\"from_endpoint\":\"" << json_escape(edge.endpoint->from_endpoint) << "\","
            << "\"to_endpoint\":\"" << json_escape(edge.endpoint->to_endpoint) << "\"";
      }
      if (edge.link_options.policy != GraphLinkPolicy::Default) {
        oss << ",\"link_policy\":\"" << link_policy_name(edge.link_options.policy) << "\","
            << "\"link_queue_depth\":" << edge.link_options.queue_depth;
      }
      if (edge.link_options.max_inflight_per_stream != -1) {
        oss << ",\"link_max_inflight_per_stream\":" << edge.link_options.max_inflight_per_stream;
      }
      if (edge.link_options.max_inflight_total != -1) {
        oss << ",\"link_max_inflight_total\":" << edge.link_options.max_inflight_total;
      }
      if (!edge.stream_id.empty()) {
        oss << ",\"link_stream_id\":\"" << json_escape(edge.stream_id) << "\"";
      }
      oss << "}";
    }
    oss << "\n  ],\n";
    try {
      write_model_fragments_json(oss, composition_->fragments, composition_->vertices,
                                 composition_->edges);
    } catch (const std::exception& e) {
      throw_io_error(error_codes::kPipelineShape, "Graph::save", path,
                     std::string("cannot serialize model options: ") + e.what(),
                     "Use representable options or rebuild the Graph in code.");
    }
    oss << "\n}\n";

    std::ofstream out(path, std::ios::binary);
    if (!out) {
      throw_io_error(error_codes::kIoOpen, "Graph::save", path, "failed to open file for writing",
                     "Check parent directory exists and is writable.");
    }
    out << oss.str();
    out.flush();
    if (!out.good()) {
      throw_io_error(error_codes::kIoOpen, "Graph::save", path, "failed while writing Graph JSON",
                     "Check disk space and file permissions.");
    }
    return;
  }

  std::ostringstream oss;
  oss << "{\n  \"version\": 1,\n  \"nodes\": [\n";

  const auto nodes = linear_nodes_snapshot("Graph::save");
  const std::vector<std::shared_ptr<Node>> save_nodes =
      session_build_materialize_model_bound_nodes(nodes, false);
  const NameTransform name_transform = make_name_transform(opt_);
  for (size_t i = 0; i < save_nodes.size(); ++i) {
    const auto& n = save_nodes[i];
    if (!n)
      continue;
    if (i)
      oss << ",\n";

    const std::string kind = n->kind();
    const std::string label = n->user_label();
    NodeFragment frag = make_node_fragment(n, static_cast<int>(i), name_transform);
    const std::string& fragment = frag.fragment;
    const auto& elements = frag.element_names;

    oss << "    {\"kind\":\"" << json_escape(kind) << "\"," << "\"label\":\"" << json_escape(label)
        << "\",";
    write_video_sender_raw_ingress_json(oss, n.get());
    oss << "\"fragment\":\"" << json_escape(fragment) << "\"," << "\"elements\":[";

    for (size_t e = 0; e < elements.size(); ++e) {
      if (e)
        oss << ",";
      oss << "\"" << json_escape(elements[e]) << "\"";
    }
    oss << "]}";
  }

  oss << "\n  ]\n}\n";

  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw_io_error(error_codes::kIoOpen, "Graph::save", path, "failed to open file for writing",
                   "Check parent directory exists and is writable.");
  }
  out << oss.str();
  out.flush();
  if (!out.good()) {
    throw_io_error(error_codes::kIoOpen, "Graph::save", path, "failed while writing Graph JSON",
                   "Check disk space and file permissions.");
  }
}

Graph Graph::load(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw_io_error(error_codes::kIoOpen, "Graph::load", path, "failed to open file for reading",
                   "Check file path and read permissions.");
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  if (!in.good() && !in.eof()) {
    throw_io_error(error_codes::kIoOpen, "Graph::load", path, "failed while reading Graph JSON",
                   "Check storage health and file permissions.");
  }

  std::string content = buf.str();
  JsonValue root;
  try {
    JsonParser parser(content);
    root = parser.parse();
  } catch (const std::exception& e) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path,
                   std::string("failed to parse JSON: ") + e.what(),
                   "Ensure JSON is valid and follows Graph::save schema.");
  }
  if (root.type != JsonValue::Type::Object) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path,
                   "invalid JSON root: expected object");
  }
  if (!root.obj) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path, "invalid JSON root object storage");
  }

  auto it_nodes = root.obj->find("nodes");
  if (it_nodes == root.obj->end() || it_nodes->second.type != JsonValue::Type::Array ||
      !it_nodes->second.arr) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path, "missing required 'nodes' array");
  }

  const auto model_error = [&](std::size_t fragment, const std::string& reason) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path,
                   "model_fragments entry (index=" + std::to_string(fragment) + "): " + reason,
                   kModelLoadHint);
  };
  const auto it_edges = root.obj->find("edges");
  const bool has_input_wrappers = object_field(*root.obj, "input_wrappers") != nullptr;
  if (has_input_wrappers && it_edges == root.obj->end()) {
    throw_io_error(error_codes::kIoParse, "Graph::load", path,
                   "'input_wrappers' requires connected Graph schema v2");
  }
  if (it_edges != root.obj->end()) {
    if (it_edges->second.type != JsonValue::Type::Array || !it_edges->second.arr) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "'edges' must be an array for connected Graph schema");
    }

    const auto& nodes = *it_nodes->second.arr;
    if (nodes.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      throw_io_error(error_codes::kIoParse, "Graph::load", path, "too many graph vertices");
    for (std::size_t i = 0; i < nodes.size(); ++i)
      if (!nodes[i].obj)
        throw_io_error(error_codes::kIoParse, "Graph::load", path,
                       "node entry must be object (node_index=" + std::to_string(i) + ")");

    const auto input_wrapper_error = [&](std::size_t index, const std::string& reason) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "input_wrappers entry (index=" + std::to_string(index) + "): " + reason);
    };
    std::vector<NamedFragment> input_wrappers;
    if (has_input_wrappers) {
      try {
        if (scalar_field(*root.obj, "version", 0) != 2)
          throw std::invalid_argument("'input_wrappers' requires connected Graph schema v2");
        const auto& saved = *optional_array(*root.obj, "input_wrappers");
        input_wrappers.reserve(saved.size());
        for (const auto& entry : saved) {
          const auto& obj = checked_object(entry, "input_wrappers entry");
          const auto start = scalar_field(obj, "start", nodes.size());
          const auto end = scalar_field(obj, "end", std::size_t{0});
          auto name = scalar_field(obj, "name", std::string{});
          const auto user_named = optional_field<bool>(obj, "user_named");
          if (start >= end || end > nodes.size())
            throw std::invalid_argument("invalid input wrapper range (start/end)");
          if (std::ranges::all_of(name, [](unsigned char c) { return std::isspace(c) != 0; }))
            throw std::invalid_argument("name requires a nonblank string");
          if (!user_named.has_value())
            throw std::invalid_argument("user_named requires a boolean");
          input_wrappers.push_back({start, end, std::move(name), *user_named});
        }
      } catch (const std::invalid_argument& e) {
        input_wrapper_error(input_wrappers.size(), e.what());
      }
    }

    std::vector<SavedModelFragment> fragments;
    std::vector<std::size_t> owner(nodes.size(), CompositionGraph::kInvalid);
    try {
      if (const auto* saved = optional_array(*root.obj, "model_fragments")) {
        fragments.reserve(saved->size());
        for (const auto& item : *saved) {
          auto fragment = parse_saved_model_fragment(item, nodes);
          for (std::size_t i = fragment.plan.graph_start; i < fragment.plan.graph_end; ++i) {
            if (owner[i] != CompositionGraph::kInvalid)
              throw std::invalid_argument("model fragment ranges overlap at node_index=" +
                                          std::to_string(i));
            owner[i] = fragments.size();
          }
          fragments.push_back(std::move(fragment));
        }
      }
    } catch (const std::invalid_argument& e) {
      model_error(fragments.size(), e.what());
    }
    const auto typed_owner = [&](std::size_t vertex) {
      const auto index = owner[vertex];
      return index != CompositionGraph::kInvalid && fragments[index].typed
                 ? index
                 : CompositionGraph::kInvalid;
    };

    GraphOptions graph_options;
    try {
      if (!fragments.empty()) {
        if (const auto* execution = optional_object(*root.obj, "model_execution")) {
          graph_options.advanced_execution = parse_execution_json(*execution);
          graph_options.processcvu_requested_run_target =
              scalar_field(*execution, "processcvu_requested_run_target",
                           graph_options.processcvu_requested_run_target);
          graph_options.kernel_runner_a65_workers = checked_a65_workers(
              scalar_field(*execution, kA65WorkersField, graph_options.kernel_runner_a65_workers));
        }
        graph_options.element_name_prefix =
            scalar_field(*root.obj, "element_name_prefix", std::string{});
        graph_options.element_name_suffix =
            scalar_field(*root.obj, "element_name_suffix", std::string{});
        (void)optional_field<std::string>(*root.obj, "graph_name");
      } else {
        graph_options.element_name_prefix = string_field(*root.obj, "element_name_prefix");
        graph_options.element_name_suffix = string_field(*root.obj, "element_name_suffix");
      }
    } catch (const std::invalid_argument& e) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     std::string("invalid graph options: ") + e.what(), kModelLoadHint);
    }
    Graph graph(string_field(*root.obj, "graph_name"), graph_options);
    graph.opt_.element_name_suffix = graph_options.element_name_suffix;
    const NameTransform transform = make_name_transform(graph.opt_);

    std::vector<CompositionEdge> parsed_edges;
    const auto& edges = *it_edges->second.arr;
    parsed_edges.reserve(edges.size());
    for (std::size_t i = 0; i < edges.size(); ++i) {
      auto fragment_index = CompositionGraph::kInvalid;
      try {
        const auto& obj = checked_object(edges[i], "edge entry");
        CompositionEdge edge;
        edge.from = scalar_field(obj, "from", nodes.size());
        edge.to = scalar_field(obj, "to", nodes.size());
        if (edge.from >= nodes.size() || edge.to >= nodes.size())
          throw std::invalid_argument("edge references invalid vertex");
        fragment_index = typed_owner(edge.from);
        if (fragment_index == CompositionGraph::kInvalid)
          fragment_index = typed_owner(edge.to);
        const bool strict = fragment_index != CompositionGraph::kInvalid;
        const auto str = [&](const char* field, const std::string& fallback = {}) {
          return strict ? scalar_field(obj, field, fallback) : string_field(obj, field, fallback);
        };
        const auto integer = [&](const char* field, int fallback) {
          return strict ? scalar_field(obj, field, fallback) : int_field(obj, field, fallback);
        };
        const auto kind = str("kind", "implicit");
        if (kind == "runtime_port")
          edge.kind = CompositionEdgeKind::RuntimePort;
        else if (kind == "public_endpoint")
          edge.kind = CompositionEdgeKind::PublicEndpoint;
        else if (strict && kind != "implicit")
          throw std::invalid_argument("unsupported edge kind '" + kind + "'");
        edge.from_port = str("from_port");
        edge.to_port = str("to_port");
        const auto link_policy = str("link_policy", "default");
        if (link_policy == "realtime_latest_by_stream") {
          edge.link_options.policy = GraphLinkPolicy::RealtimeLatestByStream;
          edge.link_options.queue_depth =
              strict ? size_field(obj, "link_queue_depth", edge.link_options.queue_depth)
                     : integer("link_queue_depth", edge.link_options.queue_depth);
        } else if (!link_policy.empty() && link_policy != "default") {
          throw std::invalid_argument("unsupported edge link_policy '" + link_policy + "'");
        } else if (strict && object_field(obj, "link_queue_depth")) {
          throw std::invalid_argument("link_queue_depth requires realtime_latest_by_stream");
        }
        edge.link_options.max_inflight_per_stream = integer("link_max_inflight_per_stream", -1);
        edge.link_options.max_inflight_total = integer("link_max_inflight_total", -1);
        edge.stream_id = str("link_stream_id");
        edge.link_options.stream_id = edge.stream_id;
        if (edge.kind == CompositionEdgeKind::PublicEndpoint) {
          edge.endpoint = EndpointEdgeMeta{.from_endpoint = str("from_endpoint"),
                                           .to_endpoint = str("to_endpoint")};
        }
        if (strict) {
          const bool implicit = edge.kind == CompositionEdgeKind::ImplicitLinear;
          const bool runtime = edge.kind == CompositionEdgeKind::RuntimePort;
          if ((runtime && (edge.from_port.empty() || edge.to_port.empty())) ||
              (!runtime && (!edge.from_port.empty() || !edge.to_port.empty())) ||
              (edge.endpoint &&
               (edge.endpoint->from_endpoint.empty() || edge.endpoint->to_endpoint.empty())) ||
              (!edge.endpoint && (!str("from_endpoint").empty() || !str("to_endpoint").empty())))
            throw std::invalid_argument("edge has incompatible ports or endpoint names");
          if ((implicit && (link_policy == "realtime_latest_by_stream" || !edge.stream_id.empty() ||
                            edge.link_options.max_inflight_per_stream != -1 ||
                            edge.link_options.max_inflight_total != -1)) ||
              edge.link_options.max_inflight_per_stream < -1 ||
              edge.link_options.max_inflight_total < -1)
            throw std::invalid_argument("edge has incompatible link settings");
        }
        parsed_edges.push_back(std::move(edge));
      } catch (const std::invalid_argument& e) {
        const std::string reason = "edge_index=" + std::to_string(i) + ": " + e.what();
        if (fragment_index != CompositionGraph::kInvalid)
          model_error(fragment_index, reason);
        throw_io_error(error_codes::kIoParse, "Graph::load", path, reason, kModelLoadHint);
      }
    }

    std::vector<CompositionGraph::CompositionVertex> typed_vertices(nodes.size());
    if (!fragments.empty()) {
      std::vector<std::vector<std::size_t>> internal_edges(fragments.size());
      for (std::size_t i = 0; i < parsed_edges.size(); ++i) {
        const auto& edge = parsed_edges[i];
        const auto from = typed_owner(edge.from);
        const auto to = typed_owner(edge.to);
        if (from != CompositionGraph::kInvalid && from == to) {
          internal_edges[from].push_back(i);
          continue;
        }
        if (from != CompositionGraph::kInvalid && edge.from != fragments[from].plan.graph_end - 1)
          model_error(from,
                      "edge_index=" + std::to_string(i) + " leaves a non-boundary model node");
        if (to != CompositionGraph::kInvalid && edge.to != fragments[to].plan.graph_start)
          model_error(to, "edge_index=" + std::to_string(i) + " enters a non-boundary model node");
      }

      const auto adjacency = boundary_adjacency(nodes.size(), parsed_edges);
      std::vector<const runtime::FragmentPlan*> by_tail(nodes.size());
      for (const auto& f : fragments)
        if (f.typed)
          by_tail[f.plan.graph_end - 1] = &f.plan;
      std::vector<std::shared_ptr<Model>> models(fragments.size());

      const auto regenerate = [&](const auto& self, std::size_t index) -> void {
        if (models[index])
          return;
        auto& fragment = fragments[index];
        auto& plan = fragment.plan;
        auto& provenance = plan.provenance;
        const auto* predecessor = linked_model_predecessor(plan, adjacency, by_tail);
        const bool compatible =
            predecessor &&
            predecessor->provenance.model_source_path == provenance.model_source_path &&
            predecessor->provenance.model_options_json == provenance.model_options_json;
        if (fragment.continues_stage.value_or(false) && !compatible) {
          if (predecessor) {
            const char* field =
                predecessor->provenance.model_source_path != provenance.model_source_path
                    ? "source_path"
                    : "model_options";
            model_error(index, std::string("continues_model_stage conflicts with ") + field +
                                   " of the preceding model fragment (node_index=" +
                                   std::to_string(predecessor->graph_start) + ")");
          } else {
            model_error(index, "continues_model_stage requires a one-to-one edge from an advancing "
                               "model stage into node_index=" +
                                   std::to_string(plan.graph_start));
          }
        }
        if (compatible && fragment.continues_stage.value_or(true)) {
          const auto earlier = owner[predecessor->graph_start];
          self(self, earlier);
          models[index] = models[earlier];
        }
        try {
          if (!models[index])
            models[index] =
                std::make_shared<Model>(provenance.model_source_path, fragment.model_options);
        } catch (const NeatError& e) {
          rethrow_model_load_error(e, path, index, provenance.model_source_path);
        } catch (const std::exception& e) {
          model_error(index, "failed to rehydrate model fragment from source_path '" +
                                 provenance.model_source_path + "': " + e.what());
        }

        // Opaque legacy ranges carry metadata, not claims to executable stages.
        if (!fragment.typed) {
          plan.boundary_hints.emplace();
          if (!fragment.is_route() && fragment.stage != Model::Stage::Full)
            return;
        }
        auto& route = fragment.route_options;
        if (fragment.typed && fragment.is_route()) {
          route.include_input = string_field(*nodes[plan.graph_start].obj, "kind") == "Input";
          route.include_output = string_field(*nodes[plan.graph_end - 1].obj, "kind") == "Output";
        }
        Graph generated = [&] {
          try {
            if (fragment.is_route() || !fragment.typed)
              return internal::ModelAccess::build_graph_fragment(*models[index], route);
            return internal::ModelAccess::build_stage_graph_fragment(*models[index],
                                                                     *fragment.stage);
          } catch (const NeatError& e) {
            rethrow_model_load_error(e, path, index, provenance.model_source_path);
          } catch (const std::exception& e) {
            model_error(index, "failed to rehydrate model fragment from source_path '" +
                                   provenance.model_source_path + "': " + e.what());
          }
          throw std::logic_error("unreachable model graph rehydration");
        }();
        auto& generated_composition = *generated.composition_;
        if (!generated_composition.fragments.empty())
          plan.boundary_hints = std::move(generated_composition.fragments.front().boundary_hints);
        if (!fragment.typed)
          return;

        if (generated_composition.vertices.size() != plan.graph_end - plan.graph_start)
          model_error(index, "stage_role '" + provenance.model_stage_role + "' generated " +
                                 std::to_string(generated_composition.vertices.size()) +
                                 " nodes, saved range has " +
                                 std::to_string(plan.graph_end - plan.graph_start));
        provenance.model_plan_source =
            std::move(generated_composition.fragments.front().provenance.model_plan_source);

        const auto& expected = generated_composition.edges;
        if (expected.size() != internal_edges[index].size())
          model_error(index, "internal edge count differs from the generated model chain");
        // Preserve the generated order; edge order also determines linear lowering.
        for (std::size_t slot = 0; slot < expected.size(); ++slot) {
          const auto i = internal_edges[index][slot];
          const auto& edge = parsed_edges[i];
          if (expected[slot].from != edge.from - plan.graph_start ||
              expected[slot].to != edge.to - plan.graph_start || expected[slot].kind != edge.kind)
            model_error(index, "internal edge_index=" + std::to_string(i) +
                                   " does not match the generated model chain");
        }

        for (std::size_t local = 0; local < generated_composition.vertices.size(); ++local) {
          const auto at = plan.graph_start + local;
          auto vertex = std::move(generated_composition.vertices[local]);
          try {
            vertex.pipeline_node =
                checked_model_node(*nodes[at].obj, std::move(vertex.pipeline_node),
                                   vertex.input_allocation, static_cast<int>(at), transform);
          } catch (const std::exception& e) {
            model_error(index, "node_index=" + std::to_string(at) + ": " + e.what());
          }
          typed_vertices[at] = std::move(vertex);
        }
      };
      for (std::size_t i = 0; i < fragments.size(); ++i)
        regenerate(regenerate, i);

      std::unordered_map<std::size_t, std::unordered_map<std::string_view, std::size_t>>
          default_ingress;
      for (std::size_t i = 0; i < parsed_edges.size(); ++i) {
        const auto& edge = parsed_edges[i];
        const auto from = typed_owner(edge.from);
        const auto to = typed_owner(edge.to);
        if (from == to)
          continue;
        const auto check_endpoint = [&](std::size_t fragment_index, bool output) {
          if (fragment_index == CompositionGraph::kInvalid)
            return;
          const auto& fragment = fragments[fragment_index];
          if (edge.kind == CompositionEdgeKind::RuntimePort) {
            if ((output && edge.from_port != "out") || (!output && edge.to_port != "in"))
              model_error(fragment_index,
                          "invalid model runtime port on edge_index=" + std::to_string(i));
            return;
          }
          if (!edge.endpoint)
            return;
          const auto& name = output ? edge.endpoint->from_endpoint : edge.endpoint->to_endpoint;
          const auto& hints = *fragment.plan.boundary_hints;
          const auto& names = output ? hints.egress_endpoint_names : hints.ingress_endpoint_names;
          // An aggregate output without an explicit pool name may have had an older generated name.
          if (names.empty() ||
              (output && names.size() == 1 && fragment.route_options.buffer_name.empty()))
            return;
          const auto vertex = output ? edge.from : edge.to;
          const auto declared = string_field(*nodes[vertex].obj, "endpoint");
          if (name != declared && std::find(names.begin(), names.end(), name) == names.end())
            model_error(fragment_index, "edge_index=" + std::to_string(i) +
                                            " refers to unknown model endpoint '" + name + "'");
        };
        check_endpoint(from, true);
        check_endpoint(to, false);
        // Public composition promotes supported fan-in to realtime before saving.
        if (to != CompositionGraph::kInvalid && edge.endpoint &&
            edge.link_options.policy == GraphLinkPolicy::Default &&
            !dynamic_cast<const Output*>(typed_vertices[edge.to].get())) {
          const auto& name = edge.endpoint->to_endpoint;
          const auto [first, inserted] = default_ingress[edge.to].try_emplace(name, i);
          if (!inserted)
            model_error(to, "duplicate default ingress to '" + name +
                                "' (edge_index=" + std::to_string(i) +
                                ", first edge_index=" + std::to_string(first->second) + ")");
        }
      }
    }

    graph.composition_->vertices.reserve(nodes.size());
    graph.composition_->pipeline_vertex_by_identity.reserve(nodes.size());
    for (std::size_t idx = 0; idx < nodes.size(); ++idx) {
      auto node = std::move(typed_vertices[idx].pipeline_node);
      if (!node)
        node = load_unowned_node(*nodes[idx].obj, path, idx, transform);
      graph.composition_->append_unlinked_pipeline_vertex(node, "Graph::load");
      graph.composition_->vertices.back().input_allocation = typed_vertices[idx].input_allocation;
      graph.groups_.push_back(Graph::GroupMeta{
          .start = idx,
          .end = idx + 1U,
          .caps_behavior = node ? node->caps_behavior() : NodeCapsBehavior::Dynamic,
          .label = "",
      });
    }

    graph.composition_->endpoint_mode =
        std::any_of(parsed_edges.begin(), parsed_edges.end(), [](const auto& edge) {
          return edge.kind == CompositionEdgeKind::PublicEndpoint;
        });
    graph.composition_->edges = std::move(parsed_edges);
    for (std::size_t i = 0; i < fragments.size(); ++i) {
      auto& fragment = fragments[i].plan;
      try {
        graph.attach_fragment_boundary_hints_(fragment.graph_start, fragment.graph_end,
                                              std::move(*fragment.boundary_hints),
                                              std::move(fragment.provenance));
      } catch (const std::exception& e) {
        model_error(i, e.what());
      }
    }

    if (has_input_wrappers) {
      for (std::size_t i = 0; i < input_wrappers.size(); ++i) {
        const auto& wrapper = input_wrappers[i];
        if (!graph.composition_->is_input_only_range(wrapper.start, wrapper.end)) {
          input_wrapper_error(i, "range must contain only Input vertices");
        }
      }
      graph.composition_->named_fragments = std::move(input_wrappers);
    } else if (!graph.endpoint_name_.empty() && !graph.composition_->vertices.empty()) {
      graph.composition_->named_fragments.push_back(NamedFragment{
          .start = 0,
          .end = graph.composition_->vertices.size(),
          .name = graph.endpoint_name_,
          .user_named = true,
      });
    }
    graph.composition_->recompute_unique_tail();
    graph.mark_composition_changed();
    return graph;
  }

  const auto* version = object_field(*root.obj, "version");
  if (version && version->type == JsonValue::Type::Number && version->num == 2) {
    std::size_t index = 0;
    try {
      if (const auto* fragments = optional_array(*root.obj, "model_fragments")) {
        const auto& nodes = *it_nodes->second.arr;
        for (const auto& fragment : *fragments) {
          const auto& obj = checked_object(fragment, "model_fragments entry");
          const auto [start, end] = saved_model_range(obj, nodes.size());
          if (claims_typed_model(obj, nodes, start, end))
            throw std::invalid_argument("typed model definition requires an 'edges' array");
          ++index;
        }
      }
    } catch (const std::invalid_argument& e) {
      model_error(index, e.what());
    }
  }

  Graph sess;
  // Loaded fragments already carry any name transforms applied at save time.
  sess.opt_.element_name_prefix.clear();
  sess.opt_.element_name_suffix.clear();
  const auto& arr = *it_nodes->second.arr;
  for (size_t idx = 0; idx < arr.size(); ++idx) {
    const auto& n = arr[idx];
    if (n.type != JsonValue::Type::Object || !n.obj) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node entry must be object (node_index=" + std::to_string(idx) + ")");
    }
    const auto& nobj = *n.obj;

    const auto it_kind = nobj.find("kind");
    const auto it_label = nobj.find("label");
    const auto it_frag = nobj.find("fragment");
    const auto it_elems = nobj.find("elements");

    if (it_kind != nobj.end() && it_kind->second.type != JsonValue::Type::String) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node 'kind' must be string (node_index=" + std::to_string(idx) + ")");
    }
    if (it_label != nobj.end() && it_label->second.type != JsonValue::Type::String) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node 'label' must be string (node_index=" + std::to_string(idx) + ")");
    }
    if (it_frag != nobj.end() && it_frag->second.type != JsonValue::Type::String) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node 'fragment' must be string (node_index=" + std::to_string(idx) + ")");
    }
    if (it_elems != nobj.end() &&
        (it_elems->second.type != JsonValue::Type::Array || !it_elems->second.arr)) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node 'elements' must be array (node_index=" + std::to_string(idx) + ")");
    }

    std::string kind = (it_kind != nobj.end() && it_kind->second.type == JsonValue::Type::String)
                           ? it_kind->second.str
                           : "Gst";
    std::string label = (it_label != nobj.end() && it_label->second.type == JsonValue::Type::String)
                            ? it_label->second.str
                            : "";
    std::string fragment =
        (it_frag != nobj.end() && it_frag->second.type == JsonValue::Type::String)
            ? it_frag->second.str
            : "";

    std::vector<std::string> elements;
    if (it_elems != nobj.end() && it_elems->second.type == JsonValue::Type::Array &&
        it_elems->second.arr) {
      const auto& elems = *it_elems->second.arr;
      for (size_t eidx = 0; eidx < elems.size(); ++eidx) {
        const auto& e = elems[eidx];
        if (e.type != JsonValue::Type::String) {
          throw_io_error(error_codes::kIoParse, "Graph::load", path,
                         "node 'elements' entry must be string (node_index=" + std::to_string(idx) +
                             ", element_index=" + std::to_string(eidx) + ")");
        }
        elements.push_back(e.str);
      }
    }

    if (fragment.empty()) {
      throw_io_error(error_codes::kIoParse, "Graph::load", path,
                     "node fragment is empty (node_index=" + std::to_string(idx) + ", kind='" +
                         kind + "')",
                     "Ensure each node has a non-empty 'fragment' field.");
    }

    if (const auto raw_ingress = parse_video_sender_raw_ingress_json(nobj, path, idx);
        raw_ingress.has_value()) {
      sess.add(nodes::groups::internal::VideoSenderRawIngress(*raw_ingress));
    } else {
      sess.add(std::make_shared<ConfiguredNode>(kind, label, fragment, elements));
    }
  }

  return sess;
}

} // namespace simaai::neat
