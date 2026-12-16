#include "nodes/io/CameraInput.h"

#include "contracts/ConfigurationError.h"
#include "gst/GstHelpers.h"
#include "gst/internal/ElementCapability.h"

#include <gst/gst.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {
namespace {

std::string upper_copy(std::string v) {
  std::transform(v.begin(), v.end(), v.begin(),
                 [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
  return v;
}

std::string gst_quote(const std::string& value) {
  std::string out;
  out.reserve(value.size() + 2);
  out.push_back('"');
  for (char ch : value) {
    if (ch == '\\' || ch == '"')
      out.push_back('\\');
    out.push_back(ch);
  }
  out.push_back('"');
  return out;
}

std::string camera_src_name(int node_index) {
  return "n" + std::to_string(node_index) + "_camera_src";
}

std::string camera_caps_name(int node_index) {
  return "n" + std::to_string(node_index) + "_camera_caps";
}

std::string camera_queue_name(int node_index) {
  return "n" + std::to_string(node_index) + "_camera_queue";
}

std::string camera_bridge_name(int node_index) {
  return "n" + std::to_string(node_index) + "_camera_bridge";
}

std::uint64_t camera_expected_frame_bytes(std::uint32_t width, std::uint32_t height,
                                          const std::string& format) {
  if (width == 0 || height == 0)
    return 0;
  const std::uint64_t pixels = static_cast<std::uint64_t>(width) * height;
  const std::string fmt = upper_copy(format);
  if (fmt == "NV12" || fmt == "I420")
    return pixels * 3U / 2U;
  if (fmt == "RGB" || fmt == "BGR")
    return pixels * 3U;
  if (fmt == "GRAY" || fmt == "GRAY8")
    return pixels;
  if (fmt == "YUYV" || fmt == "UYVY")
    return pixels * 2U;
  return 0;
}

bool libcamerasrc_property_exists(const char* property_name) {
  return element_property_exists("libcamerasrc", property_name);
}

void validate_capture_buffer_count(std::uint32_t capture_buffer_count) {
  if (capture_buffer_count > 128U)
    throw std::invalid_argument(
        "CameraInput capture_buffer_count exceeds Neat's 128-buffer provider limit");
}

// Shortest text that reads back as the same float, independent of the locale.
std::string float_text(float value) {
  char buffer[32];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  return std::string(buffer, result.ptr);
}

const char* bool_text(bool value) {
  return value ? "true" : "false";
}

std::string color_gains_text(const std::pair<float, float>& gains) {
  return "(" + float_text(gains.first) + ", " + float_text(gains.second) + ")";
}

bool has_camera_controls(const CameraInputOptions& opt) {
  return opt.auto_exposure || opt.auto_white_balance || opt.exposure_time_us || opt.analogue_gain ||
         opt.digital_gain || opt.color_gains;
}

// A manual value is refused unless its automatic mode is explicitly off: Neat never turns a
// mode off on the application's behalf.
void require_manual_mode(const std::string& field, const std::string& value, const char* mode_field,
                         const std::optional<bool>& mode) {
  if (mode.has_value() && !*mode)
    return;
  contracts::throw_invalid_option("CameraInput: " + field + "=" + value + " requires " +
                                  mode_field + "=false (got " + (mode ? "true" : "unset") +
                                  "); set " + mode_field + "=false or unset " + field);
}

void validate_gain(const char* field, const std::optional<float>& gain,
                   const std::optional<bool>& auto_exposure) {
  if (!gain)
    return;
  if (!std::isfinite(*gain) || *gain < 1.0F)
    contracts::throw_invalid_option(std::string("CameraInput: ") + field + "=" + float_text(*gain) +
                                    " is out of range; use a finite gain of at least 1");
  require_manual_mode(field, float_text(*gain), "auto_exposure", auto_exposure);
}

void validate_camera_controls(const CameraInputOptions& opt) {
  if (opt.exposure_time_us) {
    const std::string value = std::to_string(*opt.exposure_time_us);
    if (*opt.exposure_time_us <= 0)
      contracts::throw_invalid_option("CameraInput: exposure_time_us=" + value +
                                      " is out of range; use a positive time in microseconds");
    require_manual_mode("exposure_time_us", value, "auto_exposure", opt.auto_exposure);
  }
  validate_gain("analogue_gain", opt.analogue_gain, opt.auto_exposure);
  validate_gain("digital_gain", opt.digital_gain, opt.auto_exposure);
  if (opt.color_gains) {
    const auto [red, blue] = *opt.color_gains;
    const std::string value = color_gains_text(*opt.color_gains);
    if (!std::isfinite(red) || !std::isfinite(blue) || red < 0.0F || blue < 0.0F)
      contracts::throw_invalid_option("CameraInput: color_gains=" + value +
                                      " is out of range; use finite, nonnegative red and blue "
                                      "gains");
    require_manual_mode("color_gains", value, "auto_white_balance", opt.auto_white_balance);
  }
}

struct OwnedValue {
  explicit OwnedValue(GType type) {
    g_value_init(&value, type);
  }
  ~OwnedValue() {
    g_value_unset(&value);
  }
  OwnedValue(const OwnedValue&) = delete;
  OwnedValue& operator=(const OwnedValue&) = delete;
  GValue value = G_VALUE_INIT;
};

// libcamerasrc only warns about a value it cannot take and capture goes on, so a requested
// control the installed plugin cannot hold as typed is refused before the graph is built.
void require_libcamerasrc_controls(const CameraInputOptions& opt) {
  if (!has_camera_controls(opt))
    return;
  const internal::ElementClassRef klass("libcamerasrc");
  if (!klass.get())
    contracts::throw_plugin_missing("CameraInput: libcamerasrc is not available to apply camera "
                                    "controls; install the libcamera GStreamer plugin or unset "
                                    "the camera controls");
  const auto require_settable = [&klass](const char* field, const std::string& value,
                                         const char* property, const OwnedValue& typed) {
    const std::string problem =
        internal::property_assignment_problem(klass.get(), property, typed.value);
    if (!problem.empty())
      contracts::throw_property_invalid(std::string("CameraInput: ") + field + "=" + value +
                                        " cannot be set on libcamerasrc " + property + " (" +
                                        problem + "); unset " + field +
                                        " or install a libcamerasrc that accepts it");
  };
  const auto require_bool = [&require_settable](const char* field, bool value,
                                                const char* property) {
    OwnedValue typed(G_TYPE_BOOLEAN);
    g_value_set_boolean(&typed.value, value);
    require_settable(field, bool_text(value), property, typed);
  };
  const auto require_float = [&require_settable](const char* field, float value,
                                                 const char* property) {
    OwnedValue typed(G_TYPE_FLOAT);
    g_value_set_float(&typed.value, value);
    require_settable(field, float_text(value), property, typed);
  };
  if (opt.auto_exposure)
    require_bool("auto_exposure", *opt.auto_exposure, "ae-enable");
  if (opt.auto_white_balance)
    require_bool("auto_white_balance", *opt.auto_white_balance, "awb-enable");
  if (opt.exposure_time_us) {
    OwnedValue typed(G_TYPE_INT);
    g_value_set_int(&typed.value, *opt.exposure_time_us);
    require_settable("exposure_time_us", std::to_string(*opt.exposure_time_us), "exposure-time",
                     typed);
  }
  if (opt.analogue_gain)
    require_float("analogue_gain", *opt.analogue_gain, "analogue-gain");
  if (opt.digital_gain)
    require_float("digital_gain", *opt.digital_gain, "digital-gain");
  if (opt.color_gains) {
    OwnedValue typed(GST_TYPE_ARRAY);
    for (const float gain : {opt.color_gains->first, opt.color_gains->second}) {
      GValue element = G_VALUE_INIT;
      g_value_init(&element, G_TYPE_FLOAT);
      g_value_set_float(&element, gain);
      gst_value_array_append_and_take_value(&typed.value, &element);
    }
    require_settable("color_gains", color_gains_text(*opt.color_gains), "colour-gains", typed);
  }
}

// Only the controls the application set, so unset ones keep libcamera's behavior.
void append_camera_controls(std::ostringstream& ss, const CameraInputOptions& opt) {
  if (opt.auto_exposure)
    ss << " ae-enable=" << bool_text(*opt.auto_exposure);
  if (opt.auto_white_balance)
    ss << " awb-enable=" << bool_text(*opt.auto_white_balance);
  if (opt.exposure_time_us)
    ss << " exposure-time=" << std::to_string(*opt.exposure_time_us);
  if (opt.analogue_gain)
    ss << " analogue-gain=" << float_text(*opt.analogue_gain);
  if (opt.digital_gain)
    ss << " digital-gain=" << float_text(*opt.digital_gain);
  if (opt.color_gains)
    ss << " colour-gains="
       << gst_quote("<(float)" + float_text(opt.color_gains->first) + ",(float)" +
                    float_text(opt.color_gains->second) + ">");
}

std::string camera_caps_string(const CameraInputOptions& opt) {
  std::ostringstream caps;
  caps << "video/x-raw";
  caps << ",format=" << upper_copy(opt.format);
  if (opt.width > 0)
    caps << ",width=" << opt.width;
  if (opt.height > 0)
    caps << ",height=" << opt.height;
  if (opt.framerate_num > 0 && opt.framerate_den > 0)
    caps << ",framerate=" << opt.framerate_num << "/" << opt.framerate_den;
  return caps.str();
}

std::string camera_backend_fragment(const CameraInputOptions& opt, int node_index,
                                    std::uint32_t capture_buffer_count) {
  const std::string src_name = camera_src_name(node_index);
  const std::string caps_name = camera_caps_name(node_index);

  std::ostringstream ss;
  ss << "libcamerasrc name=" << src_name;
  if (capture_buffer_count > 0) {
    if (!libcamerasrc_property_exists("buffer-count")) {
      throw std::runtime_error(
          "CameraInput capture_buffer_count requires a libcamerasrc with the buffer-count "
          "property");
    }
    ss << " buffer-count=" << capture_buffer_count;
  }
  if (opt.camera_name.has_value() && !opt.camera_name->empty()) {
    ss << " camera-name=" << gst_quote(*opt.camera_name);
  }
  append_camera_controls(ss, opt);
  ss << " ! capsfilter name=" << caps_name << " caps=" << gst_quote(camera_caps_string(opt));

  // libcamerasrc captures into its own DMA-BUFs. The bridge, kept adjacent to the
  // source so it owns the ALLOCATION negotiation, forwards each frame's DMA-BUF
  // downstream as one memory; in strict mode it rejects any frame it would have
  // to copy. Scheduler's EV74 memory admission decides which exporters may reach the EV74.
  ss << " ! neatcamerabridge name=" << camera_bridge_name(node_index);
  ss << " buffer-name=" << gst_quote(opt.buffer_name);
  // Let the private bridge derive any fallback copy span from each
  // GstBuffer/GstVideoMeta. libcamera buffers may have padded strides or plane
  // offsets, so a tight width*height estimate would truncate later planes.
  ss << " copy-allowed=" << (opt.allow_cpu_fallback ? "true" : "false");

  if (opt.insert_queue) {
    ss << " ! queue name=" << camera_queue_name(node_index);
    if (opt.queue_depth > 0)
      ss << " max-size-buffers=" << opt.queue_depth;
    ss << " max-size-bytes=0 max-size-time=0";
    if (opt.leaky_queue)
      ss << " leaky=downstream";
  }

  return ss.str();
}

class CameraInputCaptureNode final : public Node, public OutputSpecProvider {
public:
  CameraInputCaptureNode(CameraInputOptions opt, std::uint32_t capture_buffer_count)
      : base_(std::move(opt)), capture_buffer_count_(capture_buffer_count) {
    validate_capture_buffer_count(capture_buffer_count_);
  }

  std::string kind() const override {
    return base_.kind();
  }
  std::string user_label() const override {
    return base_.user_label();
  }
  InputRole input_role() const override {
    return base_.input_role();
  }
  bool is_live_source() const override {
    return base_.is_live_source();
  }
  NodeCapsBehavior caps_behavior() const override {
    return base_.caps_behavior();
  }
  MemoryContract memory_contract() const override {
    return base_.memory_contract();
  }
  std::string buffer_name_hint(int node_index) const override {
    return base_.buffer_name_hint(node_index);
  }
  std::string backend_fragment(int node_index) const override {
    return camera_backend_fragment(base_.options(), node_index, capture_buffer_count_);
  }
  std::vector<std::string> element_names(int node_index) const override {
    return base_.element_names(node_index);
  }
  OutputSpec output_spec(const OutputSpec& input) const override {
    return base_.output_spec(input);
  }

private:
  CameraInput base_;
  std::uint32_t capture_buffer_count_;
};

} // namespace

CameraInput::CameraInput(CameraInputOptions opt) : opt_(std::move(opt)) {
  if (opt_.format.empty())
    opt_.format = "NV12";
  if (opt_.framerate_den == 0)
    opt_.framerate_den = 1;
  if (opt_.buffer_name.empty())
    opt_.buffer_name = "camera";
  validate_camera_controls(opt_);
  require_libcamerasrc_controls(opt_);
}

std::string CameraInput::user_label() const {
  if (opt_.camera_name.has_value() && !opt_.camera_name->empty())
    return *opt_.camera_name;
  return opt_.buffer_name;
}

std::string CameraInput::caps_string() const {
  return camera_caps_string(opt_);
}

std::string CameraInput::buffer_name_hint(int /*node_index*/) const {
  return opt_.buffer_name;
}

std::string CameraInput::backend_fragment(int node_index) const {
  return camera_backend_fragment(opt_, node_index, 0);
}

std::vector<std::string> CameraInput::element_names(int node_index) const {
  std::vector<std::string> names{camera_src_name(node_index), camera_caps_name(node_index),
                                 camera_bridge_name(node_index)};
  if (opt_.insert_queue) {
    names.push_back(camera_queue_name(node_index));
  }
  return names;
}

OutputSpec CameraInput::output_spec(const OutputSpec& /*input*/) const {
  OutputSpec out;
  out.payload_type = PayloadType::Image;
  out.media_type = "video/x-raw";
  out.format = upper_copy(opt_.format);
  out.width = static_cast<int>(opt_.width);
  out.height = static_cast<int>(opt_.height);
  out.fps_num = static_cast<int>(opt_.framerate_num);
  out.fps_den = static_cast<int>(opt_.framerate_den);
  out.memory = "SimaAI";
  out.dtype = "UInt8";
  if (out.format == "RGB" || out.format == "BGR") {
    out.layout = "HWC";
    out.depth = 3;
  } else if (out.format == "GRAY" || out.format == "GRAY8") {
    out.layout = "HW";
    out.depth = 1;
  } else if (out.format == "NV12" || out.format == "NV16" || out.format == "I420") {
    out.layout = "Planar";
    out.depth = 3;
  }
  out.certainty = SpecCertainty::Hint;
  out.note = opt_.allow_cpu_fallback
                 ? "libcamerasrc camera input with negotiated Neat allocation and CPU fallback"
                 : "libcamerasrc camera input with negotiated strict Neat zero-copy";
  out.byte_size = expected_byte_size(out);
  if (out.byte_size == 0) {
    out.byte_size =
        static_cast<std::size_t>(camera_expected_frame_bytes(opt_.width, opt_.height, opt_.format));
  }
  return out;
}

} // namespace simaai::neat

namespace simaai::neat::nodes {

std::shared_ptr<simaai::neat::Node> CameraInput(simaai::neat::CameraInputOptions opt) {
  return std::make_shared<simaai::neat::CameraInput>(std::move(opt));
}

std::shared_ptr<simaai::neat::Node>
CameraInputWithCaptureBuffers(simaai::neat::CameraInputOptions opt,
                              std::uint32_t capture_buffer_count) {
  return std::make_shared<CameraInputCaptureNode>(std::move(opt), capture_buffer_count);
}

} // namespace simaai::neat::nodes
