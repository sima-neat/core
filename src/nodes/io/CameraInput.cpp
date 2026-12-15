#include "nodes/io/CameraInput.h"

#include "gst/GstHelpers.h"
#include "nodes/io/internal/CameraInputUsb.h"
#include "nodes/io/internal/UvcCamera.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/internal/ErrorUtil.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {
namespace {

std::string camera_upper(std::string v) {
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
  const std::string fmt = camera_upper(format);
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

// ---- USB (CameraTransport::USB) ----------------------------------------------------------------

constexpr internal::uvc::Caller kUsbCaller{"CameraInput", "camera_info", "CameraInfo"};
// UsbCameraInput's limit: its capture pool (queue_depth + 6 frames held downstream) holds at most
// 64 buffers (UsbCameraInput.cpp, kMaxCaptureBuffers and kHeldDownstream).
constexpr std::uint32_t kUsbMaxQueueDepth = 58;

bool usb_decoded(const std::string& format) {
  const std::string f = camera_upper(format);
  return f == "NV12" || f == "NV16";
}

std::invalid_argument usb_error(const std::string& what) {
  return std::invalid_argument("CameraInput: " + what);
}

void validate_usb_options(const CameraInputOptions& opt) {
  if (!opt.camera_name.has_value() || opt.camera_name->empty())
    throw usb_error("a USB camera needs camera_name, one of usb_camera_ids()");
  if (opt.width == 0 || opt.height == 0 || opt.framerate_num == 0 || opt.framerate_den == 0)
    throw usb_error("a USB camera needs a nonzero width, height and frame rate");
  constexpr auto limit = std::uint32_t(std::numeric_limits<int>::max());
  if (opt.width > limit || opt.height > limit || opt.framerate_num > limit ||
      opt.framerate_den > limit)
    throw usb_error("a USB camera's width, height and frame rate must each fit a signed 32-bit "
                    "integer");
  const std::string format = camera_upper(opt.format);
  if (format != "NV12" && format != "NV16" && format != "MJPEG" && format != "YUYV")
    throw usb_error("format '" + opt.format +
                    "' is not a USB camera format; use NV12 or NV16 (decoded JPEG), MJPEG or "
                    "YUYV");
  if (format == "YUYV" && (opt.width & 1U))
    throw usb_error("YUYV requires an even width");
  if (opt.allow_cpu_fallback)
    throw usb_error("allow_cpu_fallback applies to MIPI cameras; a USB camera captures into "
                    "device memory and never copies");
  if (opt.insert_queue && opt.queue_depth > kUsbMaxQueueDepth)
    throw usb_error("queue_depth is at most " + std::to_string(kUsbMaxQueueDepth) +
                    " for a USB camera");
}

void validate_transport(const CameraInputOptions& opt) {
  if (opt.transport != CameraTransport::MIPI && opt.transport != CameraTransport::USB)
    throw usb_error("transport must be CameraTransport::MIPI or CameraTransport::USB");
}

// The UsbCameraInput options of the same camera and capture (validated options).
UsbCameraInputOptions uvc_options(const CameraInputOptions& opt) {
  UsbCameraInputOptions out;
  out.camera_name = opt.camera_name.value_or(std::string());
  out.width = opt.width;
  out.height = opt.height;
  out.framerate_num = opt.framerate_num;
  out.framerate_den = opt.framerate_den;
  out.buffer_name = opt.buffer_name.empty() ? std::string("camera") : opt.buffer_name;
  out.insert_queue = opt.insert_queue;
  out.leaky_queue = opt.leaky_queue;
  out.queue_depth = opt.queue_depth;
  out.format = camera_upper(opt.format) == "YUYV" ? UsbCameraFormat::YUYV : UsbCameraFormat::MJPEG;
  return out;
}

// Find the camera of validated USB options and check its mode, as usb_camera_info does.
CameraInfo probe_usb_camera(const CameraInputOptions& opt) {
  const UsbCameraInputOptions uvc = uvc_options(opt);
  const auto ids = internal::uvc::camera_ids(internal::uvc::list_nodes());
  if (std::find(ids.begin(), ids.end(), uvc.camera_name) == ids.end()) {
    std::string connected;
    for (const auto& id : ids)
      connected += (connected.empty() ? "" : ", ") + id;
    throw std::runtime_error("CameraInput: no USB camera with ID '" + uvc.camera_name +
                             "'; connected: " + (connected.empty() ? "none" : connected));
  }
  const auto camera = internal::uvc::resolve_camera(uvc, uvc.format, "/sys", kUsbCaller);
  return {.device = camera.device,
          .decoded_format = camera.sampling,
          .node_index = camera.index,
          .format = uvc.format,
          .row_stride = camera.row_stride,
          .storage_bytes = camera.storage_bytes,
          .color = camera.color,
          .colorimetry = camera.colorimetry,
          .width = opt.width,
          .height = opt.height,
          .framerate_num = opt.framerate_num,
          .framerate_den = opt.framerate_den};
}

// A decoded format must be the layout the camera's JPEGs decode to: the decoder keeps the chroma.
void check_decoded_format(const CameraInputOptions& opt, const CameraInfo& info) {
  if (!usb_decoded(opt.format))
    return;
  const bool nv16 = info.decoded_format == FormatTag::NV16;
  if (!nv16 && info.decoded_format != FormatTag::NV12)
    return;
  const std::string decodes_to = nv16 ? "NV16" : "NV12";
  if (camera_upper(opt.format) == decodes_to)
    return;
  throw std::runtime_error("CameraInput: USB camera '" + opt.camera_name.value_or("") + "' sends " +
                           (nv16 ? "4:2:2" : "4:2:0") + " JPEGs, which decode to " + decodes_to +
                           "; set format to \"" + decodes_to + "\"");
}

// That `info` is camera_info()'s for validated USB options `opt`, without opening anything. The
// Graph build confirms the device; the runtime compares stride and size with the driver again.
void check_usb_info(const CameraInputOptions& opt, const CameraInfo& info) {
  const bool yuyv = camera_upper(opt.format) == "YUYV";
  if (info.format != (yuyv ? UsbCameraFormat::YUYV : UsbCameraFormat::MJPEG))
    throw usb_error("capture info format does not match opt.format; call camera_info with these "
                    "options");
  const bool decoded_matches =
      yuyv ? info.decoded_format == FormatTag::YUYV
           : info.decoded_format == FormatTag::NV12 || info.decoded_format == FormatTag::NV16;
  if (!decoded_matches)
    throw usb_error("capture info format does not match the selected mode; call camera_info again");
  if (opt.width != info.width || opt.height != info.height ||
      opt.framerate_num != info.framerate_num || opt.framerate_den != info.framerate_den)
    throw usb_error("capture info describes another mode; call camera_info again");
  if (!yuyv)
    return;
  if (info.row_stride < std::uint64_t(opt.width) * 2 ||
      info.storage_bytes <
          std::uint64_t(opt.height - 1) * info.row_stride + std::uint64_t(opt.width) * 2 ||
      info.colorimetry.empty())
    throw usb_error("invalid YUYV capture info; call camera_info again");
}

std::string camera_caps_string(const CameraInputOptions& opt) {
  std::ostringstream caps;
  caps << "video/x-raw";
  caps << ",format=" << camera_upper(opt.format);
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
  // The one refusal on the GStreamer backend's path: it does not carry a USB CameraInput. A
  // process on the Dataflow backend asks this text only to describe the graph (describe_backend).
  if (opt.transport == CameraTransport::USB) {
    if (session_build_without_gstreamer())
      return internal::camera::usb_camera_input_description(opt);
    pipeline_internal::error_util::throw_session_error(
        error_codes::kPipelineShape,
        "CameraInput '" + opt.camera_name.value_or("") +
            "': a USB camera (CameraTransport::USB) runs on the Dataflow backend only.",
        {},
        "On the GStreamer backend use nodes::UsbCameraInput with the same camera ID, or select "
        "the Dataflow backend (neat/runtime.h: set_backend).");
  }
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

// A USB camera takes no capture-buffer count; the rest is checked by CameraInput's constructor.
CameraInputOptions checked_for_capture(CameraInputOptions opt, std::uint32_t capture_buffer_count) {
  if (opt.transport == CameraTransport::USB && capture_buffer_count > 0)
    throw usb_error("capture_buffer_count applies to MIPI cameras");
  return opt;
}

// CameraInput with a capture-buffer count (MIPI) or a CameraInfo (USB).
class CameraInputCaptureNode final : public Node, public OutputSpecProvider {
public:
  CameraInputCaptureNode(CameraInputOptions opt, std::uint32_t capture_buffer_count,
                         std::optional<CameraInfo> info = std::nullopt)
      : base_(checked_for_capture(std::move(opt), capture_buffer_count)),
        capture_buffer_count_(capture_buffer_count), info_(std::move(info)) {
    validate_capture_buffer_count(capture_buffer_count_);
  }

  const CameraInputOptions& options() const {
    return base_.options();
  }
  const CameraInfo* info() const {
    return info_ ? &*info_ : nullptr;
  }
  std::uint32_t capture_buffer_count() const {
    return capture_buffer_count_;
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
  std::optional<CameraInfo> info_;
};

} // namespace

CameraInput::CameraInput(CameraInputOptions opt) : opt_(std::move(opt)) {
  validate_transport(opt_);
  if (opt_.transport == CameraTransport::USB) {
    if (opt_.buffer_name.empty())
      opt_.buffer_name = "camera";
    validate_usb_options(opt_);
    return;
  }
  if (opt_.format.empty())
    opt_.format = "NV12";
  if (opt_.framerate_den == 0)
    opt_.framerate_den = 1;
  if (opt_.buffer_name.empty())
    opt_.buffer_name = "camera";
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
  if (opt_.transport == CameraTransport::USB)
    return {}; // Its elements are the backend's own.
  std::vector<std::string> names{camera_src_name(node_index), camera_caps_name(node_index),
                                 camera_bridge_name(node_index)};
  if (opt_.insert_queue) {
    names.push_back(camera_queue_name(node_index));
  }
  return names;
}

OutputSpec CameraInput::output_spec(const OutputSpec& /*input*/) const {
  OutputSpec out;
  if (opt_.transport == CameraTransport::USB) {
    const std::string format = camera_upper(opt_.format);
    const bool jpeg = format == "MJPEG";
    out.payload_type = jpeg ? PayloadType::Encoded : PayloadType::Image;
    out.media_type = jpeg ? "image/jpeg" : "video/x-raw";
    out.format = jpeg ? "JPEG" : format == "YUYV" ? "YUY2" : format;
    out.width = static_cast<int>(opt_.width);
    out.height = static_cast<int>(opt_.height);
    out.fps_num = static_cast<int>(opt_.framerate_num);
    out.fps_den = static_cast<int>(opt_.framerate_den);
    if (!jpeg) {
      out.memory = "SimaAI";
      out.dtype = "UInt8";
      out.layout = format == "YUYV" ? "HWC" : "Planar";
      out.depth = format == "YUYV" ? 2 : 3; // YUYV: packed storage bytes per pixel.
      out.byte_size = expected_byte_size(out);
    }
    out.certainty = SpecCertainty::Hint;
    out.note = jpeg               ? "USB camera input, JPEG frames"
               : format == "YUYV" ? "USB camera input, packed YUYV frames"
                                  : "USB camera input, decoded JPEG frames";
    return out;
  }
  out.payload_type = PayloadType::Image;
  out.media_type = "video/x-raw";
  out.format = camera_upper(opt_.format);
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

CameraInfo camera_info(const CameraInputOptions& opt) {
  validate_transport(opt);
  if (opt.transport != CameraTransport::USB)
    throw usb_error("camera_info() checks a USB camera; set transport to CameraTransport::USB");
  CameraInputOptions checked = opt;
  if (checked.buffer_name.empty())
    checked.buffer_name = "camera";
  validate_usb_options(checked);
  return probe_usb_camera(checked);
}

namespace internal::camera {

const CameraInputOptions* camera_input_options(const Node& node) {
  if (const auto* camera = dynamic_cast<const simaai::neat::CameraInput*>(&node))
    return &camera->options();
  if (const auto* capture = dynamic_cast<const CameraInputCaptureNode*>(&node))
    return &capture->options();
  return nullptr;
}

std::uint32_t camera_input_capture_buffer_count(const Node& node) {
  const auto* capture = dynamic_cast<const CameraInputCaptureNode*>(&node);
  return capture ? capture->capture_buffer_count() : 0U;
}

const CameraInputOptions* usb_camera_input_options(const Node& node) {
  const CameraInputOptions* opt = camera_input_options(node);
  return opt && opt->transport == CameraTransport::USB ? opt : nullptr;
}

const CameraInfo* usb_camera_input_info(const Node& node) {
  const auto* capture = dynamic_cast<const CameraInputCaptureNode*>(&node);
  return capture && capture->options().transport == CameraTransport::USB ? capture->info()
                                                                         : nullptr;
}

CameraInfo resolve_usb_camera_input(const CameraInputOptions& opt, const CameraInfo* info) {
  validate_usb_options(opt);
  if (!info) {
    CameraInfo found = probe_usb_camera(opt);
    check_decoded_format(opt, found);
    return found;
  }
  check_usb_info(opt, *info);
  check_decoded_format(opt, *info);
  (void)internal::uvc::camera_from_info(*opt.camera_name, *info, "/sys", kUsbCaller);
  return *info;
}

std::string usb_camera_input_description(const CameraInputOptions& opt) {
  return "CameraInput (USB) '" + opt.camera_name.value_or("") +
         "': carried by the Dataflow backend only";
}

} // namespace internal::camera

} // namespace simaai::neat

namespace simaai::neat::nodes {

std::shared_ptr<simaai::neat::Node> CameraInput(simaai::neat::CameraInputOptions opt) {
  return std::make_shared<simaai::neat::CameraInput>(std::move(opt));
}

std::shared_ptr<simaai::neat::Node> CameraInput(simaai::neat::CameraInputOptions opt,
                                                const simaai::neat::CameraInfo& info) {
  if (opt.transport != simaai::neat::CameraTransport::USB)
    throw std::invalid_argument(
        "CameraInput: a CameraInfo describes a USB camera; set transport to CameraTransport::USB");
  auto node = std::make_shared<CameraInputCaptureNode>(std::move(opt), 0U, info);
  check_usb_info(node->options(), info);
  return node;
}

std::shared_ptr<simaai::neat::Node>
CameraInputWithCaptureBuffers(simaai::neat::CameraInputOptions opt,
                              std::uint32_t capture_buffer_count) {
  return std::make_shared<CameraInputCaptureNode>(std::move(opt), capture_buffer_count);
}

} // namespace simaai::neat::nodes
