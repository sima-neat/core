#include "gst/GstInit.h"
#include "gst/GstHelpers.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/Input.h"
#include "nodes/sima/ImageTransform.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/EncodedSampleUtil.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorAdapters.h"
#include "asset_utils.h"
#include "test_utils.h"
#include "support/legacy_input_memory_policy.h"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <simaai/scheduler/client/dma_memory.h>

#include <gst/gst.h>
#include <gst/video/video.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {

using simaai::neat::FormatTag;
using simaai::neat::ImageSpec;
using simaai::neat::InputMemoryPolicy;
using simaai::neat::Sample;
using simaai::neat::Tensor;

struct TestGeometry {
  int width = 640;
  int height = 360;
};

TestGeometry g_geometry;

constexpr int kFps = 30;
constexpr int kFramesPerScenario = 6;
constexpr int kMinimumDecodedFrames = 3;
constexpr int kReceiverTimeoutMs = 15000;
constexpr int kScenarioSkippedExitCode = 77;
constexpr double kMinimumPsnrDb = 18.0;
constexpr std::uint8_t kPaddingSentinel = 0xD3;
constexpr std::string_view kDirectIngressKind = "VideoSenderRawIngress[direct_nv12]";
constexpr std::string_view kFallbackIngressKind = "VideoSenderRawIngress[convert_to_nv12]";
constexpr std::array<const char*, 17> kAggregateScenarioNames{{
    "system_nv12_tight",
    "system_nv12_padded",
    "auto_nv12",
    "ev74_nv12",
    "system_i420_tight",
    "system_i420_padded",
    "system_rgb",
    "system_bgr",
    "system_gray8",
    "plugin_padded_nv12_system",
    "plugin_padded_nv12_sima",
    "plugin_padded_i420_system",
    "plugin_padded_i420_sima",
    "encoded_h264_passthrough",
    "encoded_h265_passthrough",
    "native_h264_to_h264",
    "native_h265_to_h264",
}};

struct GstElementUnref {
  void operator()(GstElement* element) const {
    if (element) {
      gst_element_set_state(element, GST_STATE_NULL);
      gst_object_unref(element);
    }
  }
};

struct GstSampleUnref {
  void operator()(GstSample* sample) const {
    if (sample) {
      gst_sample_unref(sample);
    }
  }
};

struct GstObjectUnref {
  template <typename T> void operator()(T* object) const {
    if (object) {
      gst_object_unref(object);
    }
  }
};

using GstElementPtr = std::unique_ptr<GstElement, GstElementUnref>;
using GstSamplePtr = std::unique_ptr<GstSample, GstSampleUnref>;
template <typename T> using GstObjectPtr = std::unique_ptr<T, GstObjectUnref>;

class ScopedFileRemoval {
public:
  explicit ScopedFileRemoval(std::filesystem::path path) : path_(std::move(path)) {}
  ~ScopedFileRemoval() {
    std::error_code ignored;
    std::filesystem::remove(path_, ignored);
  }

  ScopedFileRemoval(const ScopedFileRemoval&) = delete;
  ScopedFileRemoval& operator=(const ScopedFileRemoval&) = delete;

private:
  std::filesystem::path path_;
};

struct RawFrame {
  FormatTag format = FormatTag::Auto;
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> bytes;
};

enum class Topology {
  Linear,
  Connected,
  Fanout,
};

struct RawScenario {
  const char* name;
  FormatTag format;
  InputMemoryPolicy memory;
  int row_padding;
  bool expect_direct;
  Topology topology = Topology::Linear;
  bool save_load = false;
};

struct MappedPlaneLayout {
  std::array<std::size_t, GST_VIDEO_MAX_PLANES> offsets{};
  std::array<int, GST_VIDEO_MAX_PLANES> strides{};
  std::array<int, GST_VIDEO_MAX_PLANES> row_bytes{};
  std::array<int, GST_VIDEO_MAX_PLANES> rows{};
  guint plane_count = 0;
  std::size_t total_bytes = 0;
};

std::string gst_format(FormatTag format) {
  switch (format) {
  case FormatTag::RGB:
    return "RGB";
  case FormatTag::BGR:
    return "BGR";
  case FormatTag::GRAY8:
    return "GRAY8";
  case FormatTag::NV12:
    return "NV12";
  case FormatTag::I420:
    return "I420";
  default:
    throw std::invalid_argument("unsupported raw test format");
  }
}

ImageSpec::PixelFormat pixel_format(FormatTag format) {
  switch (format) {
  case FormatTag::RGB:
    return ImageSpec::PixelFormat::RGB;
  case FormatTag::BGR:
    return ImageSpec::PixelFormat::BGR;
  case FormatTag::GRAY8:
    return ImageSpec::PixelFormat::GRAY8;
  case FormatTag::NV12:
    return ImageSpec::PixelFormat::NV12;
  case FormatTag::I420:
    return ImageSpec::PixelFormat::I420;
  default:
    return ImageSpec::PixelFormat::UNKNOWN;
  }
}

GstVideoFormat video_format(FormatTag format) {
  switch (format) {
  case FormatTag::RGB:
    return GST_VIDEO_FORMAT_RGB;
  case FormatTag::BGR:
    return GST_VIDEO_FORMAT_BGR;
  case FormatTag::GRAY8:
    return GST_VIDEO_FORMAT_GRAY8;
  case FormatTag::NV12:
    return GST_VIDEO_FORMAT_NV12;
  case FormatTag::I420:
    return GST_VIDEO_FORMAT_I420;
  default:
    return GST_VIDEO_FORMAT_UNKNOWN;
  }
}

std::string raw_caps(FormatTag format, int width = -1, int height = -1, int fps_n = kFps,
                     int fps_d = 1) {
  if (width <= 0) {
    width = g_geometry.width;
  }
  if (height <= 0) {
    height = g_geometry.height;
  }
  std::ostringstream caps;
  caps << "video/x-raw,format=(string)" << gst_format(format) << ",width=(int)" << width
       << ",height=(int)" << height << ",framerate=(fraction)" << fps_n << "/" << fps_d;
  return caps.str();
}

bool encoder_supports_layout_aware_input() {
  GstObjectPtr<GstElementFactory> factory(gst_element_factory_find("neatencoder"));
  require(factory != nullptr, "required GStreamer factory is unavailable: neatencoder");
  GstObjectPtr<GstPluginFeature> loaded(gst_plugin_feature_load(GST_PLUGIN_FEATURE(factory.get())));
  require(loaded != nullptr, "failed to load the neatencoder plugin");

  GstElementPtr encoder(gst_element_factory_create(GST_ELEMENT_FACTORY(loaded.get()), nullptr));
  require(encoder != nullptr, "failed to instantiate neatencoder");
  GParamSpec* capability =
      g_object_class_find_property(G_OBJECT_GET_CLASS(encoder.get()), "input-layout-aware");

  std::string plugin_path = "<unknown>";
  if (GstObjectPtr<GstPlugin> plugin(gst_plugin_feature_get_plugin(loaded.get())); plugin) {
    if (const gchar* filename = gst_plugin_get_filename(plugin.get())) {
      plugin_path = filename;
    }
  }

  // Core must remain compatible with the pre-fix plugin: absence of the
  // capability selects the converter fallback rather than failing the run.
  if (capability == nullptr) {
    std::cout << "[INFO] neatencoder=" << plugin_path
              << " input-layout-aware=<absent>; testing compatibility fallback\n";
    return false;
  }
  require(G_PARAM_SPEC_VALUE_TYPE(capability) == G_TYPE_BOOLEAN &&
              (capability->flags & G_PARAM_READABLE) != 0,
          "neatencoder input-layout-aware capability is not a readable boolean");
  gboolean layout_aware = FALSE;
  g_object_get(encoder.get(), "input-layout-aware", &layout_aware, nullptr);
  std::cout << "[INFO] neatencoder=" << plugin_path
            << " input-layout-aware=" << (layout_aware ? "true" : "false") << "\n";
  return layout_aware;
}

GstElementPtr parse_pipeline(const std::string& launch, const std::string& context) {
  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch(launch.c_str(), &error);
  if (!pipeline) {
    const std::string detail = error && error->message ? error->message : "unknown parse error";
    if (error) {
      g_error_free(error);
    }
    throw std::runtime_error(context + ": failed to create pipeline: " + detail);
  }
  if (error) {
    g_error_free(error);
  }
  return GstElementPtr(pipeline);
}

GstElement* required_element(GstElement* pipeline, const char* name, const std::string& context) {
  GstElement* element = gst_bin_get_by_name(GST_BIN(pipeline), name);
  if (!element) {
    throw std::runtime_error(context + ": missing element " + name);
  }
  return element;
}

void start_pipeline(GstElement* pipeline, const std::string& context) {
  require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          context + ": failed to enter PLAYING");
  GstState state = GST_STATE_NULL;
  GstState pending = GST_STATE_NULL;
  const GstStateChangeReturn result =
      gst_element_get_state(pipeline, &state, &pending, 3 * GST_SECOND);
  require(result != GST_STATE_CHANGE_FAILURE, context + ": asynchronous state change failed");
}

std::string bus_error(GstElement* pipeline) {
  GstBus* bus = gst_element_get_bus(pipeline);
  if (!bus) {
    return {};
  }
  GstMessage* message = gst_bus_pop_filtered(bus, GST_MESSAGE_ERROR);
  gst_object_unref(bus);
  if (!message) {
    return {};
  }

  GError* error = nullptr;
  gchar* debug = nullptr;
  gst_message_parse_error(message, &error, &debug);
  std::string text = error && error->message ? error->message : "unknown GStreamer error";
  if (debug && *debug) {
    text += " (" + std::string(debug) + ")";
  }
  if (error) {
    g_error_free(error);
  }
  g_free(debug);
  gst_message_unref(message);
  return text;
}

MappedPlaneLayout tight_layout(FormatTag format, int width, int height, int row_padding = 0) {
  MappedPlaneLayout layout;
  switch (format) {
  case FormatTag::RGB:
  case FormatTag::BGR:
    layout.plane_count = 1;
    layout.row_bytes[0] = width * 3;
    layout.rows[0] = height;
    break;
  case FormatTag::GRAY8:
    layout.plane_count = 1;
    layout.row_bytes[0] = width;
    layout.rows[0] = height;
    break;
  case FormatTag::NV12:
    layout.plane_count = 2;
    layout.row_bytes[0] = width;
    layout.row_bytes[1] = width;
    layout.rows[0] = height;
    layout.rows[1] = height / 2;
    break;
  case FormatTag::I420:
    layout.plane_count = 3;
    layout.row_bytes[0] = width;
    layout.row_bytes[1] = width / 2;
    layout.row_bytes[2] = width / 2;
    layout.rows[0] = height;
    layout.rows[1] = height / 2;
    layout.rows[2] = height / 2;
    break;
  default:
    throw std::invalid_argument("unsupported raw test layout");
  }

  std::size_t cursor = 0;
  for (guint plane = 0; plane < layout.plane_count; ++plane) {
    const int plane_padding =
        (format == FormatTag::I420 && plane > 0) ? row_padding / 2 : row_padding;
    layout.offsets[plane] = cursor;
    layout.strides[plane] = layout.row_bytes[plane] + plane_padding;
    cursor += static_cast<std::size_t>(layout.strides[plane]) *
              static_cast<std::size_t>(layout.rows[plane]);
  }
  layout.total_bytes = cursor;
  return layout;
}

void add_video_meta(GstBuffer* buffer, FormatTag format, int width, int height,
                    const MappedPlaneLayout& layout, const std::string& context) {
  gsize offsets[GST_VIDEO_MAX_PLANES] = {};
  gint strides[GST_VIDEO_MAX_PLANES] = {};
  for (guint plane = 0; plane < layout.plane_count; ++plane) {
    offsets[plane] = layout.offsets[plane];
    strides[plane] = layout.strides[plane];
  }
  require(gst_buffer_add_video_meta_full(buffer, GST_VIDEO_FRAME_FLAG_NONE, video_format(format),
                                         static_cast<guint>(width), static_cast<guint>(height),
                                         layout.plane_count, offsets, strides) != nullptr,
          context + ": failed to attach GstVideoMeta");
}

RawFrame tight_frame_from_sample(GstSample* sample, FormatTag expected,
                                 const std::string& context) {
  require(sample != nullptr, context + ": missing sample");
  GstCaps* caps = gst_sample_get_caps(sample);
  GstBuffer* buffer = gst_sample_get_buffer(sample);
  require(caps != nullptr && buffer != nullptr, context + ": incomplete sample");

  GstVideoInfo info{};
  require(gst_video_info_from_caps(&info, caps), context + ": invalid video caps");
  require(GST_VIDEO_INFO_FORMAT(&info) == video_format(expected),
          context + ": unexpected output format");

  GstVideoFrame frame{};
  require(gst_video_frame_map(&frame, &info, buffer, GST_MAP_READ),
          context + ": failed to map video frame");

  RawFrame out;
  out.format = expected;
  out.width = GST_VIDEO_INFO_WIDTH(&info);
  out.height = GST_VIDEO_INFO_HEIGHT(&info);
  const MappedPlaneLayout layout = tight_layout(expected, out.width, out.height);
  out.bytes.resize(layout.total_bytes);
  for (guint plane = 0; plane < layout.plane_count; ++plane) {
    const auto* source =
        static_cast<const std::uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, plane));
    const int source_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, plane);
    for (int row = 0; row < layout.rows[plane]; ++row) {
      std::memcpy(out.bytes.data() + layout.offsets[plane] +
                      static_cast<std::size_t>(row * layout.strides[plane]),
                  source + static_cast<std::size_t>(row * source_stride),
                  static_cast<std::size_t>(layout.row_bytes[plane]));
    }
  }
  gst_video_frame_unmap(&frame);
  return out;
}

RawFrame load_real_image(const std::string& path) {
  const std::string context = "real-image fixture";
  auto pipeline = parse_pipeline("filesrc name=source ! jpegdec ! videoconvert ! videoscale ! "
                                 "video/x-raw,format=RGB,width=" +
                                     std::to_string(g_geometry.width) +
                                     ",height=" + std::to_string(g_geometry.height) +
                                     ",pixel-aspect-ratio=1/1 ! "
                                     "appsink name=sink sync=false max-buffers=1 drop=false",
                                 context);
  GstElement* source = required_element(pipeline.get(), "source", context);
  GstElement* sink = required_element(pipeline.get(), "sink", context);
  g_object_set(source, "location", path.c_str(), nullptr);
  gst_object_unref(source);

  start_pipeline(pipeline.get(), context);
  GstSamplePtr sample(
      gst_app_sink_try_pull_sample(GST_APP_SINK(sink), static_cast<GstClockTime>(5 * GST_SECOND)));
  gst_object_unref(sink);
  if (!sample) {
    const std::string error = bus_error(pipeline.get());
    throw std::runtime_error(context + ": no decoded frame" +
                             (error.empty() ? std::string{} : ": " + error));
  }
  return tight_frame_from_sample(sample.get(), FormatTag::RGB, context);
}

RawFrame convert_frame(const RawFrame& input, FormatTag output_format) {
  const std::string context =
      "convert " + gst_format(input.format) + " to " + gst_format(output_format);
  auto pipeline = parse_pipeline(
      "appsrc name=source is-live=false format=time block=true caps=\"" +
          raw_caps(input.format, input.width, input.height) +
          "\" ! videoconvert ! video/x-raw,format=" + gst_format(output_format) +
          ",width=" + std::to_string(input.width) + ",height=" + std::to_string(input.height) +
          " ! appsink name=sink sync=false max-buffers=1 drop=false",
      context);
  GstElement* source = required_element(pipeline.get(), "source", context);
  GstElement* sink = required_element(pipeline.get(), "sink", context);
  start_pipeline(pipeline.get(), context);

  const MappedPlaneLayout input_layout = tight_layout(input.format, input.width, input.height);
  require(input.bytes.size() == input_layout.total_bytes,
          context + ": input does not match its tight video layout");
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, input.bytes.size(), nullptr);
  require(buffer != nullptr, context + ": failed to allocate input buffer");
  gst_buffer_fill(buffer, 0, input.bytes.data(), input.bytes.size());
  add_video_meta(buffer, input.format, input.width, input.height, input_layout, context);
  GST_BUFFER_PTS(buffer) = 0;
  GST_BUFFER_DURATION(buffer) = GST_SECOND / kFps;
  require(gst_app_src_push_buffer(GST_APP_SRC(source), buffer) == GST_FLOW_OK,
          context + ": appsrc rejected input");
  require(gst_app_src_end_of_stream(GST_APP_SRC(source)) == GST_FLOW_OK,
          context + ": failed to send EOS");

  GstSamplePtr sample(
      gst_app_sink_try_pull_sample(GST_APP_SINK(sink), static_cast<GstClockTime>(5 * GST_SECOND)));
  gst_object_unref(source);
  gst_object_unref(sink);
  if (!sample) {
    const std::string error = bus_error(pipeline.get());
    throw std::runtime_error(context + ": no converted frame" +
                             (error.empty() ? std::string{} : ": " + error));
  }
  return tight_frame_from_sample(sample.get(), output_format, context);
}

Tensor tensor_from_frame(const RawFrame& frame, int row_padding, bool use_dmabuf = false,
                         const std::string& frame_caps = {}) {
  const MappedPlaneLayout source_layout = tight_layout(frame.format, frame.width, frame.height);
  const MappedPlaneLayout destination_layout =
      tight_layout(frame.format, frame.width, frame.height, row_padding);

  namespace dma = simaai::scheduler::client::dma;
  GstBuffer* buffer =
      use_dmabuf ? dma::allocateDmaBufBuffer(dma::HeapKind::Cma, destination_layout.total_bytes)
                 : gst_buffer_new_allocate(nullptr, destination_layout.total_bytes, nullptr);
  require(buffer != nullptr, "failed to allocate real-frame GstBuffer");
  GstMapInfo map{};
  dma::Error error;
  std::optional<dma::CpuMapping> write;
  if (use_dmabuf) {
    auto view = dma::DmaBufView::fromGstMemory(gst_buffer_peek_memory(buffer, 0), &error);
    write = view ? view->map(dma::CpuAccess::Write, &error) : std::nullopt;
    require(write.has_value(), "cannot write DMA fixture: " + error.message());
    map.data = static_cast<guint8*>(write->data());
    map.size = write->size();
  } else {
    require(gst_buffer_map(buffer, &map, GST_MAP_WRITE), "cannot map CPU fixture");
  }
  std::memset(map.data, kPaddingSentinel, map.size);
  for (guint plane = 0; plane < destination_layout.plane_count; ++plane) {
    for (int row = 0; row < destination_layout.rows[plane]; ++row) {
      std::memcpy(map.data + destination_layout.offsets[plane] +
                      static_cast<std::size_t>(row * destination_layout.strides[plane]),
                  frame.bytes.data() + source_layout.offsets[plane] +
                      static_cast<std::size_t>(row * source_layout.strides[plane]),
                  static_cast<std::size_t>(destination_layout.row_bytes[plane]));
    }
  }
  if (write)
    require(write->finish(&error), "cannot finish DMA fixture WRITE: " + error.message());
  else
    gst_buffer_unmap(buffer, &map);

  add_video_meta(buffer, frame.format, frame.width, frame.height, destination_layout,
                 "real-frame buffer");

  GstCaps* caps = gst_caps_from_string(
      frame_caps.empty() ? raw_caps(frame.format, frame.width, frame.height).c_str()
                         : frame_caps.c_str());
  require(caps != nullptr, "failed to create real-frame caps");
  GstSample* sample = gst_sample_new(buffer, caps, nullptr, nullptr);
  gst_caps_unref(caps);
  gst_buffer_unref(buffer);
  require(sample != nullptr, "failed to create real-frame GstSample");
  Tensor tensor = simaai::neat::from_gst_sample(sample);
  gst_sample_unref(sample);
  require(tensor.semantic.image.has_value() &&
              tensor.semantic.image->format == pixel_format(frame.format),
          "GstSample adapter lost the real-frame pixel format");
  return tensor;
}

std::uint64_t fnv1a(const Tensor& tensor) {
  require(tensor.storage != nullptr && tensor.storage->holder != nullptr,
          "cannot hash tensor without GstSample storage");
  auto* sample = static_cast<GstSample*>(tensor.storage->holder.get());
  GstBuffer* buffer = sample ? gst_sample_get_buffer(sample) : nullptr;
  require(buffer != nullptr, "cannot hash tensor without GstBuffer");
  GstMapInfo map{};
  require(gst_buffer_map(buffer, &map, GST_MAP_READ), "failed to map tensor for hashing");
  std::uint64_t hash = 14695981039346656037ULL;
  for (gsize index = 0; index < map.size; ++index) {
    hash ^= map.data[index];
    hash *= 1099511628211ULL;
  }
  gst_buffer_unmap(buffer, &map);
  return hash;
}

int choose_udp_port() {
  const int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
  require(fd >= 0, "failed to create UDP port-selection socket");
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  address.sin_port = 0;
  if (::bind(fd, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0) {
    ::close(fd);
    throw std::runtime_error("failed to reserve UDP port");
  }
  socklen_t size = sizeof(address);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
    ::close(fd);
    throw std::runtime_error("failed to inspect UDP port");
  }
  const int port = ntohs(address.sin_port);
  ::close(fd);
  return port;
}

struct EncodedCodec {
  const char* name;
  const char* media_type;
  const char* rtp_encoding_name;
  const char* parser;
  const char* depayloader;
  FormatTag format;
  simaai::neat::nodes::groups::RtspCodec sender_codec;
  simaai::neat::SimaDecodeType decoder_type;
  int payload_type;
};

constexpr EncodedCodec kH264{
    .name = "H.264",
    .media_type = "video/x-h264",
    .rtp_encoding_name = "H264",
    .parser = "h264parse",
    .depayloader = "rtph264depay",
    .format = FormatTag::H264,
    .sender_codec = simaai::neat::nodes::groups::RtspCodec::H264,
    .decoder_type = simaai::neat::SimaDecodeType::H264,
    .payload_type = 96,
};

constexpr EncodedCodec kH265{
    .name = "H.265",
    .media_type = "video/x-h265",
    .rtp_encoding_name = "H265",
    .parser = "h265parse",
    .depayloader = "rtph265depay",
    .format = FormatTag::H265,
    .sender_codec = simaai::neat::nodes::groups::RtspCodec::H265,
    .decoder_type = simaai::neat::SimaDecodeType::H265,
    .payload_type = 98,
};

constexpr EncodedCodec kMjpeg{
    .name = "MJPEG",
    .media_type = "image/jpeg",
    .rtp_encoding_name = "JPEG",
    .parser = "jpegparse",
    .depayloader = "rtpjpegdepay",
    .format = FormatTag::ENCODED,
    .sender_codec = simaai::neat::nodes::groups::RtspCodec::MJPEG,
    .decoder_type = simaai::neat::SimaDecodeType::MJPEG,
    .payload_type = 26,
};

std::string first_available_element(std::initializer_list<const char*> candidates) {
  for (const char* candidate : candidates) {
    if (simaai::neat::element_exists(candidate)) {
      return candidate;
    }
  }
  return {};
}

std::string software_decoder(const EncodedCodec& codec) {
  if (codec.format == FormatTag::ENCODED)
    return first_available_element({"jpegdec"});
  if (codec.format == FormatTag::H264) {
    return first_available_element({"avdec_h264", "openh264dec"});
  }
  return first_available_element({"avdec_h265", "libde265dec"});
}

std::string software_encoder(const EncodedCodec& codec) {
  if (codec.format == FormatTag::H264) {
    if (simaai::neat::element_exists("x264enc")) {
      // All-IDR baseline keeps the native decoder's DPB empty enough for this
      // short fixture to produce output without an EOS-only flush.
      return "x264enc tune=zerolatency speed-preset=ultrafast key-int-max=1 byte-stream=true";
    }
    return first_available_element({"openh264enc", "avenc_h264"});
  }
  if (simaai::neat::element_exists("x265enc")) {
    return "x265enc tune=zerolatency speed-preset=ultrafast";
  }
  return first_available_element({"avenc_h265"});
}

std::string encoded_caps(const EncodedCodec& codec) {
  if (codec.format == FormatTag::ENCODED)
    return "image/jpeg,parsed=(boolean)true";
  return std::string(codec.media_type) +
         ",parsed=(boolean)true,stream-format=(string)byte-stream,alignment=(string)au";
}

class RtpReceiver {
public:
  RtpReceiver(int port, const EncodedCodec& codec, FormatTag format = FormatTag::RGB)
      : context_(codec.name + std::string(" RTP receiver")), format_(format) {
    const std::string decoder = software_decoder(codec);
    require(!decoder.empty(), context_ + ": no software decoder is installed");
    pipeline_ = parse_pipeline(
        "udpsrc name=rtp_source port=" + std::to_string(port) +
            " caps=\"application/x-rtp,media=(string)video,encoding-name=(string)" +
            codec.rtp_encoding_name + ",payload=(int)" + std::to_string(codec.payload_type) +
            ",clock-rate=(int)90000\" ! rtpjitterbuffer mode=none latency=25 ! " +
            codec.depayloader + " ! " + codec.parser + " ! " + decoder +
            " ! videoconvert ! "
            "video/x-raw,format=" +
            gst_format(format_) + ",width=" + std::to_string(g_geometry.width) +
            ",height=" + std::to_string(g_geometry.height) +
            " ! appsink name=sink sync=false max-buffers=32 drop=false",
        context_);
    sink_.reset(required_element(pipeline_.get(), "sink", context_));
    GstObjectPtr<GstElement> source(required_element(pipeline_.get(), "rtp_source", context_));
    GstObjectPtr<GstPad> pad(gst_element_get_static_pad(source.get(), "src"));
    gst_pad_add_probe(
        pad.get(), GST_PAD_PROBE_TYPE_BUFFER,
        [](GstPad*, GstPadProbeInfo* info, gpointer data) {
          guint8 header[2]{};
          auto* self = static_cast<RtpReceiver*>(data);
          auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
          if (gst_buffer_extract(buffer, 0, header, sizeof(header)) == sizeof(header) &&
              (header[1] & 0x80)) {
            const auto now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                 std::chrono::steady_clock::now().time_since_epoch())
                                 .count();
            if (self->received_frames_ == 0)
              self->first_packet_ns_ = now;
            self->last_packet_ns_ = now;
            ++self->received_frames_;
          }
          return GST_PAD_PROBE_OK;
        },
        this, nullptr);
    start_pipeline(pipeline_.get(), context_);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  std::vector<RawFrame> pull_frames(int maximum, bool exact = false,
                                    double* receive_span = nullptr) {
    std::vector<RawFrame> frames;
    bool drained = false;
    std::optional<std::chrono::steady_clock::time_point> final_packet;
    std::optional<GstClockTime> previous_pts;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(kReceiverTimeoutMs);
    while ((static_cast<int>(frames.size()) < maximum || (exact && !drained)) &&
           std::chrono::steady_clock::now() < deadline) {
      require(!exact || received_frames_ <= maximum, context_ + ": duplicate RTP frame");
      if (exact && !final_packet && received_frames_ == maximum)
        final_packet = std::chrono::steady_clock::now();
      if (exact && !drained && final_packet &&
          std::chrono::steady_clock::now() - *final_packet >= std::chrono::milliseconds(250)) {
        // Check a live quiet tail before draining the software decoder; UDP has no EOS.
        GstObjectPtr<GstElement> source(required_element(pipeline_.get(), "rtp_source", context_));
        require(gst_element_send_event(source.get(), gst_event_new_eos()),
                context_ + ": cannot drain receiver");
        drained = true;
      }
      GstSamplePtr sample(
          gst_app_sink_try_pull_sample(GST_APP_SINK(sink_.get()), 250 * GST_MSECOND));
      if (!sample) {
        const std::string error = bus_error(pipeline_.get());
        if (!error.empty()) {
          throw std::runtime_error(context_ + ": " + error);
        }
        continue;
      }
      GstBuffer* buffer = gst_sample_get_buffer(sample.get());
      require(buffer != nullptr, context_ + ": sample has no buffer");
      const GstClockTime pts = GST_BUFFER_PTS(buffer);
      require(pts != GST_CLOCK_TIME_NONE,
              context_ + ": decoded frame " + std::to_string(frames.size()) + " has no PTS");
      require(!previous_pts.has_value() || pts > *previous_pts,
              context_ + ": decoded frame PTS is not strictly increasing");
      previous_pts = pts;
      frames.push_back(tight_frame_from_sample(sample.get(), format_, context_));
      if (!exact &&
          frames.size() >= static_cast<std::size_t>(std::min(maximum, kMinimumDecodedFrames))) {
        break;
      }
    }
    if (exact) {
      require(frames.size() == static_cast<std::size_t>(maximum),
              context_ + ": received " + std::to_string(received_frames_.load()) +
                  " RTP frames but decoded " + std::to_string(frames.size()) + "/" +
                  std::to_string(maximum));
      GstSamplePtr extra(
          gst_app_sink_try_pull_sample(GST_APP_SINK(sink_.get()), 250 * GST_MSECOND));
      require(!extra, context_ + ": unexpected duplicate output");
    }
    if (receive_span)
      *receive_span = (last_packet_ns_.load() - first_packet_ns_.load()) / 1e9;
    return frames;
  }

private:
  std::string context_;
  FormatTag format_;
  std::atomic<int> received_frames_{0};
  std::atomic<std::int64_t> first_packet_ns_{0}, last_packet_ns_{0};
  GstElementPtr pipeline_;
  GstObjectPtr<GstElement> sink_;
};

double psnr(const RawFrame& expected, const RawFrame& actual) {
  require(expected.format == FormatTag::RGB && actual.format == FormatTag::RGB,
          "PSNR requires RGB frames");
  require(expected.width == actual.width && expected.height == actual.height &&
              expected.bytes.size() == actual.bytes.size(),
          "PSNR frame shape mismatch");
  double squared_error = 0.0;
  for (std::size_t index = 0; index < expected.bytes.size(); ++index) {
    const int difference =
        static_cast<int>(expected.bytes[index]) - static_cast<int>(actual.bytes[index]);
    squared_error += static_cast<double>(difference * difference);
  }
  const double mse = squared_error / static_cast<double>(expected.bytes.size());
  return mse <= 1e-12 ? 100.0 : 10.0 * std::log10((255.0 * 255.0) / mse);
}

double require_frame_quality(const std::string& name, const RawFrame& expected,
                             const std::vector<RawFrame>& decoded) {
  double minimum_quality = 100.0;
  for (std::size_t frame_index = 0; frame_index < decoded.size(); ++frame_index) {
    const double quality = psnr(expected, decoded[frame_index]);
    require(quality >= kMinimumPsnrDb, name + ": decoded frame " + std::to_string(frame_index) +
                                           " PSNR too low: " + std::to_string(quality) + " dB");
    minimum_quality = std::min(minimum_quality, quality);
  }
  return minimum_quality;
}

std::vector<std::uint8_t> copy_buffer_bytes(GstBuffer* buffer, const std::string& context) {
  require(buffer != nullptr, context + ": encoded sample has no buffer");
  GstMapInfo map{};
  require(gst_buffer_map(buffer, &map, GST_MAP_READ), context + ": failed to map encoded buffer");
  std::vector<std::uint8_t> bytes(map.data, map.data + map.size);
  gst_buffer_unmap(buffer, &map);
  require(!bytes.empty(), context + ": encoder produced an empty access unit");
  return bytes;
}

std::vector<Sample> generate_access_units(const EncodedCodec& codec, const RawFrame& rgb) {
  const std::string context = std::string(codec.name) + " software fixture encoder";
  const std::string encoder = software_encoder(codec);
  require(!encoder.empty(), context + ": no supported software encoder is installed");
  require(simaai::neat::element_exists(codec.parser), context + ": parser is not installed");

  auto pipeline = parse_pipeline(
      "appsrc name=source is-live=false format=time block=true caps=\"" +
          raw_caps(FormatTag::RGB, rgb.width, rgb.height) +
          "\" ! videoconvert ! video/x-raw,format=I420 ! " + encoder + " ! " + codec.parser +
          " disable-passthrough=true config-interval=-1 ! capsfilter caps=\"" +
          encoded_caps(codec) + "\" ! appsink name=sink sync=false max-buffers=32 drop=false",
      context);
  GstElement* source = required_element(pipeline.get(), "source", context);
  GstElement* sink = required_element(pipeline.get(), "sink", context);
  start_pipeline(pipeline.get(), context);

  const MappedPlaneLayout rgb_layout = tight_layout(FormatTag::RGB, rgb.width, rgb.height);
  require(rgb.bytes.size() == rgb_layout.total_bytes,
          context + ": input does not match its tight video layout");
  for (int frame_index = 0; frame_index < kFramesPerScenario; ++frame_index) {
    GstBuffer* buffer = gst_buffer_new_allocate(nullptr, rgb.bytes.size(), nullptr);
    require(buffer != nullptr, context + ": failed to allocate raw input");
    gst_buffer_fill(buffer, 0, rgb.bytes.data(), rgb.bytes.size());
    add_video_meta(buffer, FormatTag::RGB, rgb.width, rgb.height, rgb_layout, context);
    GST_BUFFER_PTS(buffer) = static_cast<GstClockTime>(frame_index) * GST_SECOND / kFps;
    GST_BUFFER_DTS(buffer) = GST_BUFFER_PTS(buffer);
    GST_BUFFER_DURATION(buffer) = GST_SECOND / kFps;
    require(gst_app_src_push_buffer(GST_APP_SRC(source), buffer) == GST_FLOW_OK,
            context + ": appsrc rejected the real-image frame");
  }
  require(gst_app_src_end_of_stream(GST_APP_SRC(source)) == GST_FLOW_OK,
          context + ": failed to send EOS");

  std::vector<Sample> access_units;
  access_units.reserve(kFramesPerScenario);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(kReceiverTimeoutMs);
  while (access_units.size() < static_cast<std::size_t>(kFramesPerScenario) &&
         std::chrono::steady_clock::now() < deadline) {
    GstSamplePtr encoded(gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 250 * GST_MSECOND));
    if (!encoded) {
      const std::string error = bus_error(pipeline.get());
      if (!error.empty()) {
        gst_object_unref(source);
        gst_object_unref(sink);
        throw std::runtime_error(context + ": " + error);
      }
      if (gst_app_sink_is_eos(GST_APP_SINK(sink))) {
        break;
      }
      continue;
    }

    const std::int64_t frame_index = static_cast<std::int64_t>(access_units.size());
    const std::int64_t duration_ns = 1000000000LL / kFps;
    Sample sample = simaai::neat::make_encoded_sample(
        copy_buffer_bytes(gst_sample_get_buffer(encoded.get()), context), encoded_caps(codec),
        frame_index * duration_ns, frame_index * duration_ns, duration_ns);
    sample.frame_id = frame_index;
    sample.stream_id = std::string("software-") + codec.name;
    access_units.push_back(std::move(sample));
  }
  gst_object_unref(source);
  gst_object_unref(sink);

  require(access_units.size() == static_cast<std::size_t>(kFramesPerScenario),
          context + ": expected " + std::to_string(kFramesPerScenario) +
              " access units, received " + std::to_string(access_units.size()));
  return access_units;
}

void run_encoded_sender_scenario(const std::string& name, const EncodedCodec& codec,
                                 const std::vector<Sample>& access_units,
                                 const RawFrame& expected_rgb, bool native_decode) {
  require(!access_units.empty(), name + ": no encoded access units");
  const int port = choose_udp_port();
  RtpReceiver receiver(port, native_decode ? kH264 : codec);

  simaai::neat::InputOptions input;
  input.payload_type = simaai::neat::PayloadType::Encoded;
  input.format = codec.format;
  input.caps_override = encoded_caps(codec);
  input.block = true;
  input.pool_max_buffers = 12;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;

  simaai::neat::Graph graph(name);
  graph.add(simaai::neat::nodes::Input("encoded", std::move(input)));
  if (native_decode) {
    simaai::neat::SimaDecodeOptions decode;
    decode.type = codec.decoder_type;
    decode.out_format = FormatTag::NV12;
    decode.raw_output = true;
    decode.dec_width = g_geometry.width;
    decode.dec_height = g_geometry.height;
    decode.dec_fps = kFps;
    graph.add(simaai::neat::nodes::SimaDecode(std::move(decode)));
    // Native decode contracts are deliberately hints. Pin the observed native
    // NV12 boundary so this E2E exercises the adaptive direct ingress too.
    graph.add(simaai::neat::nodes::CapsRaw("NV12", g_geometry.width, g_geometry.height, kFps,
                                           simaai::neat::CapsMemory::Any));

    auto sender = simaai::neat::nodes::groups::VideoSenderOptions::H264RtpUdpFromRaw(
        g_geometry.width, g_geometry.height, kFps);
    sender.encoder.bitrate_kbps = 4000;
    sender.host = "127.0.0.1";
    sender.video_port_base = port;
    graph.add(simaai::neat::nodes::groups::VideoSender(sender));
  } else {
    auto sender = simaai::neat::nodes::groups::VideoSenderOptions::Passthrough(codec.sender_codec);
    sender.host = "127.0.0.1";
    sender.video_port_base = port;
    graph.add(simaai::neat::nodes::groups::VideoSender(sender));
  }

  const std::string backend = graph.describe_backend(false);
  require((backend.find("neatdecoder") != std::string::npos) == native_decode,
          name + ": native decoder presence does not match the requested path");
  require((backend.find("neatencoder") != std::string::npos) == native_decode,
          name + ": native encoder presence does not match the requested path");
  if (!native_decode) {
    require_contains(backend, codec.parser, name + ": public encoded sender parser is missing");
  }

  simaai::neat::RunOptions options;
  options.queue_depth = 16;
  options.overflow_policy = simaai::neat::OverflowPolicy::Block;
  options.startup_preflight = false;
  simaai::neat::Run run = graph.build(Sample{access_units.front()}, options);
  // The build seed establishes the boundary contract; Run transports only
  // samples explicitly submitted through push().
  for (const Sample& access_unit : access_units) {
    require(run.push(Sample{access_unit}), name + ": push failed");
  }
  run.close_input();

  const std::vector<RawFrame> decoded = receiver.pull_frames(kFramesPerScenario);
  require(decoded.size() >= static_cast<std::size_t>(kMinimumDecodedFrames),
          name + ": expected at least " + std::to_string(kMinimumDecodedFrames) +
              " decoded frames, received " + std::to_string(decoded.size()));
  const double quality = require_frame_quality(name, expected_rgb, decoded);
  run.stop();

  std::cout << "[PASS] " << name << " decoded=" << decoded.size() << " min_psnr_db=" << quality
            << "\n";
}

std::uint64_t fnv1a(GstBuffer* buffer) {
  require(buffer != nullptr, "cannot hash a null GstBuffer");
  GstMapInfo map{};
  require(gst_buffer_map(buffer, &map, GST_MAP_READ), "failed to map GstBuffer for hashing");
  std::uint64_t hash = 14695981039346656037ULL;
  for (gsize index = 0; index < map.size; ++index) {
    hash ^= map.data[index];
    hash *= 1099511628211ULL;
  }
  gst_buffer_unmap(buffer, &map);
  return hash;
}

int checked_align_up(int value, int alignment, const char* field) {
  require(value > 0 && alignment > 0, std::string(field) + " must be positive");
  const int remainder = value % alignment;
  if (remainder == 0) {
    return value;
  }
  const int increment = alignment - remainder;
  require(value <= std::numeric_limits<int>::max() - increment,
          std::string(field) + " alignment overflow");
  return value + increment;
}

std::size_t plane_end(const MappedPlaneLayout& layout, guint plane) {
  require(plane < layout.plane_count, "plane index exceeds the mapped layout");
  require(layout.rows[plane] > 0 && layout.row_bytes[plane] > 0 &&
              layout.strides[plane] >= layout.row_bytes[plane],
          "mapped plane has invalid rows, row bytes, or stride");

  const std::size_t row_bytes = static_cast<std::size_t>(layout.row_bytes[plane]);
  require(layout.offsets[plane] <= std::numeric_limits<std::size_t>::max() - row_bytes,
          "mapped plane offset overflows its address range");
  const std::size_t first_row_end = layout.offsets[plane] + row_bytes;
  const std::size_t remaining_rows = static_cast<std::size_t>(layout.rows[plane] - 1);
  const std::size_t stride = static_cast<std::size_t>(layout.strides[plane]);
  require(remaining_rows <= (std::numeric_limits<std::size_t>::max() - first_row_end) / stride,
          "mapped plane extent overflows its address range");
  return first_row_end + remaining_rows * stride;
}

MappedPlaneLayout decoder_padded_layout(FormatTag format, int width, int height) {
  // Preserve the original 640x360 fixture layout (768x384) while allowing the
  // visible geometry to vary independently from decoder-style storage.
  constexpr int kLumaStrideAlignment = 256;
  constexpr int kStorageHeightAlignment = 32;
  const int luma_stride = checked_align_up(width, kLumaStrideAlignment, "luma stride");
  const int storage_height =
      checked_align_up(height, kStorageHeightAlignment, "luma storage height");

  MappedPlaneLayout layout = tight_layout(format, width, height);
  layout.strides[0] = luma_stride;
  layout.offsets[0] = 0;
  if (format == FormatTag::NV12) {
    layout.strides[1] = luma_stride;
    layout.offsets[1] = static_cast<std::size_t>(luma_stride) * storage_height;
    layout.total_bytes =
        layout.offsets[1] + static_cast<std::size_t>(luma_stride) * (storage_height / 2);
    return layout;
  }
  if (format == FormatTag::I420) {
    const int chroma_stride = luma_stride / 2;
    const int chroma_storage_height = storage_height / 2;
    layout.strides[1] = chroma_stride;
    layout.strides[2] = chroma_stride;
    layout.offsets[1] = static_cast<std::size_t>(luma_stride) * storage_height;
    layout.offsets[2] =
        layout.offsets[1] + static_cast<std::size_t>(chroma_stride) * chroma_storage_height;
    layout.total_bytes =
        layout.offsets[2] + static_cast<std::size_t>(chroma_stride) * chroma_storage_height;
    return layout;
  }
  throw std::invalid_argument("decoder padding is only defined for NV12 and I420");
}

GstBuffer* make_decoder_padded_buffer(const RawFrame& frame, bool use_dmabuf) {
  const MappedPlaneLayout source = tight_layout(frame.format, frame.width, frame.height);
  const MappedPlaneLayout destination =
      decoder_padded_layout(frame.format, frame.width, frame.height);
  require(destination.plane_count == source.plane_count,
          "decoder-style source and destination plane counts differ");
  for (guint plane = 0; plane < destination.plane_count; ++plane) {
    require(destination.rows[plane] == source.rows[plane] &&
                destination.row_bytes[plane] == source.row_bytes[plane],
            "decoder-style source and destination visible planes differ");
    require(plane_end(source, plane) <= frame.bytes.size(),
            "decoder-style source plane exceeds its input frame");
    require(plane_end(destination, plane) <= destination.total_bytes,
            "decoder-style destination plane exceeds its allocation");
  }
  namespace dma = simaai::scheduler::client::dma;
  GstBuffer* buffer = use_dmabuf
                          ? dma::allocateDmaBufBuffer(dma::HeapKind::Cma, destination.total_bytes)
                          : gst_buffer_new_allocate(nullptr, destination.total_bytes, nullptr);
  require(buffer != nullptr, "failed to allocate decoder-style padded input");

  GstMapInfo map{};
  dma::Error error;
  std::optional<dma::CpuMapping> write;
  if (use_dmabuf) {
    auto view = dma::DmaBufView::fromGstMemory(gst_buffer_peek_memory(buffer, 0), &error);
    write = view ? view->map(dma::CpuAccess::Write, &error) : std::nullopt;
    require(write.has_value(), "cannot write DMA fixture: " + error.message());
    map.data = static_cast<guint8*>(write->data());
    map.size = write->size();
  } else {
    require(gst_buffer_map(buffer, &map, GST_MAP_WRITE), "cannot map CPU fixture");
  }
  std::memset(map.data, kPaddingSentinel, map.size);
  for (guint plane = 0; plane < destination.plane_count; ++plane) {
    for (int row = 0; row < destination.rows[plane]; ++row) {
      std::memcpy(map.data + destination.offsets[plane] +
                      static_cast<std::size_t>(row * destination.strides[plane]),
                  frame.bytes.data() + source.offsets[plane] +
                      static_cast<std::size_t>(row * source.strides[plane]),
                  static_cast<std::size_t>(destination.row_bytes[plane]));
    }
  }
  if (write)
    require(write->finish(&error), "cannot finish DMA fixture WRITE: " + error.message());
  else
    gst_buffer_unmap(buffer, &map);

  gsize offsets[GST_VIDEO_MAX_PLANES] = {};
  gint strides[GST_VIDEO_MAX_PLANES] = {};
  for (guint plane = 0; plane < destination.plane_count; ++plane) {
    offsets[plane] = destination.offsets[plane];
    strides[plane] = destination.strides[plane];
  }
  require(gst_buffer_add_video_meta_full(
              buffer, GST_VIDEO_FRAME_FLAG_NONE, video_format(frame.format),
              static_cast<guint>(frame.width), static_cast<guint>(frame.height),
              destination.plane_count, offsets, strides) != nullptr,
          "failed to attach decoder-style GstVideoMeta");
  return buffer;
}

void run_plugin_padded_scenario(const std::string& name, const RawFrame& input,
                                const RawFrame& expected_rgb, bool use_sima_memory) {
  const int port = choose_udp_port();
  RtpReceiver receiver(port, kH264);
  const std::string encoder_format = "NV12";
  const std::string context = name + " plugin pipeline";
  auto pipeline = parse_pipeline(
      "appsrc name=source is-live=false format=time block=true caps=\"" + raw_caps(input.format) +
          "\" ! neatencoderinput ! neatencoder enc-width=" + std::to_string(g_geometry.width) +
          " enc-height=" + std::to_string(g_geometry.height) + " enc-frame-rate=" +
          std::to_string(kFps) + " enc-bitrate=4000 enc-fmt=" + encoder_format +
          " enc-ip-mode=async ! h264parse config-interval=1 ! "
          "rtph264pay pt=96 config-interval=1 timestamp-offset=0 ! "
          "udpsink host=127.0.0.1 port=" +
          std::to_string(port) + " sync=false async=false",
      context);
  GstElement* source = required_element(pipeline.get(), "source", context);
  start_pipeline(pipeline.get(), context);

  std::vector<GstBuffer*> retained;
  std::vector<std::uint64_t> hashes;
  retained.reserve(kFramesPerScenario);
  hashes.reserve(kFramesPerScenario);
  for (int frame_index = 0; frame_index < kFramesPerScenario; ++frame_index) {
    GstBuffer* buffer = make_decoder_padded_buffer(input, use_sima_memory);
    GST_BUFFER_PTS(buffer) = static_cast<GstClockTime>(frame_index) * GST_SECOND / kFps;
    GST_BUFFER_DTS(buffer) = GST_BUFFER_PTS(buffer);
    GST_BUFFER_DURATION(buffer) = GST_SECOND / kFps;
    retained.push_back(gst_buffer_ref(buffer));
    hashes.push_back(fnv1a(buffer));
    require(gst_app_src_push_buffer(GST_APP_SRC(source), buffer) == GST_FLOW_OK,
            name + ": appsrc rejected padded input");
  }
  require(gst_app_src_end_of_stream(GST_APP_SRC(source)) == GST_FLOW_OK,
          name + ": failed to send EOS");

  const std::vector<RawFrame> decoded = receiver.pull_frames(kFramesPerScenario);
  require(decoded.size() >= static_cast<std::size_t>(kMinimumDecodedFrames),
          name + ": expected at least " + std::to_string(kMinimumDecodedFrames) +
              " decoded frames, received " + std::to_string(decoded.size()));
  const double quality = require_frame_quality(name, expected_rgb, decoded);

  GstBus* bus = gst_element_get_bus(pipeline.get());
  GstMessage* message = gst_bus_timed_pop_filtered(
      bus, 30 * GST_SECOND, static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
  require(message != nullptr, name + ": encoder pipeline timed out");
  if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
    GError* error = nullptr;
    gchar* debug = nullptr;
    gst_message_parse_error(message, &error, &debug);
    const std::string detail = error && error->message ? error->message : "unknown error";
    if (error) {
      g_error_free(error);
    }
    g_free(debug);
    gst_message_unref(message);
    gst_object_unref(bus);
    throw std::runtime_error(name + ": encoder pipeline failed: " + detail);
  }
  gst_message_unref(message);
  gst_object_unref(bus);

  for (std::size_t index = 0; index < retained.size(); ++index) {
    require(fnv1a(retained[index]) == hashes[index], name + ": encoder modified a source buffer");
    gst_buffer_unref(retained[index]);
  }
  gst_object_unref(source);
  std::cout << "[PASS] " << name << " decoded=" << decoded.size() << " min_psnr_db=" << quality
            << "\n";
}

simaai::neat::Graph input_graph(const RawScenario& scenario) {
  simaai::neat::InputOptions input;
  input.payload_type = simaai::neat::PayloadType::Image;
  input.format = scenario.format;
  input.width = g_geometry.width;
  input.height = g_geometry.height;
  input.fps_n = kFps;
  input.fps_d = 1;
  input.block = true;
  input.pool_min_buffers = 2;
  input.pool_max_buffers = 12;
  input.memory_policy = scenario.memory;

  simaai::neat::Graph source(std::string(scenario.name) + "_source");
  source.add(simaai::neat::nodes::Input("frames", std::move(input)));
  return source;
}

simaai::neat::Graph sender_graph(const RawScenario& scenario, int port) {
  auto options = simaai::neat::nodes::groups::VideoSenderOptions::H264RtpUdpFromRaw(
      g_geometry.width, g_geometry.height, kFps);
  options.host = "127.0.0.1";
  options.video_port_base = port;
  options.encoder.bitrate_kbps = 4000;
  simaai::neat::Graph sender(std::string(scenario.name) + "_sender");
  sender.add(simaai::neat::nodes::groups::VideoSender(options));
  return sender;
}

simaai::neat::Graph scenario_graph(const RawScenario& scenario, int port) {
  auto source = input_graph(scenario);
  auto sender = sender_graph(scenario, port);
  if (scenario.topology == Topology::Linear) {
    simaai::neat::Graph graph(std::string(scenario.name) + "_linear");
    graph.add(std::move(source));
    graph.add(std::move(sender));
    return graph;
  }

  simaai::neat::Graph graph(std::string(scenario.name) + "_connected");
  graph.connect(source, sender);
  if (scenario.topology == Topology::Fanout) {
    simaai::neat::Graph preview(std::string(scenario.name) + "_preview");
    preview.add(simaai::neat::nodes::Output("preview", simaai::neat::OutputOptions::Latest()));
    graph.connect(source, preview);
  }
  return graph;
}

void require_selected_path(const simaai::neat::Graph& graph, const RawScenario& scenario) {
  // Linear Graph::describe_backend() intentionally renders the conservative,
  // unspecialized fragment. Connected graphs expose their edge contract during
  // description, so use those cases to assert the adaptive materialization;
  // the linear data path is still exercised end to end below.
  if (scenario.topology == Topology::Linear) {
    return;
  }
  const std::string backend = graph.describe_backend(false);
  const bool selected_direct = backend.find(kDirectIngressKind) != std::string::npos;
  const bool selected_fallback = backend.find(kFallbackIngressKind) != std::string::npos;
  // Assert the semantic specialization, not an incidental element in its backend fragment.
  require(selected_direct != selected_fallback,
          std::string(scenario.name) + ": expected exactly one adaptive ingress variant\n" +
              backend);
  require(selected_direct == scenario.expect_direct,
          std::string(scenario.name) + ": selected the wrong adaptive ingress variant\n" + backend);
}

void verify_dma_ingress_boundary() {
  namespace dma = simaai::scheduler::client::dma;
  const std::string context = "encoder ingress ownership";
  GstVideoInfo visible, storage;
  gst_video_info_init(&visible);
  require(gst_video_info_set_format(&visible, GST_VIDEO_FORMAT_NV12, 64, 8), context);
  dma::Error error;
  require(dma::encoderInputInfo(visible, &storage, &error), error.message());
  GstObjectPtr<GstBufferPool> pool(dma::createEncoderInputPool(storage, 1, 1, &error));
  require(pool != nullptr, error.message());
  GstBuffer* owned = nullptr;
  require(gst_buffer_pool_acquire_buffer(pool.get(), &owned, nullptr) == GST_FLOW_OK, context);
  std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> input(owned, gst_buffer_unref);
  auto pipeline = parse_pipeline(
      "appsrc name=source is-live=true format=time "
      "caps=\"video/x-raw,format=NV12,width=64,height=8,framerate=0/1\" "
      "! neatencoderinput ! appsink name=sink sync=false async=false enable-last-sample=false",
      context);
  GstObjectPtr<GstElement> source(required_element(pipeline.get(), "source", context));
  GstObjectPtr<GstElement> sink(required_element(pipeline.get(), "sink", context));
  start_pipeline(pipeline.get(), context);
  GstMemory* memory = gst_buffer_peek_memory(input.get(), 0);
  const GstVideoMeta* metadata = gst_buffer_get_video_meta(input.get());
  GST_BUFFER_PTS(input.get()) = 123456;
  require(gst_app_src_push_buffer(GST_APP_SRC(source.get()), gst_buffer_ref(input.get())) ==
              GST_FLOW_OK,
          context + ": push failed");
  GstSamplePtr sample(gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), 3 * GST_SECOND));
  require(sample != nullptr, context + ": no output: " + bus_error(pipeline.get()));
  GstBuffer* result = gst_sample_get_buffer(sample.get());
  const GstVideoMeta* result_metadata = gst_buffer_get_video_meta(result);
  // appsrc may make a writable metadata-only envelope (for example, to mark
  // DISCONT). Zero-copy requires the allocation and authored layout, not the
  // GstBuffer/GstVideoMeta header addresses, to survive this whole pipeline.
  const bool same_memory = gst_buffer_n_memory(result) == 1 &&
                           gst_buffer_peek_memory(result, 0) == memory &&
                           gst_buffer_get_size(result) == gst_buffer_get_size(input.get());
  bool same_layout = metadata && result_metadata && metadata->format == result_metadata->format &&
                     metadata->width == result_metadata->width &&
                     metadata->height == result_metadata->height &&
                     metadata->n_planes == result_metadata->n_planes;
  std::ostringstream identity;
  identity << "input_buffer=" << input.get() << " output_buffer=" << result
           << " input_memory=" << memory << " output_memory=" << gst_buffer_peek_memory(result, 0)
           << " input_meta=" << metadata << " output_meta=" << result_metadata;
  if (metadata && result_metadata) {
    identity << " input_layout=" << metadata->format << ':' << metadata->width << 'x'
             << metadata->height << '/' << metadata->n_planes
             << " output_layout=" << result_metadata->format << ':' << result_metadata->width << 'x'
             << result_metadata->height << '/' << result_metadata->n_planes;
    for (guint plane = 0; plane < std::min(metadata->n_planes, result_metadata->n_planes);
         ++plane) {
      same_layout = same_layout && metadata->offset[plane] == result_metadata->offset[plane] &&
                    metadata->stride[plane] == result_metadata->stride[plane];
      identity << " plane" << plane << '=' << metadata->offset[plane] << ':'
               << metadata->stride[plane] << "->" << result_metadata->offset[plane] << ':'
               << result_metadata->stride[plane];
    }
  }
  require(same_memory && same_layout,
          context +
              ": compatible DMA allocation or authored layout was replaced: " + identity.str());
  std::cout << "[INFO] " << context << ": " << identity.str() << '\n';
  require(GST_BUFFER_PTS(result) == 123456, context + ": timestamp changed");
  sample.reset();
  GstBuffer* cpu = gst_buffer_new_allocate(nullptr, visible.size, nullptr);
  require(cpu != nullptr, context + ": CPU fixture allocation failed");
  gst_buffer_memset(cpu, 0, 83, visible.size);
  GstCaps* clock = gst_caps_from_string("timestamp/x-unix");
  require(gst_buffer_add_reference_timestamp_meta(cpu, clock, 987654, 123) != nullptr, context);
  gst_caps_unref(clock);
  require(gst_app_src_push_buffer(GST_APP_SRC(source.get()), cpu) == GST_FLOW_OK,
          context + ": CPU push failed");
  sample.reset(gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), 3 * GST_SECOND));
  require(sample != nullptr, context + ": no converted CPU output: " + bus_error(pipeline.get()));
  result = gst_sample_get_buffer(sample.get());
  require(dma::isEncoderInputBuffer(result, visible), context + ": CPU output is not final DMA");
  const auto* timestamp = gst_buffer_get_reference_timestamp_meta(result, nullptr);
  require(timestamp && timestamp->timestamp == 987654 && timestamp->duration == 123,
          context + ": conversion lost independent frame metadata");
  auto view = dma::DmaBufView::fromGstMemory(gst_buffer_peek_memory(result, 0), &error);
  auto read = view ? view->map(dma::CpuAccess::Read, &error) : std::nullopt;
  require(read.has_value(), context + ": output READ failed: " + error.message());
  const auto* pixels = static_cast<const std::uint8_t*>(read->data());
  require(pixels[0] == 83 && pixels[storage.offset[1]] == 83,
          context + ": NV12 upload changed visible pixels");
  require(read->finish(&error), context + ": output READ completion failed: " + error.message());
  require(gst_element_set_state(pipeline.get(), GST_STATE_NULL) != GST_STATE_CHANGE_FAILURE,
          context);
  sample.reset();
  input.reset();
  // The producer pool has exactly one slot. A stray passthrough reference
  // would still hold it after all input, output and pipeline owners are gone.
  GstBufferPoolAcquireParams acquire{};
  acquire.flags = GST_BUFFER_POOL_ACQUIRE_FLAG_DONTWAIT;
  GstBuffer* recycled = nullptr;
  require(gst_buffer_pool_acquire_buffer(pool.get(), &recycled, &acquire) == GST_FLOW_OK,
          context + ": passthrough retained the producer pool slot after teardown");
  std::unique_ptr<GstBuffer, decltype(&gst_buffer_unref)> returned(recycled, gst_buffer_unref);
  require(gst_buffer_peek_memory(returned.get(), 0) == memory,
          context + ": producer pool replaced the passthrough allocation");
  returned.reset();
  require(gst_buffer_pool_set_active(pool.get(), FALSE), context + ": pool did not close");
}

void run_raw_scenario(const RawScenario& scenario, const RawFrame& input,
                      const RawFrame& expected_rgb) {
  if (std::string_view(scenario.name) == "system_nv12_tight") {
    verify_dma_ingress_boundary();
  }
  const int port = choose_udp_port();
  RtpReceiver receiver(port, kH264);
  simaai::neat::Graph graph = scenario_graph(scenario, port);
  require_selected_path(graph, scenario);

  if (scenario.save_load) {
    const std::filesystem::path saved_path =
        std::filesystem::temp_directory_path() /
        (std::string("video_sender_e2e_") + scenario.name + ".json");
    ScopedFileRemoval cleanup(saved_path);
    std::error_code error;
    std::filesystem::remove(saved_path, error);
    graph.save(saved_path.string());
    graph = simaai::neat::Graph::load(saved_path.string());
    require_selected_path(graph, scenario);
  }

  Tensor seed = tensor_from_frame(input, scenario.row_padding,
                                  scenario.memory == sima_test::legacy_input_policy::Cma);
  const std::uint64_t seed_hash = fnv1a(seed);
  Sample seed_sample = simaai::neat::sample_from_tensors(simaai::neat::TensorList{seed});
  seed_sample.frame_id = 0;
  seed_sample.stream_id = scenario.name;
  seed_sample.pts_ns = 0;
  seed_sample.dts_ns = 0;
  seed_sample.duration_ns = 1000000000LL / kFps;
  simaai::neat::RunOptions run_options;
  run_options.queue_depth = 16;
  run_options.overflow_policy = simaai::neat::OverflowPolicy::Block;
  run_options.startup_preflight = false;
  simaai::neat::Run run = graph.build(seed_sample, run_options);

  std::vector<Tensor> inputs;
  std::vector<std::uint64_t> input_hashes;
  inputs.reserve(kFramesPerScenario);
  input_hashes.reserve(kFramesPerScenario);
  // Graph::build uses the seed for contract discovery; submit every frame
  // explicitly through the public streaming API.
  for (int frame_index = 0; frame_index < kFramesPerScenario; ++frame_index) {
    inputs.push_back(tensor_from_frame(input, scenario.row_padding,
                                       scenario.memory == sima_test::legacy_input_policy::Cma));
    input_hashes.push_back(fnv1a(inputs.back()));
    const std::int64_t pts_ns = static_cast<std::int64_t>(frame_index) * 1000000000LL / kFps;
    // sample_from_tensors keeps a GstSample-backed tensor as the transport
    // holder, including its GstVideoMeta, while still using the normal public
    // Run::push path supported by connected and fan-out Graphs.
    Sample sample = simaai::neat::sample_from_tensors(simaai::neat::TensorList{inputs.back()});
    sample.frame_id = frame_index;
    sample.stream_id = scenario.name;
    sample.pts_ns = pts_ns;
    sample.dts_ns = sample.pts_ns;
    sample.duration_ns = 1000000000LL / kFps;
    require(run.push(std::move(sample)), std::string(scenario.name) + ": push failed");
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
  }
  run.close_input();

  const std::vector<RawFrame> decoded = receiver.pull_frames(kFramesPerScenario);
  require(decoded.size() >= static_cast<std::size_t>(kMinimumDecodedFrames),
          std::string(scenario.name) + ": expected at least " +
              std::to_string(kMinimumDecodedFrames) + " decoded frames, received " +
              std::to_string(decoded.size()));
  const double quality = require_frame_quality(scenario.name, expected_rgb, decoded);

  if (scenario.topology == Topology::Fanout) {
    const std::optional<Sample> preview = run.pull(1000);
    require(preview.has_value(), std::string(scenario.name) + ": fanout preview was not produced");
  }
  run.stop();

  // Zero-copy paths may still own the buffers until stop() joins all workers.
  require(fnv1a(seed) == seed_hash, std::string(scenario.name) + ": seed buffer was modified");
  for (std::size_t index = 0; index < inputs.size(); ++index) {
    const Tensor& tensor = inputs[index];
    require(tensor.semantic.image.has_value(),
            std::string(scenario.name) + ": pushed tensor lost image semantics");
    require(fnv1a(tensor) == input_hashes[index],
            std::string(scenario.name) + ": pushed source buffer was modified");
  }

  std::cout << "[PASS] " << scenario.name << " decoded=" << decoded.size()
            << " min_psnr_db=" << quality << "\n";
}

simaai::neat::SimaEncodeOptions encoder_options(const EncodedCodec& codec) {
  using namespace simaai::neat;
  SimaEncodeOptions options;
  options.type = codec.format == FormatTag::ENCODED ? SimaEncodeType::MJPEG
                 : codec.format == FormatTag::H265  ? SimaEncodeType::H265
                                                    : SimaEncodeType::H264;
  options.fps = kFps;
  options.num_buffers = 4;
  if (codec.format != FormatTag::ENCODED) {
    options.bitrate_kbps = 20000;
    options.gop_length = 10;
    options.idr_interval = 30;
  }
  return options;
}

std::vector<RawFrame> patterned_frames(int count) {
  std::vector<RawFrame> frames;
  for (int phase = 0; phase < count; ++phase) {
    RawFrame frame{FormatTag::NV12, g_geometry.width, g_geometry.height, {}};
    frame.bytes.resize(frame.width * frame.height * 3 / 2);
    for (int y = 0; y < frame.height; ++y)
      for (int x = 0; x < frame.width; ++x)
        frame.bytes[y * frame.width + x] = 16 + (x / 8 * 11 + y / 8 * 7 + phase * 17) % 220;
    for (int y = 0; y < frame.height / 2; ++y)
      for (int x = 0; x < frame.width / 2; ++x) {
        const auto offset = frame.width * frame.height + y * frame.width + 2 * x;
        frame.bytes[offset] = 64 + ((x / 8 + y + phase) % 2) * 112;
        frame.bytes[offset + 1] = 72 + ((x / 8 + y + phase + 1) % 2) * 104;
      }
    frames.push_back(std::move(frame));
  }
  return frames;
}

std::vector<RawFrame> decode_units(const EncodedCodec& codec, const std::vector<Sample>& units,
                                   int expected_fps_n, int expected_fps_d) {
  auto pipeline = parse_pipeline("appsrc name=source format=time caps=\"" + encoded_caps(codec) +
                                     "\" ! " + codec.parser + " ! " + software_decoder(codec) +
                                     " ! videoconvert ! video/x-raw,format=NV12 ! "
                                     "appsink name=sink sync=false",
                                 "independent software decode");
  GstObjectPtr<GstElement> source(required_element(pipeline.get(), "source", "decode"));
  GstObjectPtr<GstElement> sink(required_element(pipeline.get(), "sink", "decode"));
  start_pipeline(pipeline.get(), "decode");
  for (const auto& unit : units) {
    const auto bytes = simaai::neat::tensors_from_sample(unit, true).front().copy_payload_bytes();
    auto* buffer = gst_buffer_new_allocate(nullptr, bytes.size(), nullptr);
    require(buffer != nullptr, "cannot allocate compressed software reference");
    gst_buffer_fill(buffer, 0, bytes.data(), bytes.size());
    GST_BUFFER_PTS(buffer) = unit.pts_ns;
    GST_BUFFER_DTS(buffer) = unit.dts_ns;
    require(gst_app_src_push_buffer(GST_APP_SRC(source.get()), buffer) == GST_FLOW_OK,
            "software decoder rejected encoded frame");
  }
  require(gst_app_src_end_of_stream(GST_APP_SRC(source.get())) == GST_FLOW_OK, "decode EOS failed");
  std::vector<RawFrame> decoded;
  for (;;) {
    GstSamplePtr out(gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), 5 * GST_SECOND));
    if (!out) {
      require(gst_app_sink_is_eos(GST_APP_SINK(sink.get())),
              "software decode timed out: " + bus_error(pipeline.get()));
      break;
    }
    require(decoded.size() < units.size(), "decoder produced duplicate output");
    require(GST_BUFFER_PTS(gst_sample_get_buffer(out.get())) == units[decoded.size()].pts_ns,
            "decoded timestamp differs from encoded timestamp");
    // The reference decoder gets no input rate. H.264 and H.265 carry it in the bitstream.
    if (codec.format != FormatTag::ENCODED) {
      const auto* caps = gst_sample_get_caps(out.get());
      const auto* structure = caps ? gst_caps_get_structure(caps, 0) : nullptr;
      int decoded_fps_n = 0;
      int decoded_fps_d = 0;
      require(
          structure &&
              gst_structure_get_fraction(structure, "framerate", &decoded_fps_n, &decoded_fps_d) &&
              decoded_fps_n == expected_fps_n && decoded_fps_d == expected_fps_d,
          std::string(codec.name) + " decoded caps do not signal " +
              std::to_string(expected_fps_n) + "/" + std::to_string(expected_fps_d) + " (got " +
              std::to_string(decoded_fps_n) + "/" + std::to_string(decoded_fps_d) + ")");
    }
    decoded.push_back(tight_frame_from_sample(out.get(), FormatTag::NV12, "decoded output"));
  }
  require(decoded.size() == units.size(), "software decode lost accepted frames");
  return decoded;
}

std::vector<Sample> encode_contract(
    const EncodedCodec& codec, const std::vector<RawFrame>& frames, bool dma, int padding,
    bool cancel = false, bool cbr = false, bool intra = false, int fps_n = kFps, int fps_d = 1,
    simaai::neat::EncoderInputPolicy policy = simaai::neat::EncoderInputPolicy::Compatible) {
  using namespace simaai::neat;
  auto options = encoder_options(codec);
  options.fps = fps_n;
  options.fps_den = fps_d;
  options.input_policy = policy;
  if (codec.format == FormatTag::ENCODED)
    options.quality = intra ? 50 : 80;
  else {
    options.rate_control = cbr ? "cbr" : "vbr";
    if (intra) {
      options.gop_length = 1;
      options.idr_interval = 1;
    }
  }
  auto frame_caps =
      raw_caps(FormatTag::NV12, frames.front().width, frames.front().height, fps_n, fps_d);
  if (policy == EncoderInputPolicy::RequireDirect)
    frame_caps += ",colorimetry=bt709,chroma-site=mpeg2";
  std::vector<Tensor> tensors;
  std::vector<std::uint64_t> hashes;
  for (const auto& frame : frames) {
    tensors.push_back(tensor_from_frame(frame, padding, dma, frame_caps));
    hashes.push_back(fnv1a(tensors.back()));
  }
  auto seed = sample_from_tensors(TensorList{tensors.front()});
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::NV12;
  if (dma || cbr) {
    input.width = frames.front().width;
    input.height = frames.front().height;
  }
  input.fps_n = fps_n;
  input.fps_d = fps_d;
  input.is_live = true;
  input.do_timestamp = false;
  input.block = true;
  input.memory_policy =
      dma ? InputMemoryPolicy::Auto : sima_test::legacy_input_policy::SystemMemory;
  Graph graph("encoder-contract");
  graph.add(nodes::SimaEncode(options));
  RunOptions run_options;
  run_options.startup_preflight = false;
  run_options.queue_depth = 4;
  run_options.overflow_policy = OverflowPolicy::Block;
  run_options.output_memory = OutputMemory::ZeroCopy;
  const auto saved =
      std::filesystem::temp_directory_path() /
      (std::string("encoder-contract-") + codec.name + "-" + std::to_string(::getpid()) + ".json");
  ScopedFileRemoval cleanup(saved);
  graph.save(saved.string());
  auto loaded = Graph::load(saved.string());
  require(loaded.describe_backend(false) == graph.describe_backend(false),
          "encoder graph roundtrip changed backend");
  Graph execution;
  execution.add(nodes::Input(input));
  if (policy == EncoderInputPolicy::RequireDirect) {
    ColorConvertOptions convert;
    convert.output_format = ImageFormat::NV12;
    convert.surface = ImageSurfaceLayout::EncoderNv12;
    convert.color.matrix = ImageColorMatrix::Bt709;
    convert.color.range = ImageYuvRange::Limited;
    convert.color.input_siting = {ImageChromaSiting::Cosited, ImageChromaSiting::Centered};
    convert.color.output_siting = convert.color.input_siting;
    convert.input_colorimetry = "bt709";
    execution.add(nodes::ColorConvert(convert));
  }
  execution.add(cbr ? loaded : graph);
  execution.add(nodes::Output(OutputOptions::EveryFrame(4)));
  auto run = execution.build(seed, run_options);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  std::atomic<bool> stopping{false};
  std::exception_ptr producer_error;
  int accepted = 0;
  std::thread producer([&] {
    try {
      for (std::size_t i = 0; i < frames.size() && !stopping; ++i) {
        auto sample = sample_from_tensors(TensorList{tensors[i]});
        sample.pts_ns = i * 1000000000LL * fps_d / fps_n;
        sample.dts_ns = sample.pts_ns;
        sample.duration_ns = 1000000000LL * fps_d / fps_n;
        sample.frame_id = i;
        if (!run.push(std::move(sample))) {
          require(stopping, "Core rejected an input before cancellation");
          break;
        }
        ++accepted;
      }
      if (!stopping)
        run.close_input();
    } catch (...) {
      producer_error = std::current_exception();
    }
  });
  std::vector<Sample> units, retained;
  std::vector<std::vector<std::uint8_t>> retained_bytes;
  try {
    for (;;) {
      Sample sample;
      PullError error;
      const auto status = run.pull(5000, sample, &error);
      if (status == PullStatus::Closed)
        break;
      require(status == PullStatus::Ok, "Core encode failed: " + error.message);
      require(sample_payload_type(sample) == PayloadType::Encoded, "encoder returned raw output");
      require(sample.pts_ns ==
                  static_cast<std::int64_t>(units.size()) * 1000000000LL * fps_d / fps_n,
              "encoder lost, duplicated or reordered input timestamps");
      const auto tensor = tensors_from_sample(sample, true).front();
      require(!sample.owned && tensor.storage && tensor.storage->kind == StorageKind::GstSample,
              "retention test requires an actual native encoded-output loan");
      auto* native_sample = static_cast<GstSample*>(tensor.storage->holder.get());
      auto* caps = gst_sample_get_caps(native_sample);
      const auto* structure = caps ? gst_caps_get_structure(caps, 0) : nullptr;
      int width = 0, height = 0;
      require(structure && gst_structure_get_int(structure, "width", &width) &&
                  gst_structure_get_int(structure, "height", &height) &&
                  width == frames.front().width && height == frames.front().height,
              "encoded output caps do not match input resolution");
      if (fps_d != 1) {
        int caps_fps_n = 0, caps_fps_d = 0;
        require(gst_structure_get_fraction(structure, "framerate", &caps_fps_n, &caps_fps_d) &&
                    caps_fps_n == fps_n && caps_fps_d == fps_d,
                "encoded output caps do not carry the input frame rate");
      }
      auto* native_buffer = gst_sample_get_buffer(native_sample);
      // Mapping multiple memories can replace them with a copy, hiding lifetime bugs.
      std::vector<std::uint8_t> bytes(gst_buffer_get_size(native_buffer));
      require(!bytes.empty() &&
                  gst_buffer_extract(native_buffer, 0, bytes.data(), bytes.size()) == bytes.size(),
              "encoder returned empty or unreadable output");
      const bool is_intra =
          !GST_BUFFER_FLAG_IS_SET(gst_sample_get_buffer(native_sample), GST_BUFFER_FLAG_DELTA_UNIT);
      require(is_intra == (codec.format == FormatTag::ENCODED || intra || units.size() % 10 == 0),
              "encoded I/P cadence differs from the configured GOP");
      if (codec.format != FormatTag::ENCODED) {
        bool idr = false;
        for (std::size_t n = 0; n + 3 < bytes.size(); ++n) {
          if (bytes[n] != 0 || bytes[n + 1] != 0 || bytes[n + 2] != 1)
            continue;
          const int type =
              codec.format == FormatTag::H264 ? bytes[n + 3] & 31 : (bytes[n + 3] >> 1) & 63;
          idr |= codec.format == FormatTag::H264 ? type == 5 : type == 19 || type == 20;
        }
        require(idr == (intra || units.size() % 30 == 0),
                "encoded IDR cadence differs from configured interval");
      }
      if (retained.size() < 2) {
        auto held = sample;
        if (dma) {
          // RTP payloaders retain descendant memory after discarding the source buffer.
          auto* parent = gst_sample_get_buffer(native_sample);
          auto* view = gst_buffer_copy_region(parent, GST_BUFFER_COPY_MEMORY, 0, -1);
          require(view != nullptr, "cannot share encoded output");
          auto* descendant = gst_buffer_copy_region(view, GST_BUFFER_COPY_MEMORY, 0, -1);
          gst_buffer_unref(view);
          require(descendant != nullptr, "cannot reshare encoded output");
          GstSamplePtr fragment(
              gst_sample_new(descendant, gst_sample_get_caps(native_sample), nullptr, nullptr));
          gst_buffer_unref(descendant);
          require(fragment != nullptr, "cannot retain encoded fragment");
          held = sample_from_tensors(TensorList{from_gst_sample(fragment.get())});
        }
        retained.push_back(std::move(held));
        retained_bytes.push_back(bytes);
      }
      units.push_back(make_encoded_sample(std::move(bytes), encoded_caps(codec), sample.pts_ns,
                                          sample.dts_ns, sample.duration_ns));
      if (cancel && units.size() == 4) {
        stopping = true;
        run.stop();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  } catch (...) {
    stopping = true;
    run.stop();
    producer.join();
    throw;
  }
  producer.join();
  run.stop();
  if (producer_error)
    std::rethrow_exception(producer_error);
  require(cancel ? units.size() == 4
                 : units.size() == frames.size() && accepted == static_cast<int>(frames.size()),
          "Core encoder did not complete the requested lifecycle");
  for (std::size_t i = 0; i < retained.size(); ++i)
    require(tensors_from_sample(retained[i], true).front().copy_payload_bytes() ==
                retained_bytes[i],
            "retained encoded output changed after teardown");
  for (std::size_t i = 0; i < tensors.size(); ++i)
    require(fnv1a(tensors[i]) == hashes[i], "encoder changed input pixels or padding");
  std::cout << "[PASS] " << codec.name << " accepted=" << accepted << " completed=" << units.size()
            << " cancel=" << cancel << " dma=" << dma << " padding=" << padding << "\n";
  return units;
}

void require_pattern_quality(const std::vector<RawFrame>& expected,
                             const std::vector<RawFrame>& decoded) {
  require(decoded.size() == expected.size(), "patterned frame count differs");
  std::array<double, 3> minimum{100, 100, 100};
  for (std::size_t i = 0; i < decoded.size(); ++i) {
    const auto& want = expected[i];
    const auto& got = decoded[i];
    require(want.format == FormatTag::NV12 && got.format == FormatTag::NV12 &&
                want.width == got.width && want.height == got.height &&
                want.bytes.size() == got.bytes.size(),
            "patterned output layout differs");
    // Compare native Y/U/V values without adding RGB chroma interpolation or range conversion.
    for (int plane = 0; plane < 3; ++plane) {
      const int width = plane ? want.width / 2 : want.width;
      const int height = plane ? want.height / 2 : want.height;
      double squared_error = 0;
      for (int row = 0; row < height; ++row)
        for (int col = 0; col < width; ++col) {
          const auto offset =
              plane ? want.width * want.height + row * want.width + 2 * col + plane - 1
                    : row * want.width + col;
          const int difference = static_cast<int>(want.bytes[offset]) - got.bytes[offset];
          squared_error += difference * difference;
        }
      const double mse = squared_error / (width * height);
      const double quality = mse == 0 ? 100 : 10 * std::log10(255.0 * 255.0 / mse);
      require(quality >= 25, "patterned frame " + std::to_string(i) + " plane " +
                                 std::to_string(plane) +
                                 " PSNR below 25 dB: " + std::to_string(quality));
      minimum[plane] = std::min(minimum[plane], quality);
    }
  }
  std::cout << "[PASS] independent Y/U/V minimum PSNR=" << minimum[0] << "/" << minimum[1] << "/"
            << minimum[2] << " dB\n";
}

void sender_contract(const EncodedCodec& codec, const std::vector<RawFrame>& frames,
                     const std::vector<Sample>& units, bool raw, bool sync) {
  using namespace simaai::neat;
  const int port = choose_udp_port();
  RtpReceiver receiver(port, codec, FormatTag::NV12);
  auto options = raw ? nodes::groups::VideoSenderOptions::FromRaw(encoder_options(codec))
                     : nodes::groups::VideoSenderOptions::Passthrough(codec.sender_codec);
  options.video_port_base = port;
  options.sync = sync;
  options.async = sync;
  InputOptions input;
  input.is_live = true;
  input.do_timestamp = false;
  input.block = true;
  input.payload_type = raw ? PayloadType::Image : PayloadType::Encoded;
  input.format = raw ? FormatTag::NV12 : codec.format;
  if (!raw)
    input.caps_override = encoded_caps(codec);
  input.width = g_geometry.width;
  input.height = g_geometry.height;
  input.fps_n = kFps;
  input.fps_d = 1;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  std::vector<Sample> samples;
  if (raw) {
    for (std::size_t i = 0; i < frames.size(); ++i) {
      auto sample = sample_from_tensors(TensorList{tensor_from_frame(frames[i], 64)});
      sample.pts_ns = i * 1000000000LL / kFps;
      sample.dts_ns = sample.pts_ns;
      sample.duration_ns = 1000000000LL / kFps;
      samples.push_back(std::move(sample));
    }
  } else
    samples = units;
  Graph graph("encoder-sender-contract");
  graph.add(nodes::Input(input));
  graph.add(nodes::groups::VideoSender(options));
  RunOptions run_options;
  run_options.startup_preflight = false;
  auto run = graph.build(samples.front(), run_options);
  double receive_span = 0;
  std::exception_ptr producer_error;
  std::thread producer([&] {
    try {
      for (const auto& sample : samples)
        require(run.push(Sample{sample}), "sender rejected input");
      run.close_input();
    } catch (...) {
      producer_error = std::current_exception();
    }
  });
  std::vector<RawFrame> decoded;
  try {
    decoded = receiver.pull_frames(static_cast<int>(frames.size()), true, &receive_span);
  } catch (...) {
    run.stop();
    producer.join();
    throw;
  }
  producer.join();
  run.stop();
  if (producer_error)
    std::rethrow_exception(producer_error);
  if (sync) {
    require(receive_span >= 0.8 * (frames.size() - 1) / kFps,
            "synchronized sender ignored timestamps");
  }
  require_pattern_quality(frames, decoded);
  std::cout << "[PASS] " << codec.name << " sender raw=" << raw << " sync=" << sync
            << " accepted=" << samples.size() << " received=" << decoded.size() << "\n";
}

void reject_unrepresentable_jpeg_dimensions() {
  using namespace simaai::neat::nodes::groups;
  require(simaai::neat::element_exists("jpegenc"), "JPEG geometry test requires jpegenc");
  for (const auto& size : {std::pair{258, 130}, std::pair{2048, 720}, std::pair{640, 2160}}) {
    auto sender = VideoSenderOptions::Passthrough(RtspCodec::MJPEG);
    sender.video_port_base = choose_udp_port();
    auto pipeline = parse_pipeline(
        "videotestsrc num-buffers=1 ! video/x-raw,format=I420,width=" + std::to_string(size.first) +
            ",height=" + std::to_string(size.second) + " ! jpegenc ! " +
            VideoSender(sender).describe_backend(),
        "unsupported RTP/JPEG geometry");
    gst_element_set_state(pipeline.get(), GST_STATE_PLAYING);
    GstObjectPtr<GstBus> bus(gst_element_get_bus(pipeline.get()));
    GstMessage* message = gst_bus_timed_pop_filtered(
        bus.get(), 5 * GST_SECOND,
        static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
    require(message != nullptr, "unsupported JPEG geometry timed out without an error");
    const bool failed = GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR;
    gst_message_unref(message);
    require(failed, "JPEG sender silently accepted unrepresentable dimensions");
  }
  std::cout << "[PASS] encoded JPEG rejects unsupported RTP dimensions\n";
}

void run_encoder_contract(const EncodedCodec& codec) {
  if (codec.format == FormatTag::ENCODED)
    reject_unrepresentable_jpeg_dimensions();
  const auto frames = patterned_frames(32);
  const auto first = encode_contract(codec, frames, false, 64);
  const auto decoded = decode_units(codec, first, kFps, 1);
  require_pattern_quality(frames, decoded);
  const auto second = decode_units(codec, encode_contract(codec, frames, true, 0), kFps, 1);
  require_pattern_quality(frames, second);
  for (std::size_t i = 0; i < decoded.size(); ++i)
    require(decoded[i].bytes == second[i].bytes,
            "decoded encoder output is not deterministic across sessions");
  require_pattern_quality(
      frames,
      decode_units(codec, encode_contract(codec, frames, false, 0, false, true, true), kFps, 1));
  (void)encode_contract(codec, frames, false, 0, true);
  sender_contract(codec, frames, first, true, false);
  sender_contract(codec, frames, first, false, true);
}

std::string image_path_from_args(int argc, char** argv) {
  for (int index = 1; index + 1 < argc; ++index) {
    if (std::string(argv[index]) == "--image") {
      return argv[index + 1];
    }
  }
  if (const char* value = std::getenv("SIMA_VIDEO_SENDER_E2E_IMAGE")) {
    if (*value) {
      return value;
    }
  }
  return sima_test::test_shared_asset_path("tests/assets/preproc_dynamic/ilena_488.jpg").string();
}

std::string scenario_filter_from_args(int argc, char** argv) {
  for (int index = 1; index + 1 < argc; ++index) {
    if (std::string(argv[index]) == "--scenario") {
      return argv[index + 1];
    }
  }
  return {};
}

int positive_int_arg(int argc, char** argv, const char* flag, int default_value) {
  for (int index = 1; index + 1 < argc; ++index) {
    if (std::string(argv[index]) != flag) {
      continue;
    }
    std::size_t consumed = 0;
    const std::string value_text = argv[index + 1];
    const long value = std::stol(value_text, &consumed, 10);
    if (consumed != value_text.size() || value <= 0 || value > std::numeric_limits<int>::max()) {
      throw std::invalid_argument(std::string(flag) + " must be a positive integer");
    }
    return static_cast<int>(value);
  }
  return default_value;
}

TestGeometry geometry_from_args(int argc, char** argv) {
  TestGeometry geometry;
  geometry.width = positive_int_arg(argc, argv, "--width", geometry.width);
  geometry.height = positive_int_arg(argc, argv, "--height", geometry.height);
  if ((geometry.width & 1) != 0 || (geometry.height & 1) != 0) {
    throw std::invalid_argument("accepted raw 4:2:0 E2E geometry must have even width and height");
  }
  return geometry;
}

int run_aggregate_scenarios(int argc, char** argv) {
  int failures = 0;
  int skipped = 0;
  for (std::size_t index = 0; index < kAggregateScenarioNames.size(); ++index) {
    const char* scenario = kAggregateScenarioNames[index];
    std::cout << "[RUN] isolated scenario " << scenario << "\n" << std::flush;

    const pid_t child = ::fork();
    if (child < 0) {
      std::cerr << "[FAIL] " << scenario << ": fork failed\n";
      ++failures;
      continue;
    }
    if (child == 0) {
      std::vector<std::string> arguments;
      arguments.reserve(static_cast<std::size_t>(argc) + 2U);
      for (int argument = 0; argument < argc; ++argument) {
        arguments.emplace_back(argv[argument]);
      }
      arguments.emplace_back("--scenario");
      arguments.emplace_back(scenario);

      std::vector<char*> child_argv;
      child_argv.reserve(arguments.size() + 1U);
      for (std::string& argument : arguments) {
        child_argv.push_back(argument.data());
      }
      child_argv.push_back(nullptr);
      ::execvp(child_argv.front(), child_argv.data());
      ::dprintf(STDERR_FILENO, "[FAIL] %s: execvp failed\n", scenario);
      ::_exit(127);
    }

    int status = 0;
    pid_t waited = -1;
    do {
      waited = ::waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited < 0) {
      ++failures;
      std::cerr << "[FAIL] " << scenario << ": waitpid failed\n";
    } else if (WIFEXITED(status) && WEXITSTATUS(status) == kScenarioSkippedExitCode) {
      ++skipped;
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      ++failures;
      if (WIFSIGNALED(status)) {
        std::cerr << "[FAIL] " << scenario << ": child terminated by signal " << WTERMSIG(status)
                  << "\n";
      } else {
        std::cerr << "[FAIL] " << scenario << ": child exit status " << WEXITSTATUS(status) << "\n";
      }
    }

    // The hardware codec IPC/CMA lifecycle is not process-reentrant. Give the
    // driver a short quiescence window after each isolated child tears down.
    if (index + 1U < kAggregateScenarioNames.size()) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }

  if (failures != 0) {
    std::cerr << "[FAIL] video_sender_adaptive_ingress_e2e_test: " << failures << "/"
              << kAggregateScenarioNames.size() << " isolated scenarios failed\n";
    return 1;
  }
  std::cout << "[OK] video_sender_adaptive_ingress_e2e_test passed "
            << (kAggregateScenarioNames.size() - static_cast<std::size_t>(skipped)) << "/"
            << kAggregateScenarioNames.size() << " isolated real-image scenarios";
  if (skipped != 0) {
    std::cout << "; skipped " << skipped
              << " companion-Internals scenarios because the installed encoder predates the "
                 "layout capability";
  }
  std::cout << "\n";
  return 0;
}

} // namespace

int main(int argc, char** argv) {
  // Runtime work happens on background threads. Preserve the original
  // exception text instead of reducing an unexpected escape to "terminate".
  std::set_terminate([] {
    try {
      if (std::exception_ptr pending = std::current_exception()) {
        std::rethrow_exception(pending);
      }
    } catch (const std::exception& error) {
      std::cerr << "[FATAL] uncaught background exception: " << error.what() << "\n";
    } catch (...) {
      std::cerr << "[FATAL] uncaught non-standard background exception\n";
    }
    std::abort();
  });
  try {
    g_geometry = geometry_from_args(argc, argv);
  } catch (const std::exception& error) {
    return fail_test(error.what());
  }
  if (scenario_filter_from_args(argc, argv).empty()) {
    return run_aggregate_scenarios(argc, argv);
  }
  try {
    simaai::neat::gst_init_once();
    const auto encoder_scenario = scenario_filter_from_args(argc, argv);
    for (const auto& codec : {kH264, kH265, kMjpeg}) {
      const std::string suffix = codec.format == FormatTag::H264   ? "h264"
                                 : codec.format == FormatTag::H265 ? "h265"
                                                                   : "mjpeg";
      if (encoder_scenario == "encoder_" + suffix) {
        run_encoder_contract(codec);
        return 0;
      }
    }
    if (encoder_scenario == "encoder_fractional") {
      const auto frames = patterned_frames(32);
      for (const auto& codec : {kH264, kH265}) {
        const auto units =
            encode_contract(codec, frames, false, 0, false, false, false, 30000, 1001);
        require_pattern_quality(frames, decode_units(codec, units, 30000, 1001));
        const auto low_rate_units =
            encode_contract(codec, frames, false, 0, false, false, false, 15, 2);
        require_pattern_quality(frames, decode_units(codec, low_rate_units, 8000, 1067));
      }
      const auto direct = encode_contract(kH264, frames, true, 0, false, false, false, 30000, 1001,
                                          simaai::neat::EncoderInputPolicy::RequireDirect);
      require_pattern_quality(frames, decode_units(kH264, direct, 30000, 1001));
      return 0;
    }
    if (encoder_scenario == "encoder_concurrent") {
      const auto frames = patterned_frames(16);
      std::exception_ptr first_error, second_error;
      std::thread first([&] {
        try {
          (void)encode_contract(kH264, frames, false, 0);
        } catch (...) {
          first_error = std::current_exception();
        }
      });
      std::thread second([&] {
        try {
          (void)encode_contract(kH265, frames, false, 0);
        } catch (...) {
          second_error = std::current_exception();
        }
      });
      first.join();
      second.join();
      if (first_error)
        std::rethrow_exception(first_error);
      if (second_error)
        std::rethrow_exception(second_error);
      return 0;
    }
    const bool layout_aware = encoder_supports_layout_aware_input();
    const std::string image_path = image_path_from_args(argc, argv);
    const std::string scenario_filter = scenario_filter_from_args(argc, argv);
    std::cout << "[INFO] test_geometry=" << g_geometry.width << "x" << g_geometry.height << "\n";
    require(std::filesystem::is_regular_file(image_path),
            "missing real-image fixture: " + image_path);

    const RawFrame rgb = load_real_image(image_path);
    const std::array<RawFrame, 5> inputs{{
        rgb,
        convert_frame(rgb, FormatTag::BGR),
        convert_frame(rgb, FormatTag::GRAY8),
        convert_frame(rgb, FormatTag::NV12),
        convert_frame(rgb, FormatTag::I420),
    }};
    const auto frame_for = [&inputs](FormatTag format) -> const RawFrame& {
      for (const RawFrame& frame : inputs) {
        if (frame.format == format) {
          return frame;
        }
      }
      throw std::runtime_error("missing converted real-image frame");
    };

    const std::array<RawScenario, 9> scenarios{{
        {"system_nv12_tight", FormatTag::NV12, sima_test::legacy_input_policy::SystemMemory, 0,
         false, Topology::Connected, true},
        {"system_nv12_padded", FormatTag::NV12, sima_test::legacy_input_policy::SystemMemory, 128,
         false, Topology::Connected, false},
        {"auto_nv12", FormatTag::NV12, InputMemoryPolicy::Auto, 0, true, Topology::Fanout, false},
        {"ev74_nv12", FormatTag::NV12, sima_test::legacy_input_policy::Cma, 0, true,
         Topology::Linear, false},
        {"system_i420_tight", FormatTag::I420, sima_test::legacy_input_policy::SystemMemory, 0,
         false, Topology::Connected, false},
        {"system_i420_padded", FormatTag::I420, sima_test::legacy_input_policy::SystemMemory, 128,
         false, Topology::Connected, false},
        {"system_rgb", FormatTag::RGB, sima_test::legacy_input_policy::SystemMemory, 0, false,
         Topology::Linear, false},
        {"system_bgr", FormatTag::BGR, sima_test::legacy_input_policy::SystemMemory, 0, false,
         Topology::Linear, false},
        {"system_gray8", FormatTag::GRAY8, sima_test::legacy_input_policy::SystemMemory, 0, false,
         Topology::Linear, false},
    }};

    int failures = 0;
    std::size_t executed = 0;
    for (const RawScenario& scenario : scenarios) {
      if (!scenario_filter.empty() && scenario_filter != scenario.name) {
        continue;
      }
      ++executed;
      // The legacy encoder ignores GstVideoMeta. Its fallback still covers
      // tight NV12 and converted formats, but padded NV12 needs the companion
      // Internals layout fix to avoid interpreting padding as pixels.
      if (!layout_aware && scenario.format == FormatTag::NV12 && scenario.row_padding != 0) {
        std::cout << "[SKIP] " << scenario.name
                  << ": installed neatencoder predates input-layout-aware\n";
        return kScenarioSkippedExitCode;
      }
      try {
        const RawFrame& input = frame_for(scenario.format);
        const RawFrame expected =
            scenario.format == FormatTag::RGB ? rgb : convert_frame(input, FormatTag::RGB);
        RawScenario effective = scenario;
        effective.expect_direct = scenario.expect_direct && layout_aware;
        run_raw_scenario(effective, input, expected);
      } catch (const std::exception& error) {
        ++failures;
        std::cerr << "[FAIL] " << scenario.name << ": " << error.what() << "\n";
      }
    }

    struct PluginScenario {
      const char* name;
      FormatTag format;
      bool use_sima_memory;
    };
    const std::array<PluginScenario, 4> plugin_scenarios{{
        {"plugin_padded_nv12_system", FormatTag::NV12, false},
        {"plugin_padded_nv12_sima", FormatTag::NV12, true},
        {"plugin_padded_i420_system", FormatTag::I420, false},
        {"plugin_padded_i420_sima", FormatTag::I420, true},
    }};
    for (const PluginScenario& scenario : plugin_scenarios) {
      if (!scenario_filter.empty() && scenario_filter != scenario.name) {
        continue;
      }
      ++executed;
      if (!layout_aware) {
        std::cout << "[SKIP] " << scenario.name
                  << ": installed neatencoder predates input-layout-aware\n";
        return kScenarioSkippedExitCode;
      }
      try {
        const RawFrame& input = frame_for(scenario.format);
        const RawFrame expected = convert_frame(input, FormatTag::RGB);
        run_plugin_padded_scenario(scenario.name, input, expected, scenario.use_sima_memory);
      } catch (const std::exception& error) {
        ++failures;
        std::cerr << "[FAIL] " << scenario.name << ": " << error.what() << "\n";
      }
    }

    struct EncodedScenario {
      const char* name;
      const EncodedCodec* codec;
      bool native_decode;
    };
    const std::array<EncodedScenario, 4> encoded_scenarios{{
        {"encoded_h264_passthrough", &kH264, false},
        {"encoded_h265_passthrough", &kH265, false},
        {"native_h264_to_h264", &kH264, true},
        {"native_h265_to_h264", &kH265, true},
    }};
    std::optional<std::vector<Sample>> h264_access_units;
    std::optional<std::vector<Sample>> h265_access_units;
    const auto access_units_for = [&](const EncodedCodec& codec) -> const std::vector<Sample>& {
      auto& cached = codec.format == FormatTag::H264 ? h264_access_units : h265_access_units;
      if (!cached.has_value()) {
        cached = generate_access_units(codec, rgb);
      }
      return *cached;
    };

    for (const EncodedScenario& scenario : encoded_scenarios) {
      if (!scenario_filter.empty() && scenario_filter != scenario.name) {
        continue;
      }
      ++executed;
      try {
        require(!scenario.native_decode || simaai::neat::element_exists("neatdecoder"),
                std::string(scenario.name) +
                    ": required release E2E dependency is unavailable: neatdecoder");
        run_encoded_sender_scenario(scenario.name, *scenario.codec,
                                    access_units_for(*scenario.codec), rgb, scenario.native_decode);
      } catch (const std::exception& error) {
        ++failures;
        std::cerr << "[FAIL] " << scenario.name << ": " << error.what() << "\n";
      }
    }

    require(executed != 0U, "requested scenario does not exist: " + scenario_filter);
    if (failures != 0) {
      std::cerr << "[FAIL] video_sender_adaptive_ingress_e2e_test: " << failures << "/" << executed
                << " scenarios failed\n";
      return 1;
    }
    std::cout << "[OK] video_sender_adaptive_ingress_e2e_test passed all " << executed
              << " real-image scenarios\n";
    return 0;
  } catch (const std::exception& error) {
    return fail_test(error.what());
  }
}
