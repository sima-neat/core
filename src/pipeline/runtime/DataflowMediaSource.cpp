// An IP camera on the Dataflow backend: the camera chain's nodes, their options, and the decoder
// (DataflowMediaSource.h).

#include "pipeline/runtime/DataflowMediaSource.h"

#include "builder/internal/ElementNames.h"
#include "nodes/common/Queue.h"
#include "nodes/common/internal/QueueOptionsAccess.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/io/HttpSource.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/io/internal/CameraInputUsb.h"
#include "nodes/rtp/H264CapsFixup.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/rtp/H265Depacketize.h"
#include "nodes/rtp/RTPJpegDepacketize.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/DataflowErrorMap.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/CredentialRedaction.h"
#include "pipeline/internal/PipelineBuild.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <cmath>
#include <exception>
#include <numeric>
#include <semaphore>
#include <utility>
#include <string>
#include <string_view>
#include <system_error>

#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

namespace simaai::neat::runtime {

namespace {

using pipeline_internal::DataflowNotCarried;
constexpr const char* kOutputCaps = " (the group's option output_caps)";
constexpr const char* kLoaded =
    "it comes from a saved Graph, which keeps no options of a source: build it in the program";

// A node as a refusal names it (DataflowGraphCompiler.cpp's node_text): its kind and its label, a
// source's label without its credentials.
std::string text_of(const Node& node) {
  const std::string label = dataflow_node_label(node);
  return label.empty() ? node.kind() : node.kind() + " '" + label + "'";
}

// What the native path hands on: the decoder's frames as they are, in the format the chain's
// decoder gives (`frames`: NV12, or NV16 from a 4:2:2 Motion JPEG camera with out_format = NV16).
std::string as_they_are(std::string_view frames) {
  return "the backend hands on the decoder's " + std::string(frames) + " frames as they are";
}

std::string lower_trimmed(std::string_view text) {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

const char* decode_type_text(SimaDecodeType type) {
  switch (type) {
  case SimaDecodeType::H264:
    return "H264";
  case SimaDecodeType::JPEG:
    return "JPEG";
  case SimaDecodeType::MJPEG:
    return "MJPEG";
  case SimaDecodeType::H265:
    return "H265";
  }
  return "?";
}

using Codec = DataflowCameraConfig::Codec;

// A camera chain's codec as a refusal names it, with its depacketizer.
std::string codec_text(Codec codec) {
  switch (codec) {
  case Codec::H265:
    return "H.265 (H265Depacketize)";
  case Codec::Jpeg:
    return "Motion JPEG (RTPJpegDepacketize)";
  case Codec::H264:
    break;
  }
  return "H.264 (H264Depacketize)";
}

// SimaDecodeOptions::decoder_tuning, as the decoder matches it (SimaDecode.cpp: ASCII case and
// surrounding space ignored; its constructor refused every other value).
DataflowCameraConfig::Tuning tuning_of(const std::string& value) {
  using Tuning = DataflowCameraConfig::Tuning;
  const std::string name = lower_trimmed(value);
  if (name.empty()) {
    return Tuning::Stream;
  }
  if (name == "auto") {
    return Tuning::Auto;
  }
  if (name == "default") {
    return Tuning::Default;
  }
  if (name == "low-memory" || name == "low_memory" || name == "memory") {
    return Tuning::LowMemory;
  }
  return Tuning::ThroughputLowLatency; // its four spellings
}

// A local camera's chain, its CameraInput alone (DataflowCameraConfig::Bus), or nullopt and `why`.
// Nothing is opened here. How each option is taken:
// - transport: MIPI gives Bus::Mipi; USB gives Bus::Usb, its JPEGs decoded (codec Jpeg).
// - format: compared in any case; a MIPI camera takes "NV12" only, a USB camera "NV12" or "NV16"
//   (yuv422), decoded in the chain (codec Jpeg); "MJPEG" gives the camera's JPEGs as units
//   (local_units: to Outputs, to a SimaDecode behind it, or to both); "YUYV" gives the camera's
//   packed 4:2:2 frames as they are (yuyv: no decoder).
// - width, height: the size its frames must have, checked once the camera is open.
// - framerate_num, framerate_den: asked of the camera; the caps text carries the fraction as
//   asked and each frame's duration comes from it.
// - insert_queue, leaky_queue, queue_depth: the frames link. insert and leaky give KeepLatest
//   (DropOldest), insert without leaky gives Block, each queue_depth deep (0: the Output's depth);
//   no insert gives KeepLatest at the Output's depth. A Queue node right behind the camera decides
//   instead.
// - buffer_name, allow_cpu_fallback, camera_name, capture_buffer_count: read from the node when the
//   camera is opened; no effect here.
std::optional<DataflowCameraConfig> plan_local_camera(const std::shared_ptr<Node>& node,
                                                      std::size_t vertex, std::string element,
                                                      DataflowNotCarried* why) {
  const CameraInputOptions& opt = *simaai::neat::internal::camera::camera_input_options(*node);
  DataflowCameraConfig out;
  out.local = node;
  out.source_vertex = vertex;
  out.source_text = text_of(*node);
  out.decoder_text = out.source_text;
  out.source_element = element;
  out.stream_name = std::move(element);
  const std::string format = dataflow_local_camera_format(opt);
  const auto decline = [&](std::string fact) {
    why->code = error_codes::kOptionOutOfRange;
    why->subject = "node " + out.source_text;
    why->fact = std::move(fact);
    return std::nullopt;
  };
  if (opt.transport == CameraTransport::MIPI) {
    out.bus = DataflowCameraConfig::Bus::Mipi;
    if (format != "NV12") {
      return decline("it captures " + opt.format +
                     " frames, and a MIPI camera on this backend gives NV12 frames");
    }
  } else {
    out.bus = DataflowCameraConfig::Bus::Usb;
    if (format == "MJPEG") {
      // The camera's JPEGs as they are: an encoded chain unless a SimaDecode follows
      // (plan_dataflow_camera), its units' stream the camera's element.
      out.codec = Codec::Jpeg;
      out.local_units = true;
      out.encoded = true;
      out.decoder_text.clear();
      out.parameter_set_interval = 0;
      out.units_parameter_set_interval = 0;
    }
    if (format == "YUYV") {
      out.yuyv = true;
    } else if (!out.local_units) {
      out.codec = Codec::Jpeg;
      out.yuv422 = format == "NV16";
    }
  }
  out.stated_width = static_cast<int>(opt.width);
  out.stated_height = static_cast<int>(opt.height);
  out.stated_by = "CameraInput width, height";
  if (opt.framerate_den > 0U) {
    out.local_fps_num = opt.framerate_num;
    out.local_fps_den = opt.framerate_den;
  }
  if (opt.insert_queue) {
    QueueOptions queue;
    queue.overflow_policy = opt.leaky_queue ? OverflowPolicy::KeepLatest : OverflowPolicy::Block;
    if (opt.queue_depth > 0U) {
      queue.max_buffers = static_cast<int>(opt.queue_depth);
    }
    out.frames_queue = queue;
  }
  return out;
}

} // namespace

std::string dataflow_node_label(const Node& node) {
  std::string label = pipeline_internal::redact_gst_credentials(node.user_label());
  if (const std::size_t host = label.find("://");
      node.kind() == "HttpSource" && host != std::string::npos) {
    label.resize(std::min(label.find_first_of("/?#", host + 3), label.size()));
  }
  return label;
}

DataflowCameraNode dataflow_camera_node(const Node& node) {
  const std::string kind = node.kind();
  // A local camera (MIPI or USB) is its chain's source; UsbCameraInput, GStreamer's USB node, is
  // not (the qualifier refuses it by name).
  if (kind == "RTSPInput" || kind == "CameraInput" || kind == "FileInput" || kind == "HttpSource") {
    return DataflowCameraNode::Source;
  }
  if (kind == "Queue") {
    return DataflowCameraNode::Queue;
  }
  if (kind == "H264Depacketize" || kind == "H265Depacketize" || kind == "RTPJpegDepacketize" ||
      kind == "VideoTrackSelect" || kind == "MultipartJpegDemux") {
    return DataflowCameraNode::Depacketize;
  }
  // A Motion JPEG chain's JpegParse and EncodedCapsFixup: the source's JPEG units are already
  // rtpjpegdepay's followed by jpegparse's, and their caps are the stream's.
  if (kind == "H264CapsFixup" || kind == "JpegParse" || kind == "EncodedCapsFixup") {
    return DataflowCameraNode::CapsFixup;
  }
  if (kind == "H264Parse") {
    return DataflowCameraNode::Parse;
  }
  if (kind == "SimaDecode" || kind == "H264Decode") {
    return DataflowCameraNode::Decoder;
  }
  return DataflowCameraNode::None;
}

std::string dataflow_camera_node_fact(const Node& node, std::string_view frames) {
  const std::string kind = node.kind();
  if (kind == "H264Parse") {
    return "it splits a byte stream into access units, and a camera's chain hands the decoder "
           "whole access units (H264Depacketize)";
  }
  if (kind == "VideoConvert") {
    return std::string("it converts the decoded frames with GStreamer's videoconvert "
                       "(the group's option use_videoconvert adds it), and ") +
           as_they_are(frames);
  }
  if (kind == "VideoScale") {
    return std::string("it scales the decoded frames with GStreamer's videoscale "
                       "(the group's option use_videoscale adds it), and ") +
           as_they_are(frames);
  }
  if (kind == "VideoRate") {
    return "it limits the rate of a camera's decoded frames (the group's option use_videorate adds "
           "it): put it right behind the decoder or its Queue, and the CapsRaw that states the "
           "rate behind it";
  }
  if (kind == "CapsRaw") {
    return std::string("it is a GStreamer caps filter on the decoded frames (the group's options "
                       "output_caps and use_videorate add it), carried right behind a decoder or "
                       "a VideoRate only, and ") +
           as_they_are(frames);
  }
  if (kind == "CustomNode") {
    return "it is a GStreamer fragment (the group's option extra_fragment adds it)";
  }
  return {};
}

std::optional<OutputSpec> dataflow_camera_caps(const Node& node) {
  const auto* const caps =
      node.kind() == "CapsRaw" ? dynamic_cast<const OutputSpecProvider*>(&node) : nullptr;
  return caps ? std::optional(caps->output_spec({})) : std::nullopt;
}

bool dataflow_rate_node(const Node& node) {
  return node.kind() == "VideoRate" || dataflow_camera_caps(node).has_value();
}

bool state_dataflow_camera_caps(const Node& caps, bool limits, DataflowCameraConfig& camera,
                                DataflowNotCarried* why) {
  OutputSpec stated = dataflow_camera_caps(caps).value_or(OutputSpec{});
  const char* const frames = camera.yuyv ? "YUY2" : camera.yuv422 ? "NV16" : "NV12";
  if (!stated.format.empty() && stated.format != frames) {
    *why = {error_codes::kMediaCaps,
            "option format = " + stated.format + " of node " + text_of(caps) + kOutputCaps,
            "it asks for " + stated.format + " frames, and " + as_they_are(frames)};
    return false;
  }
  if (limits) {
    camera.limit_fps = std::max(camera.limit_fps, std::exchange(stated.fps_num, 0));
  }
  for (const auto value : {&OutputSpec::width, &OutputSpec::height, &OutputSpec::fps_num}) {
    if (int& before = camera.caps.*value; before <= 0) {
      before = stated.*value;
    } else if (stated.*value > 0 && stated.*value != before) {
      *why = {error_codes::kMediaCaps, "node " + text_of(caps) + kOutputCaps,
              "another CapsRaw of this camera states another size or rate"};
      return false;
    }
  }
  camera.stated_fps = camera.stated_fps > 0 ? camera.stated_fps : camera.caps.fps_num;
  return true;
}

std::string dataflow_local_camera_format(const CameraInputOptions& opt) {
  std::string format = opt.format;
  for (char& c : format) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return format;
}

DataflowCameraFramesName dataflow_camera_frames_name(const DataflowCameraConfig& camera,
                                                     bool merged) {
  if (!camera.local) {
    return {.label = camera.frames_label};
  }
  if (camera.local_units) {
    DataflowCameraFramesName units;
    units.units_unnamed = !merged;
    return units;
  }
  const CameraInputOptions* opt =
      simaai::neat::internal::camera::camera_input_options(*camera.local);
  if (!opt || opt->buffer_name.empty()) {
    return {};
  }
  return {opt->buffer_name, !merged};
}

std::string_view dataflow_camera_frames(const Node& decoder) {
  if (const auto* usb = simaai::neat::internal::camera::usb_camera_input_options(decoder)) {
    const std::string format = dataflow_local_camera_format(*usb);
    return format == "NV16" ? "NV16" : format == "YUYV" ? "YUYV" : "NV12";
  }
  const auto* decode = dynamic_cast<const SimaDecode*>(&decoder);
  return decode != nullptr && decode->options().type == SimaDecodeType::MJPEG &&
                 decode->options().out_format.str() == "NV16"
             ? "NV16"
             : "NV12";
}

std::optional<DataflowCameraConfig>
plan_dataflow_camera(std::span<const std::shared_ptr<Node>> chain,
                     std::span<const std::size_t> vertices, const std::string& prefix,
                     const std::string& suffix, DataflowNotCarried* why) {
  const auto decline = [why](std::string subject, std::string fact) {
    why->code = error_codes::kOptionOutOfRange;
    why->subject = std::move(subject);
    why->fact = std::move(fact);
    return std::nullopt;
  };
  std::optional<DataflowCameraConfig> local;
  if (!chain.empty() && chain.front()->kind() == "CameraInput") {
    local = plan_local_camera(
        chain.front(), vertices.empty() ? 0U : vertices.front(),
        apply_name_transform(NameTransform{prefix, suffix},
                             "n" + std::to_string(vertices.empty() ? 0U : vertices.front()) +
                                 "_camera_src"),
        why);
    // A camera that decodes its JPEGs itself is its chain alone (the compiler's qualifier); a
    // "MJPEG" camera's chain goes on to a SimaDecode, read below as an IP camera's decoder.
    if (!local || chain.size() == 1U) {
      return local;
    }
  }
  DataflowCameraConfig out = local ? std::move(*local) : DataflowCameraConfig{};
  const auto state_size = [&out](int width, int height, std::string by) {
    if (width > 0 && height > 0 && out.stated_by.empty()) {
      out.stated_width = width;
      out.stated_height = height;
      out.stated_by = std::move(by);
    }
  };
  int depacketize_fps = 0;
  int decoder_fps = 0;
  int decoder_width = 0; // a SimaDecode's dec_width, dec_height (0: not set)
  int decoder_height = 0;
  int depacketize_interval = -1; // H264Depacketize's h264parse config-interval (-1: not set)
  const H264Parse* parser = nullptr;
  std::string parser_text;
  std::size_t parser_vertex = 0;
  std::size_t depacketize_vertex = 0;
  std::size_t jpegparse_vertex = 0;
  std::string depacketize_text;
  // An element's name as its node's backend_fragment names it and the Graph's build renders it
  // (GraphNaming.cpp).
  const auto element_name = [&](const std::string& name) {
    return apply_name_transform(NameTransform{prefix, suffix}, name);
  };
  for (std::size_t k = local ? 1U : 0U; k < chain.size(); ++k) {
    const std::shared_ptr<Node>& node = chain[k];
    const std::size_t vertex = k < vertices.size() ? vertices[k] : k;
    const DataflowCameraNode role = dataflow_camera_node(*node);
    if (local && role != DataflowCameraNode::Queue && role != DataflowCameraNode::Decoder) {
      return decline("node " + text_of(*node),
                     "it is fed a USB camera's JPEG frames, which go on this backend to Outputs "
                     "or to a SimaDecode of type MJPEG (a Queue between them allowed)");
    }
    // Graph::load knows such a node by its GStreamer text alone. A source and a Queue say so below.
    if (role != DataflowCameraNode::Source && role != DataflowCameraNode::Queue &&
        dynamic_cast<const SerializedElementNames*>(node.get())) {
      return decline("node " + text_of(*node),
                     "it comes from a saved Graph, which keeps no options of a camera's nodes: "
                     "build it in the program");
    }
    switch (role) {
    case DataflowCameraNode::Source: {
      out.source_text = text_of(*node);
      out.source_vertex = vertex;
      if (node->kind() == "FileInput") {
        out.bus = DataflowCameraConfig::Bus::File;
        out.file = std::dynamic_pointer_cast<const FileInput>(node);
        if (!out.file) {
          return decline("node " + out.source_text, kLoaded);
        }
        break;
      }
      if (node->kind() == "HttpSource") {
        out.bus = DataflowCameraConfig::Bus::Http;
        out.http = std::dynamic_pointer_cast<const HttpSource>(node);
        if (!out.http) {
          return decline("node " + out.source_text, kLoaded);
        }
        const std::string& url = out.http->options().location;
        const std::string scheme = lower_trimmed(std::string_view(url).substr(0, url.find("://")));
        if (scheme != "http" && scheme != "https") {
          return decline("node HttpSource", "its URL is no http:// or https:// address");
        }
        break;
      }
      const auto source = std::dynamic_pointer_cast<const RTSPInput>(node);
      if (!source) {
        return decline("node " + out.source_text, kLoaded);
      }
      out.source = source;
      out.source_url = pipeline_internal::redact_gst_credentials(source->url());
      out.source_element = element_name("n" + std::to_string(vertex) + "_rtspsrc");
      const std::string& url = source->url();
      const std::size_t scheme_end = url.find("://");
      if (scheme_end == std::string::npos) {
        return decline("node " + out.source_text,
                       "its URL has no scheme, and the backend reads a camera at an rtsp:// URL");
      }
      const std::string scheme = lower_trimmed(std::string_view(url).substr(0, scheme_end));
      if (scheme != "rtsp") {
        return decline("node " + out.source_text,
                       "its URL's scheme is '" + scheme +
                           "://', and the backend reads a camera at an rtsp:// URL (RTSP with "
                           "RTP on its TCP connection)");
      }
      if (!source->buffer_mode().empty() && source->buffer_mode() != "none") {
        return decline("option RTSPInput::buffer_mode = '" + source->buffer_mode() + "'",
                       "it selects a mode of GStreamer's RTP jitter buffer (rtspsrc's "
                       "buffer-mode), and this backend takes the frames' times from RTP alone "
                       "('none')");
      }
      out.tcp = source->tcp();
      // Reconnect as on GStreamer: an interval above 0
      // is develop's reconnect exactly (RtspReconnect.cpp: that many seconds without media, then
      // attempts that far apart); interval 0, the default, is no automatic reconnect (RTSPInput.h:
      // "zero timeout disables it"), and so are attempts 0 (develop's "only report the loss").
      // Attempts per outage, -1 without a limit (RTSPInput accepts no other negative).
      const int interval_sec = source->reconnect_interval_sec();
      out.reconnect_attempts = source->reconnect_attempts();
      if (interval_sec > 0) {
        out.reconnect_interval_ms =
            static_cast<std::uint32_t>(std::min<long long>(interval_sec, 4'294'967LL) * 1000LL);
        out.silence_ms = 0U; // the interval
      }
      // As rtspsrc takes it (a guint property: GStreamer's build takes a negative value as the
      // unsigned number it is, without a word).
      out.latency_ms = static_cast<std::uint32_t>(source->latency_ms());
      out.drop_on_latency = source->drop_on_latency();
      break;
    }
    case DataflowCameraNode::Queue: {
      const QueueOptions options = nodes_internal::queue_of(*node).value_or(QueueOptions{});
      if (options.overflow_policy != OverflowPolicy::Block &&
          !(out.http && options.overflow_policy == OverflowPolicy::KeepLatest)) {
        if (out.http) {
          return decline("node " + text_of(*node),
                         "it keeps the oldest pictures (QueueOptions::overflow_policy "
                         "DropIncoming), and this backend hands the newest one of an HTTP camera "
                         "to the decoder: use KeepLatest");
        }
        return decline(
            "node " + text_of(*node),
            std::string("it drops data (QueueOptions::overflow_policy ") +
                (options.overflow_policy == OverflowPolicy::KeepLatest ? "KeepLatest"
                                                                       : "DropIncoming") +
                ") in front of the decoder, and a camera's access units are not dropped one at a "
                "time (a lost unit spoils the frames that follow it)");
      }
      break;
    }
    case DataflowCameraNode::Depacketize: {
      // The chain's one depacketizer decides its codec (the compiler admits one, in front of
      // the decoder).
      const std::string kind = node->kind();
      if (out.file) {
        const auto* const track = dynamic_cast<const VideoTrackSelect*>(node.get());
        out.video_track = track ? track->video_pad_index() : 0;
        break;
      }
      if (out.http) { // DataflowHttpReader needs neither the boundary nor the parts' types
        const auto* const demux = dynamic_cast<const MultipartJpegDemux*>(node.get());
        if (demux && !demux->capture_headers().empty()) {
          return decline("option MultipartJpegDemuxOptions::header_capture",
                         "it puts headers of the parts into Sample::attributes "
                         "(HttpMjpegDecodedInputOptions::header_capture sets it), and this backend "
                         "reads no part's headers");
        }
        out.codec = Codec::Jpeg;
        break;
      }
      int payload_type = 0;
      if (kind == "H265Depacketize") {
        const auto& depay = static_cast<const H265Depacketize&>(*node);
        out.codec = Codec::H265;
        payload_type = depay.payload_type();
        // Its caps filter's rate (H265Depacketize::backend_fragment), for an encoded pull's caps.
        out.caps_fixup_fps = std::max(depay.source_fps(), 0);
      } else if (kind == "RTPJpegDepacketize") {
        out.codec = Codec::Jpeg;
        payload_type = static_cast<const RTPJpegDepacketize&>(*node).payload_type();
      } else {
        const auto& depay = static_cast<const H264Depacketize&>(*node);
        out.codec = Codec::H264;
        payload_type = depay.payload_type();
        depacketize_interval = depay.h264_parse_config_interval();
        if (depay.enforce_h264_caps()) {
          state_size(depay.h264_width(), depay.h264_height(),
                     "H264Depacketize::h264_width, h264_height");
          depacketize_fps = std::max(depay.h264_fps(), 0);
        }
      }
      if (payload_type > 127) {
        return decline("option " + kind + "::payload_type = " + std::to_string(payload_type),
                       "it is above 127, the largest RTP payload type");
      }
      out.payload_type = payload_type > 0 ? static_cast<std::uint8_t>(payload_type) : 0U;
      depacketize_vertex = vertex;
      depacketize_text = text_of(*node);
      break;
    }
    case DataflowCameraNode::CapsFixup: {
      // Fallbacks for caps the stream does not state: the stream's SPS (or JPEG header) states
      // them. Each in its own codec's chain only.
      const std::string kind = node->kind();
      const bool jpeg_node = kind != "H264CapsFixup";
      if (jpeg_node != (out.codec == Codec::Jpeg) || (!jpeg_node && out.codec != Codec::H264)) {
        return decline("node " + text_of(*node),
                       "it is a node of " + std::string(jpeg_node ? "a Motion JPEG" : "an H.264") +
                           " camera's chain, behind the depacketizer of " + codec_text(out.codec));
      }
      if (kind == "H264CapsFixup") {
        out.caps_fixup_fps = std::max(static_cast<const H264CapsFixup&>(*node).fallback_fps(), 0);
      }
      if (kind == "JpegParse") {
        out.jpeg_parsed = true;
        jpegparse_vertex = vertex;
      }
      if (kind == "EncodedCapsFixup") {
        const EncodedCapsFixupOptions& fixup =
            static_cast<const EncodedCapsFixup&>(*node).options();
        const std::string media = lower_trimmed(fixup.media_type);
        if (media != "image/jpeg") {
          return decline("node " + text_of(*node),
                         "it states the caps '" + media +
                             "' behind the depacketizer of Motion JPEG (image/jpeg)");
        }
        // The rate it puts in caps that state none (GraphBuildPipeline's encoded_caps_fixup_apply):
        // the SDP's (use_rtsp_sdp_fps), which rtpjpegdepay's caps state already, else its own.
        out.caps_fixup_fps = std::max(fixup.fallback_fps, 0);
      }
      break;
    }
    case DataflowCameraNode::Parse: {
      if (out.file) {
        break; // the reader hands on whole access units, each keyframe with its parameter sets
      }
      // A second h264parse behind H264Depacketize's: access units in, access units out; only its
      // config-interval changes the bytes (the mapping below). Another framing is not carried.
      parser = &static_cast<const H264Parse&>(*node);
      parser_text = text_of(*node);
      if (out.codec != Codec::H264) {
        return decline("node " + parser_text,
                       "it is a node of an H.264 camera's chain, behind the depacketizer of " +
                           codec_text(out.codec));
      }
      parser_vertex = vertex;
      const H264ParseOptions& o = parser->options();
      if (o.enforce_caps && o.stream_format == H264ParseOptions::StreamFormat::AVC) {
        return decline("option H264ParseOptions::stream_format = AVC of node " + parser_text,
                       "it asks h264parse for AVC framing, and an encoded camera Output on this "
                       "backend gives Annex-B access units (byte-stream)");
      }
      if (o.enforce_caps && o.alignment == H264ParseOptions::Alignment::NAL) {
        return decline("option H264ParseOptions::alignment = NAL of node " + parser_text,
                       "it asks h264parse for one NAL unit per buffer, and an encoded camera "
                       "Output on this backend gives one access unit per pull");
      }
      break;
    }
    case DataflowCameraNode::Decoder: {
      out.decoder_text = text_of(*node);
      out.decoder_vertex = vertex;
      std::string element;
      if (const auto* decode = dynamic_cast<const SimaDecode*>(node.get())) {
        const SimaDecodeOptions& o = decode->options();
        const std::string type =
            std::string("option SimaDecodeOptions::type = ") + decode_type_text(o.type);
        if (o.type == SimaDecodeType::JPEG) {
          return decline(type, "it decodes single JPEG images, and a camera's Motion JPEG "
                               "stream is decoded by SimaDecodeType::MJPEG");
        }
        const Codec decodes = o.type == SimaDecodeType::H265    ? Codec::H265
                              : o.type == SimaDecodeType::MJPEG ? Codec::Jpeg
                                                                : Codec::H264;
        if (decodes != out.codec) {
          return decline(type, "it decodes another codec than the camera chain's " +
                                   codec_text(out.codec));
        }
        const std::string format = o.out_format.empty() ? "NV12" : o.out_format.str();
        if (format == "NV16" && out.codec == Codec::Jpeg) {
          out.yuv422 = true; // a 4:2:2 Motion JPEG stream's frames, as they are
        } else if (format != "NV12") {
          // H.264's refusal keeps its text; the other codecs' name the formats they give.
          return decline(
              "option SimaDecodeOptions::out_format = " + format,
              "it asks the decoder for " + format + " frames, and " + as_they_are("NV12") +
                  (out.codec == Codec::Jpeg ? " (NV16 frames from a 4:2:2 Motion JPEG stream with "
                                              "out_format = NV16)"
                                            : ""));
        }
        if (!o.raw_output) {
          return decline("option SimaDecodeOptions::raw_output = false",
                         std::string("it converts the decoded frames with GStreamer's "
                                     "videoconvert, and ") +
                             as_they_are(out.yuv422 ? "NV16" : "NV12") +
                             " (set SimaDecodeOptions::raw_output, or the group's option "
                             "decoder_raw_output, to true: the default; VideoInputGroup clears it "
                             "for output_caps in system memory)");
        }
        out.tuning = tuning_of(o.decoder_tuning);
        out.output_buffers = o.num_buffers > 0 ? static_cast<std::uint32_t>(o.num_buffers) : 0U;
        out.input_buffers = o.input_buffers > 0 ? static_cast<std::uint32_t>(o.input_buffers) : 0U;
        out.memory_opt = o.memory_opt;
        state_size(o.dec_width, o.dec_height, "SimaDecodeOptions::dec_width, dec_height");
        decoder_fps = std::max(o.dec_fps, 0);
        decoder_width = std::max(o.dec_width, 0);
        decoder_height = std::max(o.dec_height, 0);
        element = o.decoder_name;
      } else {
        const auto& legacy = static_cast<const H264Decode&>(*node);
        if (out.codec != Codec::H264) {
          return decline("node " + out.decoder_text,
                         "it decodes H.264, and the camera chain's depacketizer reads " +
                             codec_text(out.codec));
        }
        const std::string format = legacy.out_format().empty() ? "NV12" : legacy.out_format();
        if (format != "NV12") {
          return decline("option out_format = " + format + " of node H264Decode",
                         "it asks the decoder for " + format + " frames, and " +
                             as_they_are("NV12"));
        }
        if (!legacy.raw_output()) {
          return decline("option raw_output = false of node H264Decode",
                         std::string("it converts the decoded frames with GStreamer's "
                                     "videoconvert, and ") +
                             as_they_are("NV12") +
                             " (raw_output = false is H264Decode's default: construct it with "
                             "raw_output = true, or use SimaDecode)");
        }
        out.output_buffers =
            legacy.num_buffers() > 0 ? static_cast<std::uint32_t>(legacy.num_buffers()) : 0U;
        state_size(legacy.dec_width(), legacy.dec_height(), "H264Decode dec_width, dec_height");
        decoder_fps = std::max(legacy.dec_fps(), 0);
        element = legacy.decoder_name();
      }
      // The decoder's element (SimaDecode::backend_fragment).
      if (element.empty()) {
        element = "n" + std::to_string(vertex) + "_decoder";
      }
      out.stream_name = element_name(element);
      break;
    }
    case DataflowCameraNode::None:
      break;
    }
  }
  if (local) {
    // A "MJPEG" camera's decoder: its frames, the camera's rate and size. A SimaDecode that states
    // another size or rate is refused with its option, as a size an IP camera's stream does not
    // have is.
    if (decoder_width > 0 && decoder_height > 0 &&
        (decoder_width != out.stated_width || decoder_height != out.stated_height)) {
      why->code = error_codes::kMediaCaps;
      why->subject = "node " + out.decoder_text;
      why->fact =
          "option SimaDecodeOptions::dec_width, dec_height = " + std::to_string(decoder_width) +
          "x" + std::to_string(decoder_height) +
          " is not the camera's frame size: its frames are " + std::to_string(out.stated_width) +
          "x" + std::to_string(out.stated_height) + " (CameraInput width, height)";
      return std::nullopt;
    }
    // dec_fps is a whole number: 30 states a camera of 30000/1001 as well as one of 30/1, so the
    // camera's rate is compared rounded to the nearest whole number.
    if (decoder_fps > 0 &&
        (out.local_fps_den == 0U ||
         (std::uint64_t{out.local_fps_num} + std::uint64_t{out.local_fps_den} / 2U) /
                 std::uint64_t{out.local_fps_den} !=
             static_cast<std::uint64_t>(decoder_fps))) {
      why->code = error_codes::kMediaCaps;
      why->subject = "node " + out.decoder_text;
      why->fact = "option SimaDecodeOptions::dec_fps = " + std::to_string(decoder_fps) +
                  " is not the camera's rate: it captures " + std::to_string(out.local_fps_num) +
                  "/" + std::to_string(out.local_fps_den) +
                  " frames per second (CameraInput framerate_num, framerate_den)";
      return std::nullopt;
    }
    out.encoded = out.decoder_text.empty();
    out.parameter_set_interval = -1;
    return out;
  }
  // An HTTP camera states no rate: its EncodedCapsFixup's is the only one.
  out.stated_fps = decoder_fps > 0 ? decoder_fps
                   : out.http      ? std::max(out.caps_fixup_fps, 0)
                                   : depacketize_fps;
  // A tap's units and an encoded chain's: the parser's config-interval as GStreamer's
  // chain runs it; H265Depacketize's h265parse runs with config-interval=-1; a JPEG has none.
  out.units_parameter_set_interval = out.codec == Codec::H265   ? -1
                                     : out.codec == Codec::Jpeg ? 0
                                                                : std::max(depacketize_interval, 0);
  if (out.decoder_text.empty()) {
    // An encoded chain: its units are the chain's last element's,
    // named as GStreamer names the buffers it pushes.
    out.encoded = true;
    if (out.codec == Codec::H265) {
      out.parameter_set_interval = out.units_parameter_set_interval;
      out.stream_name = element_name("n" + std::to_string(depacketize_vertex) + "_h265parse");
      return out;
    }
    if (out.codec == Codec::Jpeg) {
      out.parameter_set_interval = 0;
      out.stream_name = element_name(
          out.jpeg_parsed ? "n" + std::to_string(jpegparse_vertex) + "_jpegparse"
                          : "n" + std::to_string(depacketize_vertex) + "_rtpjpegdepay");
      return out;
    }
    // H.264: h264parse's units, the last parser's config-interval. H264Depacketize's -1 leaves
    // the property unset: h264parse's default, 0.
    const int depacketized = std::max(depacketize_interval, 0);
    if (parser == nullptr) {
      out.parameter_set_interval = depacketized;
    } else if (depacketized == 0 || depacketized == parser->options().config_interval) {
      out.parameter_set_interval = parser->options().config_interval;
    } else {
      return decline("node " + parser_text,
                     "it runs h264parse with config-interval=" +
                         std::to_string(parser->options().config_interval) +
                         " behind H264Depacketize's h264parse with config-interval=" +
                         std::to_string(depacketized) +
                         ", two timers on one stream, which an encoded camera Output on this "
                         "backend does not carry");
    }
    // The units' stream: the last h264parse's element, as GStreamer names the buffers it pushes.
    out.stream_name = element_name(
        "n" + std::to_string(parser ? parser_vertex : depacketize_vertex) + "_h264parse");
  }
  return out;
}

std::string dataflow_camera_size_check(const DataflowCameraConfig& camera, std::uint32_t width,
                                       std::uint32_t height) {
  const int w = camera.caps.width;
  const int h = camera.caps.height;
  std::string stated;
  if ((w > 0 && !std::cmp_equal(w, width)) || (h > 0 && !std::cmp_equal(h, height))) {
    const std::string both = w > 0 && h > 0 ? "x" + std::to_string(h) : "";
    const char* const named = !both.empty() ? "width, height" : w > 0 ? "width" : "height";
    stated = std::string("CapsRaw ") + named + kOutputCaps + " = " + std::to_string(w > 0 ? w : h) +
             both;
  } else if (!camera.stated_by.empty() && !(std::cmp_equal(camera.stated_width, width) &&
                                            std::cmp_equal(camera.stated_height, height))) {
    stated = camera.stated_by + " = " + std::to_string(camera.stated_width) + "x" +
             std::to_string(camera.stated_height);
  }
  return stated.empty() ? stated
                        : "option " + stated + " is not the camera's frame size: its frames are " +
                              std::to_string(width) + "x" + std::to_string(height);
}

std::string dataflow_camera_rate_check(const DataflowCameraConfig& camera,
                                       const std::string& units_caps) {
  double num = 0.0;
  double den = 1.0;
  const std::size_t at = std::min(units_caps.find("framerate="), units_caps.size());
  std::sscanf(units_caps.c_str() + at, "framerate=(fraction)%lf/%lf", &num, &den);
  const double fps = num > 0.0 ? num / den : camera.stated_fps;
  const bool above = fps > 0.0 && camera.limit_fps - fps >= 1.0;
  if (!above && (camera.caps.fps_num <= 0 || std::abs(camera.caps.fps_num - fps) < 1.0)) {
    return {};
  }
  char rate[32];
  std::snprintf(rate, sizeof rate, "%g", fps);
  return std::string("option CapsRaw fps") + kOutputCaps + " = " +
         std::to_string(above ? camera.limit_fps : camera.caps.fps_num) +
         (above ? " is above" : " is not") + " the camera's rate: its frames are stated at " +
         rate + " frames per second";
}

std::string dataflow_camera_source_label(const ExecutionGraphPlan& plan,
                                         std::size_t source_vertex) {
  if (plan.node_labels.empty()) {
    return {};
  }
  if (runs_as_one_segment(plan, /*sync=*/false)) {
    return plan.node_labels.front();
  }
  // populate_node_labels: a node without a label is "node<id>".
  const auto label = [&plan](graph::NodeId id) {
    return id < plan.node_labels.size() && !plan.node_labels[id].empty()
               ? plan.node_labels[id]
               : "node" + std::to_string(id);
  };
  const graph::NodeId id = source_vertex < plan.public_nodes.size()
                               ? plan.public_nodes[source_vertex].runtime_node
                               : graph::kInvalidNode;
  if (id != graph::kInvalidNode) {
    for (const PipelineSegmentPlan& segment : plan.pipeline_segments) {
      if (!segment.fused_realtime_ingress) {
        continue;
      }
      for (const FusedRealtimeIngressBranch& branch : segment.fused_realtime_ingress->branches) {
        if (branch.source_node == id) {
          return label(id);
        }
      }
    }
    for (const PipelineSegmentPlan& segment : plan.pipeline_segments) {
      if (!segment.consumed_by_fused_realtime_ingress && !segment.node_ids.empty() &&
          std::find(segment.node_ids.begin(), segment.node_ids.end(), id) !=
              segment.node_ids.end()) {
        return label(segment.node_ids.front());
      }
    }
  }
  for (const PipelineSegmentPlan& segment : plan.pipeline_segments) {
    if (segment.boundary.source_like && !segment.node_ids.empty()) {
      return label(segment.node_ids.front());
    }
  }
  return plan.node_labels.front();
}

void redact_dataflow_camera_plan(ExecutionGraphPlan& plan) {
  const auto redacted = [](std::shared_ptr<Node>& node) {
    if (const auto* source = dynamic_cast<const RTSPInput*>(node.get())) {
      node = std::make_shared<RTSPInput>(
          pipeline_internal::redact_gst_credentials(source->url()), source->latency_ms(),
          source->tcp(), source->drop_on_latency(), source->buffer_mode(),
          source->reconnect_interval_sec(), source->reconnect_attempts());
    } else if (const auto* http = dynamic_cast<const HttpSource*>(node.get())) {
      HttpSourceOptions options = http->options();
      options.location = pipeline_internal::redact_gst_credentials(std::move(options.location));
      node = std::make_shared<HttpSource>(std::move(options));
    }
  };
  for (PipelineSegmentPlan& segment : plan.pipeline_segments) {
    for (std::shared_ptr<Node>& node : segment.nodes) {
      redacted(node);
    }
  }
  for (PublicGraphNodePlan& node : plan.public_nodes) {
    redacted(node.public_node);
    node.label = pipeline_internal::redact_gst_credentials(std::move(node.label));
  }
  for (std::string& label : plan.node_labels) {
    label = pipeline_internal::redact_gst_credentials(std::move(label));
  }
}

OverflowPolicy dataflow_camera_frames_policy(const DataflowCameraConfig& camera) {
  if (!camera.frames_queue) {
    return camera.file ? OverflowPolicy::Block : OverflowPolicy::KeepLatest;
  }
  switch (camera.frames_queue->overflow_policy) {
  case OverflowPolicy::KeepLatest:
  case OverflowPolicy::DropIncoming:
    return camera.frames_queue->overflow_policy;
  case OverflowPolicy::Block:
  case OverflowPolicy::Auto:
    break;
  }
  return OverflowPolicy::Block;
}

std::uint32_t dataflow_camera_frames_depth(const DataflowCameraConfig& camera,
                                           std::uint32_t output_depth) {
  if (camera.frames_queue && camera.frames_queue->max_buffers &&
      *camera.frames_queue->max_buffers > 0) {
    return static_cast<std::uint32_t>(*camera.frames_queue->max_buffers);
  }
  return output_depth;
}

std::string dataflow_camera_decoder_fact() {
#if defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)
  return {};
#else
  return "this build of libsima_neat runs no hardware video decoder on the Dataflow backend (it "
         "was configured without the codec package SimaCodecs 0.6.2)";
#endif
}

} // namespace simaai::neat::runtime

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA)

namespace simaai::neat::runtime {

namespace {

namespace media = ::simaai::dataflow::media;
using ::simaai::dataflow::MediaRow;

// The NeatError GStreamer's build gives a camera's failure (GstErrorNormalizer.cpp: its code, its
// title, the element as the Stage, its facts, its actions; rendered as render_diagnostic_body
// renders them), with this backend's Diagnostic ID. The location (without credentials) is the
// Source fact only of the failures whose GStreamer form has one: the RTSP source's own, the
// connection (rtsp_connection_failed) and the credentials (authentication_failed); a parser's or
// a decoder's (invalid_h264, media_format) has none.
[[noreturn]] void
throw_camera(const DataflowCameraConfig& camera, const char* code, const char* id,
             const std::string& title, std::initializer_list<std::string> actions,
             const std::string& stage = {},
             std::initializer_list<std::pair<const char*, std::string>> facts = {}) {
  std::string body = title;
  body += "\n\nStage: " + (stage.empty() ? camera.source_element : stage);
  const std::string_view kind = code;
  if ((kind == error_codes::kRtspConnectionFailed || kind == error_codes::kIoOpen) &&
      !camera.source_url.empty()) {
    body += "\nSource: " + camera.source_url;
  }
  for (const auto& [name, value] : facts) {
    body += std::string("\n") + name + ": " + value;
  }
  body += "\n\nHow to fix:";
  for (const std::string& action : actions) {
    body += "\n- " + action;
  }
  body += std::string("\n\nDiagnostic ID: ") + id;
  body = pipeline_internal::redact_gst_credentials(std::move(body));
  GraphReport report;
  report.error_code = code;
  report.repro_note = body;
  throw NeatError(pipeline_internal::error_util::decorate_error(code, body), std::move(report));
}

// GStreamer's media-format refusal (GstErrorNormalizer.cpp media_format), its two actions.
constexpr const char* kFormatTitle =
    "A pipeline stage received a media format it does not support.";
constexpr const char* kFormatConfigure =
    "Configure the connected stages to use a supported media format.";
constexpr const char* kFormatConvert =
    "Add an explicit media-format conversion stage when the formats differ.";

// The codec as an error names it.
const char* codec_name(DataflowCameraConfig::Codec codec) {
  switch (codec) {
  case DataflowCameraConfig::Codec::H265:
    return "H.265";
  case DataflowCameraConfig::Codec::Jpeg:
    return "Motion JPEG";
  case DataflowCameraConfig::Codec::H264:
    break;
  }
  return "H.264";
}

// The code of a camera stream this backend cannot read: H.264's own, else the
// codec-neutral one.
const char* invalid_stream_code(DataflowCameraConfig::Codec codec) {
  return codec == DataflowCameraConfig::Codec::H264 ? error_codes::kInvalidH264Stream
                                                    : error_codes::kInvalidStream;
}

} // namespace

void throw_dataflow_camera_format(const DataflowCameraConfig& camera, const std::string& expected,
                                  const std::string& received,
                                  std::initializer_list<std::string> actions) {
  throw_camera(camera, error_codes::kMediaFormat, "dataflow.media_format_incompatible",
               kFormatTitle, actions, camera.stream_name,
               {{"Expected format", expected}, {"Received format", received}});
}

void throw_dataflow_camera_error(const DataflowCameraConfig& camera,
                                 const simaai::dataflow::Error& error, const std::string& note) {
  if (!note.empty()) {
    // The camera's own error, its first sentence (the text before its first blank line) followed
    // by `note`.
    try {
      throw_dataflow_camera_error(camera, error);
    } catch (const NeatError& e) {
      GraphReport report = e.report();
      report.repro_note.insert(std::min(report.repro_note.find("\n\n"), report.repro_note.size()),
                               " " + note);
      std::string message =
          pipeline_internal::error_util::decorate_error(report.error_code, report.repro_note);
      throw NeatError(std::move(message), std::move(report));
    }
  }
  if (media::fault_of(error) == media::Fault::FormatNotCarried) {
    // The codec asked for, or a stream the decoder does not take.
    using C = DataflowCameraConfig::Codec;
    const std::string expected = camera.codec == C::H265 ? "H.265 Main, 8-bit 4:2:0"
                                 : camera.codec == C::Jpeg
                                     ? "Motion JPEG (RFC 2435) of type 0, 1, 64 or 65 with a size"
                                     : "H.264, 8-bit 4:2:0";
    const char* text = media::fault_text(media::Fault::FormatNotCarried);
    if (camera.codec == C::Jpeg) {
      throw_dataflow_camera_format(
          camera, expected, text,
          {kFormatConfigure, kFormatConvert,
           pipeline_internal::dataflow_backend_action(pipeline_internal::DataflowRemedy::Backend)});
    }
    throw_dataflow_camera_format(camera, expected, text, {kFormatConfigure, kFormatConvert});
  }
  if (media::fault_of(error) == media::Fault::NoMedia) {
    // The camera answers and offers no video of its codec (an audio-only mount, another codec,
    // another payload type): GStreamer's code for it, misconfig.media_caps (rtspsrc finds no
    // stream for the configured codec), in this backend's words.
    const std::string codec = codec_name(camera.codec);
    const std::string rtp_name = camera.codec == DataflowCameraConfig::Codec::Jpeg   ? "JPEG"
                                 : camera.codec == DataflowCameraConfig::Codec::H265 ? "H265"
                                                                                     : "H264";
    const std::string type = camera.payload_type ? std::to_string(camera.payload_type) : "";
    throw_camera(
        camera, error_codes::kMediaCaps, "dataflow.media_caps",
        "The RTSP server offers no " + codec + " video stream" +
            (type.empty() ? "" : ": requested " + rtp_name + " payload_type=" + type) + ".",
        {"Confirm that the RTSP mount serves " + codec + " video, not only audio or another codec" +
             (type.empty() ? "."
                           : ", and that the camera's payload_type option is the one its stream "
                             "has."),
         "Verify the host, port, and mount path of the camera's stream."});
  }
  switch (media::failure_of(error)) {
  case media::Failure::Credentials:
    throw_camera(
        camera, error_codes::kIoOpen, "dataflow.authentication_failed",
        "The remote source rejected the supplied credentials.",
        {"Verify the username, password, token, or other credentials configured for the source.",
         "Confirm that the account is allowed to access the requested stream or resource."});
  case media::Failure::InvalidStream:
    if (camera.codec == DataflowCameraConfig::Codec::H264) {
      throw_camera(camera, error_codes::kInvalidH264Stream, "dataflow.invalid_h264_stream",
                   "No valid H.264 frames were found in the input.",
                   {"Confirm that the source contains H.264 video and is not empty or truncated.",
                    "Use decoder settings that match the source codec."});
    }
    {
      // The codec and what was missing (the fault's static text).
      const char* fault = media::fault_text(media::fault_of(error));
      const std::string codec = codec_name(camera.codec);
      throw_camera(camera, error_codes::kInvalidStream, "dataflow.invalid_stream",
                   "No valid " + codec + " stream was found in the input" +
                       (fault && *fault ? std::string(" (") + fault + ")." : std::string(".")),
                   {camera.codec == DataflowCameraConfig::Codec::H265
                        ? "Confirm that the source sends H.265 video with its parameter sets "
                          "(VPS, SPS, PPS) and pictures, and is not empty or truncated."
                        : "Confirm that the source sends Motion JPEG frames (RFC 2435) and is "
                          "not empty or truncated.",
                    "Use decoder settings that match the source codec."});
    }
  case media::Failure::Connection:
  case media::Failure::Lost:
  case media::Failure::Ended:
  case media::Failure::None:
    break;
  }
  throw_camera(camera, error_codes::kRtspConnectionFailed, "dataflow.rtsp_connection_failed",
               "Neat could not connect to the RTSP source.",
               {"Confirm that the RTSP server is running and verify the host, port, and mount "
                "path.",
                "Check network reachability from the DevKit.",
                "Verify credentials if the stream requires authentication."});
}

namespace {

// A pull's error in GStreamer's form: the code, the text, the hint as its report.
PullStatus pull_error(const char* code, const std::string& text, const std::string& hint,
                      PullError& out) {
  namespace error_util = pipeline_internal::error_util;
  GraphReport report = error_util::make_report(code, text, {}, hint);
  out.code = code;
  out.message = error_util::decorate_error(code, report.repro_note);
  out.report = std::move(report);
  return PullStatus::Error;
}

// The camera's frames no longer the `width` x `height` the Run was built for.
PullStatus size_changed(std::uint32_t width, std::uint32_t height, const std::string& where,
                        pipeline_internal::DataflowRemedy remedy, PullError& out) {
  const DataflowNotCarried what{error_codes::kPipelineShape, "the stream",
                                "its frame size changed mid-stream from the " +
                                    std::to_string(width) + "x" + std::to_string(height) +
                                    " frames this Run was built for"};
  return pull_error(error_codes::kPipelineShape,
                    where + ": " + pipeline_internal::dataflow_not_carried_sentence(what) + ".",
                    pipeline_internal::dataflow_backend_action(remedy), out);
}

// The stream's end as GStreamer's Run gives it.
PullStatus source_ended(const std::string& where, PullError& out) {
  out = PullError{};
  out.code = error_codes::kSourceEnded;
  out.message = pipeline_internal::error_util::decorate_error(
      out.code, where + ": input source reached end of stream");
  return PullStatus::Closed;
}

} // namespace

namespace {

// The code of a playing camera's stream that stopped being one this carries: a format the decoder
// does not take misconfig.media_format, else its codec's invalid-stream code.
const char* stream_failure_code(const simaai::dataflow::Error& error,
                                DataflowCameraConfig::Codec codec) {
  return media::fault_of(error) == media::Fault::FormatNotCarried ? error_codes::kMediaFormat
                                                                  : invalid_stream_code(codec);
}

} // namespace

PullStatus dataflow_camera_pull_failure(const simaai::dataflow::Error& error, std::uint32_t width,
                                        std::uint32_t height, DataflowCameraConfig::Codec codec,
                                        const std::string& where, PullError& out,
                                        pipeline_internal::DataflowRemedy resized) {
  const std::string message = error.message && *error.message ? error.message : "runtime error";
  const auto set = [&](const char* code, const std::string& text, const std::string& hint) {
    return pull_error(code, text, hint, out);
  };
  const media::CameraFault local = media::camera_fault_of(error);
  if (local == media::CameraFault::Lost || local == media::CameraFault::Silent) {
    // A local camera's own end, never the pull's deadline: its Output answers from its source's
    // Disconnected (dataflow_camera_end).
    out = PullError{};
    return PullStatus::Closed;
  }
  switch (media::failure_of(error)) {
  case media::Failure::Lost:
  case media::Failure::Connection:
  case media::Failure::Credentials:
    return set(error_codes::kRtspConnectionFailed,
               where + ": Neat lost the connection to the RTSP source (" + message + ")", {});
  case media::Failure::InvalidStream:
    return set(stream_failure_code(error, codec), where + ": " + message, {});
  case media::Failure::Ended:
  case media::Failure::None:
    break;
  }
  const pipeline_internal::DataflowErrorMapping mapping =
      pipeline_internal::map_dataflow_error(error);
  if (mapping.status == PullStatus::Closed || media::failure_of(error) == media::Failure::Ended) {
    // The camera's stream ended (its BYE): GStreamer's code for it.
    return source_ended(where, out);
  }
  if (mapping.status != PullStatus::Error) {
    return mapping.status;
  }
  if (error.origin == simaai::dataflow::Origin::Codecs &&
      error.code == simaai::dataflow::ErrorCode::Unsupported &&
      !pipeline_internal::dataflow_jpeg_refusal(error) &&
      !pipeline_internal::dataflow_no_picture(error)) {
    return size_changed(width, height, where, resized, out);
  }
  return set(mapping.code, pipeline_internal::dataflow_error_text(error, where), mapping.hint);
}

std::function<void(const media::RtspSource::Event&)>
dataflow_camera_on_event(std::shared_ptr<pipeline_internal::SourceEvents> events,
                         std::shared_ptr<DataflowCameraEnd> end) {
  return [events = std::move(events), end = std::move(end)](const media::RtspSource::Event& e) {
    SourceStatus status = SourceStatus::Reconnecting;
    const char* reason =
        e.why && e.why->message && *e.why->message ? e.why->message : "the connection was lost";
    switch (e.kind) {
    case media::RtspSource::Event::Kind::Reconnecting:
      // The source sends it once per outage, before its first attempt.
      end->outage_since = std::chrono::steady_clock::now();
      std::fprintf(stderr, "[WARN] camera '%s' does not answer (%s); retrying every %u s\n",
                   end->label.c_str(), reason, (end->reconnect_interval_ms + 999U) / 1000U);
      break;
    case media::RtspSource::Event::Kind::Recovered: {
      status = SourceStatus::Recovered;
      const auto down = std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::steady_clock::now() - end->outage_since);
      std::fprintf(stderr, "[WARN] camera '%s' is back after %lld s\n", end->label.c_str(),
                   static_cast<long long>(down.count()));
      break;
    }
    case media::RtspSource::Event::Kind::Disconnected: {
      std::fprintf(stderr, "[WARN] camera '%s' is disconnected (%s)\n", end->label.c_str(), reason);
      // Recorded before the event is queued, and both before the source finishes its port: a pull
      // that finds the end reads why, and the application finds the event first.
      std::lock_guard<std::mutex> lock(end->mu);
      end->disconnected = true;
      end->why = e.why ? media::fault_of(*e.why) : media::Fault::None;
      end->oversize_datagrams = e.oversize_datagrams;
      end->largest_datagram = e.largest_datagram;
      status = SourceStatus::Disconnected;
      break;
    }
    }
    if (events) {
      events->push({end->label, status});
    }
  };
}

std::string_view dataflow_camera_runtime_text(std::string_view text) {
  for (const std::string_view source : {"media::CameraSource: ", "CameraSource: ", "UvcSource: "}) {
    if (text.starts_with(source)) {
      return text.substr(source.size());
    }
  }
  return text;
}

DataflowCameraFaultError dataflow_camera_fault_error(media::CameraFault fault,
                                                     std::string_view runtime_text,
                                                     std::string_view where,
                                                     std::string_view subject) {
  using F = media::CameraFault;
  runtime_text = dataflow_camera_runtime_text(runtime_text);
  const std::string text =
      std::string(where) + ": " + std::string(subject) + ": " + std::string(runtime_text);
  const auto not_carried = [&](const char* code) {
    const pipeline_internal::DataflowNotCarried what{code, std::string(subject),
                                                     std::string(runtime_text)};
    return DataflowCameraFaultError{
        code ? code : error_codes::kPipelineShape,
        std::string(where) + ": " + pipeline_internal::dataflow_not_carried_sentence(what) + ".",
        pipeline_internal::dataflow_backend_action(what.remedy)};
  };
  switch (fault) {
  case F::None:
    return {};
  case F::Absent:
  case F::Gone:
    return {error_codes::kCameraNotFound, text,
            "Connect the camera, or pass the ID of a connected one (USB: usb_camera_ids(); "
            "MIPI: `cam -l` on the board)."};
  case F::Lost:
  case F::Silent:
    return {error_codes::kCameraNotFound, text, "Check the camera's cable and build again."};
  case F::InUse:
    return {error_codes::kIoOpen, text,
            "Stop the other process that uses the camera, then build again."};
  case F::Bandwidth:
    return {error_codes::kIoOpen, text,
            "Ask the other cameras on the same USB controller for a smaller mode or rate, or "
            "connect this camera to another controller."};
  case F::Mode:
    return {error_codes::kMediaCaps, text,
            "Ask for a format, size and frame rate the camera offers (camera_info() checks one)."};
  case F::Pool:
    return {error_codes::kOptionOutOfRange, text, {}};
  case F::Library:
    return not_carried(error_codes::kPluginMissing);
  case F::ZeroCopy:
    return not_carried(nullptr);
  }
  return {};
}

DataflowCameraFaultError dataflow_mipi_pool_error(std::uint64_t slots, std::uint32_t buffers,
                                                  std::string_view where, std::string_view subject,
                                                  bool matched) {
  // CameraSource::Options::buffers 0: the camera's own count of requests.
  constexpr std::uint32_t kCameraBuffers = 8;
  const std::uint64_t own = buffers == 0U ? kCameraBuffers : buffers;
  const std::uint64_t links = slots > own ? slots - own : 0U;
  return {
      error_codes::kOptionOutOfRange,
      std::string(where) + ": " + std::string(subject) + ": this graph holds " +
          std::to_string(slots) + " frames of its camera at once (" + std::to_string(own) +
          " capture buffers and " + std::to_string(links) +
          (matched ? " in the matches and links behind it), more than the camera's driver "
                     "gives: use the camera in fewer matches, or lower capture_buffer_count"
                   : " in the links behind it), more than the camera's driver gives: lower "
                     "capture_buffer_count or queue_depth"),
      matched
          ? "A match keeps up to 16 frames of each camera, up to 32 of one above 30 frames a "
            "second, and its Output's max_buffers of them in results. Use one match, and "
            "take the frames for anything else from its results."
          : "Lower capture_buffer_count (0: the camera's 8), the CameraInput's queue_depth, or the "
            "max_buffers of the Queue or Output behind it."};
}

DataflowCameraFaultError dataflow_local_camera_size_error(std::uint32_t width, std::uint32_t height,
                                                          std::string_view where,
                                                          std::string_view subject) {
  if (width != 0U && height != 0U && width % 2U == 0U && height % 2U == 0U) {
    return {};
  }
  return {error_codes::kMediaCaps,
          std::string(where) + ": " + std::string(subject) + ": a frame size of " +
              std::to_string(width) + "x" + std::to_string(height) +
              ": a camera gives an even width and height, not 0",
          "Ask for an even width and height, such as 1280x720."};
}

DataflowCameraFaultError dataflow_usb_probe_error(std::string_view probe_text, bool connected,
                                                  std::string_view where,
                                                  std::string_view subject) {
  const auto has = [probe_text](std::string_view words) {
    return probe_text.find(words) != std::string_view::npos;
  };
  if (has(" JPEGs, which decode to ")) {
    return {error_codes::kMediaFormat,
            std::string(where) + ": " + std::string(subject) + ": " + std::string(probe_text),
            {}};
  }
  media::CameraFault fault = media::CameraFault::None;
  if (!connected) {
    fault = media::CameraFault::Absent;
  } else if (has(" is in use by another process")) {
    fault = media::CameraFault::InUse;
  } else if (has(" has no MJPEG mode ") || has(" has no YUYV mode ") || has(" adjusted ") ||
             has(" did not accept ")) {
    fault = media::CameraFault::Mode;
  }
  if (fault == media::CameraFault::None) {
    return {error_codes::kIoOpen,
            std::string(where) + ": " + std::string(subject) + ": " + std::string(probe_text),
            {}};
  }
  return dataflow_camera_fault_error(fault, probe_text, where, subject);
}

void throw_dataflow_camera_fault(const simaai::dataflow::Error& error, std::string_view where,
                                 std::string_view subject) {
  const DataflowCameraFaultError mapped = dataflow_camera_fault_error(
      media::camera_fault_of(error), error.message ? error.message : "", where, subject);
  if (mapped.code) {
    pipeline_internal::error_util::throw_session_error(mapped.code, mapped.text, {}, mapped.hint);
  }
}

void dataflow_local_camera_disconnected(pipeline_internal::SourceEvents* events,
                                        DataflowCameraEnd& end,
                                        const simaai::dataflow::Status& why) {
  // The runtime's text without its class name (a suffix of the same static text).
  const char* reason = why && why->message && *why->message
                           ? dataflow_camera_runtime_text(why->message).data()
                           : "the camera was disconnected";
  {
    // Recorded before the warning and the event, and all before the source finishes its port: a
    // pull that finds the end reads why, and the application finds the event first.
    std::lock_guard<std::mutex> lock(end.mu);
    end.disconnected = true;
    end.local_why = reason;
  }
  // The label is the Run's name of the source; the node is what the user made.
  const std::string node = end.node.empty() ? std::string() : " (" + end.node + ")";
  std::fprintf(stderr, "[WARN] camera '%s'%s is disconnected (%s)\n", end.label.c_str(),
               node.c_str(), reason);
  if (events) {
    events->push({end.label, SourceStatus::Disconnected});
  }
}

bool dataflow_camera_end_stops_run(bool graph_run, PullStatus end) {
  return !graph_run && (end == PullStatus::Closed || end == PullStatus::Error);
}

const DataflowCameraCodec* dataflow_failed_camera(std::span<const DataflowCameraCodec> cameras,
                                                  std::uint32_t camera,
                                                  const simaai::dataflow::Error& error) noexcept {
  if (camera < cameras.size()) {
    return &cameras[camera];
  }
  for (const DataflowCameraCodec& c : cameras) {
    if (error.op == c.source || error.op == c.decoder) {
      return &c;
    }
  }
  return cameras.empty() ? nullptr : &cameras.front();
}

DataflowCameraConfig::Codec dataflow_camera_codec(std::span<const DataflowCameraCodec> cameras,
                                                  std::uint32_t camera,
                                                  const simaai::dataflow::Error& error) noexcept {
  const DataflowCameraCodec* const failed = dataflow_failed_camera(cameras, camera, error);
  return failed ? failed->codec : DataflowCameraConfig::Codec::H264;
}

PullStatus dataflow_file_without_picture(const DataflowCameraCodec& file, const std::string& where,
                                         PullError& out) {
  return pull_error(
      error_codes::kMediaFormat,
      where + ": node " + file.file +
          (file.frames_only ? ": the decoder made no picture of its video."
                            : ": its video is interlaced, and the decoder takes progressive video "
                              "only."),
      file.frames_only ? "Encode the file again: ffmpeg -i input -c:v libx264 -pix_fmt yuv420p "
                         "output.mp4"
                       : "Encode the file again: ffmpeg -i input -vf yadif -c:v libx264 -pix_fmt "
                         "yuv420p output.mp4",
      out);
}

PullStatus dataflow_camera_end(DataflowCameraEnd& end, std::uint32_t width, std::uint32_t height,
                               DataflowCameraConfig::Codec codec, const std::string& where,
                               bool graph_run, PullError& out,
                               pipeline_internal::DataflowRemedy resized) {
  std::unique_lock<std::mutex> lock(end.mu);
  if (!end.disconnected) {
    return source_ended(where, out);
  }
  if (end.bus == DataflowCameraConfig::Bus::File || end.bus == DataflowCameraConfig::Bus::Http) {
    const PullStatus status =
        pull_error(error_codes::kIoOpen,
                   where + ": node " + end.node + ": " + end.read_failure + ".", {}, out);
    out.source = end.label;
    return status;
  }
  if (end.bus != DataflowCameraConfig::Bus::Rtsp) {
    // A local camera unplugged, failing or silent: no reconnect, its stream closes (decided).
    std::string message = where + ": camera " + end.label +
                          (end.node.empty() ? std::string() : " (" + end.node + ")") + ": " +
                          end.local_why;
    out = PullError{};
    out.source = end.label;
    out.code = error_codes::kCameraNotFound;
    out.message = graph_run ? pipeline_internal::error_util::decorate_error(out.code, message)
                            : std::move(message);
    return PullStatus::Closed;
  }
  if (end.why == media::Fault::Resized) {
    lock.unlock();
    return size_changed(width, height, where, resized, out);
  }
  const char* reason = media::fault_text(end.why);
  const simaai::dataflow::Error fault =
      end.why != media::Fault::None
          ? media::make_fault_error(end.why, simaai::dataflow::Phase::Process)
          : simaai::dataflow::Error{};
  if (end.why != media::Fault::None && media::failure_of(fault) == media::Failure::InvalidStream) {
    // A playing stream that stopped being one this carries ended only its source: the code a
    // pull gives that failure (dataflow_camera_pull_failure, by the camera's codec), the fault's
    // static text and the source's label.
    const std::string label = end.label;
    lock.unlock();
    const PullStatus status = pull_error(stream_failure_code(fault, codec),
                                         where + ": RTSP source " + label + ": " + reason, {}, out);
    out.source = label;
    return status;
  }
  // GStreamer's lost camera (RtspReconnect.cpp): the reason is the fault's static text.
  std::string message = "RTSP source " + end.label + ": " +
                        (reason && *reason ? reason : "the connection to the source was lost");
  if (end.oversize_datagrams > 0U) {
    message += ". " + std::to_string(end.oversize_datagrams) +
               " RTP datagrams larger than 2048 bytes were dropped (the largest " +
               std::to_string(end.largest_datagram) +
               " bytes), which RTP over TCP (RTSPInput::tcp = true) carries";
  }
  out = PullError{};
  out.source = end.label;
  out.code = error_codes::kRtspConnectionFailed;
  out.message = graph_run ? pipeline_internal::error_util::decorate_error(out.code, message)
                          : std::move(message);
  return PullStatus::Closed;
}

namespace {

MediaRow::Codec media_codec(DataflowCameraConfig::Codec codec) noexcept {
  return codec == DataflowCameraConfig::Codec::H265   ? MediaRow::Codec::H265
         : codec == DataflowCameraConfig::Codec::Jpeg ? MediaRow::Codec::Jpeg
                                                      : MediaRow::Codec::H264;
}

// A camera's source options as its chain states them. The URL lives in them while the session
// opens (or the late source is made), and nowhere else of this backend: wiped when they go.
struct SourceOptions {
  media::RtspSource::Options options;
  SourceOptions(const DataflowCameraConfig& camera, std::uint32_t stream,
                std::function<void(const media::RtspSource::Event&)> on_event) {
    options.stream = simaai::dataflow::StreamId{stream};
    options.codec = media_codec(camera.codec);
    options.payload_type = camera.payload_type;
    options.latency_ms = camera.latency_ms;
    options.drop_on_latency = camera.drop_on_latency;
    options.tcp = camera.tcp;
    options.reconnect_interval_ms = camera.reconnect_interval_ms;
    options.reconnect_attempts = camera.reconnect_attempts;
    options.silence_ms = camera.silence_ms;
    options.parameter_set_interval = camera.parameter_set_interval;
    options.on_event = std::move(on_event);
    options.url = camera.source->url();
  }
  ~SourceOptions() {
    explicit_bzero(options.url.data(), options.url.size());
    options.url.clear();
    options.url.shrink_to_fit();
  }
  SourceOptions(const SourceOptions&) = delete;
  SourceOptions& operator=(const SourceOptions&) = delete;
};

} // namespace

simaai::dataflow::Result<media::RtspSession>
try_open_dataflow_camera(const DataflowCameraConfig& camera,
                         std::chrono::steady_clock::time_point deadline, std::uint32_t stream,
                         std::function<void(const media::RtspSource::Event&)> on_event, int wake,
                         std::chrono::steady_clock::time_point answer_by) {
  const SourceOptions source(camera, stream, std::move(on_event));
  return media::RtspSession::open(source.options, deadline, wake, answer_by);
}

std::optional<media::StreamDescription>
dataflow_late_description(const DataflowCameraConfig& camera,
                          std::span<const media::StreamDescription> answered) {
  std::optional<media::StreamDescription> planned;
  for (const media::StreamDescription& d : answered) {
    if (d.codec != media_codec(camera.codec)) {
      continue;
    }
    if (!planned) {
      planned = d;
      continue;
    }
    planned->level_idc = std::max(planned->level_idc, d.level_idc);
    planned->reorder_free = planned->reorder_free && d.reorder_free;
  }
  return planned;
}

simaai::dataflow::OperatorRef<media::RtspSource>
add_dataflow_late_camera(simaai::dataflow::Net& net, std::string name,
                         const DataflowCameraConfig& camera, const DataflowLateCamera& late) {
  std::function<void(const media::RtspSource::Event&)> on_event = late.on_event;
  if (late.reported && on_event) {
    // The late constructor's first event is its start's (rtsp_source.h: Reconnecting, or
    // Disconnected without reconnect), which the pending merge already sent for this camera.
    on_event = [on_event = std::move(on_event), started = std::make_shared<std::atomic<bool>>(
                                                    false)](const media::RtspSource::Event& e) {
      if (started->exchange(true)) {
        on_event(e);
      }
    };
  }
  SourceOptions source(camera, late.stream, std::move(on_event));
  if (late.attempts) {
    source.options.reconnect_attempts = *late.attempts;
  }
  return net.add<media::RtspSource>(std::move(name), source.options, late.planned, late.why);
}

void dataflow_open_cameras(std::size_t n, const std::function<void(std::size_t)>& open) {
  if (n == 1U) {
    open(0);
    return;
  }
  std::counting_semaphore<kDataflowCameraOpensAtOnce> slots(kDataflowCameraOpensAtOnce);
  std::vector<std::jthread> opening; // joined when this returns
  opening.reserve(n);
  for (std::size_t k = 0; k < n; ++k) {
    const auto bounded = [&, k] {
      slots.acquire();
      open(k);
      slots.release();
    };
    try {
      opening.emplace_back(bounded);
    } catch (const std::system_error&) {
      bounded(); // no thread to be had: this camera on this thread
    }
  }
}

namespace {

// Reconnect on: an interval and attempts allowed. Off (interval 0, or reconnect_attempts 0): one
// attempt at the build, and a camera that does not answer is lost at once. The one rule of the
// build's bounds, of its table and of the pending camera.
bool reconnects(const DataflowCameraConfig& camera) noexcept {
  return camera.reconnect_interval_ms != 0U && camera.reconnect_attempts != 0;
}

} // namespace

DataflowCameraAttemptBounds
dataflow_camera_attempt_bounds(const DataflowCameraConfig& /*camera*/,
                               std::chrono::steady_clock::time_point at) {
  return {at + kDataflowCameraOpenBudget, at + kDataflowCameraAnswerBy};
}

media::Next dataflow_camera_build_next(const DataflowCameraConfig& camera,
                                       const simaai::dataflow::Error& error) {
  if (media::fault_of(error) == media::Fault::ParameterSetsUnread && reconnects(camera)) {
    // A camera that answered and played, with no parameter sets in the whole budget: pending,
    // as one that does not answer; with reconnect off the build's codec error.
    return media::Next::Retry;
  }
  // The program set an interval (develop's rules exactly: a 404 or a malformed answer retried).
  return media::next_after(error, media::When::Build, camera.reconnect_interval_ms != 0U);
}

namespace {

// A GStreamer fraction as gst_value_set_fraction stores it: reduced, 0/1 for zero.
std::string gst_fraction(std::uint64_t num, std::uint64_t den) {
  const std::uint64_t g = std::gcd(num, den);
  if (g != 0U) {
    num /= g;
    den /= g;
  }
  return std::to_string(num) + "/" + std::to_string(den);
}

// h264parse's get_profile_string: the profile name from profile_idc and the constraint_set flags
// (constraint_set N is bit 7 - N of the byte); nullptr: no name, no field.
const char* h264_profile_name(std::uint8_t profile, std::uint8_t flags) noexcept {
  const auto set = [flags](unsigned n) { return (flags & (0x80U >> n)) != 0U; };
  switch (profile) {
  case 66:
    return set(1) ? "constrained-baseline" : "baseline";
  case 77:
    return "main";
  case 88:
    return "extended";
  case 100:
    return set(4) ? (set(5) ? "constrained-high" : "progressive-high") : "high";
  case 110:
    return set(3) ? "high-10-intra" : (set(4) ? "progressive-high-10" : "high-10");
  case 122:
    return set(3) ? "high-4:2:2-intra" : "high-4:2:2";
  case 244:
    return set(3) ? "high-4:4:4-intra" : "high-4:4:4";
  case 44:
    return "cavlc-4:4:4-intra";
  case 118:
    return "multiview-high";
  case 128:
    return "stereo-high";
  case 83:
    return set(5) ? "scalable-constrained-baseline" : "scalable-baseline";
  case 86:
    return set(3) ? "scalable-high-intra"
                  : (set(5) ? "scalable-constrained-high" : "scalable-high");
  default:
    return nullptr;
  }
}

// h264parse's get_level_string: level_idc 11 with constraint_set3, or 9, is "1b".
std::string h264_level_name(std::uint8_t level, std::uint8_t flags) {
  if (level == 0U) {
    return {};
  }
  if ((level == 11U && (flags & 0x10U) != 0U) || level == 9U) {
    return "1b";
  }
  if (level % 10U == 0U) {
    return level / 10U <= 9U ? std::to_string(level / 10U) : std::string();
  }
  switch (level) {
  case 11:
  case 12:
  case 13:
  case 21:
  case 22:
  case 31:
  case 32:
  case 41:
  case 42:
  case 51:
  case 52:
  case 61:
  case 62:
    return std::to_string(level / 10U) + "." + std::to_string(level % 10U);
  default:
    return {};
  }
}

// h264parse's get_max_samples_per_second (H.264 A.3.4, its level_limits_map): level 1b on Baseline
// and Main is level 11 with constraint_set3; an unknown level takes the table's last row.
std::uint64_t h264_max_samples_per_second(std::uint8_t level, std::uint8_t profile,
                                          std::uint8_t flags) noexcept {
  if (level == 11U && (profile == 66U || profile == 77U) && (flags & 0x10U) != 0U) {
    level = 9U;
  }
  switch (level) {
  case 10:
  case 9:
    return 380160U;
  case 11:
    return 768000U;
  case 12:
    return 1536000U;
  case 13:
  case 20:
    return 3041280U;
  case 21:
    return 5068800U;
  case 22:
    return 5184000U;
  case 30:
    return 10368000U;
  case 31:
    return 27648000U;
  case 32:
    return 55296000U;
  case 40:
  case 41:
  case 42:
    return 62914560U;
  case 50:
    return 150994994U;
  case 51:
    return 251658240U;
  case 52:
    return 530841600U;
  case 60:
    return 1069547520U;
  case 61:
    return 2139095040U;
  default:
    return 4278190080U;
  }
}

// gst_video_colorimetry_to_string of what h264parse makes of the VUI's colour description
// (gst_video_color_matrix_from_iso, _transfer_function_from_iso, _color_primaries_from_iso; the
// range only when all three are known), in GStreamer's enum values; "" when GStreamer states none.
std::string gst_colorimetry(const media::ParameterSetFacts& f) {
  if (!f.colour_described) {
    return {};
  }
  unsigned matrix = 0; // GstVideoColorMatrix
  switch (f.matrix_coefficients) {
  case 0:
    matrix = 1; // RGB
    break;
  case 1:
    matrix = 3; // BT709
    break;
  case 4:
    matrix = 2; // FCC
    break;
  case 5:
  case 6:
    matrix = 4; // BT601
    break;
  case 7:
    matrix = 5; // SMPTE240M
    break;
  case 9:
    matrix = 6; // BT2020
    break;
  default:
    break;
  }
  unsigned transfer = 0; // GstVideoTransferFunction
  switch (f.transfer_characteristics) {
  case 1:
    transfer = 5; // BT709
    break;
  case 4:
    transfer = 4; // GAMMA22
    break;
  case 5:
    transfer = 8; // GAMMA28
    break;
  case 6:
    transfer = 16; // BT601
    break;
  case 7:
    transfer = 6; // SMPTE240M
    break;
  case 8:
    transfer = 1; // GAMMA10
    break;
  case 9:
    transfer = 9; // LOG100
    break;
  case 10:
    transfer = 10; // LOG316
    break;
  case 13:
    transfer = 7; // SRGB
    break;
  case 14:
    transfer = 13; // BT2020_10
    break;
  case 15:
    transfer = 11; // BT2020_12
    break;
  case 16:
    transfer = 14; // SMPTE2084
    break;
  case 18:
    transfer = 15; // ARIB_STD_B67
    break;
  default:
    break;
  }
  unsigned primaries = 0; // GstVideoColorPrimaries
  switch (f.colour_primaries) {
  case 1:
    primaries = 1; // BT709
    break;
  case 4:
    primaries = 2; // BT470M
    break;
  case 5:
    primaries = 3; // BT470BG
    break;
  case 6:
    primaries = 4; // SMPTE170M
    break;
  case 7:
    primaries = 5; // SMPTE240M
    break;
  case 8:
    primaries = 6; // FILM
    break;
  case 9:
    primaries = 7; // BT2020
    break;
  case 10:
    primaries = 9; // SMPTEST428
    break;
  case 11:
    primaries = 10; // SMPTERP431
    break;
  case 12:
    primaries = 11; // SMPTEEG432
    break;
  case 22:
    primaries = 12; // EBU3213
    break;
  default:
    break;
  }
  const unsigned range = matrix != 0U && transfer != 0U && primaries != 0U
                             ? (f.full_range ? 1U : 2U) // 0_255, 16_235
                             : 0U;
  struct Named {
    const char* name;
    unsigned range, matrix, transfer, primaries;
  };
  static constexpr Named kNamed[] = {
      {"bt601", 2, 4, 16, 4},     {"bt709", 2, 3, 5, 1},       {"smpte240m", 2, 5, 6, 5},
      {"sRGB", 1, 1, 7, 1},       {"bt2020", 2, 6, 11, 7},     {"bt2020-10", 2, 6, 13, 7},
      {"bt2100-pq", 2, 6, 14, 7}, {"bt2100-hlg", 2, 6, 15, 7},
  };
  for (const Named& n : kNamed) {
    if (n.range == range && n.matrix == matrix && n.transfer == transfer &&
        n.primaries == primaries) {
      return n.name;
    }
  }
  if (range == 0U && matrix == 0U && transfer == 0U && primaries == 0U) {
    return {};
  }
  return std::to_string(range) + ":" + std::to_string(matrix) + ":" + std::to_string(transfer) +
         ":" + std::to_string(primaries);
}

// h264parse's frame rate (gst_h264_video_calculate_framerate for a frame, no picture timing SEI:
// two fields a frame), then the level's limit (A.3.4): a rate above twice the level's maximum is
// no rate, 0/1.
std::pair<std::uint64_t, std::uint64_t> h264_parsed_rate(const media::StreamDescription& d) {
  const media::ParameterSetFacts& f = d.parameter_sets;
  std::uint64_t fps_num = 0;
  std::uint64_t fps_den = 1;
  if (f.num_units_in_tick != 0U) {
    fps_num = f.time_scale;
    fps_den = std::uint64_t{f.num_units_in_tick} * 2U;
    const std::uint64_t luma = std::uint64_t{d.coded_width} * d.coded_height;
    if (fps_num > 0U && luma > 0U) {
      const double max_fps = static_cast<double>(h264_max_samples_per_second(
                                 d.level_idc, f.profile_idc, f.constraint_flags)) /
                             static_cast<double>(luma);
      if (max_fps * 2.0 < static_cast<double>(fps_num) / static_cast<double>(fps_den)) {
        fps_num = 0;
        fps_den = 1;
      }
    }
  }
  return {fps_num, fps_den};
}

std::string h264_caps(const media::StreamDescription& d, int caps_fixup_fps) {
  const media::ParameterSetFacts& f = d.parameter_sets;
  // rtph264depay's caps first (h264parse copies its sink caps), then h264parse's fields in the
  // order gst_h264_parse_update_src_caps sets them.
  std::string caps = "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au";
  if (f.sar_width != 0U && f.sar_height != 0U) {
    caps += ", pixel-aspect-ratio=(fraction)" + gst_fraction(f.sar_width, f.sar_height);
  }
  caps += ", width=(int)" + std::to_string(d.width) + ", height=(int)" + std::to_string(d.height);
  // h264parse's rate; then the chain's H264CapsFixup (GraphBuildPipeline's h264_caps_fixup_apply)
  // replaces a rate that is not a whole number of frames a second with the SDP's a=framerate
  // rounded (within 0.1), else its fallback fps. The SDP's rate is
  // StreamDescription::sdp_framerate_milli; without one the stream's own fraction (30000/1001)
  // stays, as on GStreamer.
  auto [fps_num, fps_den] = h264_parsed_rate(d);
  const std::uint64_t g = fps_num == 0U ? fps_den : std::gcd(fps_num, fps_den);
  if (caps_fixup_fps >= 0 && !(fps_num > 0U && fps_den / g == 1U)) {
    const double stated = static_cast<double>(d.sdp_framerate_milli) / 1000.0;
    const double whole = std::round(stated);
    if (stated > 0.0 && std::fabs(stated - whole) <= 0.1) {
      fps_num = static_cast<std::uint64_t>(whole);
      fps_den = 1U;
    } else if (caps_fixup_fps > 0) {
      fps_num = static_cast<std::uint64_t>(caps_fixup_fps);
      fps_den = 1U;
    }
  }
  caps += ", framerate=(fraction)" + gst_fraction(fps_num, fps_den);
  caps += std::string(", coded-picture-structure=(string)") + (f.frames_only ? "frame" : "field");
  static constexpr const char* kChroma[] = {"4:0:0", "4:2:0", "4:2:2", "4:4:4"};
  if (d.chroma_format <= 3U) {
    caps += std::string(", chroma-format=(string)") + kChroma[d.chroma_format] +
            ", bit-depth-luma=(uint)" + std::to_string(f.bit_depth_luma) +
            ", bit-depth-chroma=(uint)" +
            std::to_string(d.chroma_format == 0U ? 0U : unsigned{f.bit_depth_chroma});
  }
  if (const std::string colorimetry = gst_colorimetry(f); !colorimetry.empty()) {
    caps += ", colorimetry=(string)" + colorimetry;
  }
  caps += ", parsed=(boolean)true";
  if (const char* profile = h264_profile_name(f.profile_idc, f.constraint_flags)) {
    caps += std::string(", profile=(string)") + profile;
  }
  if (const std::string level = h264_level_name(d.level_idc, f.constraint_flags); !level.empty()) {
    caps += ", level=(string)" + level;
  }
  caps += ", lcevc=(boolean)false";
  return caps;
}

// h265parse's rate: the VUI's timing, time_scale / num_units_in_tick (one tick per picture);
// 0/1 when the VUI states none.
std::pair<std::uint64_t, std::uint64_t> h265_parsed_rate(const media::StreamDescription& d) {
  const media::ParameterSetFacts& f = d.parameter_sets;
  if (f.num_units_in_tick == 0U || f.time_scale == 0U) {
    return {0U, 1U};
  }
  return {f.time_scale, f.num_units_in_tick};
}

// The caps text of h265parse behind rtph265depay and H265Depacketize's caps filter
// (gst_h265_parse_update_src_caps; the order of the board's GStreamer rows). The description states
// no general_tier_flag: tier "main" (the only tier below level 4).
std::string h265_caps(const media::StreamDescription& d, int source_fps) {
  const media::ParameterSetFacts& f = d.parameter_sets;
  std::string caps = "video/x-h265, stream-format=(string)byte-stream, alignment=(string)au";
  if (f.sar_width != 0U && f.sar_height != 0U) {
    caps += ", pixel-aspect-ratio=(fraction)" + gst_fraction(f.sar_width, f.sar_height);
  }
  caps += ", width=(int)" + std::to_string(d.width) + ", height=(int)" + std::to_string(d.height);
  auto [fps_num, fps_den] = h265_parsed_rate(d);
  if (fps_num == 0U && source_fps > 0) {
    // The caps filter's rate (H265Depacketize's source_fps) where the SPS states none.
    fps_num = static_cast<std::uint64_t>(source_fps);
    fps_den = 1U;
  }
  caps += ", framerate=(fraction)" + gst_fraction(fps_num, fps_den);
  static constexpr const char* kChroma[] = {"4:0:0", "4:2:0", "4:2:2", "4:4:4"};
  if (d.chroma_format <= 3U) {
    caps += std::string(", chroma-format=(string)") + kChroma[d.chroma_format] +
            ", bit-depth-luma=(uint)" + std::to_string(f.bit_depth_luma) +
            ", bit-depth-chroma=(uint)" +
            std::to_string(d.chroma_format == 0U ? 0U : unsigned{f.bit_depth_chroma});
  }
  if (const std::string colorimetry = gst_colorimetry(f); !colorimetry.empty()) {
    caps += ", colorimetry=(string)" + colorimetry;
  }
  caps += ", parsed=(boolean)true";
  // gst_codec_utils_h265_get_profile for the profiles without a general_profile_compatibility
  // test; another profile (range extensions and later) is left out.
  static constexpr const char* kProfile[] = {nullptr, "main", "main-10", "main-still-picture"};
  if (f.profile_idc >= 1U && f.profile_idc <= 3U) {
    caps += std::string(", profile=(string)") + kProfile[f.profile_idc] + ", tier=(string)main";
  } else {
    caps += ", tier=(string)main";
  }
  // gst_codec_utils_h265_get_level: general_level_idc is 30 x the level ("3.1" for 93).
  if (d.level_idc != 0U) {
    const unsigned major = d.level_idc / 30U;
    const unsigned minor = (d.level_idc % 30U) / 3U;
    caps += ", level=(string)" + std::to_string(major) +
            (minor == 0U ? std::string() : "." + std::to_string(minor));
  }
  return caps;
}

// The rate rtpjpegdepay states: the SDP's a=framerate (StreamDescription::framerate_milli), else
// 0/1.
std::string jpeg_rate(const media::StreamDescription& d) {
  return gst_fraction(d.framerate_milli, d.framerate_milli == 0U ? 1U : 1000U);
}

// The caps text of a Motion JPEG chain's units. rtpjpegdepay alone: parsed, its rate (the SDP's,
// 0/1 without one), the frame's size. Behind jpegparse: its fields from the JPEG header (an RTP
// JPEG is a baseline YCbCr frame, SOF0), the upstream rate, pixel-aspect-ratio 1/1 (no JFIF
// density). EncodedCapsFixup puts its rate in place of a 0/1 rate (gst_structure_set keeps the
// field's place).
std::string jpeg_caps(const media::StreamDescription& d, int caps_fixup_fps, bool jpeg_parsed) {
  const std::string size =
      "width=(int)" + std::to_string(d.width) + ", height=(int)" + std::to_string(d.height);
  const std::string rate = d.framerate_milli == 0U && caps_fixup_fps > 0
                               ? std::to_string(caps_fixup_fps) + "/1"
                               : jpeg_rate(d);
  if (!jpeg_parsed) {
    return "image/jpeg, parsed=(boolean)true, framerate=(fraction)" + rate + ", " + size;
  }
  return "image/jpeg, parsed=(boolean)true, " + size +
         ", sof-marker=(int)0, colorspace=(string)sYUV, sampling=(string)" +
         (d.chroma_format == 2U ? "YCbCr-4:2:2" : "YCbCr-4:2:0") +
         ", interlace-mode=(string)progressive, framerate=(fraction)" + rate +
         ", pixel-aspect-ratio=(fraction)1/1";
}

} // namespace

std::string dataflow_usb_jpeg_caps(std::uint32_t width, std::uint32_t height, std::uint32_t fps_num,
                                   std::uint32_t fps_den, std::string_view colorimetry) {
  std::string caps = "image/jpeg, width=(int)" + std::to_string(width) + ", height=(int)" +
                     std::to_string(height) + ", framerate=(fraction)" + std::to_string(fps_num) +
                     "/" + std::to_string(fps_den) +
                     ", parsed=(boolean)true, pixel-aspect-ratio=(fraction)1/1, "
                     "interlace-mode=(string)progressive";
  if (!colorimetry.empty()) {
    caps += ", colorimetry=(string)";
    caps += colorimetry;
  }
  return caps;
}

std::string dataflow_usb_yuyv_caps(std::uint32_t width, std::uint32_t height, std::uint64_t fps_num,
                                   std::uint64_t fps_den, std::string_view colorimetry) {
  std::string caps = "video/x-raw, format=(string)YUY2, interlace-mode=(string)progressive";
  caps += ", width=(int)" + std::to_string(width) + ", height=(int)" + std::to_string(height) +
          ", framerate=(fraction)" + std::to_string(fps_num) + "/" + std::to_string(fps_den) +
          ", colorimetry=(string)";
  caps += colorimetry;
  caps += ", chroma-site=(string)jpeg, pixel-aspect-ratio=(fraction)1/1";
  return caps;
}

std::string dataflow_encoded_caps(const media::StreamDescription& d, EncodedSpec::Codec codec,
                                  int caps_fixup_fps, bool jpeg_parsed) {
  switch (codec) {
  case EncodedSpec::Codec::H264:
    return h264_caps(d, caps_fixup_fps);
  case EncodedSpec::Codec::H265:
    return h265_caps(d, caps_fixup_fps);
  case EncodedSpec::Codec::JPEG:
    return jpeg_caps(d, caps_fixup_fps, jpeg_parsed);
  default:
    return {};
  }
}

std::int64_t dataflow_encoded_unit_duration(const media::StreamDescription& d,
                                            EncodedSpec::Codec codec, std::int64_t otherwise) {
  if (codec == EncodedSpec::Codec::JPEG) {
    // Neither rtpjpegdepay nor jpegparse states a duration, whatever rate the SDP or the caps state
    // (seen on a DevKit: -1 on every unit, with and without jpegparse).
    return -1;
  }
  if (codec != EncodedSpec::Codec::H264 && codec != EncodedSpec::Codec::H265) {
    return otherwise;
  }
  const auto [fps_num, fps_den] =
      codec == EncodedSpec::Codec::H264 ? h264_parsed_rate(d) : h265_parsed_rate(d);
  // The parser's duration: gst_util_uint64_scale (GST_SECOND, fps_den, fps_num), rounded down.
  return fps_num == 0U ? otherwise
                       : static_cast<std::int64_t>(1'000'000'000ULL * fps_den / fps_num);
}

EncodedSpec::Codec dataflow_encoded_codec(DataflowCameraConfig::Codec codec) noexcept {
  switch (codec) {
  case DataflowCameraConfig::Codec::H265:
    return EncodedSpec::Codec::H265;
  case DataflowCameraConfig::Codec::Jpeg:
    return EncodedSpec::Codec::JPEG;
  case DataflowCameraConfig::Codec::H264:
  default:
    return EncodedSpec::Codec::H264;
  }
}

// ---- the pending camera (DataflowPendingCamera) ------------------------------------------------

namespace {

// The NeatError the build throws, as a pull's error: its code, its message, its report.
PullError pull_error_of(const NeatError& error) {
  PullError out;
  out.code = error.report().error_code.empty() ? error_codes::kRuntimeElementFailed
                                               : error.report().error_code;
  out.message = error.what();
  out.report = error.report();
  return out;
}

media::RtspSource::Event camera_event(media::RtspSource::Event::Kind kind,
                                      const simaai::dataflow::Error* why) {
  media::RtspSource::Event e;
  e.kind = kind;
  if (why) {
    e.why = *why;
  }
  return e;
}

} // namespace

DataflowPendingCamera::DataflowPendingCamera(std::vector<Camera> cameras, Plan plan,
                                             std::chrono::steady_clock::time_point first_at)
    : cameras_(std::move(cameras)), plan_(std::move(plan)), first_at_(first_at) {
  for (Camera& c : cameras_) {
    // No interval and the build's attempt cut at the answer bound (Fault::Timeout; a refusal is
    // another fault): one attempt more, at once, the rest of the budget;
    // without an interval reconnect_attempts has no effect, as on GStreamer.
    const bool cut =
        c.config->reconnect_interval_ms == 0U && media::fault_of(c.last) == media::Fault::Timeout;
    c.attempts_left = reconnects(*c.config) ? c.config->reconnect_attempts : (cut ? 1 : 0);
    c.next_at =
        cut ? first_at : first_at + std::chrono::milliseconds(c.config->reconnect_interval_ms);
  }
  // Reconnect off (not cut), or no attempt allowed: the camera is lost at once, as GStreamer's
  // terminal first failure (RtspReconnect.cpp: no Reconnecting, Disconnected, the Outputs'
  // Closed); none left: Exhausted, no thread.
  if (!exhaust()) {
    return;
  }
  wake_ = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (wake_ < 0) {
    throw std::system_error(errno, std::generic_category(), "eventfd");
  }
  round_wake_ = ::eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  try {
    if (round_wake_ < 0) {
      throw std::system_error(errno, std::generic_category(), "eventfd");
    }
    for (const Camera& c : cameras_) {
      if (c.attempts_left != 0 && reconnects(*c.config) && c.on_event) { // a cut one: silent
        c.on_event(camera_event(media::RtspSource::Event::Kind::Reconnecting, &c.last));
      }
    }
    thread_ = std::thread([this] { opener(); });
  } catch (...) {
    ::close(wake_);
    wake_ = -1;
    if (round_wake_ >= 0) {
      ::close(round_wake_);
      round_wake_ = -1;
    }
    throw;
  }
}

DataflowPendingCamera::~DataflowPendingCamera() {
  close();
  for (const int fd : {wake_, round_wake_}) {
    if (fd >= 0) {
      ::close(fd);
    }
  }
}

void DataflowPendingCamera::request_close() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ == State::Pending || state_ == State::Planning) {
      // A plan in progress finishes on the opener's thread; its pulls are answered as closed now.
      state_ = State::Closed;
    }
  }
  cv_.notify_all();
  // Both wakes: the opener's sleep and the round's opens. A full counter is still readable: the
  // wake is never lost.
  for (const int fd : {wake_, round_wake_}) {
    if (fd >= 0) {
      const std::uint64_t one = 1;
      (void)!::write(fd, &one, sizeof one);
    }
  }
}

void DataflowPendingCamera::close() noexcept {
  request_close();
  if (thread_.joinable()) {
    thread_.join();
  }
}

DataflowPendingCamera::State DataflowPendingCamera::wait(simaai::dataflow::Deadline deadline) {
  std::unique_lock<std::mutex> lock(mu_);
  const auto settled = [this] { return state_ != State::Pending && state_ != State::Planning; };
  if (deadline == simaai::dataflow::kNoDeadline) {
    cv_.wait(lock, settled);
  } else {
    (void)cv_.wait_until(lock, deadline, settled);
  }
  return state_;
}

DataflowCameraRun* DataflowPendingCamera::published() const noexcept {
  return published_.load(std::memory_order_acquire);
}

std::shared_ptr<DataflowCameraRun> DataflowPendingCamera::run() const {
  std::lock_guard<std::mutex> lock(mu_);
  return run_;
}

std::optional<PullError> DataflowPendingCamera::failure() const {
  std::lock_guard<std::mutex> lock(mu_);
  return failure_;
}

bool DataflowPendingCamera::sleep_until(std::chrono::steady_clock::time_point at) const {
  for (;;) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= at) {
      return true;
    }
    const auto left = std::chrono::ceil<std::chrono::milliseconds>(at - now).count();
    pollfd fd{wake_, POLLIN, 0};
    const int n = ::poll(&fd, 1, static_cast<int>(std::min<long long>(left, 60'000)));
    if (n > 0) {
      return false; // woken: closing
    }
    if (n < 0 && errno != EINTR) {
      // Not a close: the opener's failure (Failed), never a camera left Pending for ever.
      throw std::system_error(errno, std::generic_category(), "poll");
    }
  }
}

bool DataflowPendingCamera::exhaust() {
  // Each Disconnected first (it records the end the Outputs answer, dataflow_camera_end), then the
  // state their pulls read; none once close() began (a camera stopped, not lost). on_event never
  // takes mu_.
  bool left = false;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ != State::Pending) {
      return false;
    }
    for (Camera& c : cameras_) {
      if (c.attempts_left != 0) {
        left = true;
      } else if (!c.lost) {
        c.lost = true;
        if (c.on_event) {
          c.on_event(camera_event(media::RtspSource::Event::Kind::Disconnected, &c.last));
        }
      }
    }
    if (left) {
      return true;
    }
    state_ = State::Exhausted;
  }
  cv_.notify_all();
  return false;
}

void DataflowPendingCamera::fail(PullError failure) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (state_ == State::Pending || state_ == State::Planning) {
      failure_ = std::move(failure);
      state_ = State::Failed;
    }
  }
  cv_.notify_all();
}

void DataflowPendingCamera::fail_with(const DataflowCameraConfig& camera,
                                      const simaai::dataflow::Error& error) {
  try {
    throw_dataflow_camera_error(camera, error);
  } catch (const NeatError& e) {
    fail(pull_error_of(e));
  }
}

void DataflowPendingCamera::opener() noexcept {
  try {
    const std::size_t n = cameras_.size();
    while (exhaust()) {
      // The next round: when the first camera still to be tried is due; every camera due then.
      auto at = std::chrono::steady_clock::time_point::max();
      for (const Camera& c : cameras_) {
        if (c.attempts_left != 0) {
          at = std::min(at, c.next_at);
        }
      }
      if (!sleep_until(at)) {
        return; // close()
      }
      // A lone camera's later attempt has the whole no-media budget, kDataflowCameraOpenBudget,
      // for its answer and its parameter sets, whatever the interval, as rtspsrc waits; a merge's
      // camera the build's bounds, so that a silent one holds the others of its round no longer
      // than kDataflowCameraAnswerBy. Each camera's next attempt is due an interval after this
      // one's start, as GStreamer's (RtspReconnect.cpp: next_attempt = now + interval when it
      // restarts its source); at once when this one took longer. A cut camera's (reconnect off)
      // one attempt has the rest of the budget from the build's start, no answer bound.
      const auto start = std::chrono::steady_clock::now();
      std::vector<std::size_t> due;
      for (std::size_t k = 0; k < n; ++k) {
        Camera& c = cameras_[k];
        if (c.attempts_left != 0 && c.next_at <= start) {
          due.push_back(k);
          if (c.attempts_left > 0) {
            --c.attempts_left;
          }
          c.next_at = start + std::chrono::milliseconds(c.config->reconnect_interval_ms);
        }
      }
      std::vector<std::optional<media::RtspSession>> sessions(n);
      std::vector<std::optional<simaai::dataflow::Error>> errors(n);
      std::vector<std::exception_ptr> thrown(n);
      // The round ends kDataflowCameraRoundGrace after its first answer, or when no other open is
      // still running: the first answer's thread waits for that, then writes the round's wake,
      // which cuts the opens still running (Fault::Stopped); nobody answering, each ends at its
      // own bound. One open alone: no grace.
      std::atomic<bool> answered_once{false};
      std::atomic<std::size_t> running{due.size()};
      const auto end_round = [&] {
        const auto until = std::chrono::steady_clock::now() + kDataflowCameraRoundGrace;
        pollfd fd{round_wake_, POLLIN, 0};
        while (running.load() != 0U && std::chrono::steady_clock::now() < until &&
               ::poll(&fd, 1, 5) == 0) {
        }
        const std::uint64_t one = 1;
        (void)!::write(round_wake_, &one, sizeof one);
      };
      dataflow_open_cameras(due.size(), [&](std::size_t i) {
        const std::size_t k = due[i];
        const Camera& c = cameras_[k];
        try {
          const DataflowCameraAttemptBounds bounds =
              !reconnects(*c.config)
                  ? DataflowCameraAttemptBounds{first_at_ + kDataflowCameraOpenBudget,
                                                simaai::dataflow::kNoDeadline}
              : n > 1U ? dataflow_camera_attempt_bounds(*c.config, start)
                       : DataflowCameraAttemptBounds{start + kDataflowCameraOpenBudget,
                                                     simaai::dataflow::kNoDeadline};
          simaai::dataflow::Result<media::RtspSession> opened = try_open_dataflow_camera(
              *c.config, bounds.deadline, c.stream, c.on_event, round_wake_, bounds.answer_by);
          if (const simaai::dataflow::Error* error = simaai::dataflow::failure(opened)) {
            errors[k] = *error;
          } else {
            sessions[k].emplace(std::get<media::RtspSession>(std::move(opened)));
          }
        } catch (...) {
          thrown[k] = std::current_exception();
        }
        running.fetch_sub(1);
        if (sessions[k] && due.size() > 1U && !answered_once.exchange(true)) {
          end_round();
        }
      });
      std::uint64_t drained = 0; // the round's wake, for the next round
      (void)!::read(round_wake_, &drained, sizeof drained);
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (state_ == State::Closed) {
          return; // the sessions close (TEARDOWN) as they leave
        }
      }
      std::vector<bool> answered(n, false);
      std::vector<bool> cut(n, false);
      for (const std::size_t k : due) {
        if (thrown[k]) {
          std::rethrow_exception(thrown[k]);
        }
        if (sessions[k]) {
          answered[k] = true;
          continue;
        }
        Camera& c = cameras_[k];
        if (media::fault_of(*errors[k]) == media::Fault::Stopped) {
          // Cut by the round's wake (not a close: that returned above): not a failed attempt. Its
          // last error stays, no event; with an interval the attempt is given back, for its late
          // source to make.
          cut[k] = true;
          if (c.config->reconnect_interval_ms != 0U && c.attempts_left >= 0) {
            ++c.attempts_left;
          }
          continue;
        }
        if (media::next_after(*errors[k], media::When::Attempt,
                              c.config->reconnect_interval_ms != 0U) != media::Next::Retry) {
          fail_with(*c.config, *errors[k]); // FailRun (an open makes no EndSource)
          return;
        }
        cameras_[k].last = *errors[k];
      }
      if (std::find(answered.begin(), answered.end(), true) == answered.end()) {
        continue;
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (state_ == State::Closed) {
          return;
        }
        state_ = State::Planning;
      }
      // The others are late: tried by their own sources with the attempts they have left; their
      // start's event is not sent again unless it is a Disconnected not sent yet (the attempts of
      // this round were its last). A cut camera without an interval (its one background attempt):
      // -1, its source makes that attempt, as the build's late camera's.
      std::vector<std::optional<DataflowLateCamera>> late(n);
      for (std::size_t k = 0; k < n; ++k) {
        const Camera& c = cameras_[k];
        if (!answered[k]) {
          late[k] = DataflowLateCamera{
              .why = c.last,
              .stream = c.stream,
              .on_event = c.on_event,
              .attempts = cut[k] && c.config->reconnect_interval_ms == 0U ? -1 : c.attempts_left,
              .reported = c.lost || c.attempts_left != 0};
        }
      }
      std::shared_ptr<DataflowCameraRun> planned;
      try {
        planned = plan_(std::move(sessions), std::move(late));
      } catch (const NeatError& e) {
        fail(pull_error_of(e));
        return;
      } catch (const std::exception& e) {
        PullError failure;
        failure.code = error_codes::kRuntimeElementFailed;
        failure.message = pipeline_internal::error_util::decorate_error(failure.code, e.what());
        fail(std::move(failure));
        return;
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        run_ = planned; // kept for the owner to stop, also when close() came during the plan
        if (state_ != State::Closed) { // Planning: plan_ never returns null
          // The Recovered first, then the state pulls read: the application finds the event
          // before the camera's first frame, as GStreamer queues it ahead of the first buffer
          // (RtspReconnect.cpp's boundary probe); none for a cut camera, which was never
          // Reconnecting (GStreamer's build waits for it). on_event never takes mu_.
          for (std::size_t k = 0; k < n; ++k) {
            if (answered[k] && reconnects(*cameras_[k].config) && cameras_[k].on_event) {
              cameras_[k].on_event(
                  camera_event(media::RtspSource::Event::Kind::Recovered, nullptr));
            }
          }
          published_.store(planned.get(), std::memory_order_release);
          state_ = State::Running;
        }
      }
      cv_.notify_all();
      return;
    }
  } catch (...) {
    // An allocation failure on the opener's thread: the camera's Outputs answer an error.
    PullError failure;
    failure.code = error_codes::kRuntimeElementFailed;
    failure.message = pipeline_internal::error_util::decorate_error(
        failure.code, "the pending camera's opener failed");
    try {
      fail(std::move(failure));
    } catch (...) {
    }
  }
}

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW_MEDIA
