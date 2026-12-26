#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/groups/GroupOutputSpec.h"
#include "nodes/groups/internal/RtspCodecMapping.h"

#include "nodes/common/EncodedCapsFixup.h"
#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoRate.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/rtp/H264CapsFixup.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/rtp/H265Depacketize.h"
#include "nodes/rtp/RTPJpegDepacketize.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/Graph.h"
#include "pipeline/PayloadType.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "pipeline/graph/internal/GraphTestHooks.h"

#include "pipeline/ErrorCodes.h"
#include "test_utils.h"

#include <gst/gst.h>
#include <gst/sdp/sdp.h>

#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using simaai::neat::Graph;

static_assert(std::is_same_v<
              decltype(simaai::neat::nodes::groups::RtspEncodedInput(
                  std::declval<const simaai::neat::nodes::groups::RtspEncodedInputOptions&>())),
              Graph>);

Graph graph_from_nodes(std::vector<std::shared_ptr<simaai::neat::Node>> nodes) {
  Graph graph;
  for (auto& node : nodes) {
    graph.add(std::move(node));
  }
  return graph;
}

void compare_graph_fragments(const Graph& actual, const Graph& expected, const std::string& label) {
  const std::string actual_text = actual.describe();
  const std::string expected_text = expected.describe();
  require(actual_text == expected_text,
          label + " mismatch\nactual:\n" + actual_text + "\nexpected:\n" + expected_text);
}

std::size_t count_substrings(const std::string& text, const std::string& needle) {
  std::size_t count = 0;
  std::size_t pos = 0;
  while ((pos = text.find(needle, pos)) != std::string::npos) {
    ++count;
    pos += needle.size();
  }
  return count;
}

void require_not_contains(const std::string& haystack, const std::string& needle,
                          const std::string& msg) {
  if (haystack.find(needle) != std::string::npos) {
    throw std::runtime_error(msg + " (unexpected: " + needle + ")");
  }
}

void require_throws_with(const std::function<void()>& fn, const std::string& needle,
                         const std::string& label) {
  try {
    fn();
  } catch (const std::exception& e) {
    require_contains(e.what(), needle, label);
    return;
  }
  throw std::runtime_error(label + ": expected exception");
}

// Strict lane: a missing decoder or a backend render failure fails the test, never skips it.
std::optional<std::string> describe_backend_if_available(const Graph& graph,
                                                         const std::string& label) {
  require(simaai::neat::element_exists("neatdecoder"), label + ": neatdecoder is required");
  return graph.describe_backend(false);
}

simaai::neat::nodes::groups::RtspEncodedInputOptions make_h264_encoded_options() {
  simaai::neat::nodes::groups::RtspEncodedInputOptions opt;
  opt.url = "rtsp://example.local/h264";
  opt.latency_ms = 123;
  opt.tcp = false;
  opt.drop_on_latency = true;
  opt.buffer_mode = "none";
  opt.payload_type = 97;
  opt.h264_parse_config_interval = 1;
  opt.h264_fps = 30;
  opt.h264_width = 640;
  opt.h264_height = 480;
  return opt;
}

simaai::neat::nodes::groups::RtspEncodedInputOptions make_mjpeg_encoded_options() {
  simaai::neat::nodes::groups::RtspEncodedInputOptions opt;
  opt.url = "rtsp://example.local/mjpeg";
  opt.codec = simaai::neat::nodes::groups::RtspCodec::MJPEG;
  opt.latency_ms = 80;
  opt.payload_type = 26;
  return opt;
}

simaai::neat::nodes::groups::RtspEncodedInputOptions make_h265_encoded_options() {
  simaai::neat::nodes::groups::RtspEncodedInputOptions opt;
  opt.url = "rtsp://example.local/h265";
  opt.codec = simaai::neat::nodes::groups::RtspCodec::H265;
  opt.latency_ms = 100;
  opt.payload_type = 98;
  opt.source_fps = 30;
  return opt;
}

void check_rtp_jpeg_depacketize_node() {
  auto node = simaai::neat::nodes::RTPJpegDepacketize(26);
  const std::string fragment = node->backend_fragment(7);
  require_contains(fragment, "application/x-rtp", "RTP JPEG caps missing");
  require_contains(fragment, "clock-rate=90000", "RTP JPEG clock-rate missing");
  require_contains(fragment, "payload=26", "RTP JPEG payload type missing");
  require_not_contains(fragment, "encoding-name=JPEG",
                       "static RTP JPEG payload 26 should not require encoding-name");
  require_contains(fragment, "rtpjpegdepay", "RTP JPEG depay element missing");
  require(node->element_names(7).size() == 2U, "RTPJpegDepacketize element_names size mismatch");

  auto dynamic_node = simaai::neat::nodes::RTPJpegDepacketize(96);
  require_contains(dynamic_node->backend_fragment(8), "encoding-name=JPEG",
                   "dynamic RTP JPEG payload should require encoding-name");

  auto unfiltered_node = simaai::neat::nodes::RTPJpegDepacketize(0);
  require_contains(unfiltered_node->backend_fragment(9), "encoding-name=JPEG",
                   "unfiltered RTP JPEG payload should still require JPEG encoding");
  require_not_contains(unfiltered_node->backend_fragment(9),
                       "payload=", "unfiltered RTP JPEG payload should not filter by payload");

  const auto* provider = dynamic_cast<simaai::neat::OutputSpecProvider*>(node.get());
  require(provider != nullptr, "RTPJpegDepacketize should provide output spec");
  const simaai::neat::OutputSpec spec = provider->output_spec({});
  require(spec.payload_type == simaai::neat::PayloadType::Encoded,
          "RTPJpegDepacketize should output encoded payload");
  require(spec.media_type == "image/jpeg", "RTPJpegDepacketize media type mismatch");
  require(spec.format == "JPEG", "RTPJpegDepacketize format mismatch");
}

void check_drop_on_latency_default() {
  require(simaai::neat::nodes::groups::RtspEncodedInputOptions{}.drop_on_latency,
          "RtspEncodedInputOptions should drop on latency by default");
  require(simaai::neat::nodes::groups::RtspDecodedInputOptions{}.drop_on_latency,
          "RtspDecodedInputOptions should drop on latency by default");
  require_contains(simaai::neat::nodes::RTSPInput("rtsp://example.local/live")->backend_fragment(0),
                   "drop-on-latency=true", "RTSPInput should drop on latency by default");
  require_not_contains(simaai::neat::nodes::RTSPInput("rtsp://example.local/live", 200, true, false)
                           ->backend_fragment(0),
                       "drop-on-latency", "RTSPInput should allow disabling drop-on-latency");
}

void check_h264_encoded_group() {
  static_assert(static_cast<int>(simaai::neat::nodes::groups::RtspCodec::H264) == 0);
  static_assert(simaai::neat::nodes::groups::RtspCodec::AVC ==
                simaai::neat::nodes::groups::RtspCodec::H264);

  const auto opt = make_h264_encoded_options();
  const Graph group = simaai::neat::nodes::groups::RtspEncodedInput(opt);

  auto avc_opt = opt;
  avc_opt.codec = simaai::neat::nodes::groups::RtspCodec::AVC;
  compare_graph_fragments(simaai::neat::nodes::groups::RtspEncodedInput(avc_opt), group,
                          "AVC encoded topology");

  std::vector<std::shared_ptr<simaai::neat::Node>> manual;
  manual.push_back(simaai::neat::nodes::RTSPInput(opt.url, opt.latency_ms, opt.tcp,
                                                  opt.drop_on_latency, opt.buffer_mode));
  manual.push_back(simaai::neat::nodes::Queue());
  manual.push_back(
      simaai::neat::nodes::H264Depacketize(opt.payload_type, opt.h264_parse_config_interval,
                                           opt.h264_fps, opt.h264_width, opt.h264_height));
  manual.push_back(simaai::neat::nodes::Queue());
  compare_graph_fragments(group, graph_from_nodes(std::move(manual)), "H264 encoded topology");

  if (const auto backend = describe_backend_if_available(group, "H264 encoded backend")) {
    require_contains(*backend, "rtspsrc", "H264 encoded backend should contain rtspsrc");
    require_contains(*backend, "drop-on-latency=true",
                     "H264 encoded backend should forward drop-on-latency");
    require_contains(*backend, "buffer-mode=none",
                     "H264 encoded backend should forward buffer-mode");
    require_contains(*backend, "rtph264depay", "H264 encoded backend should contain rtph264depay");
    require_contains(*backend, "h264parse", "H264 encoded backend should contain h264parse");
    require_contains(*backend, "payload=97", "H264 encoded backend should use H264 payload type");
  }

  const auto spec = simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(opt);
  require(spec.payload_type == simaai::neat::PayloadType::Encoded,
          "H264 encoded group should advertise encoded payload");
  require(spec.media_type == "video/x-h264", "H264 encoded group media type mismatch");
  require(spec.format == "H264", "H264 encoded group format mismatch");
  require(spec.width == 640 && spec.height == 480, "H264 encoded group shape mismatch");
  require(spec.fps_num == 30 && spec.fps_den == 1, "H264 encoded group fps mismatch");
}

void check_h264_auto_caps_fixup() {
  auto opt = make_h264_encoded_options();
  opt.h264_width = -1;
  opt.h264_height = -1;
  opt.h264_fps = -1;
  opt.fallback_h264_width = 1280;
  opt.fallback_h264_height = 720;
  opt.fallback_h264_fps = 30;
  const Graph group = simaai::neat::nodes::groups::RtspEncodedInput(opt);
  require_contains(group.describe(), "H264CapsFixup", "H264 auto caps should add H264CapsFixup");
  if (const auto backend = describe_backend_if_available(group, "H264 auto caps backend")) {
    require_contains(*backend, "h264_capsfix",
                     "H264 auto caps backend should include caps fixup identity");
  }
}

void check_h265_encoded_group() {
  const auto opt = make_h265_encoded_options();
  const Graph group = simaai::neat::nodes::groups::RtspEncodedInput(opt);

  std::vector<std::shared_ptr<simaai::neat::Node>> manual;
  manual.push_back(simaai::neat::nodes::RTSPInput(opt.url, opt.latency_ms, opt.tcp,
                                                  opt.drop_on_latency, opt.buffer_mode));
  manual.push_back(simaai::neat::nodes::Queue());
  manual.push_back(simaai::neat::nodes::H265Depacketize(opt.payload_type, opt.source_fps));
  manual.push_back(simaai::neat::nodes::Queue());
  compare_graph_fragments(group, graph_from_nodes(std::move(manual)), "H265 encoded topology");

  if (const auto backend = describe_backend_if_available(group, "H265 encoded backend")) {
    require_contains(*backend, "encoding-name=H265", "H265 RTP caps missing");
    require_contains(*backend, "rtph265depay", "H265 encoded backend should contain H265 depay");
    require_contains(*backend, "h265parse", "H265 encoded backend should contain H265 parse");
    require_contains(*backend, "framerate=(fraction)30/1",
                     "H265 source_fps should configure H265 caps");
    require_not_contains(*backend, "rtph264depay",
                         "H265 encoded backend should not contain H264 depay");
    require_not_contains(*backend, "rtpjpegdepay",
                         "H265 encoded backend should not contain RTP JPEG");
  }

  const auto spec = simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(opt);
  require(spec.payload_type == simaai::neat::PayloadType::Encoded,
          "H265 encoded group should advertise encoded payload");
  require(spec.media_type == "video/x-h265", "H265 encoded group media type mismatch");
  require(spec.format == "H265", "H265 encoded group format mismatch");
  require(spec.fps_num == 30 && spec.fps_den == 1, "H265 encoded group fps mismatch");
}

void check_h264_explicit_fallback_caps_without_probe() {
  auto opt = make_h264_encoded_options();
  opt.auto_caps_from_stream = false;
  opt.h264_width = -1;
  opt.h264_height = -1;
  opt.h264_fps = -1;
  opt.fallback_h264_width = 1280;
  opt.fallback_h264_height = 720;
  opt.fallback_h264_fps = 25;

  const Graph group = simaai::neat::nodes::groups::RtspEncodedInput(opt);
  const std::string backend = group.describe_backend(false);
  require_contains(backend, "width=(int)1280,height=(int)720",
                   "H264 explicit fallback backend should enforce geometry");
  require_contains(backend, "framerate=(fraction)25/1",
                   "H264 explicit fallback backend should enforce fps");
  require_not_contains(backend, "h264_capsfix",
                       "H264 explicit fallback backend should not add auto caps fixup");

  const auto spec = simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(opt);
  require(spec.width == 1280 && spec.height == 720,
          "H264 explicit fallback output spec shape mismatch");
  require(spec.fps_num == 25 && spec.fps_den == 1,
          "H264 explicit fallback output spec fps mismatch");

  opt.fallback_h264_height = -1;
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspEncodedInput(opt); },
                     simaai::neat::error_codes::kCaps,
                     "H.264 explicit caps require width, height, and fps");
}

void check_mjpeg_encoded_group() {
  const auto opt = make_mjpeg_encoded_options();
  const Graph group = simaai::neat::nodes::groups::RtspEncodedInput(opt);

  std::vector<std::shared_ptr<simaai::neat::Node>> manual;
  manual.push_back(simaai::neat::nodes::RTSPInput(opt.url, opt.latency_ms, opt.tcp,
                                                  opt.drop_on_latency, opt.buffer_mode));
  manual.push_back(simaai::neat::nodes::Queue());
  manual.push_back(simaai::neat::nodes::RTPJpegDepacketize(opt.payload_type));
  manual.push_back(simaai::neat::nodes::JpegParse());
  manual.push_back(simaai::neat::nodes::Queue());
  simaai::neat::EncodedCapsFixupOptions fixup{"image/jpeg", opt.source_fps};
  fixup.use_rtsp_sdp_fps = opt.auto_caps_from_stream && opt.source_fps <= 0;
  manual.push_back(simaai::neat::nodes::EncodedCapsFixup(fixup));
  compare_graph_fragments(group, graph_from_nodes(std::move(manual)), "MJPEG encoded topology");

  if (const auto backend = describe_backend_if_available(group, "MJPEG encoded backend")) {
    require_contains(*backend, "rtpjpegdepay", "MJPEG encoded backend should contain rtpjpegdepay");
    require_contains(*backend, "jpegparse", "MJPEG encoded backend should contain jpegparse");
    require_not_contains(*backend, "encoding-name=JPEG",
                         "static RTP JPEG payload 26 should not require encoding-name");
    require_contains(*backend, "payload=26", "MJPEG encoded backend should use MJPEG payload type");
    require_contains(*backend, "encoded_capsfix",
                     "MJPEG encoded backend should include caps fixup");
    require_not_contains(*backend, "h264parse",
                         "MJPEG encoded backend should not contain h264parse");
  }

  const auto spec = simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(opt);
  require(spec.payload_type == simaai::neat::PayloadType::Encoded,
          "MJPEG encoded group should advertise encoded payload");
  require(spec.media_type == "image/jpeg", "MJPEG encoded group media type mismatch");
  require(spec.format == "JPEG", "MJPEG encoded group format mismatch");
}

void check_source_fps_forwarding() {
  auto h264 = make_h264_encoded_options();
  h264.h264_fps = -1;
  h264.source_fps = 45;
  const Graph h264_group = simaai::neat::nodes::groups::RtspEncodedInput(h264);
  if (const auto backend = describe_backend_if_available(h264_group, "H264 source_fps backend")) {
    require_contains(*backend, "framerate=(fraction)45/1",
                     "H264 source_fps should configure H264 caps");
    require_not_contains(*backend, "h264_capsfix",
                         "complete H264 source caps should not need auto caps fixup");
  }
  const auto h264_spec = simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(h264);
  require(h264_spec.fps_num == 45, "H264 encoded spec should use source_fps");

  auto mjpeg = make_mjpeg_encoded_options();
  mjpeg.source_fps = 120;
  const Graph mjpeg_group = simaai::neat::nodes::groups::RtspEncodedInput(mjpeg);
  if (const auto backend = describe_backend_if_available(mjpeg_group, "MJPEG source_fps backend")) {
    require_contains(*backend, "encoded_capsfix", "MJPEG source_fps should add encoded caps fixup");
  }
  const auto mjpeg_spec = simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(mjpeg);
  require(mjpeg_spec.fps_num == 120, "MJPEG encoded spec should use source_fps");

  auto h265 = make_h265_encoded_options();
  h265.source_fps = 60;
  const Graph h265_group = simaai::neat::nodes::groups::RtspEncodedInput(h265);
  if (const auto backend = describe_backend_if_available(h265_group, "H265 source_fps backend")) {
    require_contains(*backend, "framerate=(fraction)60/1",
                     "H265 source_fps should configure H265 caps");
  }
  const auto h265_spec = simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(h265);
  require(h265_spec.fps_num == 60, "H265 encoded spec should use source_fps");

  auto bad = make_h264_encoded_options();
  bad.source_fps = 60;
  bad.h264_fps = 30;
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspEncodedInput(bad); },
                     simaai::neat::error_codes::kCaps,
                     "RtspEncodedInput: source_fps conflicts with h264_fps");
}

void check_no_queue_mode() {
  auto opt = make_mjpeg_encoded_options();
  opt.insert_queue = false;
  const Graph group = simaai::neat::nodes::groups::RtspEncodedInput(opt);
  require(count_substrings(group.describe(), "Queue") == 0,
          "insert_queue=false encoded topology should not include queues");
  if (const auto backend = describe_backend_if_available(group, "no-queue encoded backend")) {
    require_not_contains(
        *backend, "queue name=", "insert_queue=false encoded backend should not contain queues");
  }
}

// The memory_opt warning prints once per process: no earlier check may set decoder_memory_opt.
void check_decoded_output_spec_validates_decoder_options() {
  simaai::neat::nodes::groups::RtspDecodedInputOptions opt;
  opt.url = "rtsp://example.local/h264";
  opt.h264_width = 640;
  opt.h264_height = 480;
  opt.h264_fps = 30;

  auto memory_opt = opt;
  memory_opt.decoder_memory_opt = true;
  const std::string warned = capture_stderr_text(
      [&] { (void)simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(memory_opt); });
  require_contains(warned, "[WARN] memory_opt", "output spec must warn about decoder_memory_opt");

  auto dpb = opt;
  dpb.decoder_dpb_mode = "bogus";
  auto tuning = opt;
  tuning.decoder_tuning = "bogus";
  auto sched = opt;
  sched.decoder_sched = "bogus";
  for (const auto& [bad, needle] : {std::pair{dpb, "dpb_mode is not supported"},
                                    std::pair{tuning, "decoder_tuning is not supported"},
                                    std::pair{sched, "sched is not supported"}}) {
    require_throws_with([&]() { (void)simaai::neat::nodes::groups::RtspDecodedInput(bad); }, needle,
                        "decoded group refuses the option");
    require_throws_with(
        [&]() { (void)simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(bad); }, needle,
        "decoded output spec refuses the option like the group");
  }
}

void check_decoded_h264_group() {
  simaai::neat::nodes::groups::RtspDecodedInputOptions opt;
  opt.url = "rtsp://example.local/h264";
  opt.latency_ms = 90;
  opt.payload_type = 98;
  opt.h264_width = 640;
  opt.h264_height = 480;
  opt.h264_fps = 30;
  opt.decoder_name = "rtsp_h264_decoder";
  opt.num_buffers = 6;

  const Graph group = simaai::neat::nodes::groups::RtspDecodedInput(opt);
  auto avc_opt = opt;
  avc_opt.codec = simaai::neat::nodes::groups::RtspCodec::AVC;
  compare_graph_fragments(simaai::neat::nodes::groups::RtspDecodedInput(avc_opt), group,
                          "AVC decoded topology");
  require_contains(group.describe(), "SimaDecode", "H264 decoded graph should contain SimaDecode");
  if (const auto backend = describe_backend_if_available(group, "H264 decoded backend")) {
    require_contains(*backend, "rtph264depay", "H264 decoded backend should contain H264 depay");
    require_contains(*backend, "neatdecoder", "H264 decoded backend should contain neatdecoder");
    require_contains(*backend, "dec-type=h264", "H264 decoded backend should use SimaDecode(H264)");
    require_contains(*backend, "num-buffers=6", "H264 decoded backend should forward num_buffers");
    require_not_contains(*backend, "rtpjpegdepay",
                         "H264 decoded backend should not contain RTP JPEG");
    require_not_contains(*backend, "dpb-mode", "unset decoder_dpb_mode must not be sent");
    require_not_contains(*backend, "dec-sched", "unset decoder_sched must not be sent");
  }

  auto dpb_opt = opt;
  dpb_opt.decoder_dpb_mode = "no-reordering";
  if (const auto backend =
          describe_backend_if_available(simaai::neat::nodes::groups::RtspDecodedInput(dpb_opt),
                                        "H264 decoder_dpb_mode backend")) {
    require_contains(*backend, "dpb-mode=no-reordering",
                     "H264 decoded backend should forward decoder_dpb_mode");
  }

  auto tuning_opt = opt;
  tuning_opt.decoder_tuning = "throughput-low-latency";
  if (const auto backend =
          describe_backend_if_available(simaai::neat::nodes::groups::RtspDecodedInput(tuning_opt),
                                        "H264 decoder_tuning backend")) {
    require_contains(*backend, "dpb-mode=no-reordering",
                     "H264 decoded backend should map throughput-low-latency to no-reordering");
    require_not_contains(*backend, "decoder-tuning", "decoder_tuning must not be sent");
  }

  auto sched_opt = opt;
  sched_opt.decoder_sched = "realtime";
  if (const auto backend = describe_backend_if_available(
          simaai::neat::nodes::groups::RtspDecodedInput(sched_opt), "H264 decoder_sched backend")) {
    require_contains(*backend, "dec-sched=realtime",
                     "H264 decoded backend should forward decoder_sched");
  }

  const auto spec = simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(opt);
  require(spec.media_type == "video/x-raw", "H264 decoded group media type mismatch");
  require(spec.format == "NV12", "H264 decoded group format mismatch");
  require(spec.width == 640 && spec.height == 480, "H264 decoded group shape mismatch");
  require(spec.fps_num == 30 && spec.memory == "SimaAI",
          "H264 decoded group should advertise decoder-native SimaAI output");
}

void check_decoded_h265_group() {
  simaai::neat::nodes::groups::RtspDecodedInputOptions opt;
  opt.url = "rtsp://example.local/h265";
  opt.codec = simaai::neat::nodes::groups::RtspCodec::HEVC;
  opt.payload_type = 99;
  opt.dec_width = 1280;
  opt.dec_height = 720;
  opt.source_fps = 30;
  opt.decoder_name = "rtsp_h265_decoder";

  const Graph group = simaai::neat::nodes::groups::RtspDecodedInput(opt);
  require_contains(group.describe(), "SimaDecode", "H265 decoded graph should contain SimaDecode");
  if (const auto backend = describe_backend_if_available(group, "H265 decoded backend")) {
    require_contains(*backend, "payload=99", "H265 decoded backend should use payload_type");
    require_contains(*backend, "rtph265depay", "H265 decoded backend should contain H265 depay");
    require_contains(*backend, "h265parse", "H265 decoded backend should contain H265 parse");
    require_contains(*backend, "dec-type=h265", "H265 decoded backend should use SimaDecode(H265)");
    require_contains(*backend, "dec-width=1280", "H265 decoded backend should forward dec_width");
    require_contains(*backend, "dec-height=720", "H265 decoded backend should forward dec_height");
    require_contains(*backend, "framerate=(fraction)30/1",
                     "H265 decoded source_fps should configure source caps");
    require_contains(*backend, "dec-fps=30", "H265 decoded backend should forward source_fps");
    require_not_contains(*backend, "rtph264depay",
                         "H265 decoded backend should not contain H264 depay");
    require_not_contains(*backend, "rtpjpegdepay",
                         "H265 decoded backend should not contain RTP JPEG");
  }

  const auto spec = simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(opt);
  require(spec.media_type == "video/x-raw", "H265 decoded group media type mismatch");
  require(spec.format == "NV12", "H265 decoded group format mismatch");
  require(spec.width == 1280 && spec.height == 720, "H265 decoded group shape mismatch");
  require(spec.fps_num == 30 && spec.memory == "SimaAI",
          "H265 decoded group should advertise decoder-native SimaAI output");

  auto decoder_only = opt;
  decoder_only.source_fps = -1;
  decoder_only.dec_fps = 25;
  const Graph decoder_only_group = simaai::neat::nodes::groups::RtspDecodedInput(decoder_only);
  if (const auto backend =
          describe_backend_if_available(decoder_only_group, "H265 decoder-only FPS backend")) {
    require_contains(*backend, "dec-fps=25", "H265 dec_fps should configure decoder FPS");
    require_not_contains(*backend, "framerate=(fraction)25/1",
                         "H265 dec_fps should not configure source caps");
  }

  auto conflicting = opt;
  conflicting.dec_fps = 25;
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspDecodedInput(conflicting); },
                     simaai::neat::error_codes::kCaps,
                     "RtspDecodedInput: source_fps conflicts with dec_fps");
}

void check_decoded_mjpeg_group() {
  simaai::neat::nodes::groups::RtspDecodedInputOptions opt;
  opt.url = "rtsp://example.local/mjpeg";
  opt.codec = simaai::neat::nodes::groups::RtspCodec::MJPEG;
  opt.mjpeg_payload_type = 26;
  opt.decoder_name = "rtsp_mjpeg_decoder";
  opt.dec_width = 800;
  opt.dec_height = 600;
  opt.dec_fps = 25;

  const Graph group = simaai::neat::nodes::groups::RtspDecodedInput(opt);
  require_contains(group.describe(), "SimaDecode", "MJPEG decoded graph should contain SimaDecode");
  require_contains(group.describe(), "EncodedCapsFixup",
                   "MJPEG decoded graph with dec_fps should fix encoded caps");
  require(count_substrings(group.describe(), "EncodedCapsFixup") == 1,
          "MJPEG decoded graph should use one encoded caps fixup");
  if (const auto backend = describe_backend_if_available(group, "MJPEG decoded backend")) {
    require_contains(*backend, "rtpjpegdepay",
                     "MJPEG decoded backend should contain RTP JPEG depay");
    require_contains(*backend, "jpegparse", "MJPEG decoded backend should contain jpegparse");
    require_contains(*backend, "neatdecoder", "MJPEG decoded backend should contain neatdecoder");
    require_contains(*backend, "dec-type=mjpeg",
                     "MJPEG decoded backend should use SimaDecode(MJPEG)");
    require_contains(*backend, "dec-width=800", "MJPEG decoded backend should forward dec_width");
    require_contains(*backend, "dec-height=600", "MJPEG decoded backend should forward dec_height");
    require_contains(*backend, "dec-fps=25", "MJPEG decoded backend should forward dec_fps");
    require_contains(*backend, "encoded_capsfix",
                     "MJPEG decoded backend should include encoded caps fixup");
    require_not_contains(*backend, "rtph264depay",
                         "MJPEG decoded backend should not contain RTP H264 depay");
  }

  const auto spec = simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(opt);
  require(spec.media_type == "video/x-raw", "MJPEG decoded group media type mismatch");
  require(spec.format == "NV12", "MJPEG decoded group format mismatch");
  require(spec.width == 800 && spec.height == 600, "MJPEG decoded group shape mismatch");
  require(spec.fps_num == 25 && spec.memory == "SimaAI",
          "MJPEG decoded group should advertise decoder-native SimaAI output");

  opt.dec_fps = -1;
  const Graph auto_fps_group = simaai::neat::nodes::groups::RtspDecodedInput(opt);
  require_contains(auto_fps_group.describe(), "EncodedCapsFixup",
                   "MJPEG decoded graph with auto caps should fix encoded caps");
  if (const auto backend =
          describe_backend_if_available(auto_fps_group, "MJPEG auto-fps decoded backend")) {
    require_contains(*backend, "encoded_capsfix",
                     "MJPEG auto-fps backend should include encoded caps fixup");
    require_not_contains(*backend,
                         "dec-fps=", "MJPEG auto-fps backend should not invent a decoder FPS");
  }

  opt.auto_caps_from_stream = false;
  const Graph no_fps_group = simaai::neat::nodes::groups::RtspDecodedInput(opt);
  require_not_contains(
      no_fps_group.describe(), "EncodedCapsFixup",
      "MJPEG decoded graph without auto caps or dec_fps should not insert caps fixup");
}

void check_decoded_source_fps_and_videorate() {
  simaai::neat::nodes::groups::RtspDecodedInputOptions h264;
  h264.url = "rtsp://example.local/h264";
  h264.h264_width = 1920;
  h264.h264_height = 1080;
  h264.source_fps = 120;
  const Graph h264_group = simaai::neat::nodes::groups::RtspDecodedInput(h264);
  if (const auto backend =
          describe_backend_if_available(h264_group, "H264 decoded source_fps backend")) {
    require_contains(*backend, "framerate=(fraction)120/1",
                     "H264 decoded source_fps should configure source caps");
    require_contains(*backend, "dec-fps=120",
                     "H264 decoded source_fps should configure decoder FPS");
  }

  auto h264_fallback = h264;
  h264_fallback.source_fps = -1;
  h264_fallback.h264_fps = -1;
  h264_fallback.fallback_h264_fps = 30;
  const Graph h264_fallback_group = simaai::neat::nodes::groups::RtspDecodedInput(h264_fallback);
  require_contains(h264_fallback_group.describe(), "H264CapsFixup",
                   "H264 fallback FPS should keep auto caps fixup active");
  if (const auto backend =
          describe_backend_if_available(h264_fallback_group, "H264 fallback FPS backend")) {
    require_contains(*backend, "h264_capsfix",
                     "H264 fallback FPS should be handled by H264CapsFixup");
    require_contains(*backend, "dec-fps=30",
                     "H264 fallback FPS should still configure decoder FPS");
    require_not_contains(*backend, "framerate=(fraction)30/1",
                         "H264 fallback FPS must not be promoted to hard source caps");
  }

  simaai::neat::nodes::groups::RtspDecodedInputOptions mjpeg;
  mjpeg.url = "rtsp://example.local/mjpeg";
  mjpeg.codec = simaai::neat::nodes::groups::RtspCodec::MJPEG;
  mjpeg.dec_width = 1920;
  mjpeg.dec_height = 1080;
  mjpeg.source_fps = 120;
  const Graph mjpeg_group = simaai::neat::nodes::groups::RtspDecodedInput(mjpeg);
  if (const auto backend =
          describe_backend_if_available(mjpeg_group, "MJPEG decoded source_fps backend")) {
    require_contains(*backend, "encoded_capsfix",
                     "MJPEG decoded source_fps should configure encoded caps repair");
    require_contains(*backend, "dec-fps=120",
                     "MJPEG decoded source_fps should configure decoder FPS");
  }

  mjpeg.use_videorate = true;
  mjpeg.video_rate_fps = 30;
  mjpeg.output_caps.fps = 120;
  const Graph video_rate_group = simaai::neat::nodes::groups::RtspDecodedInput(mjpeg);
  require_contains(video_rate_group.describe(), "VideoRate",
                   "use_videorate should insert VideoRate");
  if (const auto backend =
          describe_backend_if_available(video_rate_group, "MJPEG videorate backend")) {
    require_contains(*backend, "videorate", "videorate backend should be present");
    require_contains(*backend, "drop-only=true", "RTSP videorate must inherit drop-only default");
    require_contains(*backend, "framerate=30/1",
                     "video_rate_fps should configure downstream framerate caps");
    require_contains(*backend, "dec-fps=120",
                     "video_rate_fps should not change decoder source FPS");
  }

  auto default_rate = mjpeg;
  default_rate.video_rate_fps = -1;
  default_rate.output_caps.fps = -1;
  const Graph default_rate_group = simaai::neat::nodes::groups::RtspDecodedInput(default_rate);
  if (const auto backend =
          describe_backend_if_available(default_rate_group, "MJPEG default videorate backend")) {
    require_contains(*backend, "framerate=120/1",
                     "videorate should use source_fps when video_rate_fps is unset");
  }

  auto bad_decoder = mjpeg;
  bad_decoder.dec_fps = 60;
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspDecodedInput(bad_decoder); },
                     simaai::neat::error_codes::kCaps,
                     "RtspDecodedInput: source_fps conflicts with dec_fps");

  auto bad_tail = mjpeg;
  bad_tail.use_videorate = false;
  bad_tail.video_rate_fps = -1;
  bad_tail.output_caps.fps = 30;
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspDecodedInput(bad_tail); },
                     simaai::neat::error_codes::kCaps,
                     "RtspDecodedInput: output_caps.fps conflicts with source_fps");

  auto bad_videorate = mjpeg;
  bad_videorate.use_videorate = false;
  bad_videorate.video_rate_fps = 30;
  bad_videorate.output_caps.fps = -1;
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspDecodedInput(bad_videorate); },
                     simaai::neat::error_codes::kCaps,
                     "RtspDecodedInput: video_rate_fps requires use_videorate=true");

  auto missing_rate = h264;
  missing_rate.source_fps = missing_rate.h264_fps = missing_rate.dec_fps = -1;
  missing_rate.fallback_h264_fps = -1;
  missing_rate.use_videorate = true;
  require_neat_error([&] { (void)simaai::neat::nodes::groups::RtspDecodedInput(missing_rate); },
                     simaai::neat::error_codes::kCaps,
                     "RtspDecodedInput: use_videorate requires video_rate_fps or source_fps");

  auto conflicting_rate = h264;
  conflicting_rate.use_videorate = true;
  conflicting_rate.video_rate_fps = 30;
  conflicting_rate.output_caps.enable = true;
  conflicting_rate.output_caps.fps = 25;
  require_neat_error([&] { (void)simaai::neat::nodes::groups::RtspDecodedInput(conflicting_rate); },
                     simaai::neat::error_codes::kCaps,
                     "RtspDecodedInput: output_caps.fps conflicts with video_rate_fps");
}

void check_decoded_mjpeg_output_caps_decoder_fallback() {
  simaai::neat::nodes::groups::RtspDecodedInputOptions opt;
  opt.url = "rtsp://example.local/mjpeg";
  opt.codec = simaai::neat::nodes::groups::RtspCodec::MJPEG;
  opt.output_caps.width = 1280;
  opt.output_caps.height = 720;
  opt.output_caps.fps = 30;

  const Graph fallback_group = simaai::neat::nodes::groups::RtspDecodedInput(opt);
  require_not_contains(fallback_group.describe(), "CapsRaw",
                       "disabled output_caps fallback should not insert tail caps");
  if (const auto backend =
          describe_backend_if_available(fallback_group, "MJPEG output-caps fallback backend")) {
    require_contains(*backend, "dec-type=mjpeg",
                     "MJPEG output-caps fallback should still use SimaDecode(MJPEG)");
    require_contains(*backend, "dec-width=1280",
                     "MJPEG output-caps fallback should configure decoder width");
    require_contains(*backend, "dec-height=720",
                     "MJPEG output-caps fallback should configure decoder height");
    require_contains(*backend, "dec-fps=30",
                     "MJPEG output-caps fallback should configure decoder fps");
    require_contains(*backend, "encoded_capsfix",
                     "MJPEG output-caps fps fallback should fix encoded caps");
    require_not_contains(*backend, "memory:SystemMemory",
                         "disabled output_caps fallback should not force system memory");
  }

  auto explicit_opt = opt;
  explicit_opt.dec_width = 800;
  explicit_opt.dec_height = 600;
  explicit_opt.dec_fps = 25;
  const Graph explicit_group = simaai::neat::nodes::groups::RtspDecodedInput(explicit_opt);
  if (const auto backend =
          describe_backend_if_available(explicit_group, "MJPEG explicit decoder backend")) {
    require_contains(*backend, "dec-width=800", "explicit MJPEG dec_width should win");
    require_contains(*backend, "dec-height=600", "explicit MJPEG dec_height should win");
    require_contains(*backend, "dec-fps=25", "explicit MJPEG dec_fps should win");
    require_not_contains(*backend, "dec-width=1280",
                         "output caps should not override explicit dec_width");
    require_not_contains(*backend, "dec-height=720",
                         "output caps should not override explicit dec_height");
    require_not_contains(*backend, "dec-fps=30",
                         "output caps should not override explicit dec_fps");
  }

  auto scaled_opt = opt;
  scaled_opt.use_videoscale = true;
  const Graph scaled_group = simaai::neat::nodes::groups::RtspDecodedInput(scaled_opt);
  if (const auto backend =
          describe_backend_if_available(scaled_group, "MJPEG scaled output backend")) {
    require_contains(*backend, "dec-fps=30",
                     "MJPEG output-caps fps should still configure decoder fps");
    require_not_contains(*backend, "dec-width=1280",
                         "scaled output width should not become decoder width");
    require_not_contains(*backend, "dec-height=720",
                         "scaled output height should not become decoder height");
  }
}

void emit_sdp(GstElement* rtspsrc, const char* text) {
  GstSDPMessage* sdp = nullptr;
  require(gst_sdp_message_new_from_text(text, &sdp) == GST_SDP_OK, "could not parse test SDP");
  g_signal_emit_by_name(rtspsrc, "on-sdp", sdp);
  gst_sdp_message_free(sdp);
}

// The SDP rate reaches the fixup through the source's on-sdp handler, and the handler stays
// valid when the fixup element is released while the source is kept.
void check_sdp_handler_outlives_fixup() {
  using namespace simaai::neat;
  gst_init_once();
  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch(
      "rtspsrc name=n0_rtspsrc location=rtsp://127.0.0.1:1/unused appsrc name=src format=time "
      "caps=image/jpeg,width=64,height=64 ! identity name=n1_encoded_capsfix ! appsink "
      "name=sink sync=false",
      &error);
  if (error)
    g_error_free(error);
  require(pipeline != nullptr, "could not create the SDP handler pipeline");
  GstElement* rtspsrc = gst_bin_get_by_name(GST_BIN(pipeline), "n0_rtspsrc");
  GstElement* fixup = gst_bin_get_by_name(GST_BIN(pipeline), "n1_encoded_capsfix");
  gst_element_set_locked_state(rtspsrc, TRUE);
  EncodedCapsFixupOptions fix{"image/jpeg", -1};
  fix.use_rtsp_sdp_fps = true;
  session_build_attach_encoded_caps_fixups(
      pipeline, {nodes::RTSPInput("rtsp://127.0.0.1:1/unused"), nodes::EncodedCapsFixup(fix)}, {});
  emit_sdp(rtspsrc, "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=s\r\nt=0 0\r\n"
                    "m=video 0 RTP/AVP 26\r\na=rtpmap:26 JPEG/90000\r\na=framerate:15\r\n");

  require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start the SDP handler pipeline");
  GstElement* source = gst_bin_get_by_name(GST_BIN(pipeline), "src");
  GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 16, nullptr);
  GstFlowReturn ret = GST_FLOW_ERROR;
  g_signal_emit_by_name(source, "push-buffer", buffer, &ret);
  gst_buffer_unref(buffer);
  gst_object_unref(source);
  GstState state = GST_STATE_NULL;
  require(ret == GST_FLOW_OK && gst_element_get_state(pipeline, &state, nullptr, 30 * GST_SECOND) ==
                                    GST_STATE_CHANGE_SUCCESS,
          "the SDP handler pipeline did not preroll");
  GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
  GstPad* sink_pad = gst_element_get_static_pad(sink, "sink");
  GstCaps* caps = gst_pad_get_current_caps(sink_pad);
  gchar* text = caps ? gst_caps_to_string(caps) : nullptr;
  const std::string negotiated = text ? text : "";
  g_free(text);
  if (caps)
    gst_caps_unref(caps);
  gst_object_unref(sink_pad);
  gst_object_unref(sink);
  require_contains(negotiated, "framerate=(fraction)15/1",
                   "the SDP rate should reach the stream through the fixup");

  // Release the fixup with its probes; the kept source must not reach freed state.
  gst_element_set_state(pipeline, GST_STATE_NULL);
  require(gst_bin_remove(GST_BIN(pipeline), fixup), "could not remove the fixup");
  bool finalized = false;
  g_object_weak_ref(
      G_OBJECT(fixup), +[](gpointer done, GObject*) { *static_cast<bool*>(done) = true; },
      &finalized);
  gst_object_unref(fixup);
  require(finalized, "the removed fixup should be finalized with its probes");
  emit_sdp(rtspsrc, "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=s\r\nt=0 0\r\n"
                    "m=video 0 RTP/AVP 26\r\na=rtpmap:26 JPEG/90000\r\na=framerate:20\r\n");
  gst_object_unref(rtspsrc);
  gst_object_unref(pipeline);
}

// Pushes 0/1 H.264 buffers 40 ms apart through `upstream` ! the H264CapsFixup identity (fallback
// 30) and returns the caps of the last buffer that reaches the sink.
std::string h264_fixup_last_caps(const std::string& upstream,
                                 const std::vector<std::shared_ptr<simaai::neat::Node>>& nodes,
                                 const char* sdp = nullptr,
                                 const std::string& fixup = "n1_h264_capsfix") {
  using namespace simaai::neat;
  gst_init_once();
  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch(
      ("appsrc name=src format=time caps=video/x-h264,stream-format=byte-stream,alignment=au,"
       "width=64,height=64,framerate=0/1 ! " +
       upstream + "identity name=" + fixup + " ! appsink name=sink sync=false" +
       (sdp ? " rtspsrc name=n0_rtspsrc location=rtsp://127.0.0.1:1/unused" : ""))
          .c_str(),
      &error);
  if (error)
    g_error_free(error);
  require(pipeline != nullptr, "could not create the derived-rate pipeline");
  GstElement* rtspsrc = sdp ? gst_bin_get_by_name(GST_BIN(pipeline), "n0_rtspsrc") : nullptr;
  if (rtspsrc)
    gst_element_set_locked_state(rtspsrc, TRUE);
  session_build_attach_h264_caps_fixups(pipeline, nodes, {});
  if (rtspsrc) {
    emit_sdp(rtspsrc, sdp);
    gst_object_unref(rtspsrc);
  }
  require(gst_element_set_state(pipeline, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start the derived-rate pipeline");
  GstElement* source = gst_bin_get_by_name(GST_BIN(pipeline), "src");
  GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline), "sink");
  std::string last_caps;
  for (int i = 0; i < 6; ++i) {
    GstBuffer* buffer = gst_buffer_new_allocate(nullptr, 16, nullptr);
    GST_BUFFER_PTS(buffer) = static_cast<GstClockTime>(i) * 40 * GST_MSECOND;
    GstFlowReturn ret = GST_FLOW_ERROR;
    g_signal_emit_by_name(source, "push-buffer", buffer, &ret);
    gst_buffer_unref(buffer);
    require(ret == GST_FLOW_OK, "could not push H.264 buffer " + std::to_string(i));
    GstSample* sample = nullptr;
    g_signal_emit_by_name(sink, "try-pull-sample", static_cast<guint64>(30 * GST_SECOND), &sample);
    require(sample != nullptr, "missing H.264 buffer " + std::to_string(i));
    gchar* text = gst_caps_to_string(gst_sample_get_caps(sample));
    last_caps = text ? text : "";
    g_free(text);
    gst_sample_unref(sample);
  }
  gst_object_unref(source);
  gst_object_unref(sink);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  return last_caps;
}

// Without H264Depacketize in front, a rate derived from buffer timestamps (40 ms -> 25/1)
// replaces the fallback the fixup guessed.
void check_h264_derived_rate_replaces_fallback() {
  using namespace simaai::neat;
  require_contains(h264_fixup_last_caps("", {nodes::Queue(), nodes::H264CapsFixup(30, 64, 64)}),
                   "framerate=(fraction)25/1",
                   "the rate derived from buffer timestamps should replace the fallback");
}

// As RtspEncodedInput builds it, H264Depacketize's capsfilter fills the fallback before the
// fixup sees the caps, so the fallback is kept and no derived rate replaces it.
void check_h264_depacketized_fallback_is_kept() {
  using namespace simaai::neat;
  require_contains(
      h264_fixup_last_caps("capsfilter name=n0_h264_caps ! ",
                           {nodes::H264Depacketize(), nodes::H264CapsFixup(30, 64, 64)}),
      "framerate=(fraction)30/1", "after H264Depacketize the fallback should reach downstream");
}

// The SDP rate of the H.264 media wins over a derived rate; a rate of another media in the same
// SDP is not taken for it, so the rate derived from 40 ms buffers (25/1) replaces the fallback.
void check_h264_sdp_rate_matches_encoding() {
  using namespace simaai::neat;
  const std::string head = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=s\r\nt=0 0\r\n"
                           "m=video 0 RTP/AVP 26\r\na=rtpmap:26 JPEG/90000\r\na=framerate:15\r\n"
                           "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n";
  const auto nodes = std::vector<std::shared_ptr<Node>>{
      nodes::RTSPInput("rtsp://127.0.0.1:1/unused"), nodes::H264CapsFixup(30, 64, 64)};
  const std::string matching = head + "a=framerate:20\r\n";
  require_contains(h264_fixup_last_caps("", nodes, matching.c_str()), "framerate=(fraction)20/1",
                   "the H.264 media's SDP rate should win over the derived rate");
  require_contains(h264_fixup_last_caps("", nodes, head.c_str()), "framerate=(fraction)25/1",
                   "another media's SDP rate must not be taken for H.264");
}

// Behind H264Depacketize the SDP rate is the selected payload's: payload 97 at 15 fps listed
// before payload 96 at 25 fps gives the default route (96) 25/1.
void check_h264_sdp_rate_matches_payload() {
  using namespace simaai::neat;
  const char* sdp = "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=s\r\nt=0 0\r\n"
                    "m=video 0 RTP/AVP 97\r\na=rtpmap:97 H264/90000\r\na=framerate:15\r\n"
                    "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=framerate:25\r\n";
  require_contains(
      h264_fixup_last_caps("capsfilter name=n1_h264_caps ! ",
                           {nodes::RTSPInput("rtsp://127.0.0.1:1/unused"), nodes::H264Depacketize(),
                            nodes::H264CapsFixup(30, 64, 64)},
                           sdp, "n2_h264_capsfix"),
      "framerate=(fraction)25/1", "the selected payload's SDP rate should be used");
}

void check_mjpeg_sdp_fps_matches_selected_payload() {
  constexpr const char* kMixedSdp = "v=0\r\n"
                                    "o=- 0 0 IN IP4 127.0.0.1\r\n"
                                    "s=Mixed codec stream\r\n"
                                    "t=0 0\r\n"
                                    "m=video 0 RTP/AVP 96\r\n"
                                    "a=rtpmap:96 H264/90000\r\n"
                                    "a=framerate:30\r\n"
                                    "m=video 0 RTP/AVP 26\r\n"
                                    "a=rtpmap:26 JPEG/90000\r\n"
                                    "a=framerate:15\r\n";

  const int mjpeg_fps =
      simaai::neat::session_test::parse_sdp_fps_for_rtp_payload_for_test(kMixedSdp, 26, "JPEG");
  require(mjpeg_fps == 15, "MJPEG SDP FPS should come from selected RTP/JPEG payload");

  const int h264_payload_as_jpeg_fps =
      simaai::neat::session_test::parse_sdp_fps_for_rtp_payload_for_test(kMixedSdp, 96, "JPEG");
  require(h264_payload_as_jpeg_fps == 0,
          "MJPEG SDP FPS should not use H264 RTP media with the same payload filter");

  const int unfiltered_mjpeg_fps =
      simaai::neat::session_test::parse_sdp_fps_for_rtp_payload_for_test(kMixedSdp, -1, "JPEG");
  require(unfiltered_mjpeg_fps == 15,
          "MJPEG SDP FPS should match JPEG media when payload filtering is disabled");

  constexpr const char* kStaticJpegSdp = "v=0\r\n"
                                         "o=- 0 0 IN IP4 127.0.0.1\r\n"
                                         "s=Static JPEG payload stream\r\n"
                                         "t=0 0\r\n"
                                         "m=video 0 RTP/AVP 96\r\n"
                                         "a=rtpmap:96 H264/90000\r\n"
                                         "a=framerate:30\r\n"
                                         "m=video 0 RTP/AVP 26\r\n"
                                         "a=framerate:15\r\n";

  const int static_jpeg_fps = simaai::neat::session_test::parse_sdp_fps_for_rtp_payload_for_test(
      kStaticJpegSdp, -1, "JPEG");
  require(static_jpeg_fps == 15,
          "MJPEG SDP FPS should recognize static RTP JPEG payload without rtpmap");

  constexpr const char* kSessionFpsSdp = "v=0\r\n"
                                         "o=- 0 0 IN IP4 127.0.0.1\r\n"
                                         "s=Session FPS stream\r\n"
                                         "t=0 0\r\n"
                                         "a=framerate:24\r\n"
                                         "m=video 0 RTP/AVP 26\r\n"
                                         "a=rtpmap:26 JPEG/90000\r\n";

  const int session_fps = simaai::neat::session_test::parse_sdp_fps_for_rtp_payload_for_test(
      kSessionFpsSdp, 26, "JPEG");
  require(session_fps == 24, "MJPEG SDP FPS should fall back to session-level framerate");
}

// Payload resolution is the one part of the codec-neutral RTSP input surface
// that live streams cannot exercise: every stream Neat is validated against
// advertises payload 96, so the `0` (filtering disabled) and explicit-override
// branches have no runtime witness. Cover the whole codec x payload_type x
// legacy-field space here instead.
void check_payload_type_resolution_matrix() {
  using simaai::neat::nodes::groups::default_payload_type;
  using simaai::neat::nodes::groups::resolve_payload_type;
  using simaai::neat::nodes::groups::RtspCodec;
  using simaai::neat::nodes::groups::RtspEncodedInputOptions;

  require(default_payload_type(RtspCodec::H264) == 96, "H264 default payload type mismatch");
  require(default_payload_type(RtspCodec::H265) == 96, "H265 default payload type mismatch");
  require(default_payload_type(RtspCodec::MJPEG) == 26, "MJPEG default payload type mismatch");

  // Moved off every codec default, so a case that returns it proves the legacy
  // field was the source rather than a coincidence.
  constexpr int kLegacy = 97;

  struct Case {
    RtspCodec codec;
    int payload_type;  ///< Value written to the codec-neutral field.
    bool legacy_set;   ///< If true, both deprecated per-codec fields carry kLegacy.
    int expected;      ///< Payload the depacketizer must be configured with.
    const char* label; ///< Failure text identifying the row.
  };

  const Case cases[] = {
      // -1 defers: the legacy field wins when set, otherwise the codec default.
      {RtspCodec::H264, -1, false, 96, "H264 unset payload should use the codec default"},
      {RtspCodec::H264, -1, true, kLegacy, "H264 unset payload should honor h264_payload_type"},
      {RtspCodec::MJPEG, -1, false, 26, "MJPEG unset payload should use the codec default"},
      {RtspCodec::MJPEG, -1, true, kLegacy, "MJPEG unset payload should honor mjpeg_payload_type"},
      {RtspCodec::H265, -1, false, 96, "H265 unset payload should use the codec default"},
      {RtspCodec::H265, -1, true, 96,
       "H265 has no legacy field and must ignore the H264/MJPEG ones"},

      // 0 disables payload filtering and must survive every legacy field state.
      {RtspCodec::H264, 0, false, 0, "H264 payload 0 should disable filtering"},
      {RtspCodec::H264, 0, true, 0, "H264 payload 0 should outrank h264_payload_type"},
      {RtspCodec::MJPEG, 0, false, 0, "MJPEG payload 0 should disable filtering"},
      {RtspCodec::MJPEG, 0, true, 0, "MJPEG payload 0 should outrank mjpeg_payload_type"},
      {RtspCodec::H265, 0, false, 0, "H265 payload 0 should disable filtering"},
      {RtspCodec::H265, 0, true, 0, "H265 payload 0 should ignore the legacy fields"},

      // An explicit payload wins outright, for every codec.
      {RtspCodec::H264, 98, false, 98, "H264 explicit payload should win"},
      {RtspCodec::H264, 98, true, 98, "H264 explicit payload should outrank h264_payload_type"},
      {RtspCodec::MJPEG, 98, false, 98, "MJPEG explicit payload should win"},
      {RtspCodec::MJPEG, 98, true, 98, "MJPEG explicit payload should outrank mjpeg_payload_type"},
      {RtspCodec::H265, 98, false, 98, "H265 explicit payload should win"},
      {RtspCodec::H265, 98, true, 98, "H265 explicit payload should ignore the legacy fields"},
  };

  for (const Case& c : cases) {
    RtspEncodedInputOptions opt;
    opt.url = "rtsp://example.local/payload-matrix";
    opt.codec = c.codec;
    opt.payload_type = c.payload_type;
    if (c.legacy_set) {
      opt.h264_payload_type = kLegacy;
      opt.mjpeg_payload_type = kLegacy;
    }
    const int resolved = resolve_payload_type(opt);
    require(resolved == c.expected, std::string(c.label) + " (got " + std::to_string(resolved) +
                                        ", expected " + std::to_string(c.expected) + ")");
  }

  // The resolved value is what reaches the pipeline: a positive payload becomes
  // a caps filter and 0 removes the constraint entirely.
  for (const RtspCodec codec : {RtspCodec::H264, RtspCodec::MJPEG, RtspCodec::H265}) {
    RtspEncodedInputOptions filtered;
    filtered.url = "rtsp://example.local/payload-filter";
    filtered.codec = codec;
    filtered.payload_type = 98;
    filtered.auto_caps_from_stream = false;
    filtered.fallback_h264_fps = 30;
    filtered.fallback_h264_width = 1280;
    filtered.fallback_h264_height = 720;
    const Graph filtered_group = simaai::neat::nodes::groups::RtspEncodedInput(filtered);
    if (const auto backend = describe_backend_if_available(filtered_group, "payload filter")) {
      require_contains(*backend, "payload=98", "explicit payload should reach the RTP caps");
    }

    auto unfiltered = filtered;
    unfiltered.payload_type = 0;
    const Graph unfiltered_group = simaai::neat::nodes::groups::RtspEncodedInput(unfiltered);
    if (const auto backend =
            describe_backend_if_available(unfiltered_group, "payload unfiltered")) {
      require_not_contains(*backend, "payload=", "payload 0 should remove the RTP caps filter");
    }
  }
}

void check_invalid_codec_errors() {
  auto encoded = make_h264_encoded_options();
  encoded.codec = static_cast<simaai::neat::nodes::groups::RtspCodec>(999);
  const std::string invalid = simaai::neat::error_codes::kOptionOutOfRange;
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspEncodedInput(encoded); },
                     invalid, "RtspEncodedInput: unsupported codec");
  require_neat_error(
      [&]() { (void)simaai::neat::nodes::groups::RtspEncodedInputOutputSpec(encoded); }, invalid,
      "RtspEncodedInputOutputSpec: unsupported codec");

  simaai::neat::nodes::groups::RtspDecodedInputOptions decoded;
  decoded.url = "rtsp://example.local/invalid";
  decoded.codec = static_cast<simaai::neat::nodes::groups::RtspCodec>(999);
  require_neat_error([&]() { (void)simaai::neat::nodes::groups::RtspDecodedInput(decoded); },
                     invalid, "unsupported codec");
  require_neat_error(
      [&]() { (void)simaai::neat::nodes::groups::RtspDecodedInputOutputSpec(decoded); }, invalid,
      "unsupported codec");
}

} // namespace

int main() {
  try {
    check_rtp_jpeg_depacketize_node();
    check_drop_on_latency_default();
    check_h264_encoded_group();
    check_h264_auto_caps_fixup();
    check_h264_explicit_fallback_caps_without_probe();
    check_h265_encoded_group();
    check_mjpeg_encoded_group();
    check_source_fps_forwarding();
    check_no_queue_mode();
    check_decoded_output_spec_validates_decoder_options();
    check_decoded_h264_group();
    check_decoded_h265_group();
    check_decoded_mjpeg_group();
    check_decoded_source_fps_and_videorate();
    check_decoded_mjpeg_output_caps_decoder_fallback();
    check_mjpeg_sdp_fps_matches_selected_payload();
    check_sdp_handler_outlives_fixup();
    check_h264_derived_rate_replaces_fallback();
    check_h264_depacketized_fallback_is_kept();
    check_h264_sdp_rate_matches_encoding();
    check_h264_sdp_rate_matches_payload();
    check_payload_type_resolution_matrix();
    check_invalid_codec_errors();
    std::cout << "[OK] unit_rtsp_encoded_input_group_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
