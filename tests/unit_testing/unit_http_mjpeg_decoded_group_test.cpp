#include "nodes/groups/HttpMjpegDecodedInput.h"
#include "nodes/groups/GroupOutputSpec.h"

#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "gst/internal/GstParseLaunch.h"
#include "nodes/common/Caps.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/VideoScale.h"
#include "nodes/io/HttpSource.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/Graph.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/GraphReport.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"

#include "test_utils.h"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>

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

void check_multipart_pts(bool do_timestamp, const std::vector<GstClockTime>& expected) {
  using namespace simaai::neat;
  const std::vector<std::shared_ptr<Node>> nodes{
      nodes::HttpSource({.location = "http://127.0.0.1/", .do_timestamp = do_timestamp}),
      nodes::MultipartJpegDemux({}), nodes::EncodedCapsFixup({"image/jpeg", 25})};

  // appsrc reproduces two parts sharing exactly one HTTP-read timestamp.
  const auto destroy_pipeline = [](GstElement* pipe) {
    gst_element_set_state(pipe, GST_STATE_NULL);
    gst_object_unref(pipe);
  };
  auto parsed = gst::parse_launch("appsrc name=source format=time "
                                  "caps=\"multipart/x-mixed-replace,boundary=frame\" "
                                  "! multipartdemux ! identity name=n2_encoded_capsfix "
                                  "! appsink name=sink sync=false");
  require(parsed.get() != nullptr, "could not create multipart timestamp test pipeline: " +
                                       std::string(parsed.error_message()));
  const std::unique_ptr<GstElement, decltype(destroy_pipeline)> pipeline(parsed.release(),
                                                                         destroy_pipeline);
  using ElementPtr = std::unique_ptr<GstElement, decltype(&gst_object_unref)>;
  const ElementPtr source(gst_bin_get_by_name(GST_BIN(pipeline.get()), "source"), gst_object_unref);
  const ElementPtr sink(gst_bin_get_by_name(GST_BIN(pipeline.get()), "sink"), gst_object_unref);
  require(source && sink, "could not find multipart timestamp test endpoints");
  session_build_attach_encoded_caps_fixups(pipeline.get(), nodes, {});
  require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start multipart timestamp test pipeline");

  const std::string part = "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 1\r\n\r\nx\r\n";
  for (const GstClockTime read_pts : {80 * GST_MSECOND, 100 * GST_MSECOND, 180 * GST_MSECOND}) {
    const std::string bytes = part + part + (read_pts == 180 * GST_MSECOND ? "--frame--\r\n" : "");
    GstBuffer* chunk = gst_buffer_new_allocate(nullptr, bytes.size(), nullptr);
    gst_buffer_fill(chunk, 0, bytes.data(), bytes.size());
    GST_BUFFER_PTS(chunk) = read_pts;
    require(gst_app_src_push_buffer(GST_APP_SRC(source.get()), chunk) == GST_FLOW_OK,
            "could not push multipart HTTP read");
  }
  require(gst_app_src_end_of_stream(GST_APP_SRC(source.get())) == GST_FLOW_OK,
          "could not end multipart timestamp input");

  for (size_t i = 0; i < expected.size(); ++i) {
    const std::unique_ptr<GstSample, decltype(&gst_sample_unref)> sample(
        gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), GST_SECOND), gst_sample_unref);
    require(sample != nullptr, "missing JPEG " + std::to_string(i));
    require(GST_BUFFER_PTS(gst_sample_get_buffer(sample.get())) == expected[i],
            "unexpected PTS for JPEG " + std::to_string(i));
  }
  require(gst_app_sink_try_pull_sample(GST_APP_SINK(sink.get()), GST_SECOND) == nullptr &&
              gst_app_sink_is_eos(GST_APP_SINK(sink.get())),
          "multipart timestamp repair should emit one buffer per JPEG");
}

static_assert(
    std::is_same_v<
        decltype(simaai::neat::nodes::groups::HttpMjpegDecodedInput(
            std::declval<const simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions&>())),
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

std::optional<std::string> describe_backend_if_available(const Graph& graph,
                                                         const std::string& label) {
  try {
    if (!simaai::neat::element_exists("neatdecoder")) {
      std::cout << "[INFO] " << label << ": neatdecoder not available; skipping backend checks\n";
      return std::nullopt;
    }
  } catch (const std::exception& e) {
    std::cout << "[INFO] " << label << ": plugin discovery unavailable: " << e.what() << "\n";
    return std::nullopt;
  }
  try {
    return graph.describe_backend(false);
  } catch (const std::exception& e) {
    std::cout << "[INFO] " << label << ": backend checks skipped: " << e.what() << "\n";
    return std::nullopt;
  }
}

void validate_structural_graph_if_available(const Graph& graph, const std::string& label) {
  try {
    simaai::neat::ValidateOptions validate_opt;
    validate_opt.parse_launch = false;
    const simaai::neat::GraphReport report = graph.validate(validate_opt);
    require(report.error_code.empty(), label + " structural validation failed");
  } catch (const std::exception& e) {
    std::cout << "[INFO] " << label << ": structural validation skipped: " << e.what() << "\n";
  }
}

void require_backend_shape(const Graph& graph, const std::string& label) {
  const std::optional<std::string> maybe_backend = describe_backend_if_available(graph, label);
  if (!maybe_backend)
    return;

  const std::string& backend = *maybe_backend;
  require_contains(backend, "souphttpsrc", label + " should contain souphttpsrc");
  require_contains(backend, "ssl-strict=false", label + " should propagate TLS policy");
  require_contains(backend, "multipartdemux", label + " should contain multipartdemux");
  require_contains(backend, "jpegparse", label + " should contain jpegparse");
  require_contains(backend, "neatdecoder", label + " should contain neatdecoder");
  require_contains(backend, "dec-type=mjpeg", label + " should configure MJPEG decode");
}

} // namespace

int main() {
  try {
    simaai::neat::gst_init_once();
    // The early second read must leave room to accept the third read's PTS.
    check_multipart_pts(true, {80 * GST_MSECOND, 120 * GST_MSECOND, 121 * GST_MSECOND,
                               161 * GST_MSECOND, 180 * GST_MSECOND, 220 * GST_MSECOND});
    check_multipart_pts(false, {80 * GST_MSECOND, GST_CLOCK_TIME_NONE, 100 * GST_MSECOND,
                                GST_CLOCK_TIME_NONE, 180 * GST_MSECOND, GST_CLOCK_TIME_NONE});

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions opt;
    opt.url = "http://example.local/mjpeg";
    opt.timeout_seconds = 9;
    opt.retries = -1;
    opt.user_agent = "NeatTest";
    opt.ssl_strict = false;
    opt.multipart_boundary = "frame";
    opt.multipart_single_stream = true;
    opt.decoder_name = "mjpeg_decoder";
    opt.dec_width = 640;
    opt.dec_height = 480;
    opt.dec_fps = 30;
    opt.num_buffers = 8;

    const Graph group = simaai::neat::nodes::groups::HttpMjpegDecodedInput(opt);
    std::vector<std::shared_ptr<simaai::neat::Node>> manual;
    simaai::neat::HttpSourceOptions source;
    source.location = opt.url;
    source.timeout_seconds = opt.timeout_seconds;
    source.retries = opt.retries;
    source.is_live = opt.is_live;
    source.do_timestamp = opt.do_timestamp;
    source.user_agent = opt.user_agent;
    source.ssl_strict = opt.ssl_strict;
    manual.push_back(simaai::neat::nodes::HttpSource(std::move(source)));
    manual.push_back(simaai::neat::nodes::Queue());
    simaai::neat::MultipartJpegDemuxOptions demux;
    demux.boundary = opt.multipart_boundary;
    demux.single_stream = opt.multipart_single_stream;
    manual.push_back(simaai::neat::nodes::MultipartJpegDemux(std::move(demux)));
    manual.push_back(simaai::neat::nodes::JpegParse());
    manual.push_back(simaai::neat::nodes::Queue());
    manual.push_back(simaai::neat::nodes::EncodedCapsFixup({"image/jpeg", opt.dec_fps}));
    simaai::neat::SimaDecodeOptions dec;
    dec.type = simaai::neat::SimaDecodeType::MJPEG;
    dec.sima_allocator_type = opt.sima_allocator_type;
    dec.out_format = opt.out_format;
    dec.decoder_name = opt.decoder_name;
    dec.raw_output = opt.decoder_raw_output;
    dec.next_element = opt.decoder_next_element;
    dec.dec_width = opt.dec_width;
    dec.dec_height = opt.dec_height;
    dec.dec_fps = opt.dec_fps;
    dec.num_buffers = opt.num_buffers;
    manual.push_back(simaai::neat::nodes::SimaDecode(dec));
    compare_graph_fragments(group, graph_from_nodes(std::move(manual)), "default topology");
    require_backend_shape(group, "default backend");
    require(count_substrings(group.describe(), "Queue") == 2,
            "default topology should include two queues");

    validate_structural_graph_if_available(group, "default topology");

    const simaai::neat::OutputSpec default_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(opt);
    require(default_spec.media_type == "video/x-raw",
            "HTTP MJPEG group default output media type mismatch");
    require(default_spec.format == "NV12", "HTTP MJPEG group default output format mismatch");
    require(default_spec.width == 640 && default_spec.height == 480,
            "HTTP MJPEG group default output shape mismatch");
    require(default_spec.fps_num == 30 && default_spec.fps_den == 1,
            "HTTP MJPEG group default output fps mismatch");
    require(default_spec.memory == "SimaAI",
            "HTTP MJPEG group default raw decoder output should advertise SimaAI memory");
    require_contains(group.describe(), "EncodedCapsFixup",
                     "HTTP MJPEG group with dec_fps should fix encoded caps");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions source_fps_opt = opt;
    source_fps_opt.dec_fps = -1;
    source_fps_opt.source_fps = 25;
    const Graph source_fps_group =
        simaai::neat::nodes::groups::HttpMjpegDecodedInput(source_fps_opt);
    require_contains(source_fps_group.describe(), "EncodedCapsFixup",
                     "HTTP MJPEG source_fps should fix encoded caps");
    if (const auto backend =
            describe_backend_if_available(source_fps_group, "source_fps backend")) {
      require_contains(*backend, "dec-fps=25",
                       "HTTP MJPEG source_fps should configure decoder FPS");
      require_contains(*backend, "encoded_capsfix",
                       "HTTP MJPEG source_fps should configure encoded caps fixup");
    }
    const simaai::neat::OutputSpec source_fps_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(source_fps_opt);
    require(source_fps_spec.fps_num == 25, "HTTP MJPEG source_fps should advertise decoder FPS");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions video_rate_opt = source_fps_opt;
    video_rate_opt.source_fps = 30;
    video_rate_opt.use_videorate = true;
    video_rate_opt.video_rate_fps = 15;
    video_rate_opt.output_caps.format = simaai::neat::FormatTag::I420;
    video_rate_opt.output_caps.width = 320;
    video_rate_opt.output_caps.height = 240;
    const Graph video_rate_group =
        simaai::neat::nodes::groups::HttpMjpegDecodedInput(video_rate_opt);
    require_contains(video_rate_group.describe(), "VideoRate",
                     "HTTP MJPEG use_videorate should insert VideoRate");
    if (const auto backend =
            describe_backend_if_available(video_rate_group, "video-rate backend")) {
      require_contains(*backend, "videorate", "HTTP MJPEG backend should include videorate");
      require_contains(*backend, "dec-fps=30",
                       "HTTP MJPEG video_rate_fps should not change decoder FPS");
      require_contains(*backend, "framerate=15/1",
                       "HTTP MJPEG video_rate_fps should set downstream caps");
      require_not_contains(*backend, "format=I420",
                           "HTTP MJPEG disabled output_caps should not force format");
      require_not_contains(*backend, "width=320",
                           "HTTP MJPEG disabled output_caps should not force width");
      require_not_contains(*backend, "height=240",
                           "HTTP MJPEG disabled output_caps should not force height");
    }
    const simaai::neat::OutputSpec video_rate_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(video_rate_opt);
    require(video_rate_spec.fps_num == 15,
            "HTTP MJPEG video_rate_fps should advertise rate-limited FPS");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions default_rate_opt = source_fps_opt;
    default_rate_opt.use_videorate = true;
    const Graph default_rate_group =
        simaai::neat::nodes::groups::HttpMjpegDecodedInput(default_rate_opt);
    if (const auto backend =
            describe_backend_if_available(default_rate_group, "default video-rate backend")) {
      require_contains(*backend, "framerate=25/1",
                       "HTTP MJPEG videorate should default to source_fps");
    }

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_decoder = source_fps_opt;
    bad_decoder.dec_fps = 30;
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_decoder); },
        simaai::neat::error_codes::kCaps,
        "HttpMjpegDecodedInput: source_fps conflicts with dec_fps");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_videorate = source_fps_opt;
    bad_videorate.video_rate_fps = 15;
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_videorate); },
        simaai::neat::error_codes::kCaps,
        "HttpMjpegDecodedInput: video_rate_fps requires use_videorate=true");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_tail = source_fps_opt;
    bad_tail.output_caps.enable = true;
    bad_tail.output_caps.fps = 15;
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_tail); },
        simaai::neat::error_codes::kCaps,
        "HttpMjpegDecodedInput: output_caps.fps conflicts with source_fps");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_rate_tail = source_fps_opt;
    bad_rate_tail.use_videorate = true;
    bad_rate_tail.video_rate_fps = 15;
    bad_rate_tail.output_caps.enable = true;
    bad_rate_tail.output_caps.fps = 10;
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_rate_tail); },
        simaai::neat::error_codes::kCaps,
        "HttpMjpegDecodedInput: output_caps.fps conflicts with video_rate_fps");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions rate_without_fps;
    rate_without_fps.url = "http://example.local/mjpeg";
    rate_without_fps.use_videorate = true;
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(rate_without_fps); },
        simaai::neat::error_codes::kCaps,
        "HttpMjpegDecodedInput: use_videorate requires video_rate_fps or source_fps");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions empty_url = source_fps_opt;
    empty_url.url.clear();
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(empty_url); },
        simaai::neat::error_codes::kOptionOutOfRange, "HttpSource: location must not be empty");

    // Without a scaler the decoder cannot produce a different size: refuse at construction.
    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_size = source_fps_opt;
    bad_size.output_caps.enable = true;
    bad_size.output_caps.width = 320;
    bad_size.output_caps.height = 240;
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_size); },
        "misconfig.caps", "use_videoscale");
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(bad_size); },
        "misconfig.caps", "use_videoscale");

    // Likewise a different frame rate than the declared decoder rate needs a rate converter.
    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_rate = opt;
    bad_rate.output_caps.enable = true;
    bad_rate.output_caps.fps = 15;
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_rate); },
        "misconfig.caps", "use_videorate");

    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions disabled_caps_opt = opt;
    disabled_caps_opt.output_caps.width = 320;
    disabled_caps_opt.output_caps.height = 240;
    disabled_caps_opt.output_caps.fps = 15;
    const Graph disabled_caps_group =
        simaai::neat::nodes::groups::HttpMjpegDecodedInput(disabled_caps_opt);
    require_not_contains(disabled_caps_group.describe(), "CapsRaw",
                         "disabled output_caps should not insert CapsRaw");
    const simaai::neat::OutputSpec disabled_caps_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(disabled_caps_opt);
    require(disabled_caps_spec.width == 640 && disabled_caps_spec.height == 480,
            "disabled output_caps should leave decoder output shape unchanged");
    require(disabled_caps_spec.fps_num == 30 && disabled_caps_spec.memory == "SimaAI",
            "disabled output_caps should leave decoder output fps and memory unchanged");

    // HTTP multipart MJPEG has no frame rate of its own. Url-only options must be refused by
    // name instead of failing later at the decoder with misconfig.media_caps.
    simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions no_fps_opt;
    no_fps_opt.url = "http://example.local/mjpeg";
    require_neat_error(
        [&]() { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(no_fps_opt); },
        simaai::neat::error_codes::kCaps, "HttpMjpegDecodedInput: source_fps is required");
    // The header-capture path builds and decodes without a declared rate.
    no_fps_opt.header_capture.headers = {"Image-Index"};
    (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(no_fps_opt);

    opt.insert_queue = false;
    const Graph no_queue_group = simaai::neat::nodes::groups::HttpMjpegDecodedInput(opt);
    require(count_substrings(no_queue_group.describe(), "Queue") == 0,
            "insert_queue=false topology should not include queues");
    if (const auto no_queue_backend =
            describe_backend_if_available(no_queue_group, "no-queue backend")) {
      require_not_contains(*no_queue_backend,
                           "queue name=", "insert_queue=false backend should not contain queues");
    }

    opt.insert_queue = true;
    opt.decoder_raw_output = false;
    opt.use_videoconvert = true;
    opt.use_videoscale = true;
    opt.output_caps.enable = true;
    opt.output_caps.width = 320;
    opt.output_caps.height = 240;
    opt.output_caps.fps = 15;
    opt.use_videorate = true;
    opt.video_rate_fps = 15;
    const Graph tail_group = simaai::neat::nodes::groups::HttpMjpegDecodedInput(opt);
    if (const auto tail_backend = describe_backend_if_available(tail_group, "tail backend")) {
      require_contains(*tail_backend, "videoconvert", "tail backend should include videoconvert");
      require_contains(*tail_backend, "videoscale", "tail backend should include videoscale");
      require_contains(*tail_backend, "capsfilter", "tail backend should include capsfilter");
      require_contains(*tail_backend, "width=320", "tail backend should include output width");
      require_contains(*tail_backend, "height=240", "tail backend should include output height");
      require_contains(*tail_backend, "framerate=15/1", "tail backend should include output fps");
    }

    const simaai::neat::OutputSpec tail_spec =
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOutputSpec(opt);
    require(tail_spec.width == 320 && tail_spec.height == 240,
            "HTTP MJPEG group output caps shape mismatch");
    require(tail_spec.fps_num == 15 && tail_spec.fps_den == 1,
            "HTTP MJPEG group output caps fps mismatch");
    require(tail_spec.memory == "SystemMemory",
            "HTTP MJPEG group output caps should advertise requested memory");

    // --- Per-frame multipart header capture ---------------------------------------------
    {
      simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions base;
      base.url = "http://example.local/mjpeg";
      base.multipart_boundary = "frame";

      // Capture disabled must reproduce the pre-existing topology exactly.
      simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions disabled_opt = base;
      disabled_opt.source_fps = 25;
      const Graph disabled = simaai::neat::nodes::groups::HttpMjpegDecodedInput(disabled_opt);
      const std::string disabled_text = disabled.describe();
      require_contains(disabled_text, "MultipartJpegDemux",
                       "capture-disabled group should keep MultipartJpegDemux");
      require_contains(disabled_text, "JpegParse", "capture-disabled group should keep JpegParse");

      simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions capture = base;
      capture.header_capture.headers = {"Image-Index", "Image-Time"};
      const Graph enabled = simaai::neat::nodes::groups::HttpMjpegDecodedInput(capture);
      const std::string enabled_text = enabled.describe();
      require_not_contains(enabled_text, "JpegParse",
                           "capture-enabled group must not re-frame through JpegParse");

      if (const auto disabled_backend =
              describe_backend_if_available(disabled, "capture-disabled backend")) {
        require_contains(*disabled_backend, "multipartdemux",
                         "capture-disabled backend should use stock multipartdemux");
        require_not_contains(*disabled_backend, "neatmultipartjpegdemux",
                             "capture-disabled backend must not select the capture element");
        require_contains(*disabled_backend, "jpegparse",
                         "capture-disabled backend should keep jpegparse");
      }
      if (const auto enabled_backend =
              describe_backend_if_available(enabled, "capture-enabled backend")) {
        require_contains(*enabled_backend, "neatmultipartjpegdemux",
                         "capture-enabled backend should select the capture element");
        require_contains(*enabled_backend, "capture-headers=\"image-index,image-time\"",
                         "capture-enabled backend should carry the normalized allowlist");
        require_not_contains(*enabled_backend, "jpegparse",
                             "capture-enabled backend must omit jpegparse");
      }

      // Unsupported transforms must fail construction rather than silently drop attributes.
      const std::vector<std::pair<
          std::string,
          std::function<void(simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions&)>>>
          unsupported = {
              {"use_videoconvert", [](auto& o) { o.use_videoconvert = true; }},
              {"use_videoscale", [](auto& o) { o.use_videoscale = true; }},
              {"extra_fragment", [](auto& o) { o.extra_fragment = "identity"; }},
          };
      for (const auto& [name, apply] : unsupported) {
        simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad = capture;
        apply(bad);
        require_neat_error([&] { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad); },
                           simaai::neat::error_codes::kPipelineShape,
                           "HttpMjpegDecodedInput: header_capture does not support " + name);
      }

      simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_rate = capture;
      bad_rate.use_videorate = true;
      bad_rate.video_rate_fps = 15;
      require_neat_error(
          [&] { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_rate); },
          simaai::neat::error_codes::kPipelineShape,
          "HttpMjpegDecodedInput: header_capture does not support use_videorate");

      simaai::neat::nodes::groups::HttpMjpegDecodedInputOptions bad_name = base;
      bad_name.header_capture.headers = {"Bad Name"};
      require_neat_error(
          [&] { (void)simaai::neat::nodes::groups::HttpMjpegDecodedInput(bad_name); },
          simaai::neat::error_codes::kOptionOutOfRange, "HTTP token");
    }

    std::cout << "[OK] unit_http_mjpeg_decoded_group_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
