// VideoInputGroup on an MP4 that declares no frame rate (issue #1744): without source_fps the
// build fails with a caps error that names the missing rate; with it, every frame arrives with
// the file's own timestamps. A file that declares a rate keeps it.
// The group reads H.264 from MP4 and MOV; another container or codec is refused by name
// (issue #1609).
#include "asset_utils.h"
#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/groups/VideoInputGroup.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "test_utils.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

namespace fs = std::filesystem;
using simaai::neat::nodes::groups::VideoInputGroupOptions;

constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr int kFrames = 120;
constexpr int64_t kBoundMs = 30000;

struct PipelineDeleter {
  void operator()(GstElement* pipeline) const {
    gst_element_set_state(pipeline, GST_STATE_NULL);
    gst_object_unref(pipeline);
  }
};
using PipelinePtr = std::unique_ptr<GstElement, PipelineDeleter>;

PipelinePtr launch(const std::string& description) {
  GError* error = nullptr;
  PipelinePtr pipeline(gst_parse_launch(description.c_str(), &error));
  const std::string message = error ? error->message : "";
  if (error)
    g_error_free(error);
  require(pipeline != nullptr && message.empty(),
          "could not create " + description + ": " + message);
  return pipeline;
}

void wait_eos(GstElement* pipeline, const std::string& what) {
  GstBus* bus = gst_element_get_bus(pipeline);
  GstMessage* message =
      gst_bus_timed_pop_filtered(bus, kBoundMs * GST_MSECOND,
                                 static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  gst_object_unref(bus);
  const bool eos = message && GST_MESSAGE_TYPE(message) == GST_MESSAGE_EOS;
  if (message)
    gst_message_unref(message);
  require(eos, what + " did not reach EOS");
}

// The issue's recipe: frames alternate between 33 ms and 50 ms, and mp4mux then records no rate.
void write_variable_rate_file(const fs::path& path) {
  PipelinePtr pipeline = launch("appsrc name=src format=time caps=video/x-raw,format=I420,width=" +
                                std::to_string(kWidth) + ",height=" + std::to_string(kHeight) +
                                ",framerate=0/1 ! openh264enc ! h264parse ! mp4mux ! filesink "
                                "location=" +
                                path.string());
  GstElement* source = gst_bin_get_by_name(GST_BIN(pipeline.get()), "src");
  require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start the file writer");
  GstClockTime pts = 0;
  for (int i = 0; i < kFrames; ++i) {
    const GstClockTime duration = (i % 2 == 0 ? 33 : 50) * GST_MSECOND;
    GstBuffer* buffer = gst_buffer_new_allocate(nullptr, kWidth * kHeight * 3 / 2, nullptr);
    gst_buffer_memset(buffer, 0, static_cast<guint8>(i * 4), kWidth * kHeight * 3 / 2);
    GST_BUFFER_PTS(buffer) = GST_BUFFER_DTS(buffer) = pts;
    GST_BUFFER_DURATION(buffer) = duration;
    pts += duration;
    GstFlowReturn ret = GST_FLOW_ERROR;
    g_signal_emit_by_name(source, "push-buffer", buffer, &ret);
    gst_buffer_unref(buffer);
    require(ret == GST_FLOW_OK, "could not push frame " + std::to_string(i));
  }
  GstFlowReturn ret = GST_FLOW_ERROR;
  g_signal_emit_by_name(source, "end-of-stream", &ret);
  gst_object_unref(source);
  wait_eos(pipeline.get(), "the variable-rate file writer");
}

void write_fixed_rate_file(const fs::path& path, const std::string& muxer) {
  PipelinePtr pipeline = launch("videotestsrc pattern=ball num-buffers=" + std::to_string(kFrames) +
                                " ! video/x-raw,width=" + std::to_string(kWidth) +
                                ",height=" + std::to_string(kHeight) +
                                ",framerate=30/1 ! videoconvert ! openh264enc ! h264parse ! " +
                                muxer + " ! filesink location=" + path.string());
  require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start the fixed-rate file writer");
  wait_eos(pipeline.get(), "the fixed-rate file writer");
}

void write_motion_jpeg_avi(const fs::path& path) {
  PipelinePtr pipeline = launch("videotestsrc num-buffers=" + std::to_string(kFrames) +
                                " ! video/x-raw,format=I420,framerate=30/1 ! jpegenc ! avimux ! "
                                "filesink location=" +
                                path.string());
  require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start the AVI writer");
  wait_eos(pipeline.get(), "the AVI writer");
}

void write_h265_mp4(const fs::path& path) {
  PipelinePtr pipeline =
      launch("filesrc location=\"" + sima_test::test_codec_perf_h265_fixture_path().string() +
             "\" ! h265parse name=parse ! mp4mux ! filesink location=" + path.string());
  GstElement* parse = gst_bin_get_by_name(GST_BIN(pipeline.get()), "parse");
  GstPad* pad = gst_element_get_static_pad(parse, "src");
  // The elementary stream has no timestamps, and mp4mux needs them.
  GstClockTime next_pts = 0;
  gst_pad_add_probe(
      pad, GST_PAD_PROBE_TYPE_BUFFER,
      [](GstPad*, GstPadProbeInfo* info, gpointer data) {
        auto* pts = static_cast<GstClockTime*>(data);
        GstBuffer* buffer = gst_buffer_make_writable(GST_PAD_PROBE_INFO_BUFFER(info));
        GST_BUFFER_PTS(buffer) = GST_BUFFER_DTS(buffer) = *pts;
        GST_PAD_PROBE_INFO_DATA(info) = buffer;
        *pts += gst_util_uint64_scale_int(GST_SECOND, 1, 30);
        return GST_PAD_PROBE_OK;
      },
      &next_pts, nullptr);
  gst_object_unref(pad);
  gst_object_unref(parse);
  require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start the H.265 file writer");
  wait_eos(pipeline.get(), "the H.265 file writer");
}

struct Baseline {
  std::string framerate;
  std::vector<int64_t> pts;
};

// What plain GStreamer demuxes from the file: the declared rate and every frame's PTS.
Baseline demux_baseline(const fs::path& path) {
  PipelinePtr pipeline = launch("filesrc location=" + path.string() +
                                " ! qtdemux ! h264parse ! appsink name=sink sync=false");
  GstElement* sink = gst_bin_get_by_name(GST_BIN(pipeline.get()), "sink");
  require(gst_element_set_state(pipeline.get(), GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE,
          "could not start the baseline reader");
  Baseline out;
  while (GstSample* sample =
             gst_app_sink_try_pull_sample(GST_APP_SINK(sink), kBoundMs * GST_MSECOND)) {
    if (out.framerate.empty()) {
      gint num = -1;
      gint den = -1;
      const GstStructure* s = gst_caps_get_structure(gst_sample_get_caps(sample), 0);
      if (gst_structure_get_fraction(s, "framerate", &num, &den))
        out.framerate = std::to_string(num) + "/" + std::to_string(den);
    }
    out.pts.push_back(static_cast<int64_t>(GST_BUFFER_PTS(gst_sample_get_buffer(sample))));
    gst_sample_unref(sample);
  }
  const bool eos = gst_app_sink_is_eos(GST_APP_SINK(sink));
  gst_object_unref(sink);
  require(eos && !out.pts.empty(), "the baseline reader did not read the whole file");
  return out;
}

struct Decoded {
  std::vector<int64_t> pts;
  std::string caps;
};

std::string describe(const VideoInputGroupOptions& opt) {
  return "source_fps=" + std::to_string(opt.source_fps) +
         " insert_queue=" + std::to_string(opt.insert_queue) +
         " parse_enforce_au=" + std::to_string(opt.parse_enforce_au);
}

Decoded decode(const VideoInputGroupOptions& opt) {
  simaai::neat::Graph graph;
  graph.add(simaai::neat::nodes::groups::VideoInputGroup(opt));
  graph.add(simaai::neat::nodes::Output(simaai::neat::OutputOptions::EveryFrame()));
  simaai::neat::Run run = graph.build(simaai::neat::RunOptions{});
  Decoded out;
  bool closed = false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kBoundMs);
  while (std::chrono::steady_clock::now() < deadline) {
    simaai::neat::Sample sample;
    simaai::neat::PullError error;
    const auto status = run.pull(1000, sample, &error);
    if (status == simaai::neat::PullStatus::Timeout)
      continue;
    if (status == simaai::neat::PullStatus::Closed) {
      closed = true;
      break;
    }
    require(status == simaai::neat::PullStatus::Ok, "pull failed: " + error.message);
    if (out.caps.empty())
      out.caps = sample.caps_string;
    out.pts.push_back(sample.pts_ns);
  }
  run.stop();
  require(closed, describe(opt) + ": the run did not close within the bound after " +
                      std::to_string(out.pts.size()) + " frames");
  return out;
}

void require_file_refused(const fs::path& path, const std::string& diagnostic_id,
                          const std::string& note) {
  VideoInputGroupOptions opt;
  opt.path = path.string();
  require_neat_error(
      [&] {
        simaai::neat::Graph graph;
        graph.add(simaai::neat::nodes::groups::VideoInputGroup(opt));
        graph.add(simaai::neat::nodes::Output());
        simaai::neat::Run run = graph.build(simaai::neat::RunOptions{});
        (void)run.pull(5000);
      },
      simaai::neat::error_codes::kMediaFormat, "Diagnostic ID: " + diagnostic_id, note);
}

} // namespace

int main() {
  try {
    simaai::neat::gst_init_once();
    for (const char* element :
         {"appsrc", "openh264enc", "h264parse", "mp4mux", "qtdemux", "videotestsrc", "appsink",
          "neatdecoder", "avimux", "h265parse", "jpegenc", "matroskamux", "qtmux"}) {
      require(simaai::neat::element_exists(element),
              std::string("missing GStreamer element ") + element);
    }

    const fs::path dir =
        fs::temp_directory_path() / ("video_input_source_fps_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    struct Cleanup {
      fs::path dir;
      ~Cleanup() {
        std::error_code ec;
        fs::remove_all(dir, ec);
      }
    } cleanup{dir};

    const fs::path variable = dir / "variable_rate.mp4";
    write_variable_rate_file(variable);
    const Baseline variable_base = demux_baseline(variable);
    require(variable_base.framerate == "0/1",
            "the variable-rate file should demux as framerate=0/1, got " + variable_base.framerate);

    VideoInputGroupOptions opt;
    opt.path = variable.string();
    require_neat_error([&] { (void)decode(opt); }, simaai::neat::error_codes::kMediaCaps,
                       "framerate=(fraction)0/1", "The stream declares no frame rate");
    require_neat_error([&] { (void)decode(opt); }, simaai::neat::error_codes::kMediaCaps,
                       "Upstream caps: video/x-h264", "source_fps");

    // Not 30 and not the average of the frame durations (about 24): it can only come from here.
    opt.source_fps = 20;
    for (const bool queue : {true, false}) {
      for (const bool au : {true, false}) {
        opt.insert_queue = queue;
        opt.parse_enforce_au = au;
        const Decoded decoded = decode(opt);
        require(decoded.pts == variable_base.pts,
                describe(opt) + ": expected " + std::to_string(variable_base.pts.size()) +
                    " frames with the demuxed PTS, got " + std::to_string(decoded.pts.size()));
        require_contains(decoded.caps, "framerate=(fraction)20/1",
                         describe(opt) + ": the decoder should negotiate source_fps");
        std::cout << "[INFO] " << describe(opt) << ": " << decoded.pts.size() << " frames, caps "
                  << decoded.caps << "\n";
      }
    }

    // A rate in the file wins over source_fps.
    const fs::path fixed = dir / "fixed_rate.mp4";
    write_fixed_rate_file(fixed, "mp4mux");
    const Baseline fixed_base = demux_baseline(fixed);
    require(fixed_base.framerate == "30/1",
            "the fixed-rate file should demux as 30/1, got " + fixed_base.framerate);
    VideoInputGroupOptions fixed_opt;
    fixed_opt.path = fixed.string();
    fixed_opt.source_fps = 10;
    const Decoded fixed_decoded = decode(fixed_opt);
    require(fixed_decoded.pts == fixed_base.pts, "the fixed-rate file lost frames or PTS");
    require_contains(fixed_decoded.caps, "framerate=(fraction)30/1",
                     "a declared rate must reach the decoder unchanged");

    const fs::path mov = dir / "h264.mov";
    write_fixed_rate_file(mov, "qtmux");
    VideoInputGroupOptions mov_opt;
    mov_opt.path = mov.string();
    require(decode(mov_opt).pts.size() == kFrames, "the H.264 MOV file lost frames");

    const fs::path mkv = dir / "h264.mkv";
    write_fixed_rate_file(mkv, "matroskamux");
    require_file_refused(mkv, "qtdemux.container_unreadable", "Use an intact MP4 or MOV file.");
    const fs::path avi = dir / "motion_jpeg.avi";
    write_motion_jpeg_avi(avi);
    require_file_refused(avi, "qtdemux.container_unreadable", "Use an intact MP4 or MOV file.");
    const fs::path h265 = dir / "h265.mp4";
    write_h265_mp4(h265);
    require_file_refused(h265, "videotrackselect.track_format",
                         "Selected pad: video_0\nTrack format: video/x-h265\nNext node: H264Parse");

    std::cout << "[OK] video_input_source_fps_test: " << variable_base.pts.size()
              << " variable-rate frames, " << fixed_base.pts.size() << " fixed-rate frames\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
