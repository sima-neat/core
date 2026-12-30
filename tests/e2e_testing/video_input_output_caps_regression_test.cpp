// VideoInputGroup output_caps on a 640x480, 30 fps clip (issue #1526): the clip's own rate and a
// scaled size deliver frames of the requested size; a size nothing in the pipeline can produce
// ends in a negotiation error from build() or a pull, never in an empty last_error().
#include "gst/GstHelpers.h"
#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/groups/VideoInputGroup.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "test_main.h"
#include "test_utils.h"

#include <gst/gst.h>

#include <chrono>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <unistd.h>

namespace {

namespace fs = std::filesystem;
using simaai::neat::nodes::groups::VideoInputGroupOptions;

constexpr int kClipWidth = 640;
constexpr int kClipHeight = 480;
constexpr int kClipFps = 30;
constexpr int kClipFrames = 30;
constexpr int kFramesToCheck = 2;
constexpr int kPullTimeoutMs = 1000;
constexpr int kBoundMs = 20000;

void write_clip(const fs::path& path) {
  const std::string description =
      "videotestsrc pattern=ball num-buffers=" + std::to_string(kClipFrames) +
      " ! video/x-raw,width=" + std::to_string(kClipWidth) +
      ",height=" + std::to_string(kClipHeight) + ",framerate=" + std::to_string(kClipFps) +
      "/1 ! videoconvert ! openh264enc ! h264parse ! mp4mux ! filesink location=" + path.string();
  GError* error = nullptr;
  GstElement* pipeline = gst_parse_launch(description.c_str(), &error);
  const std::string message = error ? error->message : "";
  if (error)
    g_error_free(error);
  require(pipeline != nullptr && message.empty(), "could not create the clip writer: " + message);
  GstBus* bus = gst_element_get_bus(pipeline);
  gst_element_set_state(pipeline, GST_STATE_PLAYING);
  GstMessage* done =
      gst_bus_timed_pop_filtered(bus, kBoundMs * GST_MSECOND,
                                 static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  const bool eos = done && GST_MESSAGE_TYPE(done) == GST_MESSAGE_EOS;
  if (done)
    gst_message_unref(done);
  gst_object_unref(bus);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  require(eos, "the clip writer did not reach EOS");
}

VideoInputGroupOptions clip_options(const fs::path& clip) {
  VideoInputGroupOptions opt;
  opt.path = clip.string();
  opt.output_caps.enable = true;
  return opt;
}

struct Outcome {
  int frames = 0;
  bool closed = false;
  std::string error_code; // from build() or the failing pull
  std::string diagnostic; // build(): what(); otherwise last_error() after the bounded pull
  std::string frame_error;
};

std::string describe(const Outcome& outcome) {
  return std::to_string(outcome.frames) + " frames, " + (outcome.closed ? "stream ended, " : "") +
         "error code '" + outcome.error_code + "', diagnostic '" + outcome.diagnostic + "'";
}

std::string frame_mismatch(const simaai::neat::Sample& sample, int width, int height) {
  if (sample.tensors.size() != 1U)
    return "expected one tensor per frame, got " + std::to_string(sample.tensors.size());
  const simaai::neat::Tensor& tensor = sample.tensors.front();
  const std::string caps_width = "width=(int)" + std::to_string(width);
  const std::string caps_height = "height=(int)" + std::to_string(height);
  if (tensor.width() != width || tensor.height() != height ||
      sample.caps_string.find(caps_width) == std::string::npos ||
      sample.caps_string.find(caps_height) == std::string::npos) {
    return "expected " + std::to_string(width) + "x" + std::to_string(height) + ", got a " +
           std::to_string(tensor.width()) + "x" + std::to_string(tensor.height()) +
           " tensor with caps " + sample.caps_string;
  }
  return "";
}

// Pulls until `frames_wanted` frames of the expected size arrive, the run reports an error or
// ends, or the bound expires.
Outcome run_bounded(const VideoInputGroupOptions& opt, int frames_wanted, int width, int height) {
  Outcome outcome;
  simaai::neat::Graph graph;
  try {
    graph.add(simaai::neat::nodes::groups::VideoInputGroup(opt));
    graph.add(simaai::neat::nodes::Output(simaai::neat::OutputOptions::EveryFrame()));
    simaai::neat::Run run = graph.build(simaai::neat::RunOptions{});
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(kBoundMs);
    while (outcome.frames < frames_wanted && std::chrono::steady_clock::now() < deadline) {
      simaai::neat::Sample sample;
      simaai::neat::PullError error;
      const auto status = run.pull(kPullTimeoutMs, sample, &error);
      if (status == simaai::neat::PullStatus::Timeout)
        continue;
      if (status == simaai::neat::PullStatus::Ok) {
        ++outcome.frames;
        if (outcome.frame_error.empty())
          outcome.frame_error = frame_mismatch(sample, width, height);
        continue;
      }
      outcome.closed = status == simaai::neat::PullStatus::Closed;
      outcome.error_code = error.code;
      break;
    }
    outcome.diagnostic = run.last_error();
    run.stop();
  } catch (const simaai::neat::NeatError& e) {
    outcome.error_code = e.report().error_code;
    outcome.diagnostic = e.what();
  }
  return outcome;
}

void require_frames(const std::string& name, const VideoInputGroupOptions& opt, int width,
                    int height) {
  const Outcome outcome = run_bounded(opt, kFramesToCheck, width, height);
  require(outcome.frames == kFramesToCheck && outcome.error_code.empty(),
          name + ": expected " + std::to_string(kFramesToCheck) + " frames, got " +
              describe(outcome));
  require(outcome.frame_error.empty(), name + ": " + outcome.frame_error);
  std::cout << "[INFO] " << name << ": " << describe(outcome) << "\n";
}

// Frames, a timeout or a clean end of stream do not satisfy this: only a reported error does.
void require_negotiation_error(const std::string& name, const VideoInputGroupOptions& opt) {
  const Outcome outcome =
      run_bounded(opt, kClipFrames + 1, opt.output_caps.width, opt.output_caps.height);
  // The tail capsfilter can refuse a buffer before the decoder reports its refused push, so
  // either negotiation code is valid here.
  require(outcome.error_code == simaai::neat::error_codes::kMediaCaps ||
              outcome.error_code == simaai::neat::error_codes::kMediaFormat,
          name + ": expected a negotiation error from build() or a pull, got " + describe(outcome));
  require(!outcome.diagnostic.empty(),
          name + ": the negotiation error left no diagnostic: " + describe(outcome));
  std::cout << "[INFO] " << name << ": " << describe(outcome) << "\n";
}

} // namespace

RUN_TEST("video_input_output_caps_regression_test", [] {
  simaai::neat::gst_init_once();
  for (const char* element :
       {"videotestsrc", "videoconvert", "openh264enc", "h264parse", "mp4mux", "neatdecoder"}) {
    require(simaai::neat::element_exists(element),
            std::string("missing GStreamer element ") + element);
  }

  const fs::path dir =
      fs::temp_directory_path() / ("video_input_output_caps_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{dir};
  const fs::path clip = dir / "clip.mp4";
  write_clip(clip);

  VideoInputGroupOptions source_rate = clip_options(clip);
  source_rate.output_caps.fps = kClipFps;
  require_frames("the clip's own 30 fps", source_rate, kClipWidth, kClipHeight);

  VideoInputGroupOptions unscaled = clip_options(clip);
  unscaled.output_caps.width = 320;
  unscaled.output_caps.height = 240;
  require_negotiation_error("320x240 without use_videoscale", unscaled);

  VideoInputGroupOptions scaled = unscaled;
  scaled.use_videoscale = true;
  require_frames("320x240 with use_videoscale", scaled, 320, 240);
})
