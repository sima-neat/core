// Matching by capture time on the Dataflow backend with a camera as a branch, on the public API: an
// RTSP Motion JPEG camera on 127.0.0.1 (the runtime's scripted server) beside pushed Inputs.
//
//   what meets        frames and pushed items at most the limit apart, no frame twice; two matches
//                     of one camera; the camera's own Output beside them
//   a Combine         ByFrame and ByPts of two branches of the camera: a frame with itself, and the
//                     Bundle's own times, number, name and counts are its first field's
//   a limit           a VideoRate behind the camera: 1000 frames in two Combines, ByFrame and
//                     ByPts, none of them missing; beside it every frame; a match with another
//                     camera
//   B-frames          a camera that sends pictures before those that are shown first: every picture
//                     in a Combine, one after the other, and a match with a second such camera
//   nobody pulls      a match whose Output is full does not hold the camera, and stop() ends a pull
//   the times         an item on another clock is refused before the first frame came
//   what a pull says  the silent branch by its name; the branch whose end ended the match
//   a late program    OutputOptions::Latest() behind the camera (its frames, with --model a
//                     Model's results) gives the newest item; the Output beside it loses none
//   image Nodes       the program's own Resize and ColorConvert of a camera's frames, of one camera
//                     and of two in a merge; what the camera's size does not allow is its open's
//   into Nodes        places that the camera's picture gives, by the program's own Nodes or
//                     (--model) by a Model, matched with pushed features that are used again: into
//                     a Node on each core, and (--model) into the Model behind it
//   a camera away     lost and back: the match goes on; not there at the build: its error
//   a Model           with --model, and nothing else then: a frame and the Model's result of it,
//                     its boxes or its heads (one record), of the YOLOv8 package in SIMA_YOLO_TAR;
//                     a slow program that keeps the last result Run::on_output gives has a new one
//   two images        with --model as well, of the package in SIMA_TEST_TWO_IMAGES_PACKAGE: INT8,
//                     `left` [1,96,128,3] and `right` [1,64,64,3]
//
// The camera is decoded, so it runs where the decoder is. Registered twice: the rows without a
// Model, and --model as an end-to-end test, which fails without its package.

#include "model/Model.h"
#include "neat/nodes.h"
#include "nodes/common/Caps.h"
#include "nodes/common/Output.h"
#include "nodes/common/VideoRate.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "asset_utils.h"
#include "support/backend_selection.h"
#include "tracker_model_fixture.h"
#include "test_main.h"
#include "test_utils.h"

#include "support/rtsp_script_server.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;
namespace t = simaai::dataflow::test;

constexpr auto kSoon = 10000ms; // for an item that is on its way
constexpr auto kLimit = 40ms;
constexpr int kWidth = 160;
constexpr int kHeight = 120;

std::int64_t now_ns() {
  return std::chrono::steady_clock::now().time_since_epoch().count();
}

std::string reply(const std::string& headers, const std::string& body = {}) {
  return "RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\n" + headers +
         (body.empty() ? "" : "Content-Length: " + std::to_string(body.size()) + "\r\n") + "\r\n" +
         body;
}

// `value` in `bytes` bytes, the highest first.
std::string big_endian(std::uint32_t value, int bytes) {
  std::string out;
  while (bytes-- > 0) {
    out += static_cast<char>((value >> (8 * bytes)) & 0xffU);
  }
  return out;
}

// The entropy-coded data of a picture as RFC 2435 type 1 (4:2:0) at Q 80 carries it.
std::string jpeg_scan() {
  std::vector<std::uint8_t> jpeg;
  require(cv::imencode(".jpg", cv::Mat(kHeight, kWidth, CV_8UC3, cv::Scalar(40, 120, 200)), jpeg,
                       {cv::IMWRITE_JPEG_QUALITY, 80}),
          "encode a picture");
  std::size_t at = 2; // past SOI: the segments, up to the scan's
  while (jpeg.at(at + 1) != 0xDAU) {
    at += 2U + (std::size_t{jpeg.at(at + 2)} << 8U) + jpeg.at(at + 3);
  }
  at += 2U + (std::size_t{jpeg.at(at + 2)} << 8U) + jpeg.at(at + 3);
  return {jpeg.begin() + static_cast<std::ptrdiff_t>(at), jpeg.end() - 2};
}

// One picture in one RTP packet, interleaved on channel 0.
std::string rtp_jpeg(std::uint32_t k, const std::string& scan) {
  const std::string packet = std::string("\x80\x9a", 2) + big_endian(k & 0xffffU, 2) +
                             big_endian(k * 4500U, 4) + std::string("\x51\x57\xA1\x1E", 4) +
                             std::string("\0\0\0\0\x01\x50", 6) + static_cast<char>(kWidth / 8) +
                             static_cast<char>(kHeight / 8) + scan;
  return std::string("$\0", 2) + big_endian(static_cast<std::uint32_t>(packet.size()), 2) + packet;
}

// What a camera sends once it plays: 20 frames a second, `frames` of them.
void film_of(t::ScriptStream& stream, std::uint32_t frames) {
  const std::string scan = jpeg_scan();
  for (std::uint32_t k = 1; k <= frames && stream.send(rtp_jpeg(k, scan)) && stream.sleep(50ms);
       ++k) {
  }
}
void film(t::ScriptStream& stream) {
  film_of(stream, UINT32_MAX);
}

// A Motion JPEG camera; the build learns its size from its first picture.
const std::string kJpeg = "m=video 0 RTP/AVP 26\r\na=rtpmap:26 JPEG/90000\r\na=framerate:20\r\n";
// A 1280x720 H.264 camera, whose description alone gives the build its size.
const std::string kH264 = "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\n"
                          "a=fmtp:96 packetization-mode=1;sprop-parameter-sets="
                          "Z2QAH6yyAKALdgIgAAADACAAAAeB4wZJ,aOvMsiw=\r\n";

std::vector<t::ScriptStep> camera_that(std::function<void(t::ScriptStream&)> plays,
                                       const std::string& media = kJpeg) {
  std::vector<t::ScriptStep> steps = {
      {"OPTIONS", reply("Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"), "", false, ""},
      {"DESCRIBE",
       reply("Content-Type: application/sdp\r\n",
             "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\n" + media + "a=control:stream=0\r\n"),
       "", false, ""},
      {"SETUP",
       reply("Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: s1;timeout=60\r\n"), "",
       false, ""},
      {"PLAY", reply("Session: s1\r\n"), "", false, ""}};
  steps.back().stream = std::move(plays);
  return steps;
}

using nodes::groups::RtspCodec;

Graph camera(const std::string& url, int reconnect_every_s = 0,
             RtspCodec codec = RtspCodec::MJPEG) {
  nodes::groups::RtspDecodedInputOptions options;
  options.url = url;
  options.codec = codec;
  options.reconnect_interval_sec = reconnect_every_s;
  return nodes::groups::RtspDecodedInput(options);
}

std::shared_ptr<Node> input(const std::string& name) {
  InputOptions options;
  options.shape = {4};
  options.dtype = TensorDType::Float32;
  return nodes::Input(name, options);
}

Tensor item(std::int64_t captured_ns, ClockId clock = ClockId::Monotonic) {
  Stamp stamp;
  stamp.source_time = {captured_ns, clock};
  return Tensor::from_vector(std::vector<float>(4), {4}, TensorMemory::CPU).with_stamp(stamp);
}

// Pushes an item captured now into "cloud", 50 a second, until it goes or `run` stops.
class Pushes {
public:
  explicit Pushes(Run& run)
      : thread_([this, &run] {
          while (!stop_ && run.push("cloud", {item(now_ns())})) {
            std::this_thread::sleep_for(20ms);
          }
        }) {}
  ~Pushes() {
    stop_ = true;
    thread_.join();
  }

private:
  std::atomic<bool> stop_{false};
  std::thread thread_;
};

std::int64_t captured(const Tensor& tensor) {
  require(tensor.stamp().source_time.clock == ClockId::Monotonic, "a time on the host's clock");
  return tensor.stamp().source_time.ns;
}

// The camera's frames, as "frames", and the items pushed into "cloud", matched as "scene".
Graph scene_of(const Graph& source, OutputOptions scene = {}) {
  scene.match_within = kLimit;
  const auto output = nodes::Output("scene", std::move(scene));
  const auto frames = nodes::Output("frames");
  Graph app;
  app.connect(source, frames).connect(frames, output).connect(input("cloud"), output);
  return app;
}

void what_meets() {
  t::ScriptServer server(camera_that(film));
  const Graph source = camera(server.url("/camera"));
  Graph app = scene_of(source);
  const auto frames = nodes::Output("same frames");
  const auto pair = nodes::Output("pair", {.match_within = kLimit, .reuse_last = {{"pose", 60s}}});
  app.connect(source, frames).connect(frames, pair).connect(input("pose"), pair);
  app.connect(source, nodes::Output("preview", OutputOptions::Latest()));
  Run run = app.build();
  require(run.push("pose", {item(now_ns())}), "push a pose");
  std::optional<Pushes> pushes(std::in_place, run);
  std::int64_t before = 0;
  for (int k = 0; k < 10; ++k) {
    const Result<TensorList> scene = run.pull("scene", kSoon);
    require(scene.ok(), scene.error().message);
    const std::int64_t frame = captured(scene["frames"]);
    require(std::abs(captured(scene["cloud"]) - frame) <= std::chrono::nanoseconds(kLimit).count(),
            "at most the limit apart");
    require(frame > before, "a frame is in one result, and the next result is a later one");
    before = frame;
    require(scene["frames"].is_nv12() && scene["frames"].width() == kWidth &&
                scene["frames"].height() == kHeight,
            "a branch is the camera's frame, as its Output gives it");
  }
  const Result<TensorList> found = run.pull("pair", kSoon);
  require(found.ok(), found.error().message);
  require(captured(found["same frames"]) > captured(found["pose"]), "the last pose, used again");
  require(run.pull("preview", kSoon).ok(), "the camera's own Output");
  // close_input ends the pushed branches, and with them the match; the camera's own Output goes on.
  pushes.reset();
  run.close_input();
  Result<TensorList> end = run.pull("scene", kSoon);
  while (end.ok()) {
    end = run.pull("scene", kSoon);
  }
  require(end.status() == PullStatus::Closed, "no more results: " + end.error().message);
  require_contains(end.error().message, "\"cloud\" was closed", "which branch ended it");
  require(run.pull("preview", kSoon).ok(), "the camera's own Output goes on");
}

// A Combine of the camera's frames with themselves. The Bundle says what its first field says, as
// GStreamer's join gives it: a program that sends its pts_ns beside the camera's video sends the
// video's own time, which starts at 0, and not the host's.
void a_combine(CombinePolicy policy) {
  t::ScriptServer server(camera_that(film));
  const Graph source = camera(server.url("/camera"));
  const auto left = nodes::Output("left");
  const auto right = nodes::Output("right");
  const auto pair = nodes::Output("pair", {.combine_policy = policy});
  Graph app;
  app.connect(source, left).connect(source, right).connect(left, pair).connect(right, pair);
  Run run = app.build();
  std::int64_t before = -1;
  for (int k = 0; k < 10; ++k) {
    Sample bundle;
    PullError error;
    require(run.pull("pair", static_cast<int>(kSoon / 1ms), bundle, &error) == PullStatus::Ok,
            error.message);
    require(bundle.fields.size() == 2U, "a Bundle of both branches");
    const auto facts = [](const Sample& of) {
      return of.stream_id + " frame " + std::to_string(of.frame_id) + " times " +
             std::to_string(of.pts_ns) + "/" + std::to_string(of.dts_ns) + "/" +
             std::to_string(of.duration_ns) + " seq " + std::to_string(of.input_seq) + "/" +
             std::to_string(of.orig_input_seq);
    };
    const std::string first = facts(bundle.fields[0]);
    require(facts(bundle) == first,
            "the Bundle says '" + facts(bundle) + "', its first field '" + first + "'");
    require(facts(bundle.fields[1]) == first, "and so does the other field");
    require(bundle.pts_ns > before && !bundle.stream_id.empty() && bundle.frame_id >= 0,
            "a later frame of a named camera: " + first);
    before = bundle.pts_ns;
  }
  require(before < 3'600'000'000'000, "the video's time: " + std::to_string(before));
}

// `source`'s frames, at most `fps` per second.
Graph limited(const Graph& source, int fps, Graph& app) {
  Graph limit("limit");
  limit.add(nodes::VideoRate());
  limit.add(nodes::CapsRaw("NV12", -1, -1, fps));
  app.connect(source, limit);
  return limit;
}

void a_limit() {
  constexpr int kPairs = 1000;
  // 20 frames a second by their own times, each sent as soon as the program is at most three
  // behind: a busy host makes this test slow, and loses no frame.
  std::atomic<std::uint32_t> pulled{0};
  t::ScriptServer server(camera_that([&pulled](t::ScriptStream& stream) {
    const std::string scan = jpeg_scan();
    for (std::uint32_t k = 1; stream.send(rtp_jpeg(k, scan)); ++k) {
      while (k >= pulled + 4U) {
        if (!stream.sleep(1ms)) {
          return;
        }
      }
    }
  }));
  const Graph source = camera(server.url("/camera"));
  Graph app;
  const Graph limit = limited(source, 10, app);
  const auto left = nodes::Output("left");
  const auto right = nodes::Output("right");
  app.connect(limit, left).connect(limit, right);
  for (const CombinePolicy policy : {CombinePolicy::ByFrame, CombinePolicy::ByPts}) {
    const auto pair = nodes::Output(policy == CombinePolicy::ByFrame ? "by frame" : "by pts",
                                    {.combine_policy = policy});
    app.connect(left, pair).connect(right, pair);
  }
  app.connect(source, nodes::Output("every"));
  Run run = app.build();
  MeasureScope counted = run.start_measurement();
  const auto pulls = [&run](const std::string& output) {
    Sample sample;
    PullError error;
    require(run.pull(output, static_cast<int>(kSoon / 1ms), sample, &error) == PullStatus::Ok,
            output + ": " + error.message);
    return sample;
  };
  std::int64_t id = -1;
  std::int64_t every = -1;
  for (int k = 0; k < kPairs; ++k) {
    const Sample pair = pulls("by frame");
    require(pair.fields.at(0).frame_id == pair.fields.at(1).frame_id &&
                (k == 0 || pair.frame_id == id + 2),
            "every second frame, with itself: " + std::to_string(pair.frame_id) + " behind " +
                std::to_string(id));
    id = pair.frame_id;
    const Sample other = pulls("by pts");
    require(other.pts_ns == pair.pts_ns && other.fields.at(0).pts_ns == other.fields.at(1).pts_ns,
            "the same ones by their times");
    require(pair.fields.at(0).duration_ns == 100'000'000 &&
                pair.fields.at(0).caps_string.find("framerate=(fraction)10/1") != std::string::npos,
            "a Sample says the limit: " + pair.fields.at(0).caps_string);
    for (int n = 0; n < 2; ++n) {
      const Sample frame = pulls("every");
      require(every < 0 || frame.frame_id == every + 1, "every frame beside the limit");
      every = frame.frame_id;
      ++pulled;
    }
  }
  require(counted.stop().counters.outputs_dropped == 0U, "a frame that is not due is no drop");
}

void a_limited_match() {
  t::ScriptServer server(camera_that(film));
  t::ScriptServer second(camera_that(film));
  const auto frames = nodes::Output("frames");
  const auto others = nodes::Output("others");
  const auto scene = nodes::Output("scene", {.match_within = kLimit});
  Graph app;
  app.connect(limited(camera(server.url("/camera")), 10, app), frames).connect(frames, scene);
  app.connect(camera(second.url("/camera")), others).connect(others, scene);
  Run run = app.build();
  std::int64_t before = 0;
  for (int k = 0; k < 20; ++k) {
    const Result<TensorList> matched = run.pull("scene", kSoon);
    require(matched.ok(), matched.error().message);
    const std::int64_t at = captured(matched["frames"]);
    require(at > before && std::abs(captured(matched["others"]) - at) <=
                               std::chrono::nanoseconds(kLimit).count(),
            "the next frame of the limited camera, with one of the other camera");
    before = at;
  }
}

// tests/assets/video/b_frames.h264 again and again, 20 pictures a second: each GOP is the pictures
// 0 2 1 4 3 6 5 8 7, one slice each.
std::filesystem::path b_frames_file() {
  return sima_test::test_shared_asset_path("tests/assets/video/b_frames.h264");
}
void film_of_b_frames(t::ScriptStream& stream) {
  std::ifstream file(b_frames_file(), std::ios::binary);
  const std::string bytes{std::istreambuf_iterator<char>(file), {}};
  const std::string start("\0\0\1", 3);
  std::vector<std::string> nals;
  for (std::size_t at = bytes.find(start); at != std::string::npos;) {
    const std::size_t next = bytes.find(start, at + 3U);
    std::string nal = bytes.substr(at + 3U, next == std::string::npos ? next : next - at - 3U);
    nal.erase(nal.find_last_not_of('\0') + 1U); // the next start code's first zero
    nals.push_back(std::move(nal));
    at = next;
  }
  std::uint32_t packets = 0;
  std::uint32_t pictures = 0;
  while (!nals.empty()) {
    for (const std::string& nal : nals) {
      const int type = nal[0] & 0x1f;
      const bool slice = type == 1 || type == 5;
      const std::uint32_t k = pictures % 9U;
      const std::uint32_t shown = pictures - k + (k == 0U ? 0U : k % 2U == 1U ? k + 1U : k - 1U);
      const std::string packet = "\x80" + std::string(1, slice ? '\xe0' : '\x60') +
                                 big_endian(++packets & 0xffffU, 2) + big_endian(shown * 4500U, 4) +
                                 big_endian(7U, 4) + nal;
      if (!stream.send(std::string("$\0", 2) +
                       big_endian(static_cast<std::uint32_t>(packet.size()), 2) + packet)) {
        return;
      }
      if (slice) {
        ++pictures;
        if (!stream.sleep(50ms)) {
          return;
        }
      }
    }
  }
}

void b_frames() {
  require(std::filesystem::exists(b_frames_file()), "missing: " + b_frames_file().string());
  const std::string media =
      "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1\r\n";
  t::ScriptServer server(camera_that(film_of_b_frames, media));
  t::ScriptServer second(camera_that(film_of_b_frames, media));
  const Graph source = camera(server.url("/camera"), 0, RtspCodec::H264);
  const auto left = nodes::Output("left");
  const auto right = nodes::Output("right");
  const auto pair = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
  const auto frames = nodes::Output("frames");
  const auto others = nodes::Output("others");
  const auto scene = nodes::Output("scene", {.match_within = kLimit});
  Graph app;
  app.connect(source, left).connect(source, right).connect(left, pair).connect(right, pair);
  app.connect(source, frames).connect(frames, scene);
  app.connect(camera(second.url("/camera"), 0, RtspCodec::H264), others).connect(others, scene);
  Run run = app.build();
  std::int64_t id = -1;
  std::int64_t pts = -1;
  for (int k = 0; k < 30; ++k) { // more than three GOPs
    Sample bundle;
    PullError error;
    require(run.pull("pair", static_cast<int>(kSoon / 1ms), bundle, &error) == PullStatus::Ok,
            error.message);
    require(k == 0 || (bundle.frame_id == id + 1 && bundle.pts_ns > pts),
            "every picture: frame " + std::to_string(bundle.frame_id) + " at " +
                std::to_string(bundle.pts_ns) + " behind " + std::to_string(id) + " at " +
                std::to_string(pts));
    id = bundle.frame_id;
    pts = bundle.pts_ns;
  }
  std::int64_t before = 0;
  for (int k = 0; k < 10; ++k) {
    const Result<TensorList> matched = run.pull("scene", kSoon);
    require(matched.ok(), matched.error().message);
    const std::int64_t at = captured(matched["frames"]);
    require(at > before && std::abs(captured(matched["others"]) - at) <=
                               std::chrono::nanoseconds(kLimit).count(),
            "the next picture, with one of the other camera");
    before = at;
  }
}

void nobody_pulls() {
  t::ScriptServer server(camera_that(film));
  const Graph source = camera(server.url("/camera"));
  OutputOptions every;
  every.max_buffers = 1; // full after one result, and the match waits
  Graph app = scene_of(source, every);
  app.connect(source, nodes::Output("live", OutputOptions::Latest()));
  Run run = app.build();
  const Pushes pushes(run);
  // More frames than the match and its queues hold.
  std::int64_t first = 0;
  std::int64_t last = 0;
  while (last - first < 3'000'000'000) {
    const Result<TensorList> live = run.pull("live", kSoon);
    require(live.ok(), "the camera goes on: " + live.error().message);
    last = captured(live->front());
    first = first == 0 ? last : first;
  }
  while (run.pull("scene", 0ms).ok()) {
  }
  std::thread stop([&run] {
    std::this_thread::sleep_for(100ms);
    run.stop();
  });
  PullStatus status = PullStatus::Ok;
  while (status == PullStatus::Ok) { // the last results, then the stop
    status = run.pull("scene", std::chrono::hours(1)).status();
  }
  stop.join();
  require(status == PullStatus::Closed, "stop() ends a pull that waits");
}

void a_silent_camera() {
  t::ScriptServer server(camera_that([](t::ScriptStream& stream) { stream.hold(); }, kH264));
  Run run = scene_of(camera(server.url("/camera"), 0, RtspCodec::H264)).build();
  // The camera's frames are on the host's clock, which is known before the first one is here.
  require_neat_error([&] { (void)run.push("cloud", {item(now_ns(), ClockId::Tai)}); },
                     error_codes::kInputShape,
                     "this item's time is on ClockId::Tai, and Output \"scene\" matches on "
                     "ClockId::Monotonic");
  require(run.push("cloud", {item(now_ns())}), "push");
  require_contains(run.pull("scene", 50ms).error().message, "\"frames\" has given no item yet",
                   "the camera is silent");
}

void a_camera_that_ends() {
  t::ScriptServer server(camera_that([](t::ScriptStream& stream) {
    (void)stream.send(rtp_jpeg(1, jpeg_scan()));
    (void)stream.sleep(200ms);
    stream.close();
  }));
  Run run = scene_of(camera(server.url("/camera"))).build();
  const Pushes pushes(run);
  Result<TensorList> end = run.pull("scene", kSoon);
  while (end.ok()) {
    end = run.pull("scene", kSoon);
  }
  require(end.status() == PullStatus::Closed &&
              end.error().code == error_codes::kRtspConnectionFailed,
          "the camera's own error: " + end.error().code + " " + end.error().message);
  require_contains(end.error().message, "\"frames\" ended: RTSP source ", "by the branch's name");
  require(run.pull("scene", kSoon).error().message == end.error().message, "and again");
}

void a_camera_away() {
  {
    std::vector<t::ScriptStep> steps = camera_that([](t::ScriptStream& stream) {
      (void)stream.send(rtp_jpeg(1, jpeg_scan()));
      (void)stream.sleep(200ms);
      stream.close();
    });
    for (t::ScriptStep& step : camera_that(film)) {
      steps.push_back(std::move(step));
    }
    t::ScriptServer server(std::move(steps));
    Run run = scene_of(camera(server.url("/camera"), 1)).build();
    const Pushes pushes(run);
    for (int k = 0; k < 5; ++k) { // more than the one frame of the first connection
      const Result<TensorList> scene = run.pull("scene", 30000ms);
      require(scene.ok(), "the camera is back: " + scene.error().message);
    }
    const std::optional<SourceEvent> event = run.poll_source_event();
    require(event && event->status == SourceStatus::Reconnecting, "the camera's own events");
  }
  std::string nowhere;
  {
    const t::ScriptServer gone({}, false, /*listening=*/false);
    nowhere = gone.url("/camera");
  }
  require_neat_error([&] { (void)scene_of(camera(nowhere)).build(); },
                     error_codes::kRtspConnectionFailed, "could not connect to the RTSP source");
}

// `source` gives 40 items and then none. A program that pulls "late" only then gets the newest, of
// `source` or of the Model behind it.
void a_late_program(const Graph& source, const Model* model = nullptr) {
  const auto late_output = nodes::Output("late", OutputOptions::Latest());
  const auto every_output = nodes::Output("every", OutputOptions::EveryFrame(2));
  Graph app;
  if (model) {
    app.connect(source, *model).connect(*model, late_output).connect(*model, every_output);
  } else {
    app.connect(source, late_output).connect(source, every_output);
  }
  Run run = app.build();
  MeasureScope measured = run.start_measurement();
  std::int64_t items = 0;
  std::int64_t last = -1;
  for (Result<TensorList> next = run.pull("every", kSoon); next.ok();
       next = run.pull("every", 2000ms)) {
    const std::int64_t number = next->front().stamp().frame_id;
    require(items++ == 0 || number == last + 1, "\"every\" loses nothing");
    last = number;
  }
  require(items >= 30, "the camera did not wait for \"late\": " + std::to_string(items));
  const Result<TensorList> late = run.pull("late", kSoon);
  require(late.ok(), late.error().message);
  require(late->front().stamp().frame_id == last, "the newest item");
  require(run.pull("late", 0ms).status() == PullStatus::Timeout, "and only that one");
  const std::uint64_t dropped = measured.stop().counters.outputs_dropped;
  require(dropped >= static_cast<std::uint64_t>(items) / 2U, // but those before the measurement
          "the older ones are counted: " + std::to_string(dropped));
}

void film_of_40(t::ScriptStream& stream) {
  film_of(stream, 40);
  stream.hold();
}

void image_nodes() {
  std::vector<t::ScriptStep> connections;
  for (int k = 0; k < 4; ++k) {
    std::ranges::move(camera_that(film), std::back_inserter(connections));
    connections.push_back({"TEARDOWN", reply(""), "", /*close=*/true, ""});
  }
  t::ScriptServer server(std::move(connections)), second(camera_that(film));
  const auto small = nodes::Resize({.width = 64, .height = 48});
  Graph g = camera(server.url("/camera"));
  g.add(nodes::ColorConvert({.output_format = ImageFormat::RGB}));
  g.add(nodes::Queue());
  g.add(small);
  g.add(nodes::Output());
  for (int build = 0; build < 2; ++build) { // the picture is one colour: RGB 200, 120, 40
    Run run = g.build();
    for (int k = 0; k < 5; ++k) {
      const Result<TensorList> image = run.pull(kSoon);
      require(image.ok(), image.error().message);
      const std::vector<std::uint8_t> bytes = image->front().copy_dense_bytes_tight();
      require(bytes.size() == 64U * 48U * 3U && std::abs(bytes[0] - 200) < 12 &&
                  std::abs(bytes[1] - 120) < 12 && std::abs(bytes[2] - 40) < 12,
              "the camera's picture at 64x48");
    }
  }
  Graph into, both;
  into.add(nodes::Input("frame"));
  into.add(small);
  into.add(nodes::Output("small"));
  both.connect(camera(server.url("/camera")), into);
  both.connect(camera(second.url("/camera")), into);
  Run run = both.build();
  std::set<std::uint32_t> streams;
  for (int k = 0; k < 40 && streams.size() < 2U; ++k) {
    const Result<TensorList> image = run.pull("small", kSoon);
    require(image.ok(), image.error().message);
    streams.insert(image->front().stamp().stream);
  }
  require(streams.size() == 2U, "both cameras' pictures");
  run.stop();
  Graph tiny = camera(server.url("/camera"));
  tiny.add(nodes::Resize({16, 12, ResizeInterpolation::BoxAverage}));
  tiny.add(nodes::Output());
  require_neat_error([&] { (void)tiny.build(); }, error_codes::kPipelineShape,
                     "a camera's 160x120 NV12 frame");
}

Tensor device(const Tensor& tensor, std::int64_t captured_ns) {
  Stamp stamp;
  stamp.source_time = {captured_ns, ClockId::Monotonic};
  return tensor.dsp().with_stamp(stamp);
}
std::shared_ptr<Node> tensor_of(const std::string& name, const Tensor& of) {
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.shape = of.shape;
  options.dtype = of.dtype;
  return nodes::Input(name, options);
}

// The canvas of pushed features at the places that the Nodes of `find` (behind the camera) find in
// each picture, and with `behind` that Model's results of the canvas: what a second Graph gives for
// the same places, pulled and pushed. A result is of its picture, not of the features used again.
void into_nodes(const std::function<std::shared_ptr<Node>(Graph&, const Graph&)>& find,
                std::int64_t pillars, SimaKernelTarget target, const Model* behind = nullptr) {
  std::vector<std::int8_t> values(static_cast<std::size_t>(pillars) * 16U);
  for (std::size_t k = 0; k < values.size(); ++k) {
    values[k] = static_cast<std::int8_t>(k * 7U % 251U);
  }
  const Tensor features =
      device(Tensor::from_vector(values, {pillars, 16}, TensorMemory::CPU), now_ns());
  const Tensor count =
      device(Tensor::from_vector(std::vector<std::int32_t>{static_cast<std::int32_t>(pillars)}, {1},
                                 TensorMemory::CPU),
             now_ns());
  SimaPillarScatterOptions scatter;
  scatter.rows = behind ? 480 : 8;
  scatter.columns = behind ? 160 : 8;
  scatter.target = target;
  const auto line_into = [&](Graph& app, const std::shared_ptr<Node>& from) {
    const auto node = nodes::SimaPillarScatter(scatter);
    const auto out = nodes::Output("out", OutputOptions::EveryFrame(4));
    app.connect(from, node);
    if (behind) {
      const Graph inference = behind->inference();
      const Graph results = behind->postprocess();
      app.connect(node, inference).connect(inference, results).connect(results, out);
    } else {
      app.connect(node, out);
    }
  };
  t::ScriptServer server(camera_that(film));
  const auto places = nodes::Output("places");
  const auto pairs =
      nodes::Output("pairs", {.match_within = kLimit,
                              .reuse_last = {{"features", std::chrono::milliseconds::max()},
                                             {"count", std::chrono::milliseconds::max()}}});
  Graph app;
  app.connect(tensor_of("features", features), pairs);
  const std::shared_ptr<Node> last = find(app, camera(server.url("/camera")));
  app.connect(last, nodes::Output("found", OutputOptions::EveryFrame(8)));
  app.connect(last, places).connect(places, pairs).connect(tensor_of("count", count), pairs);
  line_into(app, pairs);
  Run run = app.build();
  require(run.push("features", {features}) && run.push("count", {count}), "push the features");

  Graph alone;
  line_into(alone, nodes::Input("in"));
  std::optional<Run> second;
  std::map<std::int64_t, Tensor> found;
  std::int64_t before = -1;
  for (int k = 0; k < 10; ++k) {
    const Result<TensorList> result = run.pull("out", kSoon);
    require(result.ok(), result.error().message);
    const Stamp& stamp = result->front().stamp();
    require(stamp.frame_id > before && captured(result->front()) > captured(features),
            "a later picture's number and time: " + std::to_string(stamp.frame_id) + " after " +
                std::to_string(before) + ", stream " + stamp.stream_name + ", " +
                std::to_string(captured(result->front()) - captured(features)) + " ns later");
    before = stamp.frame_id;
    while (!found.contains(before)) {
      const Result<TensorList> next = run.pull("found", kSoon);
      require(next.ok(), next.error().message);
      found.insert_or_assign(next->front().stamp().frame_id, next->front());
    }
    require(captured(found.at(before)) == captured(result->front()), "the picture's time");
    const TensorList frame{features, found.at(before).dsp(), count};
    if (!second) {
      second.emplace(alone.build(frame));
    }
    require(second->push("in", frame), second->last_error());
    const Result<TensorList> expected = second->pull("out", kSoon);
    require(expected.ok(), expected.error().message);
    require(result->size() == expected->size(), "the tensors that two Graphs give");
    for (std::size_t i = 0; i < result->size(); ++i) {
      require((*result)[i].copy_payload_bytes() == (*expected)[i].copy_payload_bytes(),
              "picture " + std::to_string(before) + ": the bytes that two Graphs give");
    }
  }
}

// The largest channel of each pixel of a small picture, as places: BGR 40, 120, 200 is (2, 2).
std::shared_ptr<Node> places_of_a_picture(Graph& app, const Graph& source) {
  const auto color = nodes::ColorConvert({.output_format = ImageFormat::BGR});
  const auto small = nodes::Resize({.width = 2, .height = 5});
  const auto largest = nodes::SimaArgMax({});
  app.connect(source, color).connect(color, small).connect(small, largest);
  return largest;
}

// The same with a Model behind the match; and a Model in front of it, where the program of
// `package` writes one buffer: its result is places of 8 scores each, two for a place.
void models_around_a_match(const std::string& package) {
  const sima_test::Program program(package);
  Model::Options tensor;
  tensor.preprocess.kind = InputKind::Tensor;
  const Model reads(sima_test::program_package("canvas", {"canvas", {1, 480, 160, 16}}, program),
                    tensor);
  if (program.outputs.size() != 1U) {
    std::cout << "[INFO] the Model's program writes " << program.outputs.size()
              << " buffers: the places in front of the match are the picture's\n";
    into_nodes(places_of_a_picture, 5, SimaKernelTarget::DSP, &reads);
    return;
  }
  Model::Options image;
  image.preprocess.kind = InputKind::Image;
  image.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
  const Model finds(sima_test::program_package("places", {"image", {1, 640, 640, 3}}, program),
                    image);
  into_nodes(
      [&finds](Graph& app, const Graph& source) -> std::shared_ptr<Node> {
        const Graph preprocess = finds.preprocess();
        const Graph inference = finds.inference();
        const auto largest = nodes::SimaArgMax({});
        app.connect(source, preprocess).connect(preprocess, inference);
        app.connect(inference, largest);
        return largest;
      },
      program.outputs.front() / 32, SimaKernelTarget::DSP, &reads);
}

// `decoded`: the Model gives its boxes, one tensor; else its heads, several. `options_of_scene`:
// match_within = 0, or a Combine, which gives the same.
void a_model_behind_the_camera(const std::string& package, bool decoded,
                               const OutputOptions& options_of_scene) {
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
  if (decoded) {
    options.decode_type = BoxDecodeType::YoloV8;
    options.score_threshold = 0.5F;
    options.top_k = 100;
  }
  const Model model(package, options);
  t::ScriptServer server(camera_that(film));
  const Graph source = camera(server.url("/camera"));
  const auto frames = nodes::Output("frames");
  const auto objects = nodes::Output("objects");
  const auto scene = nodes::Output("scene", options_of_scene);
  Graph app;
  app.connect(source, frames).connect(frames, scene);
  app.connect(source, model).connect(model, objects).connect(objects, scene);
  Run run = app.build();
  for (int k = 0; k < 10; ++k) {
    const Result<TensorList> result = run.pull("scene", kSoon);
    require(result.ok(), result.error().message);
    require(captured(result["frames"]) == captured(result["objects"]),
            "a frame and the Model's result of that frame");
    require(result["frames"].stamp().frame_id == result["objects"].stamp().frame_id, "its number");
    const Tensor& objects_of = result["objects"];
    require(objects_of.is_record() == !decoded, "several tensors are one record");
    for (const std::string& name : objects_of.field_names()) {
      require(captured(objects_of[name]) == captured(result["frames"]), "a tensor by its name");
    }
  }
  Sample bundle;
  PullError error;
  require(run.pull("scene", static_cast<int>(kSoon / 1ms), bundle, &error) == PullStatus::Ok,
          error.message);
  require(bundle.fields.size() == 2U && bundle.fields[0].pts_ns == bundle.fields[1].pts_ns,
          "a Bundle of the frame and its result");
  require(options_of_scene.combine_policy == CombinePolicy::None ||
              bundle.pts_ns == bundle.fields[0].pts_ns,
          "a Combine's Bundle has the frame's time");
}

void a_slow_program(const std::string& package) {
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
  const Model model(package, options);
  t::ScriptServer server(camera_that(film));
  Graph app;
  app.connect(camera(server.url("/camera")), model);
  app.connect(model, nodes::Output("objects", OutputOptions::EveryFrame(1)));
  std::mutex mutex;
  std::int64_t newest = 0; // of the last result: when its frame was captured
  Run run = app.build();
  run.on_output("objects", [&](const TensorList& objects) {
    const std::lock_guard lock(mutex);
    newest = captured(objects.front());
  });
  for (int k = 0; k < 2; ++k) {
    const std::int64_t busy_since = now_ns();
    std::this_thread::sleep_for(3s);
    const std::lock_guard lock(mutex);
    require(newest > busy_since + 1'000'000'000, "a result of a frame captured meanwhile");
  }
}

Model two_images(const std::string& package, InputKind kind) {
  Model::Options options;
  options.preprocess.kind = kind;
  if (kind == InputKind::Image) {
    options.preprocess.normalize.enable = AutoFlag::On; // pixels / 255
    options.preprocess.resize.enable = AutoFlag::On;
    options.preprocess.resize.mode = ResizeMode::Stretch;
  }
  return Model(package, options);
}

// Two images of their inputs' sizes, pushed each into its Input, give what their pixels give as
// ready tensors that Model::build takes together; each in the other's place, resized, they do not.
void the_bytes_of_ready_tensors(const std::string& package) {
  Model ready = two_images(package, InputKind::Tensor);
  Model model = two_images(package, InputKind::Image);
  const std::vector<std::string> names = ready.graph().inputs();
  Stamp stamp;
  stamp.source_time = {1000, ClockId::Monotonic};
  std::vector<InputOptions> declared(2);
  TensorList images;
  TensorList tensors;
  for (std::size_t i = 0; i < 2U; ++i) {
    const std::vector<std::int64_t> shape = ready.input_specs().at(i).shape;
    declared[i].payload_type = PayloadType::Image;
    declared[i].format = FormatTag::RGB;
    declared[i].height = static_cast<int>(shape.at(1));
    declared[i].width = static_cast<int>(shape.at(2));
    cv::Mat pixels(declared[i].height, declared[i].width, CV_8UC3);
    std::vector<float> values;
    for (int k = 0; k < declared[i].height * declared[i].width * 3; ++k) {
      pixels.data[k] = static_cast<std::uint8_t>(k * (3U + i) + (k / 97) * 31U);
      values.push_back(static_cast<float>(pixels.data[k]) / 255.0F);
    }
    images.push_back(Tensor::from_cv_mat(pixels, ImageSpec::PixelFormat::RGB, TensorMemory::DSP)
                         .with_stamp(stamp));
    tensors.push_back(Tensor::from_vector(values, shape, TensorMemory::DSP));
  }
  const TensorList expected = ready.run(tensors, static_cast<int>(kSoon / 1ms));
  for (const bool swapped : {false, true}) {
    const Graph graph = model.graph({.match_within = 0ms});
    Graph app;
    for (const std::size_t i : {0U, 1U}) {
      app.connect(nodes::Input(names.at(i), declared[swapped ? 1U - i : i]), graph);
    }
    Run run = app.connect(graph, nodes::Output("both")).build();
    for (const std::size_t i : {0U, 1U}) {
      require(run.push(names[i], {images[swapped ? 1U - i : i]}), "push an image");
    }
    const Result<TensorList> both = run.pull("both", kSoon);
    require(both.ok(), both.error().message);
    const bool same = std::ranges::equal(*both, expected, {}, &Tensor::copy_payload_bytes,
                                         &Tensor::copy_payload_bytes);
    require(same != swapped, swapped ? "swapped" : "byte for byte");
  }
}

// `left` and `right` into the Model of two images.
Graph stereo(const Model& model, const Graph& left, const Graph& right,
             std::chrono::milliseconds within = kLimit) {
  const Graph graph = model.graph({.match_within = within});
  const auto at_left = nodes::Output("left");
  const auto at_right = nodes::Output("right");
  Graph app;
  app.connect(left, at_left).connect(at_left, graph);
  app.connect(right, at_right).connect(at_right, graph);
  app.connect(graph, nodes::Output("both", OutputOptions::EveryFrame(1)));
  return app;
}

// Two cameras; the right one goes and comes back.
void two_cameras(const Model& model) {
  std::atomic<bool> missed{false};
  std::vector<t::ScriptStep> steps = camera_that([](t::ScriptStream& stream) {
    film_of(stream, 40);
    stream.close();
  });
  for (t::ScriptStep& step : camera_that([&missed](t::ScriptStream& stream) {
         for (int k = 0; k < 30 && !missed; ++k) {
           (void)stream.sleep(50ms);
         }
         film(stream);
       })) {
    steps.push_back(std::move(step));
  }
  t::ScriptServer at_left(camera_that(film));
  t::ScriptServer at_right(std::move(steps));
  const Graph left = camera(at_left.url("/left"));
  const Graph right = camera(at_right.url("/right"), 1);
  Graph app = stereo(model, left, right);
  app.connect(left, nodes::Output("left frames")).connect(right, nodes::Output("right frames"));
  Run run = app.build();
  std::vector<std::int64_t> lefts;
  std::vector<std::int64_t> rights;
  const auto see = [&run](const char* name, std::vector<std::int64_t>& into) {
    while (const Result<TensorList> frame = run.pull(name, 0ms)) {
      into.push_back(captured(frame->front()));
    }
  };
  constexpr std::int64_t kApart = std::chrono::nanoseconds(kLimit).count();
  int results = 0;
  while (!missed || results < 20) {
    const Result<TensorList> both = run.pull("both", missed ? 30000ms : 400ms);
    see("left frames", lefts);
    see("right frames", rights);
    if (!both) {
      require(!missed && results >= 10, "pairs until the camera went: " + both.error().message);
      require_contains(both.error().message, "\"right\" gave its last item", "which camera went");
      missed = true;
      results = 0;
      continue;
    }
    ++results;
    const std::int64_t older = captured(both->front()); // of the two frames
    for (const std::vector<std::int64_t>* frames : {&lefts, &rights}) {
      require(std::ranges::any_of(
                  *frames, [&](std::int64_t at) { return at >= older && at <= older + kApart; }),
              "both frames within the limit");
    }
  }
}

void a_pair_that_ends(const Model& model) {
  t::ScriptServer left(camera_that(film));
  t::ScriptServer right(camera_that([](t::ScriptStream& stream) {
    film_of(stream, 5);
    stream.close();
  }));
  Run run = stereo(model, camera(left.url("/left")), camera(right.url("/right"))).build();
  Result<TensorList> end = run.pull("both", kSoon);
  while (end.ok()) {
    end = run.pull("both", kSoon);
  }
  require(end.status() == PullStatus::Closed, "closed: " + end.error().message);
  require_contains(end.error().message, "\"right\" ended: RTSP source ", "by its name");
}

void stops_under_load(const Model& model) {
  std::ptrdiff_t after_first = 0;
  for (int k = 0; k < 10; ++k) {
    {
      t::ScriptServer left(camera_that(film));
      t::ScriptServer right(camera_that(film));
      Run run = stereo(model, camera(left.url("/left")), camera(right.url("/right"))).build();
      const Result<TensorList> held = run.pull("both", kSoon);
      require(held.ok(), held.error().message);
      std::this_thread::sleep_for(200ms); // nobody pulls: the results wait, and the frames
      run.stop();
      require(!held->front().copy_payload_bytes().empty(), "a result outlives the stop");
    }
    const std::ptrdiff_t open = std::ranges::count_if(
        std::filesystem::directory_iterator("/proc/self/fd"), [](const auto& fd) {
          std::error_code gone;
          return read_symlink(fd.path(), gone).string().find("dmabuf") != std::string::npos;
        });
    after_first = k == 0 ? open : after_first;
    require(open <= after_first, "every buffer is back");
  }
}

// The frames of one camera have a time each: a limit of 0 pairs a frame with itself alone.
void one_camera_into_both(const Model& model) {
  t::ScriptServer server(camera_that(film));
  const Graph source = camera(server.url("/camera"));
  Run run = stereo(model, source, source, 0ms).build();
  std::int64_t before = -1;
  for (int k = 0; k < 10; ++k) {
    const Result<TensorList> both = run.pull("both", kSoon);
    require(both.ok(), both.error().message);
    require(both->front().stamp().frame_id > before, "the next frame");
    before = both->front().stamp().frame_id;
  }
}

} // namespace

RUN_BACKEND_TEST(
    "unit_dataflow_camera_match_test", ([&] {
      require(sima_test::on_dataflow(), "run with --backend=dataflow");
      if (std::find(argv + 1, argv + argc, std::string_view("--model")) != argv + argc) {
        const std::string package = sima_test::resolve_yolov8s_tar();
        require(!package.empty(), "--model needs a YOLOv8 package");
        a_model_behind_the_camera(package, /*decoded=*/true, {.match_within = 0ms});
        a_model_behind_the_camera(package, /*decoded=*/false, {.match_within = 0ms});
        a_slow_program(package);
        models_around_a_match(package);
        {
          Model::Options options;
          options.preprocess.kind = InputKind::Image;
          options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
          const Model model(package, options);
          t::ScriptServer server(camera_that(film_of_40));
          a_late_program(camera(server.url("/camera")), &model);
        }
        for (const CombinePolicy policy : {CombinePolicy::ByFrame, CombinePolicy::ByPts}) {
          a_model_behind_the_camera(package, /*decoded=*/true, {.combine_policy = policy});
        }
        if (const char* images = std::getenv("SIMA_TEST_TWO_IMAGES_PACKAGE")) {
          the_bytes_of_ready_tensors(images);
          const Model model = two_images(images, InputKind::Image);
          two_cameras(model);
          a_pair_that_ends(model);
          stops_under_load(model);
          one_camera_into_both(model);
        } else {
          std::cout << "[SKIP] a Model of two images: no SIMA_TEST_TWO_IMAGES_PACKAGE\n";
        }
        return;
      }
      what_meets();
      a_combine(CombinePolicy::ByFrame);
      a_combine(CombinePolicy::ByPts);
      a_limit();
      a_limited_match();
      b_frames();
      nobody_pulls();
      a_silent_camera();
      a_camera_that_ends();
      for (const SimaKernelTarget target : {SimaKernelTarget::CPU, SimaKernelTarget::DSP}) {
        into_nodes(places_of_a_picture, 5, target);
      }
      image_nodes();
      a_camera_away();
      t::ScriptServer server(camera_that(film_of_40));
      a_late_program(camera(server.url("/camera")));
    }));
