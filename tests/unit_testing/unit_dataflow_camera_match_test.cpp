// Matching by capture time on the Dataflow backend with a camera as a branch, on the public API: an
// RTSP Motion JPEG camera on 127.0.0.1 (the runtime's scripted server) beside pushed Inputs.
//
//   what meets        frames and pushed items at most the limit apart, no frame twice; two matches
//                     of one camera; the camera's own Output beside them
//   nobody pulls      a match whose Output is full does not hold the camera, and stop() ends a pull
//   the times         an item on another clock is refused before the first frame came
//   what a pull says  the silent branch by its name; the branch whose end ended the match
//   a camera away     lost and back: the match goes on; not there at the build: its error
//   a Model           with --model, and nothing else then: a frame and the Model's result of it,
//                     its boxes or its heads (one record), of the YOLOv8 package in SIMA_YOLO_TAR;
//                     a slow program that keeps the last result Run::on_output gives has a new one
//
// The camera is decoded, so it runs where the decoder is. Registered twice: the rows without a
// Model, and --model as an end-to-end test, which fails without its package.

#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "asset_utils.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include "support/rtsp_script_server.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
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

// What a camera sends once it plays: 20 frames a second.
void film(t::ScriptStream& stream) {
  const std::string scan = jpeg_scan();
  for (std::uint32_t k = 1; stream.send(rtp_jpeg(k, scan)) && stream.sleep(50ms); ++k) {
  }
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
        for (const CombinePolicy policy : {CombinePolicy::ByFrame, CombinePolicy::ByPts}) {
          a_model_behind_the_camera(package, /*decoded=*/true, {.combine_policy = policy});
        }
        return;
      }
      what_meets();
      nobody_pulls();
      a_silent_camera();
      a_camera_that_ends();
      a_camera_away();
    }));
