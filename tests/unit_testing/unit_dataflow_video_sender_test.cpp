// A camera's frames sent as H.264 over RTP/UDP on the Dataflow backend, on the public API: an RTSP
// Motion JPEG camera on 127.0.0.1 (the runtime's scripted server) into groups::VideoSender, and a
// socket of the test as the receiver.
//
//   levels        the level that frames are encoded with, per size and rate
//   alone         a graph with a sender and no Output: whole pictures arrive, the first one with
//                 its parameter sets; nothing to pull; no error while it runs and after its stop
//   beside        an Output, and a second sender to the same address behind a Queue: the Output's
//                 frames as without them
//   a slow Output a program that does not pull its Output holds its frames, and the sender goes on
//   counted       a camera faster than the encoder: each frame arrives or is in outputs_dropped
//   a camera away a camera that goes, for good or to come back, is told by the Run's events and is
//                 no error of the Run
//   refused       a stated size that is not the camera's; a receiver whose name nobody knows
//   again         started and stopped several times
//   pushed        NV12 frames of the program's, of each size: whole pictures at the times that the
//                 frames state; nothing to pull; a frame of another size takes nothing with it
//   the colour    the stream states what a ColorConvert made of pushed RGB, and nothing of NV12
//   pushed, all   what was pushed before close_input() leaves before a stop, also with nobody there
//   pushed, left  a stop that is given no time ends, and says what did not leave
//   pushed fast   under each overflow policy, a frame arrives at both senders or is counted
//
// The camera is decoded and its frames are encoded, so it runs where both are. The rows of what
// arrives hold on both backends (--backend).

#include "neat/runtime.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/Input.h"
#include "nodes/sima/ImageTransform.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/GraphMetrics.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "pipeline/runtime/DataflowSender.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include "support/rtsp_script_server.h"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <array>
#include <bitset>
#include <chrono>
#include <cstdint>
#include <future>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;
using nodes::groups::VideoSenderOptions;
namespace t = simaai::dataflow::test;

constexpr auto kSoon = 10000ms; // for a frame that is on its way
constexpr int kWidth = 640;
constexpr int kHeight = 480;

constexpr int level(int stated, int width, int height, int fps) {
  return runtime::dataflow_sender_level(static_cast<std::uint8_t>(stated),
                                        static_cast<std::uint32_t>(width),
                                        static_cast<std::uint32_t>(height), fps);
}
static_assert(level(40, 1920, 1080, 30) == 40 && level(40, 1920, 1080, 31) == 42);
static_assert(level(40, 1920, 1080, 60) == 42 && level(40, 1920, 1080, 61) == 51);
static_assert(level(40, 1920, 1080, 90) == 51 && level(40, 1920, 1080, 91) == 52);
static_assert(level(40, 1280, 720, 60) == 40 && level(40, 1280, 720, 61) == 42);
static_assert(level(40, 1280, 720, 120) == 42 && level(40, 1280, 720, 121) == 50);
static_assert(level(51, 1920, 1080, 30) == 51 && level(41, 640, 480, 200) == 41);

// The layout that the encoder reads: the pitch, the rows in front of the chroma plane, the size.
constexpr bool laid_out(std::uint32_t width, std::uint32_t height, std::uint32_t pitch,
                        std::uint32_t rows) {
  const runtime::DataflowDecodedFrame f = runtime::dataflow_encoder_frame(width, height);
  return f.pitch == pitch && f.y_offset == 0U && f.uv_offset == std::uint64_t{pitch} * rows &&
         f.bytes == f.uv_offset * 3U / 2U;
}
static_assert(laid_out(800, 600, 832, 600) && laid_out(854, 480, 896, 480));
static_assert(laid_out(1366, 768, 1408, 768) && laid_out(682, 382, 704, 384));
static_assert(laid_out(1920, 1080, 1920, 1080) && laid_out(64, 2, 64, 8));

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

// `pictures` pictures, each in one RTP packet, interleaved on channel 0, one every `gap`.
void film(t::ScriptStream& stream, std::uint32_t pictures, std::chrono::milliseconds gap,
          bool then_hold = true) {
  const std::string scan = jpeg_scan();
  for (std::uint32_t k = 1; k <= pictures; ++k) {
    const std::string packet = std::string("\x80\x9a", 2) + big_endian(k & 0xffffU, 2) +
                               big_endian(k * 4500U, 4) + std::string("\x51\x57\xA1\x1E", 4) +
                               std::string("\0\0\0\0\x01\x50", 6) + static_cast<char>(kWidth / 8) +
                               static_cast<char>(kHeight / 8) + scan;
    if (!stream.send(std::string("$\0", 2) +
                     big_endian(static_cast<std::uint32_t>(packet.size()), 2) + packet) ||
        !stream.sleep(gap)) {
      return;
    }
  }
  if (then_hold) {
    stream.hold();
  }
}

std::vector<t::ScriptStep> camera_steps(std::uint32_t pictures = UINT32_MAX,
                                        std::chrono::milliseconds gap = 50ms) {
  const auto reply = [](const std::string& headers, const std::string& body = {}) {
    return "RTSP/1.0 200 OK\r\nCSeq: {cseq}\r\n" + headers +
           (body.empty() ? "" : "Content-Length: " + std::to_string(body.size()) + "\r\n") +
           "\r\n" + body;
  };
  std::vector<t::ScriptStep> steps = {
      {"OPTIONS", reply("Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"), "", false, ""},
      {"DESCRIBE",
       reply("Content-Type: application/sdp\r\n",
             "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 26\r\n"
             "a=rtpmap:26 JPEG/90000\r\na=framerate:20\r\na=control:stream=0\r\n"),
       "", false, ""},
      {"SETUP",
       reply("Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: s1;timeout=60\r\n"), "",
       false, ""},
      {"PLAY", reply("Session: s1\r\n"), "", false, ""}};
  steps.back().stream = [=](t::ScriptStream& stream) { film(stream, pictures, gap); };
  return steps;
}

Graph camera(const t::ScriptServer& server, int reconnect_every_s = 0, bool may_drop = true) {
  nodes::groups::RtspDecodedInputOptions options;
  options.url = server.url("/camera");
  options.codec = nodes::groups::RtspCodec::MJPEG;
  options.reconnect_interval_sec = reconnect_every_s;
  options.drop_on_latency = may_drop;
  return nodes::groups::RtspDecodedInput(options);
}

// A receiver on 127.0.0.1, and what its packets say.
class Receiver {
public:
  Receiver() : fd_(::socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0)) {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const timeval wait{.tv_sec = kSoon.count() / 1000, .tv_usec = 0};
    socklen_t len = sizeof(a);
    require(fd_ >= 0 && ::bind(fd_, reinterpret_cast<sockaddr*>(&a), len) == 0 &&
                ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait)) == 0 &&
                ::getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len) == 0,
            "a receiver on 127.0.0.1");
    port_ = ntohs(a.sin_port);
  }
  Receiver(const Receiver&) = delete;
  Receiver& operator=(const Receiver&) = delete;
  ~Receiver() {
    ::close(fd_);
  }

  // A sender to this receiver.
  Graph sender(VideoSenderOptions options = VideoSenderOptions::FromRaw({.fps = 20})) const {
    options.host = "127.0.0.1";
    options.video_port_base = port_;
    return nodes::groups::VideoSender(options);
  }

  struct Picture {
    std::uint32_t source = 0;
    std::uint32_t time = 0;
    std::set<int> units; // the NAL unit types in it
    std::string sps;     // its sequence parameter set
  };
  // The next picture, whole: its packets in their order and with one time, the last one marked.
  Picture next() {
    Picture picture;
    for (bool first = true;; first = false) {
      std::array<std::uint8_t, 2048> p{};
      const ssize_t size = ::recv(fd_, p.data(), p.size(), 0);
      require(size > 13, "a packet of the sender");
      const auto word = [&p](std::size_t at) {
        return std::uint32_t{p[at]} << 24U | std::uint32_t{p[at + 1]} << 16U |
               std::uint32_t{p[at + 2]} << 8U | p[at + 3];
      };
      const std::uint32_t sequence = word(0) & 0xffffU;
      require((p[0] >> 6U) == 2U && (p[1] & 0x7fU) == 96U, "RTP of payload type 96");
      require(first || (word(4) == picture.time && sequence == ((sequence_ + 1U) & 0xffffU)),
              "the packets of one picture, in order");
      sequence_ = sequence;
      picture.time = word(4);
      picture.source = word(8);
      const int type = p[12] & 0x1f;
      for (std::size_t at = 13; type == 24 && at + 2 < static_cast<std::size_t>(size);) {
        const std::size_t length = std::size_t{p[at]} << 8U | p[at + 1];
        picture.units.insert(p[at + 2] & 0x1f); // several units in one packet
        if ((p[at + 2] & 0x1f) == 7) {
          picture.sps.assign(p.begin() + at + 2, p.begin() + at + 2 + length);
        }
        at += 2U + length;
      }
      if (type != 24) {
        picture.units.insert(type == 28 ? p[13] & 0x1f : type);
      }
      if (type == 7) {
        picture.sps.assign(p.begin() + 12, p.begin() + size);
      }
      if ((p[1] & 0x80U) != 0U) {
        return picture;
      }
    }
  }

  // The pictures that come until none did for `quiet`.
  std::size_t count_until(std::chrono::seconds quiet) const {
    const timeval wait{.tv_sec = quiet.count(), .tv_usec = 0};
    require(::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &wait, sizeof(wait)) == 0, "a time limit");
    std::array<std::uint8_t, 2048> p{};
    std::size_t pictures = 0;
    while (::recv(fd_, p.data(), p.size(), 0) > 0) {
      pictures += p[1] >> 7U; // the last packet of a picture
    }
    return pictures;
  }
  // The stream of the next packet, when several come here.
  std::uint32_t next_source() const {
    std::array<std::uint8_t, 2048> p{};
    require(::recv(fd_, p.data(), p.size(), 0) > 12, "a packet of a sender");
    return std::uint32_t{p[8]} << 24U | std::uint32_t{p[9]} << 16U | std::uint32_t{p[10]} << 8U |
           p[11];
  }

private:
  int fd_ = -1;
  std::uint16_t port_ = 0;
  std::uint32_t sequence_ = 0;
};

// The steps that a Run's nodes have a time for (GraphNodeMetrics::elements).
std::multiset<std::string> steps(const Run& run) {
  std::multiset<std::string> names;
  for (const GraphNodeMetrics& node : build_graph_metrics_report_run_lifetime(run).node_metrics) {
    for (const GraphElementMetrics& element : node.elements) {
      names.insert(element.name);
    }
  }
  return names;
}

void alone() {
  t::ScriptServer server(camera_steps());
  Receiver receiver;
  Graph g;
  g.connect(camera(server), receiver.sender());
  Run run = g.build();
  const Receiver::Picture first = receiver.next();
  require(first.units.contains(7) && first.units.contains(8) && first.units.contains(5),
          "the stream starts with its parameter sets and a key picture");
  std::uint32_t before = first.time;
  for (int k = 0; k < 20; ++k) {
    const Receiver::Picture picture = receiver.next();
    const std::uint32_t step = picture.time - before; // of the RTP clock, 90 kHz
    require(picture.source == first.source && step > 0U && step < 90'000U * 10U,
            "one stream, each picture later than the one before: " + std::to_string(step));
    before = picture.time;
  }
  require(run.running() && run.last_error().empty(), "it runs: " + run.last_error());
  if (backend() == RunBackend::Dataflow) {
    const Result<TensorList> nothing = run.pull(0ms);
    require(nothing.status() == PullStatus::Error, "nothing to pull");
    require_contains(nothing.error().message, "this graph has no Output, only video senders",
                     "nothing to pull");
  }
  run.stop();
  require(!run.running() && run.last_error().empty(), "a stop is no error: " + run.last_error());
}

void beside() {
  t::ScriptServer server(camera_steps());
  Receiver receiver;
  const Graph source = camera(server);
  Graph queued;
  queued.add(nodes::Queue(QueueOptions{2, OverflowPolicy::KeepLatest}));
  queued.add(receiver.sender());
  Graph g;
  g.connect(source, nodes::Output("frames"));
  g.connect(source, receiver.sender());
  g.connect(source, queued);
  Run run = g.build();
  std::int64_t before = 0;
  for (int k = 0; k < 20; ++k) {
    const Result<TensorList> frame = run.pull("frames", kSoon);
    require(frame.ok(), "the camera's own Output: " + frame.error().message);
    require(frame->front().is_nv12() && frame->front().width() == kWidth &&
                frame->front().height() == kHeight &&
                frame->front().stamp().source_time.ns > before,
            "the camera's frames, in their order");
    before = frame->front().stamp().source_time.ns;
  }
  std::set<std::uint32_t> streams;
  for (int k = 0; k < 1000 && streams.size() < 2U; ++k) {
    streams.insert(receiver.next_source());
  }
  require(streams.size() == 2U, "two streams at one address");
  if (backend() == RunBackend::Dataflow) {
    require(steps(run) == std::multiset<std::string>{"decoding", "encoding and sending",
                                                     "encoding and sending"},
            "a time for the decoder and for each sender");
  }
  run.stop();
  require(run.last_error().empty(), "a stop is no error: " + run.last_error());
}

void a_slow_output() {
  t::ScriptServer server(camera_steps());
  Receiver receiver;
  const Graph source = camera(server);
  Graph g;
  g.connect(source, nodes::Output("newest", OutputOptions::Latest()));
  g.connect(source, receiver.sender());
  Run run = g.build();
  for (int k = 0; k < 40; ++k) {
    (void)receiver.next();
  }
  require(run.pull("newest", kSoon).ok(), "the Output's newest frame");
}

void counted() {
  constexpr std::uint32_t kPictures = 100;
  t::ScriptServer server(camera_steps(kPictures, 0ms));
  Receiver receiver;
  Graph g;
  // Every picture reaches the decoder: the source drops none of its own when it is held up.
  g.connect(camera(server, 0, /*may_drop=*/false),
            receiver.sender(VideoSenderOptions::FromRaw({.fps = 20, .num_buffers = 1})));
  Run run = g.build();
  (void)receiver.next();
  const std::size_t arrived = 1U + receiver.count_until(3s);
  const std::uint64_t dropped = run_internal::stats(run).outputs_dropped;
  require(arrived + dropped == kPictures, std::to_string(arrived) +
                                              " of the camera's frames arrived and " +
                                              std::to_string(dropped) + " are counted as dropped");
}

void a_camera_away() {
  for (const int reconnect_every_s : {0, 1}) {
    std::vector<t::ScriptStep> steps = camera_steps();
    steps.back().stream = [](t::ScriptStream& stream) {
      film(stream, 5, 50ms, /*then_hold=*/false);
      stream.close();
    };
    if (reconnect_every_s > 0) { // the camera again, on its next connection
      for (const t::ScriptStep& step : camera_steps()) {
        steps.push_back(step);
      }
    }
    t::ScriptServer server(std::move(steps));
    Receiver receiver;
    Graph g;
    g.connect(camera(server, reconnect_every_s), receiver.sender());
    Run run = g.build();
    (void)receiver.next();
    std::optional<SourceEvent> event;
    for (int k = 0; k < 1000 && !event; ++k) {
      event = run.poll_source_event();
      std::this_thread::sleep_for(10ms);
    }
    require(event && event->status == (reconnect_every_s == 0 ? SourceStatus::Disconnected
                                                              : SourceStatus::Reconnecting),
            "the camera's event");
    for (int k = 0; k < 5 && reconnect_every_s > 0; ++k) {
      (void)receiver.next(); // the fifth, at the latest, is of the second connection
    }
    require(run.last_error().empty(), "no error of the Run: " + run.last_error());
    run.stop();
    require(run.last_error().empty(), "nor after its stop: " + run.last_error());
  }
}

void refused() {
  t::ScriptServer server(camera_steps());
  const Receiver receiver;
  Graph stated;
  stated.connect(camera(server),
                 receiver.sender(VideoSenderOptions::H264RtpUdpFromRaw(1280, 720, 20)));
  require_neat_error([&] { (void)stated.build(); }, error_codes::kMediaCaps,
                     "states 1280x720 frames, and its frames are 640x480");
  t::ScriptServer other(camera_steps());
  VideoSenderOptions nowhere = VideoSenderOptions::FromRaw({});
  nowhere.host = "nowhere.invalid";
  Graph unknown;
  unknown.connect(camera(other), nodes::groups::VideoSender(nowhere));
  std::string what;
  try {
    (void)unknown.build();
  } catch (const NeatError& e) {
    what = e.what();
  }
  require_contains(what, "Graph::build: VideoSender to nowhere.invalid:9000: ", "by its name");
}

void again() {
  for (int k = 0; k < 5; ++k) {
    t::ScriptServer server(camera_steps());
    Receiver receiver;
    Graph g;
    g.connect(camera(server), receiver.sender());
    Run run = g.build();
    require(receiver.next().units.contains(5), "each run starts with a key picture");
  }
}

// A frame of the program's, at `pts_ms` when that is stated.
Sample frame(int width, int height, std::int64_t pts_ms = -1, bool rgb = false) {
  Sample out;
  out.kind = SampleKind::TensorSet;
  out.tensors = {rgb ? from_cv_mat(cv::Mat(height, width, CV_8UC3, cv::Scalar(200, 90, 30)),
                                   ImageSpec::PixelFormat::RGB, TensorMemory::CPU)
                     : make_nv12_tensor(width, height, 128)};
  out.pts_ns = pts_ms < 0 ? -1 : pts_ms * 1'000'000;
  return out;
}

Graph pushes(const Graph& sender, const Graph* second = nullptr, bool rgb = false) {
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = rgb ? FormatTag::RGB : FormatTag::NV12;
  if (backend() == RunBackend::GStreamer) {
    options.fps_n = 20; // the sender's: GStreamer converts no frames of an unstated rate to it
  }
  const auto input = nodes::Input("frames", options);
  Graph g;
  g.connect(input, sender);
  if (second) {
    g.connect(input, *second);
  }
  return g;
}

void pushed() {
  for (const auto& [width, height, rgb] : {std::tuple{800, 600, false},
                                           {854, 480, false},
                                           {1366, 768, false},
                                           {682, 382, false},
                                           {1920, 1080, false},
                                           {854, 480, true},
                                           {1280, 720, true}}) {
    const std::string size =
        std::to_string(width) + "x" + std::to_string(height) + (rgb ? " RGB" : "");
    Receiver receiver;
    Run run = pushes(receiver.sender(), nullptr, rgb).build(frame(width, height, -1, rgb).tensors);
    require(!run.can_pull() && run.can_push(), size + ": it takes frames and gives none");
    std::vector<std::uint32_t> times;
    const auto send = [&](std::int64_t pts_ms) {
      require(run.push("frames", frame(width, height, pts_ms, rgb)), size + ": a push");
      const Receiver::Picture picture = receiver.next();
      require(!times.empty() || picture.units.contains(5), size + ": a key picture first");
      times.push_back(picture.time);
    };
    for (const std::int64_t pts_ms : {1000, 1040, 1040, 1100, 1050}) {
      send(pts_ms);
    }
    require(times[1] - times[0] == 3600U && times[3] - times[0] == 9000U &&
                times[4] - times[0] == 4500U,
            size + ": the frames' own times, of 90 kHz, also one that goes back");
    if (backend() == RunBackend::Dataflow) {
      require(times[0] == 90'000U && times[2] == times[1] + 1U, size + ": each its own time");
      // Without a time of its own a frame has the Run's: how long it takes frames.
      for (const std::int64_t pts_ms :
           {std::int64_t{-1}, std::int64_t{3'600'000}, std::int64_t{-1}}) {
        send(pts_ms);
      }
      require(times[6] == 324'000'000U && times[5] < times[7] && times[7] < times[6],
              size + ": the Run's time, a frame's, and the Run's again");
      require_neat_error([&] { (void)run.push("frames", frame(width - 2, height, -1, rgb)); },
                         error_codes::kInputShape,
                         rgb ? "its size is fixed for a Run"
                             : "was bound to by its seed or first push");
      send(3'600'040);
      require(times.back() == 324'003'600U, size + ": and goes on");
      const Result<TensorList> nothing = run.pull(0ms);
      require(nothing.status() == PullStatus::Error, size + ": nothing to pull");
      require_contains(nothing.error().message, "this graph has no Output, only video senders",
                       size + ": nothing to pull");
    }
    run.stop();
    require(run.last_error().empty(), size + ": " + run.last_error());
  }
}

void the_colour() {
  Receiver receiver;
  const Graph sender = receiver.sender();
  Graph own;
  own.add(nodes::ColorConvert({.output_format = ImageFormat::NV12,
                               .color = {.matrix = ImageColorMatrix::Bt601},
                               .surface = ImageSurfaceLayout::EncoderNv12}));
  own.add(sender);
  for (const auto& [line, height, rgb, matrix] : {std::tuple{&sender, 480, true, 6},
                                                  {&sender, 720, true, 1},
                                                  {&own, 720, true, 6},
                                                  {&sender, 720, false, 0}}) {
    Run run = pushes(*line, nullptr, rgb).build();
    MeasureScope measured = run.start_measurement();
    require(run.push("frames", frame(1280, height, -1, rgb)), "a push");
    std::string bits;
    for (const char byte : receiver.next().sps) {
      bits += std::bitset<8>(static_cast<unsigned char>(byte)).to_string();
    }
    for (const int stated : {1, 6}) { // full range, described: primaries, transfer, matrix
      const std::string one = std::bitset<8>(static_cast<unsigned>(stated)).to_string();
      const bool found = bits.find("11" + one + one + one) != std::string::npos;
      require(!bits.empty() && found == (stated == matrix),
              "the colour of " + std::to_string(height));
    }
    require(measured.stop().counters.inputs_pushed == 1U, "a measurement without an Output");
    std::multiset<std::string> expected{"encoding and sending"};
    if (rgb) {
      expected.insert("color conversion");
    }
    require(steps(run) == expected, "a time for the conversion and for the sender");
  }
}

// The pictures that come to `receiver` from now on, counted while they come: none is lost there.
std::future<std::size_t> counting(const Receiver& receiver) {
  return std::async(std::launch::async, [&receiver] { return receiver.count_until(3s); });
}

void pushed_all() {
  constexpr std::size_t kFrames = 60;
  for (const bool there : {true, false}) {
    std::optional<Receiver> receiver(std::in_place);
    Run run = pushes(receiver->sender()).build();
    std::future<std::size_t> pictures;
    if (there) {
      pictures = counting(*receiver);
    } else {
      receiver.reset(); // its port is closed from here on
    }
    for (std::size_t k = 0; k < kFrames; ++k) {
      require(run.push("frames", frame(kWidth, kHeight)), "a push waits for room");
    }
    run.close_input();
    run.stop();
    require(run.last_error().empty(), "no error of the Run: " + run.last_error());
    const RunStats stats = run_internal::stats(run);
    require(stats.inputs_dropped == 0U && stats.outputs_dropped == 0U, "nothing dropped");
    const std::size_t arrived = there ? pictures.get() : kFrames;
    require(arrived == kFrames, std::to_string(arrived) + " of the pushed frames arrived");
  }
}

// A stop whose time is over before everything is sent ends in order and counts what it left. The
// one frame inside the encoder then is not counted: the runtime does not report it.
void pushed_left() {
  constexpr std::size_t kFrames = 30;
  Receiver receiver;
  RunOptions options;
  options.queue_depth = static_cast<int>(kFrames);
  Run run = pushes(receiver.sender(VideoSenderOptions::FromRaw({.fps = 20, .num_buffers = 1})))
                .build(options);
  std::future<std::size_t> pictures = counting(receiver);
  for (std::size_t k = 0; k < kFrames; ++k) {
    require(run.push("frames", frame(1920, 1080)), "a push");
  }
  run.close_input();
  require(setenv("SIMA_PIPELINE_STREAM_STOP_TIMEOUT_MS", "1", 1) == 0, "setenv");
  run.stop();
  require(unsetenv("SIMA_PIPELINE_STREAM_STOP_TIMEOUT_MS") == 0, "unsetenv");
  require(run.last_error().empty(), "no error of the Run: " + run.last_error());
  const std::uint64_t left = run_internal::stats(run).outputs_dropped;
  const std::size_t arrived = pictures.get();
  require(arrived + left == kFrames || arrived + left + 1U == kFrames,
          std::to_string(arrived) + " arrived and " + std::to_string(left) + " were left");
}

void pushed_fast() {
  constexpr std::size_t kFrames = 100;
  for (const OverflowPolicy policy :
       {OverflowPolicy::Block, OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
    for (const std::size_t senders : {1U, 2U}) {
      Receiver receiver;
      const auto one = VideoSenderOptions::FromRaw({.fps = 20, .num_buffers = 1});
      const Graph sender = receiver.sender(one);
      const Graph second = receiver.sender(one);
      RunOptions options;
      options.queue_depth = 1;
      options.overflow_policy = policy;
      Run run = pushes(sender, senders == 2U ? &second : nullptr).build(options);
      std::future<std::size_t> pictures = counting(receiver);
      const Sample pushed = frame(kWidth, kHeight);
      std::size_t taken = 0;
      for (std::size_t k = 0; k < kFrames; ++k) {
        taken += run.try_push("frames", pushed) ? 1U : 0U;
      }
      run.close_input();
      run.stop();
      const RunStats stats = run_internal::stats(run);
      const std::size_t arrived = pictures.get();
      const std::string row = std::to_string(senders) + " senders: " + std::to_string(arrived) +
                              " pictures of " + std::to_string(taken) + " frames, dropped " +
                              std::to_string(stats.inputs_dropped) + " and " +
                              std::to_string(stats.outputs_dropped);
      if (senders == 1U) {
        const bool evicts = policy == OverflowPolicy::KeepLatest;
        require(
            arrived + (evicts ? stats.inputs_dropped : 0U) == taken &&
                stats.outputs_dropped == 0U && (!evicts || taken == kFrames) &&
                (policy != OverflowPolicy::DropIncoming || taken + stats.inputs_dropped == kFrames),
            row);
      } else {
        require(arrived <= 2U * taken && (policy != OverflowPolicy::Block || arrived == 2U * taken),
                row);
      }
    }
  }
}

} // namespace

int main(int argc, char** argv) {
  try {
    sima_test::select_backend(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
  return sima_test::run_test("unit_dataflow_video_sender_test", [&] {
    alone();
    std::cout << "[OK] alone\n";
    beside();
    std::cout << "[OK] beside\n";
    a_slow_output();
    std::cout << "[OK] a slow Output\n";
    if (backend() == RunBackend::Dataflow) {
      counted();
      std::cout << "[OK] counted\n";
      a_camera_away();
      std::cout << "[OK] a camera away\n";
      refused();
      std::cout << "[OK] refused\n";
    }
    again();
    std::cout << "[OK] again\n";
    pushed();
    std::cout << "[OK] pushed\n";
    if (backend() == RunBackend::Dataflow) {
      the_colour();
      std::cout << "[OK] the colour\n";
      pushed_all();
      std::cout << "[OK] pushed, all\n";
      pushed_left();
      std::cout << "[OK] pushed, left\n";
      pushed_fast();
      std::cout << "[OK] pushed fast\n";
    }
  });
}
