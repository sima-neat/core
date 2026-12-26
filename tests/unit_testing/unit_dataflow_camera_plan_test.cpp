// A camera graph on the Dataflow backend: which chains of the
// customer's camera nodes the backend recognises, what each option becomes, and every refusal, in
// the one not-carried form with its exact code, subject and fact. Public API only.
//
// A refused build connects to nothing: each URL names a port this process listens on, and the
// listener counts connections. A carried one goes on to the camera, which hangs up: the build
// returns with the camera lost (reconnect off, the default), or pending (an interval and attempts
// left). A URL with a user and a password shows that no text names them.
//
// Rows:
//   shape      chains the backend does not carry: RTP packets to an Output,
//              two cameras, a camera and a public Input, a decoder fed RTP packets, two Queues
//              behind the decoder, two parsers' timers on one stream, a parser in front of the
//              decoder; and the encoded chains it carries: RtspEncodedInput's units to an
//              Output, H264Depacketize then H264ParseAu(-1) to an Output
//   nodes      the GStreamer-only nodes RtspDecodedInputOptions adds (videoconvert, videoscale,
//              a fragment)
//   rates      a VideoRate behind a decoder or a CameraInput, and where it is refused
//   caps       a caps filter right behind the decoder (output_caps, or a CapsRaw of the program's,
//              behind a graphs::Branch of the units too) carried, also in front of a Queue, each
//              value stated or left open and of any memory; one that asks for another format than
//              the decoder's, a second one, one behind a Queue, behind a CameraInput, in front of
//              the decoder or behind a converter refused
//   codecs     H.265 and Motion JPEG chains (NV12; Motion JPEG NV16) carried, to Outputs with or
//              without a decoder beside them; H.265 NV16,
//              Motion JPEG I420, a video conversion behind an NV16 decoder, a
//              SimaDecode of single JPEG images, a decoder or parser of another codec than the
//              depacketizer's, refused
//   options    each option refused, with its text
//   accepted   options that name GStreamer's mechanics, latency_ms = 0 and -5 (rtspsrc
//              takes both), tcp = false and the reconnect options (the runtime's), accepted: the
//              build goes on to the decoder, or (a build with the decoder) to the camera, which
//              hangs up and is lost (pending with an interval and attempts left); a Queue behind
//              the decoder of each overflow policy (what happens to the decoded
//              frames)
//   merge      several cameras into one consumer (GraphLinkPolicy::RealtimeLatestByStream, the
//              composition's own for live fan-in): the customer's default chain
//              (RtspDecodedInput with default options, no Queue behind its decoder) carried for 2
//              and 8 cameras, with explicit caps too, an H.264 and an H.265 camera (each chain
//              its own codec), and a merged camera with an Output of its own; refused before
//              anything connects: an NV12 and an NV16 camera, 65 cameras, different per-stream
//              caps, one stream id twice, a Queue other than KeepLatest behind a merged decoder, an
//              encoded chain into a merge
//   pushed an application's Input joined into the cameras' merge by a plain connect():
//              carried with its NV12 frames declared, after or between the cameras; refused before
//              anything connects without a declared NV12 size, with bounds, as BGR, beside the
//              merge, into Inputs alone, with a camera's stream id, and into a merge of NV16
//              cameras in front of a Model
//   sender     a groups::VideoSender behind the decoder, and the same nodes placed by hand: alone,
//              beside an Output, behind a Queue, per camera of a merge, two to one address, through
//              GraphLinkPolicy::RealtimeLatestByStream; every refusal: other codecs, options of
//              GStreamer's pipeline, options the encoder has not, what is not one line of nodes, a
//              sender fed by two cameras or by NV16 frames
//   forwards   a groups::VideoSender of a camera's own H.264 or H.265 (Passthrough): alone, beside
//              an Output of the units, a decoder or both, behind a Queue or a live link, per
//              camera of a merge as the example programs have it; every refusal: another codec
//              than the camera's, Motion JPEG, sync, decoded frames, pushed units, two cameras
//   file       the video of a file (groups::VideoInputGroup): into Outputs, a Combine, a sender
//              that encodes and a Model, beside a camera, with the group's options, planned up to
//              the opening of the file; every refusal: a converter, a fragment, another format, the
//              file's bytes or its encoded video to a node, a Graph loaded from a file
//   http       an HTTP camera (groups::HttpMjpegDecodedInput): its options, its nodes by hand, its
//              consumers, planned up to the connection; every refusal
//   decoder    a build of libsima_neat with no video decoder on Dataflow refuses the camera's
//              decoder, last, after everything else was checked
//   model      (--model-package, SIMA_TEST_PREPROC_MODEL_PACKAGE or SIMA_YOLO_TAR: a YOLOv8
//              package) the Model's stages behind the decoder are planned before anything
//              connects: an NV12 model goes on to the decoder (also behind a merge of 2 and 8
//              cameras, and of an H.264 and an H.265 camera), a BGR one is refused; a Queue
//              between the Model's stages is refused; a Model that reads neither NV12 nor NV16
//              behind a 4:2:2 Motion JPEG camera (out_format = NV16) is misconfig.media_format; an
//              NV12 or NV16 Model goes on to the decoder behind one or two NV16 cameras and behind
//              a merge of an NV12 and an NV16 camera; a pushed Input of NV12 frames beside NV16
//              cameras is refused (into a Model or an Output);
//              a tap beside a Motion JPEG or an H.265 decoder in front of a Model (a decoder into
//              a Model of its format) goes on to the camera as without the tap; an NV16
//              decoder into an NV12 Model is misconfig.media_format, as without the tap; a USB
//              "MJPEG" camera's JPEGs to an Output beside its SimaDecode, into an NV16 Model, go
//              on to look for the camera; the example programs' graphs of a sender, a Model
//              and their joined debug frames go on to the camera
#include "graphs/Fragments.h"
#include "model/Model.h"
#include "nodes/common/Caps.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "nodes/io/CameraInput.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/VideoTrackSelect.h"
#include "nodes/groups/HttpMjpegDecodedInput.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/groups/VideoInputGroup.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/HttpSource.h"
#include "nodes/io/Input.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/io/UdpOutput.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/rtp/H265Depacketize.h"
#include "nodes/rtp/RTPJpegDepacketize.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Packetize.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/SimaDecode.h"
#include "nodes/sima/SimaEncode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/RealtimeLinkOptions.h"
#include "asset_utils.h"
#include "cli_utils.h"
#include "support/backend_selection.h"
#include "support/graph_validate.h"
#include "test_main.h"
#include "test_utils.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <thread>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <optional>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using nodes::groups::RtspCodec;
using nodes::groups::RtspDecodedInputOptions;

constexpr const char* kUser = "camuser";
constexpr const char* kPassword = "s3cret";

// A camera on 127.0.0.1 that hangs up: a thread of the test accepts each connection and closes it
// at once, and counts them. A build refused before it connects leaves the count as it was.
class Listener {
public:
  Listener() {
    fd_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    require(fd_ >= 0 && ::bind(fd_, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 &&
                ::listen(fd_, 8) == 0,
            "listen on 127.0.0.1");
    socklen_t len = sizeof(a);
    ::getsockname(fd_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    thread_ = std::thread([this] {
      for (;;) {
        const int fd = ::accept4(fd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd < 0) {
          return; // the listening socket was shut down
        }
        connections_.fetch_add(1); // counted before the hang-up the build waits for
        ::close(fd);
      }
    });
  }
  ~Listener() {
    ::shutdown(fd_, SHUT_RDWR);
    thread_.join();
    ::close(fd_);
  }
  std::string url() const {
    return std::string("rtsp://") + kUser + ":" + kPassword +
           "@127.0.0.1:" + std::to_string(port_) + "/cam";
  }
  std::string redacted() const {
    return "rtsp://<redacted>@127.0.0.1:" + std::to_string(port_) + "/cam";
  }
  std::size_t connections() const {
    return connections_.load();
  }

private:
  int fd_ = -1;
  std::uint16_t port_ = 0;
  std::atomic<std::size_t> connections_{0};
  std::thread thread_;
};

const Listener& camera() {
  static const Listener listener;
  return listener;
}

const std::string kHint = ".\nHint: To run this program on the GStreamer backend, call "
                          "simaai::neat::set_backend(simaai::neat::RunBackend::GStreamer)";

// The build of `g` is refused with `code` and exactly "<subject> is not carried by the Dataflow
// backend: <fact>." and the hint; no credential is named, and the camera was not connected.
void refused(const std::string& row, Graph g, const std::string& code, const std::string& subject,
             const std::string& fact) {
  std::string what;
  std::string report;
  const std::size_t before = camera().connections();
  const std::string checked = sima_test::validated(g, code, row).to_json();
  try {
    (void)g.build(RunOptions{});
  } catch (const NeatError& e) {
    what = e.what();
    report = e.report().to_json();
    require(e.report().error_code == code,
            row + ": code " + e.report().error_code + " where " + code + " is expected: " + what);
  }
  require(!what.empty(), row + ": the build was not refused");
  // An empty subject: a refusal whose subject names a node by its label (the fact is what is
  // checked).
  require_contains(what,
                   (subject.empty() ? std::string() : "Graph::build: " + subject) +
                       " is not carried by the Dataflow backend: " + fact + kHint,
                   row + ": the refusal");
  for (const std::string& text : {what, report, checked}) {
    require(text.find(kPassword) == std::string::npos && text.find(kUser) == std::string::npos,
            row + ": a credential in: " + text);
  }
  require(camera().connections() == before, row + ": the build connected to the camera");
  std::cout << "[OK] " << row << "\n";
}

RtspDecodedInputOptions options() {
  RtspDecodedInputOptions o;
  o.url = camera().url();
  o.source_fps = 30;
  return o;
}

Graph decoded(const RtspDecodedInputOptions& o) {
  Graph g;
  g.add(nodes::groups::RtspDecodedInput(o));
  g.add(nodes::Output());
  return g;
}

std::string decoder_fact() {
  return "this build of libsima_neat runs no hardware video decoder on the Dataflow backend (it "
         "was configured without the codec package SimaCodecs 0.6.2)";
}

// What a carried row's camera is after the build, when the build has the decoder.
enum class AfterBuild {
  Pending, // reconnect on (an interval, attempts left): every pull times out while it is tried
  Lost,    // reconnect off (interval 0, the default, or attempts 0): GStreamer's lost camera
  Failed,  // a merge with a pushed Input, or a match: the build fails, its component with it
};

// A chain the backend carries: its build goes on to the camera. In a build of libsima_neat with no
// decoder that is the decoder's refusal, last, without a connection. In one with the decoder every
// camera of the graph is connected, once each (the cameras are opened at once), and this camera
// hangs up, a fault the build retries, so the build returns. With reconnect off (interval 0, the
// default; or reconnect_attempts = 0: `after` Lost) each Output answers
// GStreamer's lost camera, Closed io.rtsp_connection_failed "RTSP source <label>: <why>" (a graph
// Run's, its Outputs named, with "[io.rtsp_connection_failed] " in front, as GStreamer's graph
// path decorates its sources' close), and a linear Run stops. A row that sets an interval with
// attempts left (`after` Pending) has its camera pending (develop's GStreamer with
// reconnect on builds with its camera offline, its rtsp_reconnect_test offline start): each
// Output's pull(0) answers Timeout and the Run runs. A merge of cameras only, none answering, is
// pending as a whole: with reconnect off each camera is lost at the build, a
// camera's own Output ends as a lost lone camera's and the merged Output ("detections") as a
// running merge's whose cameras all ended, Closed io.source_ended (`after` Lost). A merge with a
// pushed Input (`after` Failed) is not pending: the build fails with GStreamer's connection error,
// which names the camera by its source (its URL without credentials). Every row of a run gives the
// decoder or not; the first row tells which.
void carried(const std::string& row, Graph g, const std::string& decoder = "SimaDecode",
             std::size_t cameras = 1U, AfterBuild after = AfterBuild::Lost) {
  static int decoder_built = -1;
  std::string what;
  std::string code;
  std::optional<Run> run;
  const std::size_t before = camera().connections();
  try {
    run.emplace(g.build(RunOptions{}));
  } catch (const NeatError& e) {
    what = e.what();
    code = e.report().error_code;
  }
  // Nothing refused without the network connects: no decoder, no connection. With the decoder the
  // build opens all its cameras at once and waits for every one, so each is connected once.
  const std::size_t made = camera().connections() - before;
  const bool connected = made > 0U;
  if (decoder_built < 0) {
    decoder_built = connected ? 1 : 0;
    std::cout << "[INFO] this build " << (connected ? "runs" : "has no") << " camera decoder\n";
  }
  if (decoder_built == 0) {
    require(made == 0U && code == error_codes::kPipelineShape &&
                what.find("Graph::build: node " + decoder +
                          " is not carried by the Dataflow backend: " + decoder_fact() + kHint) !=
                    std::string::npos,
            row + ": refused at the decoder, unconnected: " + what);
  } else if (after == AfterBuild::Failed) {
    require(!run.has_value() && made == cameras && code == error_codes::kRtspConnectionFailed &&
                what.find("Neat could not connect to the RTSP source.") != std::string::npos &&
                what.find("Source: " + camera().redacted()) != std::string::npos,
            row + ": each camera connected once (" + std::to_string(made) + " connections for " +
                std::to_string(cameras) +
                "), then the merge's build fails, naming its camera: " + what);
  } else {
    require(run.has_value() && made == cameras,
            row + ": each camera connected once (" + std::to_string(made) + " connections for " +
                std::to_string(cameras) + "), then the build returns: " + what);
    std::vector<std::string> outputs = run->output_names();
    if (outputs.empty()) {
      outputs.emplace_back(); // a linear Run: the unnamed pull
    }
    for (const std::string& name : outputs) {
      Sample sample;
      PullError err;
      const PullStatus status =
          name.empty() ? run->pull(0, sample, &err) : run->pull(name, 0, sample, &err);
      const std::string where = row + ": Output '" + name + "': ";
      if (after == AfterBuild::Pending) {
        require(status == PullStatus::Timeout, where + "pull(0) of a pending camera answers " +
                                                   std::to_string(static_cast<int>(status)) + " " +
                                                   err.message);
      } else if (cameras > 1U && name == "detections") {
        require(status == PullStatus::Closed && err.code == error_codes::kSourceEnded &&
                    err.message.find(": input source reached end of stream") != std::string::npos,
                where + "the merge ended: Closed " + err.code + " " + err.message);
      } else {
        // A graph Run (named Outputs) carries the code in front of the message, a linear Run not.
        const std::string prefix =
            name.empty() ? std::string()
                         : "[" + std::string(error_codes::kRtspConnectionFailed) + "] ";
        require(status == PullStatus::Closed && err.code == error_codes::kRtspConnectionFailed &&
                    !err.source.empty() &&
                    err.message.rfind(prefix + "RTSP source " + err.source + ": ", 0) == 0,
                where + "no attempt left: Closed " + err.code + " '" + err.source + "' " +
                    err.message);
      }
      for (const std::string& text : {err.message, err.source}) {
        require(text.find(kPassword) == std::string::npos && text.find(kUser) == std::string::npos,
                where + "a credential in: " + text);
      }
    }
    require(run->running() == (after == AfterBuild::Pending || !outputs.front().empty()),
            row + ": running() " + std::to_string(run->running()));
  }
  require(what.find(kPassword) == std::string::npos && what.find(kUser) == std::string::npos,
          row + ": a credential in: " + what);
  std::cout << "[OK] " << row << "\n";
}

void shape() {
  const std::string source = "node RTSPInput '" + camera().redacted() + "'";
  // A chain that ends encoded has no decoder: a build without one refuses at its source.
  const std::string source_node = "RTSPInput '" + camera().redacted() + "'";
  {
    // Two cameras, each into its own Output: two components, carried.
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), nodes::Output("a"));
    g.connect(nodes::groups::RtspDecodedInput(options()), nodes::Output("b"));
    carried("shape: two cameras, each to its own Output", std::move(g), "SimaDecode", 2U);
  }
  {
    // One camera's frames to two Outputs (a fan-out behind the decoder), carried.
    Graph g;
    Graph camera_graph = nodes::groups::RtspDecodedInput(options());
    g.connect(camera_graph, nodes::Output("a"));
    g.connect(camera_graph, nodes::Output("b"));
    carried("shape: one camera to two Outputs", std::move(g));
  }
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::Output());
    refused("shape: RTP packets to an Output", std::move(g), error_codes::kPipelineShape, source,
            "it hands the camera's RTP packets to an Output, and a camera's chain on this backend "
            "is RTSPInput, H264Depacketize and a decoder (SimaDecode)");
  }
  {
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.source_fps = 30;
    Graph g;
    g.add(nodes::groups::RtspEncodedInput(o));
    g.add(nodes::Output());
    carried("shape: an encoded stream to an Output (U1)", std::move(g), source_node);
  }
  {
    // H264Depacketize then H264ParseAu(-1): the parser's config-interval, carried.
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize(96));
    g.add(nodes::H264ParseAu(-1));
    g.add(nodes::Output());
    carried("shape: H264Depacketize, H264ParseAu(-1), Output (U1)", std::move(g), source_node);
  }
  {
    // Two timers on one stream (config-interval 1, then 2): not carried.
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize(96, 1));
    g.add(nodes::H264Parse(2));
    g.add(nodes::Output());
    refused("shape: H264Depacketize(96, 1) then H264Parse(2)", std::move(g),
            error_codes::kOptionOutOfRange, "node H264Parse",
            "it runs h264parse with config-interval=2 behind H264Depacketize's h264parse with "
            "config-interval=1, two timers on one stream, which an encoded camera Output on this "
            "backend does not carry");
  }
  {
    // A parser in front of the decoder: the decoder's units are its own contract.
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize(96));
    g.add(nodes::H264Parse(1));
    g.add(nodes::SimaDecode());
    g.add(nodes::Output());
    refused("shape: H264Parse in front of the decoder", std::move(g), error_codes::kPipelineShape,
            "node H264Parse",
            "it splits a byte stream into access units, and a camera's chain hands the decoder "
            "whole access units (H264Depacketize)");
  }
  {
    Graph g;
    g.add(nodes::groups::RtspDecodedInput(options()));
    g.add(nodes::groups::RtspDecodedInput(options()));
    g.add(nodes::Output());
    refused("shape: a camera chained into another", std::move(g), error_codes::kPipelineShape,
            "node RTSPInput '" + camera().redacted() + "'",
            "it stands where a camera's chain on this backend has none (RTSPInput, Queue, the "
            "depacketizer, Queue, JpegParse or a caps fixup, the decoder, a Queue, a Model's "
            "stages, Outputs)");
  }
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::Input());
    g.add(nodes::Output());
    refused("shape: a camera and a public Input", std::move(g), error_codes::kPipelineShape,
            "this graph", "it has a camera source (RTSPInput) and a public Input");
  }
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::SimaDecode());
    g.add(nodes::Output());
    refused("shape: a decoder fed RTP packets", std::move(g), error_codes::kPipelineShape,
            "node SimaDecode",
            "it is fed the camera's RTP packets, with no depacketizer (H264Depacketize, "
            "H265Depacketize or RTPJpegDepacketize) in front of it");
  }
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize());
    g.add(nodes::SimaDecode());
    g.add(nodes::Queue());
    g.add(nodes::Queue(QueueOptions{1, OverflowPolicy::KeepLatest}));
    g.add(nodes::Output());
    refused("shape: two Queues behind the decoder", std::move(g), error_codes::kPipelineShape,
            "node Queue",
            "it is a second Queue behind the camera's decoder, and the one Queue right behind the "
            "decoder decides what happens to the decoded frames");
  }
  {
    // A tap: H264Depacketize's units to an Output and on to the decoder, carried.
    Graph g;
    std::shared_ptr<Node> depacketize = nodes::H264Depacketize(96);
    std::shared_ptr<Node> decode = nodes::SimaDecode();
    g.connect(nodes::RTSPInput(camera().url()), depacketize);
    g.connect(depacketize, nodes::Output("units"));
    g.connect(depacketize, decode);
    g.connect(decode, nodes::Output("frames"));
    carried("shape: a tap, H264Depacketize to an Output and to SimaDecode (U1, E5)", std::move(g));
  }
  {
    // The same tap as graphs::Branch behind RtspEncodedInput: one branch to an Output, the other
    // through the decoder to an Output, carried.
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.source_fps = 30;
    Graph branch = graphs::Branch("encoded", {"units", "decode"});
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("units_out"));
    Graph decoded_frames("decode");
    decoded_frames.add(nodes::Input("decode"));
    decoded_frames.add(nodes::SimaDecode());
    decoded_frames.add(nodes::Output("frames"));
    Graph g;
    g.connect(nodes::groups::RtspEncodedInput(o), branch);
    g.connect(branch, units);
    g.connect(branch, decoded_frames);
    carried("shape: a tap, graphs::Branch behind RtspEncodedInput (U1, E5)", std::move(g));
  }
}

// The detector a program joins cameras into: an Input, a Model's stages (none: the frames), an
// Output.
Graph detector(const Model* model = nullptr) {
  Graph g("detector");
  g.add(nodes::Input("detector_frame"));
  if (model) {
    g.add(model->preprocess());
    g.add(model->inference());
    g.add(model->postprocess());
  }
  g.add(nodes::Output("detections"));
  return g;
}

// `cameras` default chains (RtspDecodedInput, default options: no Queue behind the decoder) joined
// into `into` by plain connect() calls (the composition promotes them to
// RealtimeLatestByStream), or with `link` when one is given.
Graph merged(std::size_t cameras, Graph into, const GraphLinkOptions* link = nullptr,
             const RtspDecodedInputOptions& o = options()) {
  Graph g;
  for (std::size_t i = 0; i < cameras; ++i) {
    if (link) {
      g.connect(nodes::groups::RtspDecodedInput(o), into, *link);
    } else {
      g.connect(nodes::groups::RtspDecodedInput(o), into);
    }
  }
  return g;
}

// An H.264 and an H.265 camera (default chains otherwise) joined into `into`: each chain has its
// own codec, as each of GStreamer's branches has.
Graph mixed_codecs(Graph into) {
  RtspDecodedInputOptions h265 = options();
  h265.codec = RtspCodec::H265;
  Graph g;
  g.connect(nodes::groups::RtspDecodedInput(options()), into);
  g.connect(nodes::groups::RtspDecodedInput(h265), into);
  return g;
}

void merge_rows() {
  constexpr const char* kSubjectByLabel = "";
  carried("merge: an H.264 and an H.265 camera into one Output", mixed_codecs(detector()),
          "SimaDecode", 2U, AfterBuild::Lost);
  {
    // Cameras of two formats merge into one Output, each frame described by its own camera's
    // layout (the cameras here hang up first).
    RtspDecodedInputOptions mjpeg422 = options();
    mjpeg422.codec = RtspCodec::MJPEG;
    mjpeg422.out_format = FormatTag::NV16;
    const Graph into = detector();
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), into);
    g.connect(nodes::groups::RtspDecodedInput(mjpeg422), into);
    carried("merge: an NV12 and an NV16 camera into one Output", std::move(g), "SimaDecode", 2U,
            AfterBuild::Lost);
  }
  carried("merge: the default chain of 2 cameras into one Output", merged(2, detector()),
          "SimaDecode", 2U, AfterBuild::Lost);
  carried("merge: the default chain of 8 cameras into one Output", merged(8, detector()),
          "SimaDecode", 8U, AfterBuild::Lost);
  {
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    link.max_inflight_per_stream = 2;
    link.max_inflight_total = 3;
    carried("merge: 2 cameras, explicit caps", merged(2, detector(), &link), "SimaDecode", 2U,
            AfterBuild::Lost);
  }
  {
    // A merged camera with an Output of its own beside the merge (its decoder fans out).
    Graph g;
    Graph into = detector();
    Graph first = nodes::groups::RtspDecodedInput(options());
    g.connect(first, into);
    g.connect(first, nodes::Output("camera0"));
    g.connect(nodes::groups::RtspDecodedInput(options()), into);
    carried("merge: a merged camera with its own Output", std::move(g), "SimaDecode", 2U,
            AfterBuild::Lost);
  }
  refused("merge: 65 cameras", merged(65, detector()), error_codes::kPipelineShape, kSubjectByLabel,
          "it is fed by 65 cameras, and a merge on this backend takes at most 64");
  {
    Graph g;
    Graph into = detector();
    for (const int cap : {2, 3}) {
      GraphLinkOptions link;
      link.policy = GraphLinkPolicy::RealtimeLatestByStream;
      link.max_inflight_per_stream = cap;
      g.connect(nodes::groups::RtspDecodedInput(options()), into, link);
    }
    refused("merge: different per-stream caps", std::move(g), error_codes::kPipelineShape,
            kSubjectByLabel,
            "its cameras' links ask for different max_inflight_per_stream (2 and 3), and a merge "
            "on this backend has one per-stream cap for all its cameras");
  }
  {
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    link.stream_id = "lobby";
    refused("merge: one stream id twice", merged(2, detector(), &link), error_codes::kPipelineShape,
            kSubjectByLabel,
            "two of its cameras' links carry one stream id ('lobby'), and each camera of a merge "
            "is a stream of its own");
  }
  {
    Graph g;
    Graph into = detector();
    for (int i = 0; i < 2; ++i) {
      Graph c = nodes::groups::RtspDecodedInput(options());
      QueueOptions q;
      q.overflow_policy = OverflowPolicy::Block;
      c.add(nodes::Queue(q));
      g.connect(c, into);
    }
    refused("merge: a Block Queue behind a merged decoder", std::move(g),
            error_codes::kPipelineShape, "node Queue",
            "it is a Queue that keeps frames behind a decoder whose camera feeds a merge "
            "(GraphLinkPolicy::RealtimeLatestByStream), and the merge keeps each camera's newest "
            "frame: only OverflowPolicy::KeepLatest is carried there");
  }
  {
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.source_fps = 30;
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    Graph g;
    Graph into = detector();
    g.connect(nodes::groups::RtspDecodedInput(options()), into, link);
    g.connect(nodes::groups::RtspEncodedInput(o), into, link);
    refused("merge: an encoded chain into a merge", std::move(g), error_codes::kPipelineShape,
            kSubjectByLabel,
            "it is fed through a GraphLinkPolicy::RealtimeLatestByStream link, which on this "
            "backend joins cameras' decoded frames (a decoder, or the Queue right behind it) into "
            "one Model's first stage or one Output");
  }
  {
    // A camera with a tap beside its decoder (graphs::Branch behind RtspEncodedInput) whose
    // frames go into a merge: refused before anything connects.
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.source_fps = 30;
    Graph branch = graphs::Branch("encoded", {"units", "decode"});
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("units_out"));
    Graph decoded_frames("decode");
    decoded_frames.add(nodes::Input("decode"));
    decoded_frames.add(nodes::SimaDecode());
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    Graph into = detector();
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), into, link);
    g.connect(nodes::groups::RtspEncodedInput(o), branch);
    g.connect(branch, units);
    g.connect(branch, decoded_frames);
    g.connect(decoded_frames, into, link);
    refused("merge: a camera with a tap beside its decoder into a merge", std::move(g),
            error_codes::kPipelineShape, kSubjectByLabel,
            "it hands its access units to Outputs beside a decoder whose frames go into a merge "
            "of several cameras, and a tap beside the decoder is carried only for a camera of its "
            "own on this backend");
  }
}

// An application's frames as the Input of a merge declares them: NV12 1280x720.
InputOptions nv12_frames(int width = 1280, int height = 720) {
  InputOptions in;
  in.payload_type = PayloadType::Image;
  in.format = FormatTag::NV12;
  in.width = width;
  in.height = height;
  return in;
}

// `cameras` chains (`chain`, by default the default one) and an Input "app" (`in`) joined into
// `into` by plain connect() calls, the Input's edge in the place `at` among them, or with `link` on
// every edge when one is given. A plain connect() of the Input is promoted only behind an edge that
// is realtime already (two cameras before it): GraphComposition.cpp, Graph::connect.
Graph merged_with_input(std::size_t cameras, Graph into, const InputOptions& in,
                        std::size_t at = static_cast<std::size_t>(-1),
                        const GraphLinkOptions* link = nullptr,
                        const RtspDecodedInputOptions& chain = options()) {
  Graph g;
  Graph app("app_source");
  app.add(nodes::Input("app", in));
  const auto connect = [&](const Graph& from) {
    if (link) {
      g.connect(from, into, *link);
    } else {
      g.connect(from, into);
    }
  };
  for (std::size_t i = 0; i <= cameras; ++i) {
    if (i == std::min(at, cameras)) {
      connect(app);
    }
    if (i < cameras) {
      connect(nodes::groups::RtspDecodedInput(chain));
    }
  }
  return g;
}

// An application's Input joined into the cameras' merge: carried with its NV12 frames
// declared, last or between the cameras; refused before anything connects without a declared
// NV12 size, with a bound instead of a size, as BGR, beside the merge, into Inputs only, and with
// a camera's stream id.
void pushed_rows() {
  constexpr const char* kSubjectByLabel = "";
  carried("pushed: an Input after 2 cameras into one Output",
          merged_with_input(2, detector(), nv12_frames()), "SimaDecode", 2U, AfterBuild::Failed);
  {
    // Between the cameras the Input's edge needs the link itself: a plain connect() is promoted
    // only next to an edge that is realtime already, or between two live sources.
    GraphLinkOptions realtime;
    realtime.policy = GraphLinkPolicy::RealtimeLatestByStream;
    carried("pushed: an Input between 2 cameras into one Output (RealtimeLatestByStream links)",
            merged_with_input(2, detector(), nv12_frames(), 1U, &realtime), "SimaDecode", 2U,
            AfterBuild::Failed);
  }
  carried("pushed: an Input after 8 cameras into one Output",
          merged_with_input(8, detector(), nv12_frames()), "SimaDecode", 8U, AfterBuild::Failed);
  const std::string kNoSize =
      "it joins a merge of cameras (GraphLinkPolicy::RealtimeLatestByStream) without a declared "
      "NV12 frame size (InputOptions::format NV12, width and height), and a pushed Input of a "
      "merge on this backend takes NV12 frames of the cameras' size";
  refused("pushed: an Input without a declared size",
          merged_with_input(2, detector(), nv12_frames(-1, -1)), error_codes::kInputShape,
          "Input [app]", kNoSize);
  {
    InputOptions bounded = nv12_frames(-1, -1);
    bounded.max_width = 1280;
    bounded.max_height = 720;
    refused("pushed: an Input with bounds instead of a size",
            merged_with_input(2, detector(), bounded), error_codes::kInputShape, "Input [app]",
            kNoSize);
  }
  {
    InputOptions bgr = nv12_frames();
    bgr.format = FormatTag::BGR;
    refused("pushed: a BGR Input", merged_with_input(2, detector(), bgr), error_codes::kInputShape,
            "Input [app]", kNoSize);
  }
  {
    Graph g = merged(2, detector());
    g.connect(nodes::Input("app", nv12_frames()), nodes::Output("own"));
    refused("pushed: an Input beside the merge", std::move(g), error_codes::kPipelineShape,
            "this graph", "it has a camera source (RTSPInput) and a public Input");
  }
  {
    Graph g;
    Graph into = detector();
    for (const char* name : {"a", "b"}) {
      Graph app(std::string(name) + "_source");
      app.add(nodes::Input(name, nv12_frames()));
      GraphLinkOptions realtime;
      realtime.policy = GraphLinkPolicy::RealtimeLatestByStream;
      g.connect(app, into, realtime);
    }
    g.connect(nodes::groups::RtspDecodedInput(options()), nodes::Output("camera"));
    refused("pushed: Inputs alone into a merge", std::move(g), error_codes::kPipelineShape,
            "this graph", "it has a camera source (RTSPInput) and a public Input");
  }
  {
    GraphLinkOptions link;
    link.policy = GraphLinkPolicy::RealtimeLatestByStream;
    link.stream_id = "lobby";
    refused("pushed: an Input with a camera's stream id",
            merged_with_input(1, detector(), nv12_frames(), 1U, &link), error_codes::kPipelineShape,
            kSubjectByLabel,
            "two of its inputs' links carry one stream id ('lobby'), and each input of a merge is "
            "a stream of its own");
  }
}

// A merge's total cap, as GStreamer's neatlatestbystreammux takes it: an explicit total wins, then
// the environment's, then min(sum of the per-stream caps, 8). A total of 0 (the environment's 0) is
// no total gate on GStreamer's mux, so the merge enforces only each stream's cap: per_stream x N.
void total_rows() {
  namespace pi = simaai::neat::pipeline_internal;
  constexpr const char* kEnv = "SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL";
  const char* saved = std::getenv(kEnv);
  const std::string restore = saved ? saved : "";
  GraphLinkOptions link;
  link.policy = GraphLinkPolicy::RealtimeLatestByStream;
  const auto same = [](const GraphLinkOptions& o) -> const GraphLinkOptions& { return o; };
  const auto enforced = [&](const std::vector<GraphLinkOptions>& links) {
    return pi::enforced_realtime_max_inflight_total(
        pi::resolved_realtime_max_inflight_total(links, same),
        pi::resolved_realtime_max_inflight_per_stream(links.front()), links.size());
  };
  ::unsetenv(kEnv);
  require(enforced(std::vector<GraphLinkOptions>(2, link)) == 8U &&
              enforced(std::vector<GraphLinkOptions>(8, link)) == 8U,
          "total: the default is min(sum of per-stream caps, 8)");
  ::setenv(kEnv, "0", 1);
  require(pi::resolved_realtime_max_inflight_total(std::vector<GraphLinkOptions>(8, link), same) ==
                  0 &&
              enforced(std::vector<GraphLinkOptions>(2, link)) == 8U &&
              enforced(std::vector<GraphLinkOptions>(8, link)) == 32U,
          "total: the environment's 0 is no total gate (GStreamer's mux), per-stream x N");
  ::setenv(kEnv, "3", 1);
  require(enforced(std::vector<GraphLinkOptions>(8, link)) == 3U, "total: the environment's 3");
  GraphLinkOptions explicit_total = link;
  explicit_total.max_inflight_total = 5;
  ::setenv(kEnv, "0", 1);
  require(enforced({link, explicit_total}) == 5U, "total: an explicit total wins over the "
                                                  "environment's 0");
  require(pi::enforced_realtime_max_inflight_total(0, std::numeric_limits<int>::max(), 64U) ==
              std::numeric_limits<std::uint32_t>::max(),
          "total: per-stream x N saturates");
  if (saved) {
    ::setenv(kEnv, restore.c_str(), 1);
  } else {
    ::unsetenv(kEnv);
  }
  std::cout << "[OK] merge: total caps (explicit, environment, 0 = per-stream x N, default)\n";
}

void node_rows() {
  const std::string as_they_are = "and the backend hands on the decoder's NV12 frames as they are";
  RtspDecodedInputOptions convert = options();
  convert.use_videoconvert = true;
  refused("nodes: use_videoconvert", decoded(convert), error_codes::kPipelineShape,
          "node VideoConvert",
          "it converts the decoded frames with GStreamer's videoconvert "
          "(the group's option use_videoconvert adds it), " +
              as_they_are);
  RtspDecodedInputOptions scale = options();
  scale.use_videoscale = true;
  refused("nodes: use_videoscale", decoded(scale), error_codes::kPipelineShape, "node VideoScale",
          "it scales the decoded frames with GStreamer's videoscale "
          "(the group's option use_videoscale adds it), " +
              as_they_are);
  RtspDecodedInputOptions fragment = options();
  fragment.extra_fragment = "identity";
  refused("nodes: extra_fragment", decoded(fragment), error_codes::kPipelineShape,
          "node CustomNode 'identity'",
          "it is a GStreamer fragment (the group's option extra_fragment adds it)");
}

// `chain` of nodes, then an Output.
Graph chained(const std::vector<std::shared_ptr<Node>>& chain) {
  Graph g;
  for (const std::shared_ptr<Node>& node : chain) {
    g.add(node);
  }
  g.add(nodes::Output());
  return g;
}

// A caps filter right behind the decoder: carried, its format compared here; its size and rate are
// compared once the camera has said its own (unit_dataflow_camera_open_test).
void caps_rows() {
  const std::string filter =
      "it is a GStreamer caps filter on the decoded frames (the group's options output_caps and "
      "use_videorate add it), carried right behind a decoder or a VideoRate only, and the backend "
      "hands on the decoder's NV12 frames as they are";
  const auto with_caps = [](FormatSpec format, int width, int height, int fps,
                            CapsMemory memory = CapsMemory::Any) {
    RtspDecodedInputOptions o = options();
    o.output_caps.enable = true;
    o.output_caps.format = format;
    o.output_caps.width = width;
    o.output_caps.height = height;
    o.output_caps.fps = fps;
    o.output_caps.memory = memory;
    return o;
  };
  const auto chain = [](std::vector<std::shared_ptr<Node>> behind) {
    std::vector<std::shared_ptr<Node>> nodes{nodes::RTSPInput(camera().url()),
                                             nodes::H264Depacketize(), nodes::SimaDecode()};
    nodes.insert(nodes.end(), behind.begin(), behind.end());
    return chained(nodes);
  };
  carried("caps: output_caps, its format alone", decoded(with_caps(FormatTag::NV12, -1, -1, -1)));
  carried("caps: output_caps, every value",
          decoded(with_caps(FormatTag::NV12, 1280, 720, 30, CapsMemory::SystemMemory)));
  {
    RtspDecodedInputOptions o = with_caps(FormatTag::NV16, -1, -1, -1);
    o.codec = RtspCodec::MJPEG;
    o.out_format = FormatTag::NV16;
    carried("caps: output_caps NV16 behind an NV16 decoder", decoded(o));
    o.output_caps.format = FormatTag::NV12;
    refused("caps: output_caps NV12 behind an NV16 decoder", decoded(o), error_codes::kMediaCaps,
            "option format = NV12 of node CapsRaw (the group's option output_caps)",
            "it asks for NV12 frames, and the backend hands on the decoder's NV16 frames as they "
            "are");
  }
  refused("caps: output_caps I420", decoded(with_caps(FormatTag::I420, 1280, 720, 30)),
          error_codes::kMediaCaps,
          "option format = I420 of node CapsRaw (the group's option output_caps)",
          "it asks for I420 frames, and the backend hands on the decoder's NV12 frames as they "
          "are");
  carried("caps: a CapsRaw of the program's", chain({nodes::CapsRaw("NV12", 1280, 720)}));
  carried("caps: a CapsRaw in front of a Queue",
          chain({nodes::CapsRaw("NV12", 1280),
                 nodes::Queue(QueueOptions{1, OverflowPolicy::KeepLatest})}));
  // A branch of the units into the program's own decoder and filter, the other branch encoded.
  const auto branch = [](const std::string& format) {
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.source_fps = 30;
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("units_out"));
    Graph frames("decode");
    frames.add(nodes::Input("decode"));
    frames.add(nodes::SimaDecode());
    frames.add(nodes::CapsRaw(format, 1280, 720, 30));
    frames.add(nodes::Output("frames"));
    Graph split = graphs::Branch("encoded", {"units", "decode"});
    Graph g;
    g.connect(nodes::groups::RtspEncodedInput(o), split);
    g.connect(split, units);
    g.connect(split, frames);
    return g;
  };
  carried("caps: behind a decoder on a Branch of the units", branch("NV12"));
  refused("caps: I420 behind a decoder on a Branch of the units", branch("I420"),
          error_codes::kMediaCaps,
          "option format = I420 of node CapsRaw (the group's option output_caps)",
          "it asks for I420 frames, and the backend hands on the decoder's NV12 frames as they "
          "are");
  carried("caps: a second CapsRaw", chain({nodes::CapsRaw("NV12"), nodes::CapsRaw("NV12", 1280)}));
  refused("caps: a second CapsRaw of another width",
          chain({nodes::CapsRaw("NV12", 640), nodes::CapsRaw("NV12", 1280)}),
          error_codes::kMediaCaps, "node CapsRaw (the group's option output_caps)",
          "another CapsRaw of this camera states another size or rate");
  carried("caps: a CapsRaw behind a Queue", chain({nodes::Queue(), nodes::CapsRaw("NV12")}));
  refused("caps: a CapsRaw in front of the decoder",
          chained({nodes::RTSPInput(camera().url()), nodes::H264Depacketize(),
                   nodes::CapsRaw("NV12"), nodes::SimaDecode()}),
          error_codes::kPipelineShape, "node CapsRaw", filter);
  refused("caps: a CapsRaw behind a USB CameraInput",
          chained({nodes::CameraInput(CameraInputOptions{}), nodes::CapsRaw("NV12")}),
          error_codes::kPipelineShape, "node CapsRaw", filter);
  RtspDecodedInputOptions scale = with_caps(FormatTag::NV12, 640, 360, -1);
  scale.use_videoscale = true;
  refused("caps: use_videoscale and output_caps", decoded(scale), error_codes::kPipelineShape,
          "node VideoScale",
          "it scales the decoded frames with GStreamer's videoscale "
          "(the group's option use_videoscale adds it), and the backend hands on the "
          "decoder's NV12 frames as they are");
}

// A frame rate behind a camera: carried right behind its decoder, on either side of its Queue, and
// behind a CameraInput that gives frames; in front of whatever takes them.
void rate_rows() {
  const auto chain = [](std::vector<std::shared_ptr<Node>> behind) {
    std::vector<std::shared_ptr<Node>> nodes{nodes::RTSPInput(camera().url()),
                                             nodes::H264Depacketize(), nodes::SimaDecode()};
    nodes.insert(nodes.end(), behind.begin(), behind.end());
    return chained(nodes);
  };
  const auto rate = [](int fps) { return nodes::CapsRaw("NV12", -1, -1, fps); };
  const auto newest = [] { return nodes::Queue(QueueOptions{1, OverflowPolicy::KeepLatest}); };
  RtspDecodedInputOptions group = options();
  group.use_videorate = true;
  carried("rates: use_videorate", decoded(group));
  group.video_rate_fps = 15;
  carried("rates: video_rate_fps", decoded(group));
  carried("rates: no rate stated", chain({nodes::VideoRate()}));
  carried("rates: in front of the Queue", chain({nodes::VideoRate(), rate(15), newest()}));
  carried("rates: behind the Queue", chain({newest(), nodes::VideoRate(), rate(15)}));
  carried("rates: the Queue between the two", chain({nodes::VideoRate(), newest(), rate(15)}));
  carried("rates: the decoder's rate stated in front",
          chain({rate(30), nodes::VideoRate(), rate(15)}));
  carried("rates: the same rate twice",
          chain({nodes::VideoRate(), rate(15), newest(), nodes::VideoRate(), rate(15)}));
  refused("rates: two rates",
          chain({nodes::VideoRate(), rate(15), newest(), nodes::VideoRate(), rate(10)}),
          error_codes::kPipelineShape, "node CapsRaw",
          "a VideoRate in front of it states another rate: set one");
  // Every frame to one Output, and two rates beside it.
  {
    const Graph source = nodes::groups::RtspDecodedInput(options());
    Graph g;
    g.connect(source, nodes::Output("every"));
    for (const int fps : {15, 10}) {
      Graph limited("limited" + std::to_string(fps));
      limited.add(nodes::VideoRate());
      limited.add(rate(fps));
      g.connect(source, limited);
      g.connect(limited, nodes::Output("at" + std::to_string(fps)));
    }
    carried("rates: beside every frame", std::move(g));
  }
  group.output_caps.enable = true;
  group.output_caps.width = 1280;
  group.output_caps.height = 720;
  carried("rates: two limited cameras in a merge", merged(2, detector(), nullptr, group),
          "SimaDecode", 2U, AfterBuild::Lost);
  {
    // Its units to an Output, its limited frames into a detector and an Output.
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("units_out"));
    Graph decode("decode");
    decode.connect(nodes::Input("decode"), nodes::SimaDecode());
    decode.add(nodes::VideoRate());
    decode.add(rate(15));
    decode.add(nodes::Output("frames_out"));
    Graph split = graphs::Branch("encoded", {"units", "decode"});
    Graph frames = graphs::Branch("decoded", {"detector_frame", "preview"});
    Graph preview("preview");
    preview.add(nodes::Input("preview"));
    preview.add(nodes::Output("previewed"));
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.source_fps = 30;
    Graph g;
    g.connect(nodes::groups::RtspEncodedInput(o), split);
    g.connect(split, units);
    g.connect(split, decode);
    g.connect(decode, frames);
    g.connect(frames, detector());
    g.connect(frames, preview);
    carried("rates: on a Branch of the units, into a Branch", std::move(g));
  }
  const std::string where =
      "it limits the rate of a camera's decoded frames (the group's option use_videorate adds "
      "it): put it right behind the decoder or its Queue, and the CapsRaw that states the "
      "rate behind it";
  refused("rates: in front of the decoder",
          chained({nodes::RTSPInput(camera().url()), nodes::H264Depacketize(), nodes::VideoRate(),
                   nodes::SimaDecode()}),
          error_codes::kPipelineShape, "node VideoRate", where);
  CameraInputOptions jpegs;
  jpegs.transport = CameraTransport::USB;
  jpegs.camera_name = "usb-1-1:1.0";
  jpegs.format = "MJPEG";
  refused("rates: the JPEGs of a USB camera",
          chained({nodes::CameraInput(jpegs), nodes::VideoRate(), rate(15)}),
          error_codes::kPipelineShape, "node VideoRate", where);
  refused("rates: another format", chain({nodes::VideoRate(), nodes::CapsRaw("I420", -1, -1, 15)}),
          error_codes::kMediaCaps,
          "option format = I420 of node CapsRaw (the group's option output_caps)",
          "it asks for I420 frames, and the backend hands on the decoder's NV12 frames as they "
          "are");
}

// The other codecs' chains (step B): RtspDecodedInput's H.265 and Motion JPEG chains, NV12 and, for
// Motion JPEG, NV16, go on to the camera; what does not fit one camera chain is refused.
void codec_rows() {
  const std::string as_they_are = "and the backend hands on the decoder's NV12 frames as they are";
  RtspDecodedInputOptions h265 = options();
  h265.codec = RtspCodec::H265;
  carried("codecs: H.265, NV12", decoded(h265));
  RtspDecodedInputOptions mjpeg = options();
  mjpeg.codec = RtspCodec::MJPEG;
  carried("codecs: Motion JPEG, NV12", decoded(mjpeg));
  RtspDecodedInputOptions mjpeg422 = mjpeg;
  mjpeg422.out_format = FormatTag::NV16;
  carried("codecs: Motion JPEG, NV16", decoded(mjpeg422));
  {
    // SimaDecode after RtspEncodedInput, by hand: the same chain.
    nodes::groups::RtspEncodedInputOptions encoded;
    encoded.url = camera().url();
    encoded.codec = RtspCodec::MJPEG;
    encoded.source_fps = 30;
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    decode.out_format = FormatTag::NV16;
    Graph g;
    g.add(nodes::groups::RtspEncodedInput(encoded));
    g.add(nodes::SimaDecode(decode));
    g.add(nodes::Output());
    carried("codecs: RtspEncodedInput MJPEG + SimaDecode NV16", std::move(g));
  }
  RtspDecodedInputOptions h265_422 = h265;
  h265_422.out_format = FormatTag::NV16;
  refused("codecs: H.265, NV16", decoded(h265_422), error_codes::kOptionOutOfRange,
          "option SimaDecodeOptions::out_format = NV16",
          "it asks the decoder for NV16 frames, " + as_they_are);
  RtspDecodedInputOptions mjpeg_i420 = mjpeg;
  mjpeg_i420.out_format = FormatTag::I420;
  refused("codecs: Motion JPEG, I420", decoded(mjpeg_i420), error_codes::kOptionOutOfRange,
          "option SimaDecodeOptions::out_format = I420",
          "it asks the decoder for I420 frames, " + as_they_are +
              " (NV16 frames from a 4:2:2 Motion JPEG stream with out_format = NV16)");
  RtspDecodedInputOptions mjpeg422_convert = mjpeg422;
  mjpeg422_convert.use_videoconvert = true;
  refused("codecs: Motion JPEG, NV16, use_videoconvert", decoded(mjpeg422_convert),
          error_codes::kPipelineShape, "node VideoConvert",
          "it converts the decoded frames with GStreamer's videoconvert "
          "(the group's option use_videoconvert adds it), and the backend hands on the "
          "decoder's NV16 frames as they are");
  {
    SimaDecodeOptions jpeg;
    jpeg.type = SimaDecodeType::JPEG;
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::RTPJpegDepacketize());
    g.add(nodes::SimaDecode(jpeg));
    g.add(nodes::Output());
    refused("codecs: SimaDecode type JPEG", std::move(g), error_codes::kOptionOutOfRange,
            "option SimaDecodeOptions::type = JPEG",
            "it decodes single JPEG images, and a camera's Motion JPEG stream is decoded by "
            "SimaDecodeType::MJPEG");
  }
  {
    SimaDecodeOptions mjpeg_decode;
    mjpeg_decode.type = SimaDecodeType::MJPEG;
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H265Depacketize());
    g.add(nodes::SimaDecode(mjpeg_decode));
    g.add(nodes::Output());
    refused("codecs: an MJPEG decoder behind H265Depacketize", std::move(g),
            error_codes::kOptionOutOfRange, "option SimaDecodeOptions::type = MJPEG",
            "it decodes another codec than the camera chain's H.265 (H265Depacketize)");
  }
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize());
    g.add(nodes::JpegParse());
    g.add(nodes::SimaDecode());
    g.add(nodes::Output());
    refused("codecs: JpegParse behind H264Depacketize", std::move(g),
            error_codes::kOptionOutOfRange, "node JpegParse",
            "it is a node of a Motion JPEG camera's chain, behind the depacketizer of H.264 "
            "(H264Depacketize)");
  }
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::RTPJpegDepacketize(200));
    g.add(nodes::SimaDecode());
    g.add(nodes::Output());
    refused("codecs: RTPJpegDepacketize payload_type = 200", std::move(g),
            error_codes::kOptionOutOfRange, "option RTPJpegDepacketize::payload_type = 200",
            "it is above 127, the largest RTP payload type");
  }
  // An encoded chain (no decoder) and a tap beside the decoder are carried of any codec.
  const std::string source_node = "RTSPInput '" + camera().redacted() + "'";
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H265Depacketize());
    g.add(nodes::Output());
    carried("codecs: H265Depacketize to an Output (no decoder, step A)", std::move(g), source_node);
  }
  {
    // rtsp_reconnect_test's standalone shape.
    Graph g;
    g.add(nodes::RTSPInput(camera().url(), 200, true, true, "", 1, 1));
    g.add(nodes::RTPJpegDepacketize(26));
    g.add(nodes::Output("recording", OutputOptions::EveryFrame()));
    carried("codecs: RTPJpegDepacketize to an Output (no decoder, step A)", std::move(g),
            source_node, 1U, AfterBuild::Pending);
  }
  {
    // rtsp_reconnect_test's source(): RTSPInput, Queue, RTPJpegDepacketize, JpegParse, Queue,
    // EncodedCapsFixup.
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.codec = RtspCodec::MJPEG;
    o.source_fps = 20;
    o.reconnect_interval_sec = 10;
    o.reconnect_attempts = 1;
    Graph g;
    g.add(nodes::groups::RtspEncodedInput(o));
    g.add(nodes::Output());
    carried("codecs: RtspEncodedInput MJPEG to an Output (step A)", std::move(g), source_node, 1U,
            AfterBuild::Pending);
  }
  {
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.codec = RtspCodec::H265;
    Graph g;
    g.add(nodes::groups::RtspEncodedInput(o));
    g.add(nodes::Output());
    carried("codecs: RtspEncodedInput H265 to an Output (step A)", std::move(g), source_node);
  }
  {
    // H264Parse behind another codec's depacketizer stays refused.
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::RTPJpegDepacketize());
    g.add(nodes::H264Parse());
    g.add(nodes::Output());
    refused("codecs: H264Parse behind RTPJpegDepacketize, to an Output", std::move(g),
            error_codes::kOptionOutOfRange, "node H264Parse",
            "it is a node of an H.264 camera's chain, behind the depacketizer of Motion JPEG "
            "(RTPJpegDepacketize)");
  }
  {
    // A tap beside an H.265 decoder (graphs::Branch behind RtspEncodedInput).
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.codec = RtspCodec::H265;
    o.source_fps = 30;
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::H265;
    Graph branch = graphs::Branch("encoded", {"units", "decode"});
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("units_out"));
    Graph decoded_frames("decode");
    decoded_frames.add(nodes::Input("decode"));
    decoded_frames.add(nodes::SimaDecode(decode));
    decoded_frames.add(nodes::Output("frames_out"));
    Graph g;
    g.connect(nodes::groups::RtspEncodedInput(o), branch);
    g.connect(branch, units);
    g.connect(branch, decoded_frames);
    carried("codecs: a tap beside an H.265 decoder", std::move(g));
  }
}

void option_rows() {
  const std::string as_they_are = "and the backend hands on the decoder's NV12 frames as they are";
  const std::string source = "node RTSPInput '" + camera().redacted() + "'";
  RtspDecodedInputOptions mode = options();
  mode.buffer_mode = "slave";
  refused("options: buffer_mode", decoded(mode), error_codes::kOptionOutOfRange,
          "option RTSPInput::buffer_mode = 'slave'",
          "it selects a mode of GStreamer's RTP jitter buffer (rtspsrc's buffer-mode), and this "
          "backend takes the frames' times from RTP alone ('none')");
  mode.buffer_mode = "none";
  carried("options: buffer_mode = none", decoded(mode));
  RtspDecodedInputOptions tls = options();
  tls.url = "rtsps://" + std::string(kUser) + ":" + kPassword + "@127.0.0.1:1/cam";
  refused("options: an rtsps URL", decoded(tls), error_codes::kOptionOutOfRange,
          "node RTSPInput 'rtsps://<redacted>@127.0.0.1:1/cam'",
          "its URL's scheme is 'rtsps://', and the backend reads a camera at an rtsp:// URL (RTSP "
          "with RTP on its TCP connection)");
  RtspDecodedInputOptions bare = options();
  bare.url = "127.0.0.1/cam";
  refused("options: a URL without a scheme", decoded(bare), error_codes::kOptionOutOfRange,
          "node RTSPInput '127.0.0.1/cam'",
          "its URL has no scheme, and the backend reads a camera at an rtsp:// URL");
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize(200));
    g.add(nodes::SimaDecode());
    g.add(nodes::Output());
    refused("options: payload_type = 200", std::move(g), error_codes::kOptionOutOfRange,
            "option H264Depacketize::payload_type = 200",
            "it is above 127, the largest RTP payload type");
  }
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::Queue(QueueOptions{std::nullopt, OverflowPolicy::KeepLatest}));
    g.add(nodes::H264Depacketize());
    g.add(nodes::SimaDecode());
    g.add(nodes::Output());
    refused("options: a dropping Queue", std::move(g), error_codes::kOptionOutOfRange, "node Queue",
            "it drops data (QueueOptions::overflow_policy KeepLatest) in front of the decoder, "
            "and a camera's access units are not dropped one at a time (a lost unit spoils the "
            "frames that follow it)");
  }
  RtspDecodedInputOptions converted = options();
  converted.decoder_raw_output = false;
  refused(
      "options: decoder_raw_output = false", decoded(converted), error_codes::kOptionOutOfRange,
      "option SimaDecodeOptions::raw_output = false",
      "it converts the decoded frames with GStreamer's videoconvert, " + as_they_are +
          " (set SimaDecodeOptions::raw_output, or the group's option decoder_raw_output, to true: "
          "the default; VideoInputGroup clears it for output_caps in system memory)");
  RtspDecodedInputOptions i420 = options();
  i420.out_format = FormatTag::I420;
  refused("options: out_format = I420", decoded(i420), error_codes::kOptionOutOfRange,
          "option SimaDecodeOptions::out_format = I420",
          "it asks the decoder for I420 frames, " + as_they_are);
  {
    SimaDecodeOptions h265;
    h265.type = SimaDecodeType::H265;
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize());
    g.add(nodes::SimaDecode(h265));
    g.add(nodes::Output());
    refused("options: SimaDecode type H265", std::move(g), error_codes::kOptionOutOfRange,
            "option SimaDecodeOptions::type = H265",
            "it decodes another codec than the camera chain's H.264 (H264Depacketize)");
  }
  {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize());
    g.add(nodes::H264Decode());
    g.add(nodes::Output());
#pragma GCC diagnostic pop
    refused("options: H264Decode's default raw_output", std::move(g),
            error_codes::kOptionOutOfRange, "option raw_output = false of node H264Decode",
            "it converts the decoded frames with GStreamer's videoconvert, " + as_they_are +
                " (raw_output = false is H264Decode's default: construct it with raw_output = "
                "true, or use SimaDecode)");
  }
}

void accepted() {
  carried("accepted: RtspDecodedInput's defaults", decoded(options()));
  RtspDecodedInputOptions zero = options();
  zero.latency_ms = 0;
  carried("accepted: latency_ms = 0", decoded(zero));
  RtspDecodedInputOptions negative = options();
  negative.latency_ms = -5;
  carried("accepted: latency_ms = -5 (GStreamer takes it too)", decoded(negative));
  // RTP over UDP and the camera's recovery are the runtime's (RtspSource::Options::tcp,
  // reconnect_interval_ms, reconnect_attempts): the build goes on to the camera.
  RtspDecodedInputOptions udp = options();
  udp.tcp = false;
  carried("accepted: tcp = false (RTP over UDP)", decoded(udp));
  RtspDecodedInputOptions reconnect = options();
  reconnect.reconnect_interval_sec = 5;
  reconnect.reconnect_attempts = 3;
  carried("accepted: reconnect_interval_sec = 5, reconnect_attempts = 3", decoded(reconnect),
          "SimaDecode", 1U, AfterBuild::Pending);
  RtspDecodedInputOptions report_only = options();
  report_only.reconnect_interval_sec = 1;
  report_only.reconnect_attempts = 0;
  carried("accepted: reconnect_interval_sec = 1, reconnect_attempts = 0", decoded(report_only),
          "SimaDecode", 1U, AfterBuild::Lost);
  RtspDecodedInputOptions mechanics = options();
  mechanics.insert_queue = false;
  mechanics.sync_mode = true;
  mechanics.drop_on_latency = false;
  mechanics.payload_type = 0;
  mechanics.h264_parse_config_interval = 1;
  mechanics.sima_allocator_type = 3;
  mechanics.decoder_name = "camera_decoder";
  mechanics.decoder_next_element = "CVU";
  mechanics.num_buffers = 12;
  mechanics.decoder_input_buffers = 8;
  mechanics.decoder_tuning = " Throughput ";
  mechanics.decoder_memory_opt = true;
  carried("accepted: GStreamer's mechanics", decoded(mechanics));
  RtspDecodedInputOptions stated = options();
  stated.auto_caps_from_stream = false;
  stated.h264_width = 1280;
  stated.h264_height = 720;
  stated.h264_fps = 30;
  stated.source_fps = 30;
  carried("accepted: a stated frame size (checked against the stream's)", decoded(stated));
  {
    Graph g;
    g.add(nodes::RTSPInput(camera().url(), 0, true, false));
    g.add(nodes::Queue());
    g.add(nodes::H264Depacketize(96));
    g.add(nodes::Queue(QueueOptions{4, OverflowPolicy::Block}));
    g.add(nodes::SimaDecode());
    g.add(nodes::Output());
    carried("accepted: a chain added by hand", std::move(g));
  }
  {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    Graph g;
    g.add(nodes::RTSPInput(camera().url()));
    g.add(nodes::H264Depacketize());
    g.add(nodes::H264Decode(2, "NV12", {}, /*raw_output=*/true));
    g.add(nodes::Output());
#pragma GCC diagnostic pop
    carried("accepted: H264Decode with raw_output = true", std::move(g), "H264Decode");
  }
  // The Queue behind the decoder, one row per overflow policy: Latest (KeepLatest), every frame
  // (Block, and Auto, which is Block for a Queue), keep waiting (DropIncoming).
  const std::pair<const char*, QueueOptions> frames_queues[] = {
      {"accepted: a Queue behind the decoder, KeepLatest",
       QueueOptions{1, OverflowPolicy::KeepLatest}},
      {"accepted: a Queue behind the decoder, Block", QueueOptions{}},
      {"accepted: a Queue behind the decoder, Auto",
       QueueOptions{std::nullopt, OverflowPolicy::Auto}},
      {"accepted: a Queue behind the decoder, DropIncoming",
       QueueOptions{3, OverflowPolicy::DropIncoming}},
  };
  for (const auto& [row, queue] : frames_queues) {
    Graph g;
    g.add(nodes::groups::RtspDecodedInput(options()));
    g.add(nodes::Queue(queue));
    g.add(nodes::Output());
    carried(row, std::move(g));
  }
}

Model::Options model_options(PreprocessColorFormat format) {
  Model::Options o;
  o.preprocess.kind = InputKind::Image;
  o.preprocess.enable = AutoFlag::On;
  o.preprocess.normalize.enable = AutoFlag::On;
  o.preprocess.color_convert.input_format = format;
  o.decode_type = BoxDecodeType::YoloV8;
  o.score_threshold = 0.49F;
  o.nms_iou_threshold = 0.5F;
  o.top_k = 100;
  return o;
}

Graph camera_into(const Model& model, const RtspDecodedInputOptions& chain = options()) {
  Graph g;
  g.add(nodes::groups::RtspDecodedInput(chain));
  g.add(model.preprocess());
  g.add(model.inference());
  g.add(model.postprocess());
  g.add(nodes::Output());
  return g;
}

// ---- video senders ---------------------------------------------------------------------------

using nodes::groups::VideoSenderOptions;

VideoSenderOptions sender_options(SimaEncodeOptions encoder = {}, int channel = 0) {
  VideoSenderOptions o = VideoSenderOptions::FromRaw(std::move(encoder));
  o.channel = channel;
  return o;
}

// A camera into `sender`, and into an Output beside it.
Graph sends(const Graph& sender, const RtspDecodedInputOptions& from = options()) {
  const Graph source = nodes::groups::RtspDecodedInput(from);
  Graph g;
  g.connect(source, sender);
  g.connect(source, nodes::Output("frames"));
  return g;
}

Graph sends(const VideoSenderOptions& o) {
  return sends(nodes::groups::VideoSender(o));
}

// The nodes of a sender placed by hand, `between` its encoder and its parser.
Graph by_hand(const std::shared_ptr<Node>& encoder, const std::shared_ptr<Node>& between = {}) {
  Graph g;
  g.add(encoder);
  if (between) {
    g.add(between);
  }
  g.add(nodes::H264Parse());
  g.add(nodes::H264Packetize());
  g.add(nodes::UdpOutput());
  return g;
}

void sender_rows() {
  carried("sender: beside an Output", sends(sender_options()));
  carried("sender: its frames' size stated",
          sends(VideoSenderOptions::H264RtpUdpFromRaw(1280, 720, 30)));
  carried("sender: its nodes placed by hand", sends(by_hand(nodes::H264EncodeSima(1280, 720, 30))));
  for (const OverflowPolicy policy :
       {OverflowPolicy::Block, OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
    Graph queued;
    queued.add(nodes::Queue(QueueOptions{3, policy}));
    queued.add(nodes::groups::VideoSender(sender_options()));
    carried("sender: a Queue in front of it", sends(queued));
  }
  {
    Graph g = sends(sender_options());
    SimaEncodeOptions most;
    most.num_buffers = 20;
    most.profile = "high";
    most.level = "5.2";
    most.rate_control = "cbr";
    const Graph source = nodes::groups::RtspDecodedInput(options());
    g.connect(source, nodes::groups::VideoSender(sender_options(most)));
    g.connect(source, nodes::groups::VideoSender(sender_options(most)));
    carried("sender: three to one address, two cameras", std::move(g), "SimaDecode", 2U);
  }
  {
    // Each camera's link to its sender keeps the newest frame, as a merge's: no merge.
    GraphLinkOptions live;
    live.policy = GraphLinkPolicy::RealtimeLatestByStream;
    const Graph into = detector();
    Graph g;
    for (int k = 0; k < 2; ++k) {
      live.stream_id = "stream" + std::to_string(k);
      const Graph source = nodes::groups::RtspDecodedInput(options());
      g.connect(source, into, live);
      g.connect(source, nodes::groups::VideoSender(sender_options({}, k)), live);
    }
    carried("sender: one for each camera of a merge", std::move(g), "SimaDecode", 2U);
  }

  const std::string to = "VideoSender to 127.0.0.1:9000";
  const auto option = [&to](const std::string& row, const VideoSenderOptions& o,
                            const std::string& name, const std::string& fact) {
    refused("sender: " + row, sends(o), error_codes::kOptionOutOfRange,
            "option " + name + " of " + to, fact);
  };
  VideoSenderOptions paced = sender_options();
  paced.sync = true;
  option("sync", paced, "VideoSenderOptions::sync",
         "it paces the packets by GStreamer's pipeline clock, and this backend sends each frame as "
         "soon as it is encoded: leave it false");
  SimaEncodeOptions direct;
  direct.input_policy = EncoderInputPolicy::RequireDirect;
  carried("sender: RequireDirect", sends(sender_options(direct)));
  for (const SimaEncodeType type : {SimaEncodeType::H265, SimaEncodeType::MJPEG}) {
    SimaEncodeOptions other;
    other.type = type;
    refused("sender: another codec", sends(sender_options(other)), error_codes::kPipelineShape, "",
            "this backend encodes H.264 only: set SimaEncodeOptions::type to "
            "SimaEncodeType::H264");
  }
  const std::string line = " it takes a H264Parse and nothing else: use groups::VideoSender, put a "
                           "Queue or a link's options in front of it, and connect what else needs "
                           "the frames to the camera";
  refused("sender: a Queue behind its encoder", sends(by_hand(nodes::SimaEncode(), nodes::Queue())),
          error_codes::kPipelineShape, "node SimaEncode",
          "this backend encodes video to send it, in one line of nodes, and right behind node "
          "SimaEncode" +
              line);
  {
    Graph encoded("encoded");
    encoded.add(nodes::SimaEncode());
    encoded.add(nodes::Output("encoded"));
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), encoded);
    refused("sender: encoded frames to an Output", std::move(g), error_codes::kPipelineShape,
            "node SimaEncode",
            "this backend encodes video to send it, in one line of nodes, and right behind node "
            "SimaEncode" +
                line);
  }
  {
    const Graph sender = nodes::groups::VideoSender(sender_options());
    GraphLinkOptions live;
    live.policy = GraphLinkPolicy::RealtimeLatestByStream;
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), sender, live);
    g.connect(nodes::groups::RtspDecodedInput(options()), sender, live);
    refused("sender: two cameras into one", std::move(g), error_codes::kPipelineShape, to,
            "it is fed by 2 nodes, and a sender's stream is one camera's or one Input's: "
            "give each a VideoSender with a channel of its own");
  }
  RtspDecodedInputOptions mjpeg422 = options();
  mjpeg422.codec = RtspCodec::MJPEG;
  mjpeg422.out_format = FormatTag::NV16;
  refused("sender: NV16 frames", sends(nodes::groups::VideoSender(sender_options()), mjpeg422),
          error_codes::kPipelineShape, to,
          "the encoder takes NV12 frames (4:2:0), and node SimaDecode gives NV16: use a camera or "
          "a camera format that gives NV12");
}

// ---- video senders that forward a camera's own stream ------------------------------------------

nodes::groups::RtspEncodedInputOptions encoded_options(RtspCodec codec = RtspCodec::H264) {
  nodes::groups::RtspEncodedInputOptions o;
  o.url = camera().url();
  o.codec = codec;
  o.source_fps = 30;
  return o;
}

Graph forwards(int channel = 0, bool sync = false, RtspCodec codec = RtspCodec::H264) {
  VideoSenderOptions o = VideoSenderOptions::Passthrough(codec);
  o.channel = channel;
  o.sync = sync;
  return nodes::groups::VideoSender(o);
}

GraphLinkOptions live_link(int stream) {
  GraphLinkOptions live;
  live.policy = GraphLinkPolicy::RealtimeLatestByStream;
  live.queue_depth = 3;
  live.stream_id = "stream" + std::to_string(stream);
  return live;
}

// The graph of the example programs that send the camera's stream to a viewer: through a
// graphs::Branch or straight from the source, a decoder, into `into`, and a sender per camera.
Graph viewers(std::size_t cameras, const Graph& into, bool branched,
              RtspCodec codec = RtspCodec::H264) {
  SimaDecodeOptions decode;
  decode.type = codec == RtspCodec::H265 ? SimaDecodeType::H265 : SimaDecodeType::H264;
  Graph g;
  for (std::size_t k = 0; k < cameras; ++k) {
    const GraphLinkOptions live = live_link(static_cast<int>(k));
    const Graph source = nodes::groups::RtspEncodedInput(encoded_options(codec));
    Graph decoder("decode");
    decoder.connect(nodes::Input("decode"), nodes::SimaDecode(decode));
    Graph video("video");
    video.connect(nodes::Input("video"), forwards(static_cast<int>(k), false, codec));
    if (branched) {
      const Graph branch = graphs::Branch("encoded", {"decode", "video"});
      g.connect(source, branch);
      g.connect(branch, decoder, live);
      g.connect(branch, video, live);
    } else {
      g.connect(source, decoder);
      g.connect(source, video, live);
    }
    g.connect(decoder, into, live);
  }
  return g;
}

void forwarding_rows() {
  const std::string to = "VideoSender to 127.0.0.1:9000";
  const std::string kSets = " (parameter sets at every keyframe, in the camera's encoded Output "
                            "too)";
  const auto planned = [](const std::string& row, const Graph& g, const std::string& senders,
                          const std::string& without = {}) {
    const std::string text = g.validate().pipeline_string;
    require_contains(text, " -> " + senders, "forwards: " + row);
    require(without.empty() || text.find(without) == std::string::npos, row + ": " + text);
    std::cout << "[OK] forwards: " << row << "\n";
  };
  const Graph source = nodes::groups::RtspEncodedInput(encoded_options());
  const auto beside = [&source](const Graph& sender, const GraphLinkOptions& link = {}) {
    Graph g;
    g.connect(source, sender, link);
    g.connect(source, nodes::Output("units"));
    return g;
  };
  Graph alone;
  alone.connect(source, forwards());
  planned("alone", alone, to, kSets);
  Graph two;
  two.connect(source, forwards());
  two.connect(source, forwards(1), live_link(0));
  planned("two of one camera", two, to + "; camera ");
  const std::string source_node = "RTSPInput '" + camera().redacted() + "'";
  planned("beside an Output of the units", beside(forwards()), to + kSets);
  carried("forwards: beside an Output of the units", beside(forwards()), source_node);
  carried("forwards: through a live link", beside(forwards(), live_link(0)), source_node);
  for (const OverflowPolicy policy :
       {OverflowPolicy::Block, OverflowPolicy::KeepLatest, OverflowPolicy::DropIncoming}) {
    Graph queued;
    queued.add(nodes::Queue(QueueOptions{30, policy}));
    queued.add(forwards());
    carried("forwards: a Queue in front of it", beside(queued), source_node);
  }
  {
    Graph by_hand;
    by_hand.add(nodes::H264Packetize());
    by_hand.add(nodes::UdpOutput());
    planned("nodes placed by hand, with no parser", beside(by_hand),
            "VideoSender to 127.0.0.1:5000" + kSets);
  }
  {
    // The decoded frames to an Output and to a sender that encodes them, the units to an Output.
    const auto decode = nodes::SimaDecode();
    Graph g = beside(forwards());
    g.connect(source, decode);
    g.connect(decode, nodes::Output("frames"));
    g.connect(decode, nodes::groups::VideoSender(sender_options({}, 1)));
    carried("forwards: beside a decoder, Outputs and a sender that encodes", std::move(g));
  }
  {
    // Of an H.265 camera, the units to an Output and to a sender, the frames to an Output.
    const Graph h265 = nodes::groups::RtspEncodedInput(encoded_options(RtspCodec::H265));
    SimaDecodeOptions options;
    options.type = SimaDecodeType::H265;
    const auto decode = nodes::SimaDecode(options);
    Graph g;
    g.connect(h265, forwards(0, false, RtspCodec::H265));
    g.connect(h265, nodes::Output("units"));
    g.connect(h265, decode);
    g.connect(decode, nodes::Output("frames"));
    carried("forwards: H.265, beside a decoder and Outputs", std::move(g));
  }
  for (const bool branched : {true, false}) {
    const std::string how = branched ? ", through a Branch" : ", from the source";
    carried("forwards: beside a decoder" + how, viewers(1, detector(), branched));
    carried("forwards: one for each camera of a merge" + how, viewers(3, detector(), branched),
            "SimaDecode", 3U);
    carried("forwards: H.265, beside a decoder" + how,
            viewers(1, detector(), branched, RtspCodec::H265));
  }
  {
    const Graph h265 = nodes::groups::RtspEncodedInput(encoded_options(RtspCodec::H265));
    Graph g;
    g.connect(h265, forwards(0, false, RtspCodec::H265));
    planned("H.265, alone", g, to, kSets);
    g.connect(h265, forwards(1, false, RtspCodec::H265), live_link(0));
    g.connect(h265, nodes::Output("units"));
    carried("forwards: H.265, two and an Output of the units", std::move(g), source_node);
  }

  const auto refuse = [](const std::string& row, Graph g, const std::string& subject,
                         const std::string& fact) {
    refused("forwards: " + row, std::move(g), error_codes::kPipelineShape, subject, fact);
  };
  refused("forwards: sync", beside(forwards(0, true)), error_codes::kOptionOutOfRange,
          "option VideoSenderOptions::sync of " + to,
          "it paces the packets by GStreamer's pipeline clock, and this backend sends each access "
          "unit as soon as the camera gave it: leave it false");
  const auto fed = [](RtspCodec camera, RtspCodec sender) {
    Graph g;
    g.connect(nodes::groups::RtspEncodedInput(encoded_options(camera)), forwards(0, false, sender));
    return g;
  };
  refuse("Motion JPEG", fed(RtspCodec::MJPEG, RtspCodec::MJPEG),
         "VideoSenderOptions::Passthrough(RtspCodec::MJPEG)",
         "this backend forwards a camera's H.264 or H.265 stream: connect the camera's "
         "groups::RtspDecodedInput to a groups::VideoSender made with "
         "VideoSenderOptions::FromRaw");
  const std::string gives = ", and node " + source_node + " gives ";
  const std::string same = ": give VideoSenderOptions::Passthrough the camera's codec";
  refuse("H.265 of an H.264 camera", fed(RtspCodec::H264, RtspCodec::H265), to,
         "it forwards H.265" + gives + "H.264" + same);
  refuse("H.264 of an H.265 camera", fed(RtspCodec::H265, RtspCodec::H264), to,
         "it forwards H.264" + gives + "H.265" + same);
  refuse("H.265 of a Motion JPEG camera", fed(RtspCodec::MJPEG, RtspCodec::H265), to,
         "it forwards H.265" + gives +
             "Motion JPEG: set the camera to H.264 or H.265, or send its decoded frames "
             "(VideoSenderOptions::FromRaw)");
  {
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), forwards());
    refuse("decoded frames", std::move(g), to,
           "it forwards a camera's encoded stream, and node SimaDecode gives decoded frames: "
           "connect it to the camera's groups::RtspEncodedInput, or make it with "
           "VideoSenderOptions::FromRaw");
  }
  {
    Graph g;
    g.connect(source, nodes::groups::VideoSender(sender_options()));
    refuse("a sender that encodes, fed the units", std::move(g), "node VideoSender",
           "it is fed a camera's encoded stream, and it encodes decoded frames: connect it to a "
           "groups::RtspDecodedInput, or make it with VideoSenderOptions::Passthrough to send that "
           "stream as it is");
  }
  {
    InputOptions units;
    units.payload_type = PayloadType::Encoded;
    units.format = FormatTag::H264;
    Graph g;
    g.connect(nodes::Input("units", units), forwards());
    refuse("units that the program pushes", std::move(g), to,
           "it forwards a camera's encoded stream, and node Input 'units' is no camera: connect it "
           "to the camera's groups::RtspEncodedInput, or push frames, not encoded, into an Input "
           "and send them with VideoSenderOptions::FromRaw");
  }
  {
    const std::string file =
        std::filesystem::temp_directory_path() / "camera_plan_test_sender.json";
    alone.save(file);
    refuse(
        "a Graph loaded from a file", Graph::load(file), "node H264Packetize",
        "this backend sends a camera's own H.264 or H.265 stream (groups::RtspEncodedInput into a "
        "groups::VideoSender made with VideoSenderOptions::Passthrough) and the video that it "
        "encodes itself, on the hardware encoder, from a camera's decoded frames or from frames "
        "pushed into an Input (VideoSenderOptions::FromRaw): use one of these, or end the graph "
        "in an Output and send what you pull in the program");
    std::filesystem::remove(file);
  }
  {
    const Graph sender = forwards();
    Graph g;
    g.connect(source, sender, live_link(0));
    g.connect(nodes::groups::RtspEncodedInput(encoded_options()), sender, live_link(1));
    refuse("two cameras into one", std::move(g), to,
           "it is fed by 2 nodes, and a sender's stream is one camera's or one Input's: give each "
           "a VideoSender with a channel of its own");
  }
  {
    Graph g;
    Graph units;
    units.add(nodes::Output("units"));
    g.connect(source, units, live_link(0));
    refuse("a live link of units elsewhere", std::move(g), "node Output 'units'",
           "it is fed through a GraphLinkPolicy::RealtimeLatestByStream link, which on this "
           "backend joins cameras' decoded frames (a decoder, or the Queue right behind it) into "
           "one Model's first stage or one Output");
  }
}

// Frames that the program pushes into `sender`, and into what is `beside` it.
Graph pushes(const Graph& sender, int width = 1280, int height = 720,
             FormatTag format = FormatTag::NV12, const std::shared_ptr<Node>& beside = {}) {
  InputOptions frames;
  frames.payload_type = PayloadType::Image;
  frames.format = format;
  frames.width = width;
  frames.height = height;
  const auto input = nodes::Input("camera", frames);
  Graph g;
  g.connect(input, sender);
  if (beside) {
    g.connect(input, beside);
  }
  return g;
}

void pushed_sender_rows() {
  const std::string to = "VideoSender to 127.0.0.1:9000";
  const Graph sender = nodes::groups::VideoSender(sender_options());
  const auto queued = [&sender](OverflowPolicy policy) {
    Graph g;
    g.add(nodes::Queue(QueueOptions{3, policy}));
    g.add(sender);
    return g;
  };
  const auto planned = [](const std::string& row, const Graph& g, const std::string& senders) {
    require_contains(g.validate().pipeline_string, " -> " + senders, "pushed: " + row);
  };
  for (const auto& [width, height] :
       {std::pair{800, 600}, {854, 480}, {1366, 768}, {682, 382}, {1920, 1080}, {0, 0}}) {
    planned(std::to_string(width) + "x" + std::to_string(height), pushes(sender, width, height),
            to);
  }
  planned("nodes placed by hand", pushes(by_hand(nodes::H264EncodeSima(1280, 720, 30))),
          "VideoSender to 127.0.0.1:5000");
  planned("a Queue", pushes(queued(OverflowPolicy::Block)), to);
  Graph two;
  const auto input = nodes::Input("camera");
  two.connect(input, sender);
  two.connect(input, nodes::groups::VideoSender(sender_options({}, 1)));
  planned("two senders", two, to + ", VideoSender to 127.0.0.1:9001");

  refused("pushed: an odd size", pushes(sender, 1365, 768), error_codes::kInputShape,
          "Input [camera] as declared",
          "raw 4:2:0 geometry must be positive and even, and its frames are 1365x768: crop or "
          "resize them to an even width and height");
  refused("pushed: GRAY8", pushes(sender, 1280, 720, FormatTag::GRAY8), error_codes::kInputShape,
          "Input [camera] as declared",
          "it feeds a VideoSender, which takes NV12, RGB and BGR frames: push one of these, or put "
          "nodes::ColorConvert in front of it");
  for (const FormatTag format : {FormatTag::RGB, FormatTag::BGR}) {
    planned("RGB or BGR", pushes(sender, 800, 600, format), to);
    planned("RGB or BGR of any size", pushes(sender, 0, 0, format), "ColorConvert (planned then)");
  }
  refused("pushed: an Output beside it",
          pushes(sender, 1280, 720, FormatTag::NV12, nodes::Output("frames")),
          error_codes::kPipelineShape, "node Input 'camera'",
          "it feeds a VideoSender and node Output 'frames': give the VideoSender an Input of its "
          "own, and push the frame into both");
  SimaEncodeOptions direct;
  direct.input_policy = EncoderInputPolicy::RequireDirect;
  refused("pushed: RequireDirect", pushes(nodes::groups::VideoSender(sender_options(direct))),
          error_codes::kOptionOutOfRange,
          "option SimaEncodeOptions::input_policy = RequireDirect of " + to,
          "a pushed frame is copied or converted for the encoder: set "
          "EncoderInputPolicy::Compatible, or put nodes::ColorConvert with "
          "ImageSurfaceLayout::EncoderNv12 in front of it");
  const auto rgb_frames = [] {
    InputOptions frames;
    frames.payload_type = PayloadType::Image;
    frames.format = FormatTag::RGB;
    frames.width = 1280;
    frames.height = 720;
    return frames;
  };
  // The program's own Nodes in front of it.
  const auto prepared = [&](ImageSurfaceLayout surface, bool beside) {
    const auto resize = nodes::Resize({.width = 854, .height = 480});
    const auto convert =
        nodes::ColorConvert({.output_format = ImageFormat::NV12, .surface = surface});
    Graph g;
    g.connect(nodes::Input("camera", rgb_frames()), resize);
    g.connect(resize, convert);
    g.connect(convert, nodes::groups::VideoSender(sender_options(direct)));
    if (beside) {
      g.connect(resize, nodes::Output("small"));
    }
    return g;
  };
  planned("Nodes in front", prepared(ImageSurfaceLayout::EncoderNv12, false), to);
  refused("pushed: another surface", prepared(ImageSurfaceLayout::Native, false),
          error_codes::kPipelineShape, "node Preproc",
          "a VideoSender takes its result: end in nodes::ColorConvert with ImageFormat::NV12 and "
          "ImageSurfaceLayout::EncoderNv12");
  refused("pushed: an Output beside a Node", prepared(ImageSurfaceLayout::EncoderNv12, true),
          error_codes::kPipelineShape, "node Input 'camera'",
          "it feeds a VideoSender and node Output 'small': give the VideoSender an Input of its "
          "own, and push the frame into both");
  // A caps string that repeats the other options says nothing new; any other is refused.
  const auto stated = [&](const std::string& caps, int fps, const std::shared_ptr<Node>& to_node) {
    InputOptions frames = rgb_frames();
    frames.fps_n = fps;
    frames.caps_override = caps;
    Graph g;
    const auto input = nodes::Input("camera", frames);
    to_node ? g.connect(input, to_node) : g.connect(input, sender);
    return g;
  };
  for (const auto& node : {std::shared_ptr<Node>(), nodes::Output("frames")}) {
    for (const auto& [caps, fps] :
         {std::pair{"video/x-raw,format=RGB,width=1280,height=720,framerate=25/1", 25},
          {"video/x-raw, height=(int)720, width=(int)1280, format=(string)RGB", 0},
          {"video/x-raw,framerate=(fraction)25/1", 0}}) {
      (void)stated(caps, fps, node).validate();
    }
    for (const char* const caps :
         {"video/x-raw,format=BGR", "video/x-raw,width=640", "video/x-raw,framerate=30/1",
          "video/x-raw,format=RGB,interlace-mode=progressive", "image/jpeg"}) {
      refused(std::string("pushed: ") + caps, stated(caps, 25, node),
              error_codes::kOptionOutOfRange,
              "option InputOptions::caps_override of Input [camera]",
              "it is a GStreamer caps string, and this backend's inputs take the spec of what is "
              "pushed");
    }
  }
  Graph dropping; // the Queue a graph of its own
  const auto frames = nodes::Input("camera");
  const auto queue = nodes::Queue(QueueOptions{3, OverflowPolicy::KeepLatest});
  dropping.connect(frames, queue);
  dropping.connect(queue, sender);
  const auto drops = [&to](Graph g) {
    refused("pushed: a Queue that drops", std::move(g), error_codes::kPipelineShape, to,
            "the Queue in front of it drops frames (QueueOptions::overflow_policy): let it block, "
            "and drop at the push (RunOptions::overflow_policy)");
  };
  drops(pushes(queued(OverflowPolicy::KeepLatest)));
  drops(std::move(dropping));
}

// The graphs of the example programs: a camera's Branch into a sender and a Model, and, with debug
// frames, into an Output that is joined with the Model's results.
Graph example(const Model& detect, CombinePolicy debug, const GraphLinkOptions& link = {}) {
  std::vector<std::string> names = {"video", "model"};
  if (debug != CombinePolicy::None) {
    names.push_back("debug_frame");
  }
  const Graph branch = graphs::Branch("source", names);
  Graph video("video");
  video.connect(nodes::Input("video"),
                nodes::groups::VideoSender(VideoSenderOptions::H264RtpUdpFromRaw(1280, 720, 30)));
  Graph model("model");
  model.connect(nodes::Input("model"), detect);
  Graph detections("detections");
  detections.add(nodes::Output("detections", OutputOptions::EveryFrame(4)));
  Graph g;
  g.connect(nodes::groups::RtspDecodedInput(options()), branch);
  g.connect(branch, video, link);
  g.connect(branch, model, link);
  g.connect(model, detections);
  if (debug != CombinePolicy::None) {
    Graph frames("debug_frame");
    frames.add(nodes::Output("debug_frame", OutputOptions::EveryFrame(4)));
    const Graph joined = graphs::Combine({"debug_frame", "detections"}, "debug_output", debug);
    g.connect(branch, frames, link);
    g.connect(frames, joined);
    g.connect(detections, joined);
  }
  return g;
}

constexpr const char* kReads =
    "this backend reads the H.264 video of MP4 and MOV files (nodes::groups::VideoInputGroup) and "
    "the Motion JPEG of an HTTP camera (nodes::groups::HttpMjpegDecodedInput), each up to its "
    "decoder, no other file and no other HTTP address: put another video file's H.264 into an MP4 "
    "file (ffmpeg -i input -c copy output.mp4), or read an image in the program (cv::imread) and "
    "push it, Tensor::from_cv_mat, into an Input";

// ---- the video of a file --------------------------------------------------------------------

nodes::groups::VideoInputGroupOptions no_film() {
  nodes::groups::VideoInputGroupOptions o;
  o.path = "/nonexistent/film.mp4";
  return o;
}

Graph played(const nodes::groups::VideoInputGroupOptions& o) {
  Graph g;
  g.add(nodes::groups::VideoInputGroup(o));
  g.add(nodes::Output());
  return g;
}

// A graph the backend carries whose file is not there: validate() finds nothing, and the build
// comes as far as opening the file (or, in a build of libsima_neat with no decoder, as far as
// that).
void carried_file(const std::string& row, Graph g) {
  (void)sima_test::validated(g, "", row);
  try {
    (void)g.build(RunOptions{});
  } catch (const NeatError& e) {
    const std::string what = e.what();
    const bool undecoded = what.find(decoder_fact()) != std::string::npos;
    require(undecoded || (e.report().error_code == error_codes::kFileNotFound &&
                          what.find("Graph::build: node FileInput '/nonexistent/film.mp4': there "
                                    "is no such file.") != std::string::npos),
            row + ": " + e.report().error_code + " " + what);
    std::cout << "[OK] " << row << "\n";
    return;
  }
  require(false, row + ": built without its file");
}

void file_rows() {
  const auto one_with = [](auto set) {
    nodes::groups::VideoInputGroupOptions o = no_film();
    set(o);
    return played(o);
  };
  using Options = nodes::groups::VideoInputGroupOptions;
  carried_file("file: VideoInputGroup", played(no_film()));
  carried_file("file: sync_mode", one_with([](Options& o) { o.sync_mode = true; }));
  carried_file("file: no Queue, the parser's other settings", one_with([](Options& o) {
                 o.insert_queue = false;
                 o.parse_enforce_au = false;
                 o.parse_config_interval = -1;
               }));
  carried_file("file: another video track",
               one_with([](Options& o) { o.demux_video_pad_index = 3; }));
  carried_file("file: output_caps", one_with([](Options& o) {
                 o.output_caps.enable = true;
                 o.output_caps.width = 640;
               }));
  {
    Graph g;
    const Graph film = nodes::groups::VideoInputGroup(no_film());
    g.connect(film, nodes::Output("a"));
    g.connect(film, nodes::Output("b", OutputOptions::Latest()));
    carried_file("file: two Outputs", std::move(g));
  }
  for (const CombinePolicy policy : {CombinePolicy::ByFrame, CombinePolicy::ByPts}) {
    Graph g;
    const Graph film = nodes::groups::VideoInputGroup(no_film());
    const auto left = nodes::Output("left");
    const auto right = nodes::Output("right");
    const auto both = nodes::Output("both", {.combine_policy = policy});
    g.connect(film, left).connect(film, right).connect(left, both).connect(right, both);
    carried_file("file: Combine " + std::to_string(static_cast<int>(policy)), std::move(g));
  }
  {
    Graph g;
    g.connect(nodes::groups::VideoInputGroup(no_film()),
              nodes::groups::VideoSender(sender_options()));
    carried_file("file: a groups::VideoSender that encodes", std::move(g));
  }
  {
    Graph g;
    g.connect(nodes::groups::VideoInputGroup(no_film()), nodes::Output("film"));
    g.connect(nodes::groups::RtspDecodedInput(options()), nodes::Output("camera"));
    const std::size_t before = camera().connections();
    carried_file("file: a camera beside it", std::move(g));
    require(camera().connections() == before, "file: the camera was connected without the file");
  }

  const std::string as_they_are =
      ", and the backend hands on the decoder's NV12 frames as they are";
  refused("file: use_videoconvert", one_with([](Options& o) { o.use_videoconvert = true; }),
          error_codes::kPipelineShape, "node VideoConvert",
          "it converts the decoded frames with GStreamer's videoconvert (the group's option "
          "use_videoconvert adds it)" +
              as_they_are);
  refused("file: use_videoscale", one_with([](Options& o) { o.use_videoscale = true; }),
          error_codes::kPipelineShape, "node VideoScale",
          "it scales the decoded frames with GStreamer's videoscale (the group's option "
          "use_videoscale adds it)" +
              as_they_are);
  refused("file: extra_fragment", one_with([](Options& o) { o.extra_fragment = "identity"; }),
          error_codes::kPipelineShape, "node CustomNode 'identity'",
          "it is a GStreamer fragment (the group's option extra_fragment adds it)");
  refused(
      "file: output_caps I420", one_with([](Options& o) {
        o.output_caps.enable = true;
        o.output_caps.format = FormatTag::I420;
      }),
      error_codes::kMediaCaps,
      "option format = I420 of node CapsRaw (the group's option output_caps)",
      "it asks for I420 frames, and the backend hands on the decoder's NV12 frames as they are");
  refused("file: output_caps in system memory", one_with([](Options& o) {
            o.output_caps.enable = true;
            o.output_caps.memory = CapsMemory::SystemMemory;
          }),
          error_codes::kOptionOutOfRange, "option SimaDecodeOptions::raw_output = false",
          "it converts the decoded frames with GStreamer's videoconvert, and the backend hands on "
          "the decoder's NV12 frames as they are (set SimaDecodeOptions::raw_output, or "
          "the group's option decoder_raw_output, to true: the default; VideoInputGroup "
          "clears it for output_caps in system memory)");
  const std::string source = "node FileInput '/nonexistent/film.mp4'";
  refused("file: its bytes to a parser",
          chained({nodes::FileInput(no_film().path), nodes::H264Parse(), nodes::SimaDecode()}),
          error_codes::kPipelineShape, source, kReads);
  refused("file: its encoded video to an Output",
          chained({nodes::FileInput(no_film().path), nodes::VideoTrackSelect(0),
                   nodes::H264ParseAu(1)}),
          error_codes::kPipelineShape, "",
          "it is fed the encoded video of a file, and this backend hands on a file's decoded "
          "frames only: put it behind the decoder (nodes::groups::VideoInputGroup ends in one)");
  // Two films meet by their own times; a camera's frames have none of these.
  for (const bool camera_beside : {false, true}) {
    const auto film = nodes::Output("film");
    const auto other = nodes::Output("other");
    const auto pair = nodes::Output("pair", {.match_within = std::chrono::milliseconds(20)});
    Graph g;
    g.connect(nodes::groups::VideoInputGroup(no_film()), film).connect(film, pair);
    g.connect(camera_beside ? nodes::groups::RtspDecodedInput(options())
                            : nodes::groups::VideoInputGroup(no_film()),
              other)
        .connect(other, pair);
    if (camera_beside) {
      refused("file: matched with a camera", std::move(g), error_codes::kPipelineShape, source,
              "its pictures have the times of the file, and it is matched together with a camera, "
              "whose frames have the time of their capture: give each an Output of its own, and "
              "pair what you pull in the program");
    } else {
      carried_file("file: two films matched by their times", std::move(g));
    }
  }
  {
    std::filesystem::create_directories(sima_test::test_tmp_root());
    const std::string saved = (sima_test::test_tmp_root() / "film_graph.json").string();
    played(no_film()).save(saved);
    refused("file: a loaded Graph", Graph::load(saved), error_codes::kOptionOutOfRange, source,
            "it comes from a saved Graph, which keeps no options of a source: build it in the "
            "program");
    decoded(options()).save(saved);
    refused("shape: a loaded Graph of a camera", Graph::load(saved), error_codes::kOptionOutOfRange,
            "",
            "it comes from a saved Graph, which keeps no options of a source: build it in the "
            "program");
    Graph decoder;
    decoder.add(nodes::SimaDecode());
    decoder.add(nodes::Output("frames"));
    decoder.save(saved);
    Graph units;
    units.add(nodes::RTSPInput(camera().url()));
    units.add(nodes::H264Depacketize());
    Graph g;
    g.connect(units, Graph::load(saved));
    refused("shape: a loaded decoder behind a camera", std::move(g), error_codes::kOptionOutOfRange,
            "",
            "it comes from a saved Graph, which keeps no options of a camera's nodes: build it in "
            "the program");
  }
}

// ---- an HTTP camera -------------------------------------------------------------------------

// No server: the loopback's port 1 refuses the connection.
nodes::groups::HttpMjpegDecodedInputOptions no_camera() {
  nodes::groups::HttpMjpegDecodedInputOptions o;
  o.url = std::string("http://") + kUser + ":" + kPassword + "@127.0.0.1:1/cam?pwd=" + kPassword;
  o.source_fps = 30;
  o.retries = 0;
  return o;
}

Graph watched(const nodes::groups::HttpMjpegDecodedInputOptions& o) {
  Graph g;
  g.add(nodes::groups::HttpMjpegDecodedInput(o));
  g.add(nodes::Output());
  return g;
}

// A graph the backend carries whose camera is not there, as carried_file.
void carried_http(const std::string& row, Graph g) {
  (void)sima_test::validated(g, "", row);
  try {
    (void)g.build(RunOptions{});
  } catch (const NeatError& e) {
    const std::string what = e.what();
    const bool undecoded = what.find(decoder_fact()) != std::string::npos;
    require(undecoded ||
                (e.report().error_code == error_codes::kIoOpen &&
                 what.find("Graph::build: node HttpSource 'http://<redacted>@127.0.0.1:1': it does "
                           "not answer (Connection refused).") != std::string::npos),
            row + ": " + e.report().error_code + " " + what);
    const std::string report = e.report().to_json();
    require((what + report).find(kPassword) == std::string::npos &&
                (what + report).find(kUser) == std::string::npos,
            row + ": a credential in " + report);
    std::cout << "[OK] " << row << "\n";
    return;
  }
  require(false, row + ": built without its camera");
}

void http_rows() {
  using Options = nodes::groups::HttpMjpegDecodedInputOptions;
  const auto one_with = [](auto set) {
    Options o = no_camera();
    set(o);
    return watched(o);
  };
  const auto source = [] { return nodes::HttpSource({.location = no_camera().url, .retries = 0}); };
  carried_http("http: HttpMjpegDecodedInput", watched(no_camera()));
  carried_http("http: every option with nothing to do here", one_with([](Options& o) {
                 o.is_live = false;
                 o.do_timestamp = false;
                 o.multipart_boundary = "frame";
                 o.multipart_single_stream = true;
                 o.insert_queue = false;
                 o.sync_mode = true;
                 o.sima_allocator_type = 1;
                 o.decoder_next_element = "CPU";
               }));
  carried_http("http: every option that is carried", one_with([](Options& o) {
                 o.timeout_seconds = 0;
                 o.user_agent = "a test";
                 o.ssl_strict = false;
                 o.out_format = FormatTag::NV16;
                 o.decoder_name = "eyes";
                 o.dec_width = 1280;
                 o.dec_height = 720;
                 o.dec_fps = 30;
                 o.num_buffers = 6;
                 o.output_caps.enable = true;
                 o.output_caps.format = FormatTag::NV16;
                 o.output_caps.width = 1280;
                 o.output_caps.height = 720;
                 o.output_caps.fps = 30;
               }));
  SimaDecodeOptions decode;
  decode.type = SimaDecodeType::MJPEG;
  carried_http("http: the nodes by hand",
               chained({source(), nodes::MultipartJpegDemux(), nodes::SimaDecode(decode)}));
  carried_http("http: a Queue that keeps the newest picture",
               chained({source(), nodes::MultipartJpegDemux(),
                        nodes::Queue(QueueOptions{1, OverflowPolicy::KeepLatest}),
                        nodes::SimaDecode(decode)}));
  {
    Graph g;
    const Graph from = nodes::groups::HttpMjpegDecodedInput(no_camera());
    g.connect(from, nodes::Output("a", OutputOptions::Latest()));
    g.connect(from, nodes::groups::VideoSender(sender_options()));
    carried_http("http: an Output and a groups::VideoSender that encodes", std::move(g));
  }
  {
    const auto left = nodes::Output("left");
    const auto right = nodes::Output("right");
    const auto pair = nodes::Output("pair", {.match_within = std::chrono::milliseconds(20)});
    Graph g;
    g.connect(nodes::groups::HttpMjpegDecodedInput(no_camera()), left).connect(left, pair);
    g.connect(nodes::groups::HttpMjpegDecodedInput(no_camera()), right).connect(right, pair);
    carried_http("http: two cameras matched by their times", std::move(g));
  }
  {
    Graph g;
    g.connect(nodes::groups::HttpMjpegDecodedInput(no_camera()), nodes::Output("http"));
    g.connect(nodes::groups::RtspDecodedInput(options()), nodes::Output("rtsp"));
    carried_http("http: an RTSP camera beside it", std::move(g));
  }

  const std::string as_they_are =
      ", and the backend hands on the decoder's NV12 frames as they are";
  refused("http: use_videoconvert", one_with([](Options& o) { o.use_videoconvert = true; }),
          error_codes::kPipelineShape, "node VideoConvert",
          "it converts the decoded frames with GStreamer's videoconvert (the group's option "
          "use_videoconvert adds it)" +
              as_they_are);
  refused("http: use_videoscale", one_with([](Options& o) { o.use_videoscale = true; }),
          error_codes::kPipelineShape, "node VideoScale",
          "it scales the decoded frames with GStreamer's videoscale (the group's option "
          "use_videoscale adds it)" +
              as_they_are);
  carried_http("http: use_videorate", one_with([](Options& o) { o.use_videorate = true; }));
  refused("http: extra_fragment", one_with([](Options& o) { o.extra_fragment = "identity"; }),
          error_codes::kPipelineShape, "node CustomNode 'identity'",
          "it is a GStreamer fragment (the group's option extra_fragment adds it)");
  refused("http: header_capture",
          one_with([](Options& o) { o.header_capture.headers = {"Image-Index"}; }),
          error_codes::kOptionOutOfRange, "option MultipartJpegDemuxOptions::header_capture",
          "it puts headers of the parts into Sample::attributes "
          "(HttpMjpegDecodedInputOptions::header_capture sets it), and this backend reads no "
          "part's headers");
  refused("http: decoder_raw_output = false",
          one_with([](Options& o) { o.decoder_raw_output = false; }),
          error_codes::kOptionOutOfRange, "option SimaDecodeOptions::raw_output = false",
          "it converts the decoded frames with GStreamer's videoconvert, and the backend hands on "
          "the decoder's NV12 frames as they are (set SimaDecodeOptions::raw_output, or the "
          "group's option decoder_raw_output, to true: the default; VideoInputGroup clears it for "
          "output_caps in system memory)");
  refused("http: another scheme", one_with([](Options& o) { o.url = "rtsp://127.0.0.1/cam"; }),
          error_codes::kOptionOutOfRange, "node HttpSource",
          "its URL is no http:// or https:// address");
  refused("http: no scheme", one_with([](Options& o) { o.url = "127.0.0.1/cam"; }),
          error_codes::kOptionOutOfRange, "node HttpSource",
          "its URL is no http:// or https:// address");
  refused("http: a Queue that keeps the oldest pictures",
          chained({source(), nodes::MultipartJpegDemux(),
                   nodes::Queue(QueueOptions{1, OverflowPolicy::DropIncoming}),
                   nodes::SimaDecode(decode)}),
          error_codes::kOptionOutOfRange, "",
          "it keeps the oldest pictures (QueueOptions::overflow_policy DropIncoming), and this "
          "backend hands the newest one of an HTTP camera to the decoder: use KeepLatest");
  refused("http: its pictures to an Output",
          chained({source(), nodes::MultipartJpegDemux(), nodes::JpegParse()}),
          error_codes::kPipelineShape, "",
          "it is fed the JPEG pictures of an HTTP camera, and this backend hands on that camera's "
          "decoded frames only: put it behind the decoder (nodes::groups::HttpMjpegDecodedInput "
          "ends in one)");
  refused("http: a page, no multipart stream",
          chained({source(), nodes::JpegParse(), nodes::SimaDecode(decode)}),
          error_codes::kPipelineShape, "", kReads);
  refused("http: an RTSP camera's packets to MultipartJpegDemux",
          chained({nodes::RTSPInput(camera().url()), nodes::MultipartJpegDemux(),
                   nodes::SimaDecode(decode)}),
          error_codes::kPipelineShape, "",
          "it stands where a camera's chain on this backend has none (RTSPInput, Queue, the "
          "depacketizer, Queue, JpegParse or a caps fixup, the decoder, a Queue, a Model's stages, "
          "Outputs)");
  std::filesystem::create_directories(sima_test::test_tmp_root());
  const std::string saved = (sima_test::test_tmp_root() / "http_graph.json").string();
  watched(no_camera()).save(saved);
  refused("http: a loaded Graph", Graph::load(saved), error_codes::kOptionOutOfRange, "",
          "it comes from a saved Graph, which keeps no options of a source: build it in the "
          "program");
}

void model_rows(const std::string& archive) {
  const Model nv12(archive, model_options(PreprocessColorFormat::NV12));
  {
    Graph g;
    g.add(nodes::groups::VideoInputGroup(no_film()));
    g.add(nv12.preprocess());
    g.add(nv12.inference());
    g.add(nv12.postprocess());
    g.add(nodes::Output());
    carried_file("model: an NV12 YOLOv8 behind a file", std::move(g));
  }
  carried("model: an NV12 YOLOv8 behind the camera", camera_into(nv12));
  carried("model: a sender beside it", example(nv12, CombinePolicy::None));
  carried("model: a sender beside it, debug frames by capture time",
          example(nv12, CombinePolicy::ByPts), "SimaDecode", 1U, AfterBuild::Failed);
  carried("model: a sender beside it, debug frames by frame number",
          example(nv12, CombinePolicy::ByFrame), "SimaDecode", 1U, AfterBuild::Failed);
  {
    GraphLinkOptions live;
    live.policy = GraphLinkPolicy::RealtimeLatestByStream;
    live.queue_depth = 3;
    live.stream_id = "stream0";
    carried("model: a sender beside it, live links", example(nv12, CombinePolicy::None, live));
  }
  {
    Graph g;
    g.add(nodes::groups::RtspDecodedInput(options()));
    g.add(nodes::Queue(QueueOptions{1, OverflowPolicy::KeepLatest}));
    g.add(nv12.preprocess());
    g.add(nv12.inference());
    g.add(nv12.postprocess());
    g.add(nodes::Output());
    carried("model: a Queue behind the decoder, in front of the model", std::move(g));
  }
  {
    Graph g;
    g.add(nodes::groups::RtspDecodedInput(options()));
    g.add(nv12.preprocess());
    g.add(nodes::Queue(QueueOptions{1, OverflowPolicy::KeepLatest}));
    g.add(nv12.inference());
    g.add(nv12.postprocess());
    g.add(nodes::Output());
    refused(
        "model: a Queue between the model's stages", std::move(g), error_codes::kPipelineShape,
        "node Queue",
        "it drops frames, or stands behind a Model's stage or the last Node, and the Queue that "
        "decides what happens to a camera's decoded frames stands right behind the decoder");
  }
  carried("model: the default chain of 2 cameras into an NV12 YOLOv8 (a merge)",
          merged(2, detector(&nv12)), "SimaDecode", 2U, AfterBuild::Lost);
  carried("model: the default chain of 8 cameras into an NV12 YOLOv8 (a merge)",
          merged(8, detector(&nv12)), "SimaDecode", 8U, AfterBuild::Lost);
  carried("model: an H.264 and an H.265 camera into an NV12 YOLOv8 (a merge)",
          mixed_codecs(detector(&nv12)), "SimaDecode", 2U, AfterBuild::Lost);
  carried("model: 2 cameras and an Input of NV12 frames into an NV12 YOLOv8 (a merge)",
          merged_with_input(2, detector(&nv12), nv12_frames()), "SimaDecode", 2U,
          AfterBuild::Failed);
  const Model bgr(archive, model_options(PreprocessColorFormat::BGR));
  const std::size_t before = camera().connections();
  std::string what;
  try {
    (void)camera_into(bgr).build(RunOptions{});
  } catch (const NeatError& e) {
    what = e.what();
  }
  require_contains(what,
                   "\nExpected format: BGR (the Model's input format)\nReceived format: NV12\n",
                   "model: a BGR YOLOv8 behind the camera");
  require(camera().connections() == before, "model: a BGR YOLOv8: connected to the camera");
  std::cout << "[OK] model: a BGR YOLOv8 behind the camera\n";
  // A 4:2:2 Motion JPEG camera (out_format = NV16), and a Model whose input format is unset, which
  // takes each camera's own frames.
  RtspDecodedInputOptions mjpeg422 = options();
  mjpeg422.codec = RtspCodec::MJPEG;
  mjpeg422.out_format = FormatTag::NV16;
  const Model unset(archive, model_options(PreprocessColorFormat::Auto));
  carried("model: an NV12 camera, the Model's input format unset", camera_into(unset));
  carried("model: an NV16 camera, the Model's input format unset", camera_into(unset, mjpeg422));
  // A Model that reads NV12 frames takes an NV16 camera too, alone or in a merge beside an NV12
  // camera: its preproc is asked for the camera's format. A Model of another format refuses it.
  const auto nv16_merge = [&] {
    const Graph into = detector(&nv12);
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), into);
    g.connect(nodes::groups::RtspDecodedInput(mjpeg422), into);
    return g;
  };
  carried("model: an NV16 camera into an NV12 Model", camera_into(nv12, mjpeg422));
  carried("model: an H.264 and an NV16 camera into an NV12 Model (a merge)", nv16_merge(),
          "SimaDecode", 2U, AfterBuild::Lost);
  // a Model that reads NV16 frames runs behind 4:2:2 Motion JPEG cameras,
  // one or several of one merge.
  const Model nv16(archive, model_options(PreprocessColorFormat::NV16));
  carried("model: an NV16 camera into an NV16 YOLOv8", camera_into(nv16, mjpeg422));
  carried("model: an NV12 camera into an NV16 YOLOv8", camera_into(nv16));
  carried("model: 2 NV16 cameras into an NV16 YOLOv8 (a merge)",
          merged(2, detector(&nv16), nullptr, mjpeg422), "SimaDecode", 2U, AfterBuild::Lost);
  // A USB camera of format "YUYV" in front of a Model that reads NV12, NV16 or YUYV frames: the
  // route is planned for the camera's YUYV frames (a YUYV Model's preproc with the camera's
  // colour), and the build goes on to look for the camera (none is connected here: the probe's
  // text). A Model of another format is refused with misconfig.media_format before the camera is
  // looked for. `preproc`: the program's own preproc node in place of the Model's (GStreamer's way
  // to give a YUYV Model its colour).
  const auto usb_yuyv_into = [](const Model& model, std::shared_ptr<Node> preproc = nullptr) {
    CameraInputOptions opt;
    opt.transport = CameraTransport::USB;
    opt.camera_name = "usb-0000:00:14.0-1";
    opt.width = 640;
    opt.height = 480;
    opt.format = "YUYV";
    Graph g;
    g.add(nodes::CameraInput(opt));
    if (preproc) {
      g.add(std::move(preproc));
    } else {
      g.add(model.preprocess());
    }
    g.add(model.inference());
    g.add(model.postprocess());
    g.add(nodes::Output());
    return g;
  };
  const Model yuyv(archive, model_options(PreprocessColorFormat::YUYV));
  // On GStreamer a YUYV Model's preproc takes its frames' colour from the program
  // (PreprocOptions::input_color): here BT.601 limited range, as a webcam states it.
  const auto stating_colour = [](const Model& model) -> std::shared_ptr<Node> {
    PreprocOptions o(model);
    ImageColorOptions colour;
    colour.matrix = ImageColorMatrix::Bt601;
    colour.range = ImageYuvRange::Limited;
    o.input_color = colour;
    return nodes::Preproc(std::move(o));
  };
  for (const auto& [row, model] :
       {std::pair<const char*, const Model*>{"model: a YUYV camera into an NV12 YOLOv8", &nv12},
        {"model: a YUYV camera into an NV16 YOLOv8", &nv16},
        {"model: a YUYV camera into a YUYV YOLOv8", &yuyv}}) {
    std::string text;
    try {
      (void)usb_yuyv_into(*model).build(RunOptions{});
    } catch (const std::exception& e) {
      text = e.what();
    }
    require(text.find("CameraInput: no USB camera with ID 'usb-0000:00:14.0-1'") !=
                std::string::npos,
            std::string(row) + ": the build says: " + text);
    std::cout << "[OK] " << row << "\n";
  }
  {
    // A USB camera's JPEGs (format "MJPEG") straight into a Model's first stage: refused by the
    // planner, before any camera is opened (no camera of this ID exists).
    const char* const row = "model: a USB MJPEG camera into a YOLOv8";
    CameraInputOptions opt;
    opt.transport = CameraTransport::USB;
    opt.camera_name = "usb-0000:00:14.0-1";
    opt.width = 640;
    opt.height = 480;
    opt.format = "MJPEG";
    Graph g;
    g.add(nodes::CameraInput(opt));
    g.add(nv12.preprocess());
    g.add(nv12.inference());
    g.add(nv12.postprocess());
    g.add(nodes::Output());
    std::string text;
    std::string code;
    try {
      (void)g.build(RunOptions{});
    } catch (const NeatError& e) {
      text = e.what();
      code = e.report().error_code;
    }
    require(code == error_codes::kPipelineShape &&
                text.find("is not carried by the Dataflow backend: it is fed a USB camera's JPEG "
                          "frames (format \"MJPEG\"), which go on this backend to Outputs or to a "
                          "SimaDecode of type MJPEG") != std::string::npos,
            std::string(row) + ": code " + code + ": " + text);
    std::cout << "[OK] " << row << "\n";
  }
  {
    // A program's own Preproc stating input_color in front of a YUYV Model's inference (the
    // GStreamer backend's way): planned, and the build goes on to look for the camera.
    const char* const row = "model: a YUYV camera into a program's Preproc that states input_color";
    std::string text;
    std::string code;
    try {
      (void)usb_yuyv_into(yuyv, stating_colour(yuyv)).build(RunOptions{});
    } catch (const NeatError& e) {
      text = e.what();
      code = e.report().error_code;
    }
    require(text.find("is not carried") == std::string::npos &&
                text.find("no USB camera") != std::string::npos,
            std::string(row) + ": code " + code + ": " + text);
    std::cout << "[OK] " << row << "\n";
  }
  {
    const char* const row = "model: a YUYV camera into a BGR YOLOv8";
    std::string text;
    std::string code;
    try {
      (void)usb_yuyv_into(bgr).build(RunOptions{});
    } catch (const NeatError& e) {
      text = e.what();
      code = e.report().error_code;
    }
    require(code == error_codes::kMediaFormat, std::string(row) + ": code " + code + ": " + text);
    require_contains(text,
                     "\nExpected format: BGR (the Model's input format)\nReceived format: YUYV "
                     "(format \"YUYV\")",
                     row);
    std::cout << "[OK] " << row << "\n";
  }
  {
    // A YUYV webcam and an IP camera (NV12) merged in front of an NV12 YOLOv8: two layouts, each
    // camera's frames run by its own layout's preproc; the build goes on to look for the webcam,
    // opened before the IP camera connects.
    const char* const row = "model: a YUYV and an H.264 camera into an NV12 YOLOv8 (a merge)";
    CameraInputOptions opt;
    opt.transport = CameraTransport::USB;
    opt.camera_name = "usb-0000:00:14.0-1";
    opt.width = 640;
    opt.height = 480;
    opt.format = "YUYV";
    const Graph into = detector(&nv12);
    Graph g;
    Graph webcam;
    webcam.add(nodes::CameraInput(opt));
    g.connect(webcam, into);
    g.connect(nodes::groups::RtspDecodedInput(options()), into);
    std::string text;
    try {
      (void)g.build(RunOptions{});
    } catch (const std::exception& e) {
      text = e.what();
    }
    require_contains(text, "CameraInput: no USB camera with ID 'usb-0000:00:14.0-1'", row);
    std::cout << "[OK] " << row << "\n";
  }
  // A USB camera of format "MJPEG" whose JPEGs go to an Output beside its SimaDecode (a tap), the
  // decoder's frames into a Model of the decoder's format: the route is planned, and the build goes
  // on to look for the camera (none is connected here: the probe's text).
  {
    const char* const row = "model: a USB camera's JPEGs to an Output beside its SimaDecode "
                            "(NV16), into an NV16 YOLOv8";
    CameraInputOptions opt;
    opt.transport = CameraTransport::USB;
    opt.camera_name = "usb-0000:00:14.0-1";
    opt.width = 640;
    opt.height = 480;
    opt.format = "MJPEG";
    SimaDecodeOptions decode;
    decode.type = SimaDecodeType::MJPEG;
    decode.out_format = FormatTag::NV16;
    auto usb_camera = nodes::CameraInput(opt);
    auto decoder = nodes::SimaDecode(decode);
    Graph g;
    g.connect(usb_camera, decoder);
    g.connect(decoder, detector(&nv16));
    g.connect(usb_camera, nodes::Output("jpegs"));
    std::string text;
    try {
      (void)g.build(RunOptions{});
    } catch (const std::exception& e) {
      text = e.what();
    }
    require_contains(text, "CameraInput: no USB camera with ID 'usb-0000:00:14.0-1'", row);
    std::cout << "[OK] " << row << "\n";
  }
  // A tap beside a Motion JPEG or an H.265 camera's decoder (graphs::Branch behind
  // RtspEncodedInput) whose frames go into a Model: carried, the build goes on to the camera as
  // without the tap; a Model that reads NV12 frames takes the decoder's NV16 frames too, as without
  // the tap.
  const auto tap_into = [&](const Model& model, FormatTag out_format,
                            RtspCodec codec = RtspCodec::MJPEG) {
    nodes::groups::RtspEncodedInputOptions o;
    o.url = camera().url();
    o.codec = codec;
    o.source_fps = 30;
    SimaDecodeOptions decode;
    decode.type = codec == RtspCodec::H265 ? SimaDecodeType::H265 : SimaDecodeType::MJPEG;
    decode.out_format = out_format;
    Graph branch = graphs::Branch("encoded", {"units", "decode"});
    Graph units("units");
    units.add(nodes::Input("units"));
    units.add(nodes::Output("units_out"));
    Graph decoded_frames("decode");
    decoded_frames.add(nodes::Input("decode"));
    decoded_frames.add(nodes::SimaDecode(decode));
    decoded_frames.add(model.preprocess());
    decoded_frames.add(model.inference());
    decoded_frames.add(model.postprocess());
    decoded_frames.add(nodes::Output("detections"));
    Graph g;
    g.connect(nodes::groups::RtspEncodedInput(o), branch);
    g.connect(branch, units);
    g.connect(branch, decoded_frames);
    return g;
  };
  for (const auto& [row, graph] :
       {std::pair<const char*, std::function<Graph()>>{
            "model: a tap beside an NV16 Motion JPEG decoder into an NV16 YOLOv8",
            [&] { return tap_into(nv16, FormatTag::NV16); }},
        {"model: a tap beside an NV12 Motion JPEG decoder into an NV12 YOLOv8",
         [&] { return tap_into(nv12, FormatTag::NV12); }},
        {"model: a tap beside an NV16 Motion JPEG decoder into an NV12 YOLOv8",
         [&] { return tap_into(nv12, FormatTag::NV16); }},
        {"model: a tap beside an H.265 decoder into an NV12 YOLOv8",
         [&] { return tap_into(nv12, FormatTag::NV12, RtspCodec::H265); }}}) {
    carried(row, graph());
  }
  // A pushed Input beside NV16 cameras stays refused: its frames are copied into an NV12 layout.
  for (const auto& [row, graph] :
       {std::pair<const char*, std::function<Graph()>>{
            "model: 2 NV16 cameras and an Input of NV12 frames into an NV12 Model (a merge): the "
            "pushed Input takes NV12 frames",
            [&] {
              return merged_with_input(2, detector(&nv12), nv12_frames(), 2U, nullptr, mjpeg422);
            }},
        {"model: 2 NV16 cameras and an Input of NV12 frames into an NV16 YOLOv8 (a merge): the "
         "pushed Input takes NV12 frames",
         [&] {
           return merged_with_input(2, detector(&nv16), nv12_frames(), 2U, nullptr, mjpeg422);
         }},
        {"merge: 2 NV16 cameras and an Input of NV12 frames into one Output: the pushed Input "
         "takes NV12 frames",
         [&] { return merged_with_input(2, detector(), nv12_frames(), 2U, nullptr, mjpeg422); }}}) {
    refused(row, graph(), error_codes::kPipelineShape, "Input [app]",
            "it joins a merge in which node SimaDecode gives NV16 frames (out_format = NV16), and "
            "a pushed Input of a merge on this backend takes NV12 frames");
  }
  {
    // Cameras of two formats in front of a Model are planned once they answer, each by its own
    // layout's preproc and BoxDecode kernel (the cameras here hang up first).
    const Graph into = detector(&nv16);
    Graph g;
    g.connect(nodes::groups::RtspDecodedInput(options()), into);
    g.connect(nodes::groups::RtspDecodedInput(mjpeg422), into);
    carried("model: an NV12 and an NV16 camera into an NV16 YOLOv8 (a merge)", std::move(g),
            "SimaDecode", 2U, AfterBuild::Lost);
  }
}

} // namespace

int main(int argc, char** argv) {
  std::string archive;
  ::unsetenv("http_proxy"); // a proxy of the machine's is not asked
  sima_test::get_arg(argc, argv, "--model-package", archive);
  for (const char* name : {"SIMA_TEST_PREPROC_MODEL_PACKAGE", "SIMA_YOLO_TAR"}) {
    if (const char* staged = std::getenv(name); archive.empty() && staged) {
      archive = staged;
    }
  }
  try {
    sima_test::select_backend(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
  return sima_test::run_test("unit_dataflow_camera_plan_test", [&] {
    shape();
    merge_rows();
    pushed_rows();
    total_rows();
    node_rows();
    caps_rows();
    rate_rows();
    codec_rows();
    option_rows();
    accepted();
    sender_rows();
    forwarding_rows();
    pushed_sender_rows();
    file_rows();
    http_rows();
    if (archive.empty()) {
      std::cout << "[SKIP] model: no YOLOv8 package (--model-package, "
                   "SIMA_TEST_PREPROC_MODEL_PACKAGE or SIMA_YOLO_TAR)\n";
    } else {
      model_rows(archive);
    }
  });
}
