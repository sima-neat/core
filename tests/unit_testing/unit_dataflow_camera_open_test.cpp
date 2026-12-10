// The camera's session opened at a Dataflow build (DataflowMediaSource.h, open_dataflow_camera),
// against the runtime's scripted RTSP server (tests/support/rtsp_script_server.h of the runtime) on
// 127.0.0.1: what the build throws for each way a camera cannot be opened, in the form GStreamer's
// build gives the same failure (its code, title, Stage, Source and actions; this backend's
// Diagnostic ID), with no credential in any text; a camera that opens, and a frame size the options
// state that is not the camera's. No device is opened.
//
// Rows:
//   refused      nothing listens on the port: io.rtsp_connection_failed
//   not found    DESCRIBE answered 404: io.rtsp_connection_failed
//   rejected     credentials refused twice (401, then 401 to the Authorization): io.open
//   missing      the camera asks for credentials the URL does not give: io.open
//   no H.264     the SDP has no H.264 video: codec.invalid_h264_stream
//   opened       a camera set up (open ends at SETUP; PLAY comes when a Session starts it): the
//                session's description; the options' stated size against it; released unplayed,
//                the session is torn down without a PLAY
//   pull errors  what a camera Run's pull returns for each runtime Error it can meet
//                (dataflow_camera_pull_failure): a silent camera (the runtime's code for it is
//                Timeout, as a pull's deadline is) and a lost one are io.rtsp_connection_failed, a
//                stream without a keyframe codec.invalid_h264_stream, the pull's own deadline
//                Timeout, the stream's end Closed with io.source_ended, a mid-stream size change
//                the not-carried form, a decoder failure codec.decode_failed
//   options      tcp and the reconnect options carried into the runtime's source's options
//   source label the label of a camera's events and of its loss, per source: the plan's first
//                label for one segment; else the segment or fused branch that holds that source
//   lost camera  a camera that plays, then its connection closes (no reconnect): its Disconnected
//                is queued when the pull finds the end, and the end is Closed with
//                io.rtsp_connection_failed and the source's label (dataflow_camera_on_event,
//                dataflow_camera_end); no event, PullError or label names the URL's user or password
//   camera ends  the other terminal answers: the server's end Closed io.source_ended; a camera back
//                at another size (Disconnected(Resized)) on a camera with its own Output the
//                mid-stream size error (Error, pipeline.shape, the text quoted below); a loss over
//                UDP with datagrams dropped as too large one sentence more
//   export       the plan run_to_json and the run exports draw a camera Run's topology from names
//   the
//                source without its credentials (redact_dataflow_camera_plan)
//   frames       what happens to the decoded frames (DECISIONS.md 70): the policy and depth of the
//                frames' link for no Queue behind the decoder and a Queue of each policy
//                (dataflow_camera_frames_policy, dataflow_camera_frames_depth)
#include "nodes/io/RTSPInput.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/RtspReconnect.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "test_main.h"
#include "test_utils.h"

#include "dataflow/media/fault.h"
#include "support/rtsp_script_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;
namespace t = simaai::dataflow::test;

constexpr const char* kUser = "camuser";
constexpr const char* kPassword = "s3cret";

std::string reply(const std::string& status, const std::string& headers = "",
                  const std::string& body = "") {
  return "RTSP/1.0 " + status + "\r\nCSeq: {cseq}\r\n" + headers +
         (body.empty() ? "" : "Content-Length: " + std::to_string(body.size()) + "\r\n") + "\r\n" +
         body;
}

// A 1280x720 High-profile SPS and its PPS (the runtime's media tests' stream).
const std::string kSdp = "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\n"
                         "a=rtpmap:96 H264/90000\r\n"
                         "a=fmtp:96 packetization-mode=1;sprop-parameter-sets="
                         "Z2QAH6yyAKALdgIgAAADACAAAAeB4wZJ,aOvMsiw=\r\na=control:stream=0\r\n";
const std::string kAudioSdp = "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=audio 0 RTP/AVP 97\r\n"
                              "a=rtpmap:97 opus/48000/2\r\na=control:stream=0\r\n";

std::vector<t::ScriptStep> handshake(const std::string& sdp) {
  std::vector<t::ScriptStep> s = {
      {"OPTIONS", reply("200 OK", "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"), "",
       false, ""},
      {"DESCRIBE", reply("200 OK", "Content-Type: application/sdp\r\n", sdp), "", false, ""},
      {"SETUP",
       reply("200 OK",
             "Transport: RTP/AVP/TCP;unicast;interleaved=0-1\r\nSession: s1;timeout=60\r\n"),
       "", false, ""},
  };
  return s;
}

// The handshake and the PLAY that a started Session sends (the runtime's start in two steps: open
// ends at SETUP, the source plays when its Session starts); `stream` runs once PLAY is answered.
std::vector<t::ScriptStep> played(const std::string& sdp,
                                  std::function<void(t::ScriptStream&)> stream) {
  std::vector<t::ScriptStep> s = handshake(sdp);
  s.push_back({"PLAY", reply("200 OK", "Session: s1\r\n"), "", false, ""});
  s.back().stream = std::move(stream);
  return s;
}

// The chain RtspDecodedInput adds, as the compiler hands it over (vertices 0, 2, 5 of the group's
// nodes, a Graph whose suffix is "_1").
runtime::DataflowCameraConfig camera(const std::string& url, int width = -1, int height = -1) {
  const std::vector<std::shared_ptr<Node>> chain{
      nodes::RTSPInput(url), nodes::H264Depacketize(96, -1, 30, width, height, width > 0),
      nodes::SimaDecode()};
  const std::vector<std::size_t> vertices{0, 2, 5};
  pipeline_internal::DataflowNotCarried why;
  std::optional<runtime::DataflowCameraConfig> out =
      runtime::plan_dataflow_camera(chain, vertices, "", "_1", &why);
  require(out.has_value(), "the chain plans: " + why.subject + ": " + why.fact);
  require(out->source_element == "n0_rtspsrc_1" && out->stream_name == "n5_decoder_1",
          "the elements' names: " + out->source_element + ", " + out->stream_name);
  return *out;
}

std::chrono::steady_clock::time_point in(std::chrono::seconds s) {
  return std::chrono::steady_clock::now() + s;
}

// The build's error for `config`'s camera, exactly as GStreamer's build renders it with this
// backend's Diagnostic ID.
void fails(const std::string& row, const runtime::DataflowCameraConfig& config,
           const std::string& code, const std::string& title,
           const std::vector<std::string>& actions, const std::string& id) {
  std::string what;
  std::string report;
  try {
    (void)runtime::open_dataflow_camera(config, in(std::chrono::seconds(10)));
  } catch (const NeatError& e) {
    what = e.what();
    report = e.report().to_json();
    require(e.report().error_code == code, row + ": code " + e.report().error_code);
  }
  std::string body = "[" + code + "] " + title +
                     "\n\nStage: n0_rtspsrc_1\nSource: " + config.source_url + "\n\nHow to fix:";
  for (const std::string& action : actions) {
    body += "\n- " + action;
  }
  body += "\n\nDiagnostic ID: " + id;
  require(what == body, row + ": the error is\n" + what + "\nwhere\n" + body + "\nis expected");
  for (const std::string& text : {what, report}) {
    require(text.find(kPassword) == std::string::npos && text.find(kUser) == std::string::npos,
            row + ": a credential in: " + text);
  }
  std::cout << "[OK] " << row << "\n";
}

const std::vector<std::string> kConnection = {
    "Confirm that the RTSP server is running and verify the host, port, and mount path.",
    "Check network reachability from the DevKit.",
    "Verify credentials if the stream requires authentication.",
};
const std::vector<std::string> kCredentials = {
    "Verify the username, password, token, or other credentials configured for the source.",
    "Confirm that the account is allowed to access the requested stream or resource.",
};

std::string userinfo() {
  return std::string(kUser) + ":" + kPassword;
}

} // namespace

RUN_TEST(
    "unit_dataflow_camera_open_test", ([] {
      {
        // A port nobody listens on: one taken and closed again.
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        socklen_t len = sizeof(a);
        require(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 &&
                    ::getsockname(fd, reinterpret_cast<sockaddr*>(&a), &len) == 0,
                "a free port");
        ::close(fd);
        const std::string url =
            "rtsp://" + userinfo() + "@127.0.0.1:" + std::to_string(ntohs(a.sin_port)) + "/cam";
        fails("refused", camera(url), error_codes::kRtspConnectionFailed,
              "Neat could not connect to the RTSP source.", kConnection,
              "dataflow.rtsp_connection_failed");
      }
      {
        t::ScriptServer server({
            {"OPTIONS", reply("200 OK", "Public: OPTIONS, DESCRIBE\r\n"), "", false, ""},
            {"DESCRIBE", reply("404 Not Found"), "", false, ""},
        });
        fails("not found", camera(server.url("/cam", userinfo())),
              error_codes::kRtspConnectionFailed, "Neat could not connect to the RTSP source.",
              kConnection, "dataflow.rtsp_connection_failed");
      }
      {
        const std::string challenge =
            "WWW-Authenticate: Digest realm=\"cam\", nonce=\"abc123\"\r\n";
        t::ScriptServer server({
            {"OPTIONS", reply("200 OK", "Public: OPTIONS, DESCRIBE\r\n"), "", false, ""},
            {"DESCRIBE", reply("401 Unauthorized", challenge), "", false, ""},
            {"DESCRIBE", reply("401 Unauthorized", challenge), "", false, ""},
        });
        fails("rejected", camera(server.url("/cam", userinfo())), error_codes::kIoOpen,
              "The remote source rejected the supplied credentials.", kCredentials,
              "dataflow.authentication_failed");
      }
      {
        t::ScriptServer server({
            {"OPTIONS", reply("200 OK", "Public: OPTIONS, DESCRIBE\r\n"), "", false, ""},
            {"DESCRIBE", reply("401 Unauthorized", "WWW-Authenticate: Basic realm=\"cam\"\r\n"), "",
             false, ""},
        });
        fails("missing", camera(server.url("/cam")), error_codes::kIoOpen,
              "The remote source rejected the supplied credentials.", kCredentials,
              "dataflow.authentication_failed");
      }
      {
        t::ScriptServer server(handshake(kAudioSdp));
        fails("no H.264", camera(server.url("/cam", userinfo())), error_codes::kInvalidH264Stream,
              "No valid H.264 frames were found in the input.",
              {"Confirm that the source contains H.264 video and is not empty or truncated.",
               "Use decoder settings that match the source codec."},
              "dataflow.invalid_h264_stream");
      }
      {
        t::ScriptServer server(handshake(kSdp));
        const runtime::DataflowCameraConfig config = camera(server.url("/cam"), 640, 360);
        std::optional<simaai::dataflow::media::RtspSession> session(
            runtime::open_dataflow_camera(config, in(std::chrono::seconds(10))));
        const auto d = session->description();
        require(d.width > 0 && d.height > 0 && d.coded_width >= d.width &&
                    d.coded_height >= d.height && d.max_unit_bytes > 0,
                "opened: the camera's description");
        require(server.errors().empty(), "opened: the server saw what it expected");
        const pipeline_internal::DataflowNotCarried size =
            runtime::dataflow_camera_size_check(config, d.width, d.height);
        const std::string expected =
            "option H264Depacketize::h264_width, h264_height = 640x360 is not carried by "
            "the Dataflow backend: it differs from the camera's " +
            std::to_string(d.width) + "x" + std::to_string(d.height) +
            " frames, and the backend hands on the camera's frames at their own size";
        require(pipeline_internal::dataflow_not_carried_sentence(size) == expected &&
                    size.code == std::string(error_codes::kOptionOutOfRange),
                "opened: a stated size that is not the camera's: " +
                    pipeline_internal::dataflow_not_carried_sentence(size));
        require(
            !runtime::dataflow_camera_size_check(
                camera(server.url("/cam"), static_cast<int>(d.width), static_cast<int>(d.height)),
                d.width, d.height),
            "opened: the camera's own size, stated");
        // A session set up and never played (no Session started it): released, it is torn down
        // without a PLAY (the server's script ends at SETUP; a PLAY would be answered unasked).
        session.reset();
        std::vector<std::string> seen = server.requests();
        for (int i = 0; i < 100 && (seen.empty() || seen.back().rfind("TEARDOWN", 0) != 0); ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          seen = server.requests();
        }
        require(server.errors().empty() && seen.size() == 4U &&
                    seen.back().rfind("TEARDOWN", 0) == 0,
                "opened: released unplayed, the last of " + std::to_string(seen.size()) +
                    " requests is TEARDOWN, no PLAY");
        std::cout << "[OK] opened: " << d.width << "x" << d.height << ", coded " << d.coded_width
                  << "x" << d.coded_height << "\n";
      }
      {
        namespace rt = simaai::dataflow;
        namespace m = simaai::dataflow::media;
        struct Row {
          const char* what;
          rt::Error error;
          PullStatus status;
          std::string code;
          std::string text;
        };
        rt::Error size = rt::make_error(rt::ErrorCode::Unsupported, rt::Phase::Process,
                                        "DecodeOp: the camera's frame size changed");
        size.origin = rt::Origin::Codecs;
        rt::Error decoder = rt::make_error(rt::ErrorCode::Internal, rt::Phase::Process,
                                           "DecodeOp: the decoder failed");
        decoder.origin = rt::Origin::Codecs;
        const Row rows[] = {
            {"a silent camera", m::make_fault_error(m::Fault::Silence, rt::Phase::Process),
             PullStatus::Error, error_codes::kRtspConnectionFailed,
             "Run::pull: Neat lost the connection to the RTSP source (RTSP: the source sent "
             "nothing for 20 s)"},
            {"a lost camera", m::make_fault_error(m::Fault::SessionLost, rt::Phase::Process),
             PullStatus::Error, error_codes::kRtspConnectionFailed,
             "Run::pull: Neat lost the connection to the RTSP source (RTSP: the connection to "
             "the source was lost)"},
            {"no keyframe", m::make_fault_error(m::Fault::NoKeyframe, rt::Phase::Process),
             PullStatus::Error, error_codes::kInvalidH264Stream,
             "Run::pull: RTSP: no H.264 keyframe arrived from the source in time"},
            {"the pull's deadline",
             rt::make_error(rt::ErrorCode::Timeout, rt::Phase::Process, "Fetch: deadline passed"),
             PullStatus::Timeout, "", ""},
            {"the stream's end (a closed Fetch)",
             rt::make_error(rt::ErrorCode::Closed, rt::Phase::Process, "Fetch: closed"),
             PullStatus::Closed, error_codes::kSourceEnded,
             "Run::pull: input source reached end of stream"},
            {"a size change", size, PullStatus::Error, error_codes::kPipelineShape,
             "Run::pull: the camera's stream is not carried by the Dataflow backend: its frame "
             "size changed mid-stream from the 1280x720 frames this Run was built for."},
            {"a decoder failure", decoder, PullStatus::Error, error_codes::kDecodeFailed,
             "Run::pull: DecodeOp: the decoder failed"},
        };
        for (const Row& row : rows) {
          PullError out;
          const PullStatus status =
              runtime::dataflow_camera_pull_failure(row.error, 1280, 720, "Run::pull", out);
          require(status == row.status, std::string("pull errors: ") + row.what + ": status " +
                                            std::to_string(static_cast<int>(status)));
          if (status == PullStatus::Error || status == PullStatus::Closed) {
            require(out.code == row.code && out.message.find(row.text) != std::string::npos,
                    std::string("pull errors: ") + row.what + ": " + out.code + " " + out.message);
          }
        }
        std::cout << "[OK] pull errors\n";
      }
      {
        const std::string url = "rtsp://" + userinfo() + "@127.0.0.1:8554/cam";
        runtime::ExecutionGraphPlan plan;
        plan.pipeline_segments.emplace_back().nodes = {nodes::RTSPInput(url, 0, true, false),
                                                       nodes::SimaDecode()};
        plan.public_nodes.emplace_back().public_node = nodes::RTSPInput(url);
        plan.public_nodes.back().label = url;
        plan.node_labels = {url, "SimaDecode"};
        runtime::redact_dataflow_camera_plan(plan);
        const auto* source =
            dynamic_cast<const RTSPInput*>(plan.pipeline_segments.front().nodes.front().get());
        const auto* public_source =
            dynamic_cast<const RTSPInput*>(plan.public_nodes.front().public_node.get());
        const std::string redacted = "rtsp://<redacted>@127.0.0.1:8554/cam";
        require(source && public_source && source->url() == redacted &&
                    source->user_label() == redacted && public_source->url() == redacted &&
                    plan.public_nodes.front().label == redacted &&
                    plan.node_labels.front() == redacted && plan.node_labels.back() == "SimaDecode",
                "export: every URL of the plan without its credentials");
        require(source->latency_ms() == 0 && source->tcp() && !source->drop_on_latency(),
                "export: the source's other options kept");
        std::cout << "[OK] export\n";
      }
      {
        // RTSPInput's transport and recovery options as the runtime's source takes them
        // (RtspSource::Options::tcp, reconnect_interval_ms, reconnect_attempts).
        struct Row {
          bool tcp;
          int interval_sec;
          int attempts;
          std::uint32_t interval_ms;
        };
        for (const Row row : {Row{true, 0, -1, 0U}, Row{false, 5, 3, 5000U}, Row{true, 1, 0, 1000U},
                              Row{true, 0, 4, 0U}}) {
          const std::vector<std::shared_ptr<Node>> chain{
              nodes::RTSPInput("rtsp://127.0.0.1:1/cam", 200, row.tcp, true, "",
                               row.interval_sec, row.attempts),
              nodes::H264Depacketize(96), nodes::SimaDecode()};
          pipeline_internal::DataflowNotCarried why;
          const std::optional<runtime::DataflowCameraConfig> config =
              runtime::plan_dataflow_camera(chain, std::vector<std::size_t>{4, 5, 6}, "", "", &why);
          require(config && config->tcp == row.tcp &&
                      config->reconnect_interval_ms == row.interval_ms &&
                      config->reconnect_attempts == row.attempts && config->source_vertex == 4U,
                  "options: tcp " + std::to_string(row.tcp) + ", interval " +
                      std::to_string(row.interval_sec) + ", attempts " +
                      std::to_string(row.attempts) + ": " + why.subject + " " + why.fact);
        }
        std::cout << "[OK] options\n";
      }
      {
        // The label of a camera's events and of its loss (dataflow_camera_source_label), the label
        // GStreamer's start gives each source: the plan's first node label for a Run of one
        // pipeline segment; otherwise the source's own: its fused branch's node, else the first
        // node of the segment that holds it ("node<id>" when that label is empty).
        runtime::ExecutionGraphPlan one;
        one.linear_compat = true;
        one.pipeline_segments.emplace_back().node_ids = {0, 1, 2};
        one.node_labels = {"cam", "decoder", "out"};
        runtime::ExecutionGraphPlan several;
        several.pipeline_segments.emplace_back().node_ids = {3};
        several.pipeline_segments.back().boundary.source_like = false;
        several.pipeline_segments.emplace_back().node_ids = {1, 2};
        several.pipeline_segments.back().boundary.source_like = true;
        several.pipeline_segments.emplace_back().node_ids = {4, 5};
        several.pipeline_segments.back().boundary.source_like = true;
        several.pipeline_segments.emplace_back().node_ids = {7};
        several.pipeline_segments.back().boundary.source_like = true;
        several.pipeline_segments.emplace_back().fused_realtime_ingress.emplace();
        several.pipeline_segments.back().fused_realtime_ingress->branches.emplace_back().source_node =
            6;
        several.node_labels = {"graph", "front-door", "decoder", "out", "back-door", "decoder2",
                               "yard", ""};
        several.public_nodes.resize(9);
        several.public_nodes[0].runtime_node = 1;  // vertex 0: the front door's source
        several.public_nodes[3].runtime_node = 4;  // vertex 3: the back door's
        several.public_nodes[5].runtime_node = 6;  // vertex 5: a fused branch's source
        several.public_nodes[8].runtime_node = 7;  // vertex 8: a source without a label
        require(runtime::dataflow_camera_source_label(one, 0) == "cam" &&
                    runtime::dataflow_camera_source_label(several, 0) == "front-door" &&
                    runtime::dataflow_camera_source_label(several, 3) == "back-door" &&
                    runtime::dataflow_camera_source_label(several, 5) == "yard" &&
                    runtime::dataflow_camera_source_label(several, 8) == "node7" &&
                    runtime::dataflow_camera_source_label(several, 1) == "front-door" &&
                    runtime::dataflow_camera_source_label(runtime::ExecutionGraphPlan{}, 0).empty(),
                "source label: one segment; each source of several (its segment, its fused "
                "branch, an unlabelled one); a vertex the plan does not place; an empty plan");
        std::cout << "[OK] source label\n";
      }
      {
        namespace rt = simaai::dataflow;
        namespace m = simaai::dataflow::media;
        // The camera plays (the SDP gives its SPS), then the server closes the connection.
        t::ScriptServer server(
            played(kSdp, [](t::ScriptStream& stream) { stream.close(); }));
        const std::string url = server.url("/cam", userinfo());
        // The label as a Run gets it: from the plan the exports draw, redacted.
        runtime::ExecutionGraphPlan plan;
        plan.linear_compat = true;
        plan.pipeline_segments.emplace_back().node_ids = {0, 1};
        plan.node_labels = {url, "SimaDecode"};
        runtime::redact_dataflow_camera_plan(plan);
        auto events = std::make_shared<pipeline_internal::SourceEvents>();
        auto end = std::make_shared<runtime::DataflowCameraEnd>();
        end->label = runtime::dataflow_camera_source_label(plan, 0);
        m::RtspSession session =
            runtime::open_dataflow_camera(camera(url), in(std::chrono::seconds(10)), 0,
                                          runtime::dataflow_camera_on_event(events, end));
        const std::uint32_t bound = session.description().max_unit_bytes;
        rt::Net net;
        const auto source = net.add<m::RtspSource>("camera", std::move(session));
        const auto fetch = net.add<rt::Fetch>(
            "units",
            rt::PortSpec{.payload = rt::TensorSpec{.dtype = rt::DType::UInt8,
                                                   .shape = rt::Shape::of({rt::Dim{1, bound}}),
                                                   .layout = rt::Dense{}},
                         .media = true},
            rt::Fetch::Options{});
        require(!net.connect(source.out(), fetch.in(),
                             rt::LinkPolicy{.depth = 4, .overflow = rt::Overflow::Block}),
                "lost camera: the Net");
        rt::Result<rt::Plan> compiled = std::move(net).compile(rt::CompileOptions{});
        require(rt::failure(compiled) == nullptr, "lost camera: the Plan");
        rt::Result<rt::Session> made =
            std::get<rt::Plan>(std::move(compiled)).instantiate(rt::SessionOptions{});
        require(rt::failure(made) == nullptr, "lost camera: the Session");
        rt::Session& running = std::get<rt::Session>(made);
        require(!running.start(), "lost camera: started");
        rt::Result<rt::Message> pulled = running.pull(rt::FetchRef{fetch}, in(std::chrono::seconds(30)));
        while (rt::failure(pulled) == nullptr) {
          pulled = running.pull(rt::FetchRef{fetch}, in(std::chrono::seconds(30)));
        }
        // What the Run's pull reads of the Fetch: the end, as a server's end would be.
        PullError fetched;
        require(runtime::dataflow_camera_pull_failure(*rt::failure(pulled), 1280, 720, "Run::pull",
                                                      fetched) == PullStatus::Closed,
                "lost camera: the Fetch ends (" + std::string(rt::failure(pulled)->message) + ")");
        // The event is in the queue when the pull finds the end: it came first.
        const std::optional<SourceEvent> event = events->pop();
        require(event && event->source == end->label &&
                    event->status == SourceStatus::Disconnected && !events->pop(),
                "lost camera: one Disconnected under the source's label, before the end");
        PullError lost;
        const PullStatus status = runtime::dataflow_camera_end(*end, 1280, 720, "Run::pull", lost);
        const std::string expected =
            "RTSP source " + end->label + ": " + m::fault_text(m::Fault::SessionLost);
        require(status == PullStatus::Closed && lost.code == error_codes::kRtspConnectionFailed &&
                    lost.source == end->label && lost.message == expected,
                "lost camera: Closed " + lost.code + " source '" + lost.source + "': " +
                    lost.message);
        require(end->label == "rtsp://<redacted>@" + url.substr(url.find('@') + 1),
                "lost camera: the label is the redacted URL: " + end->label);
        for (const std::string& text : {event->source, lost.message, lost.source, end->label}) {
          require(text.find(kPassword) == std::string::npos && text.find(kUser) == std::string::npos,
                  "lost camera: a credential in: " + text);
        }
        (void)running.stop(in(std::chrono::seconds(5)));
        std::cout << "[OK] lost camera: " << lost.message << "\n";
      }
      {
        namespace rt = simaai::dataflow;
        namespace m = simaai::dataflow::media;
        const auto ended = [](m::Fault why, std::uint64_t oversize, std::uint32_t largest,
                              PullError& out) {
          auto events = std::make_shared<pipeline_internal::SourceEvents>();
          auto end = std::make_shared<runtime::DataflowCameraEnd>();
          end->label = "front-door";
          if (why != m::Fault::None) {
            m::RtspSource::Event e;
            e.kind = m::RtspSource::Event::Kind::Disconnected;
            e.why = m::make_fault_error(why, rt::Phase::Process);
            e.oversize_datagrams = oversize;
            e.largest_datagram = largest;
            runtime::dataflow_camera_on_event(events, end)(e);
          }
          return runtime::dataflow_camera_end(*end, 1280, 720, "Run::pull", out);
        };
        PullError bye;
        require(ended(m::Fault::None, 0, 0, bye) == PullStatus::Closed &&
                    bye.code == error_codes::kSourceEnded &&
                    bye.message.find("Run::pull: input source reached end of stream") !=
                        std::string::npos &&
                    bye.source.empty(),
                "camera ends: the server's end: " + bye.code + " " + bye.message);
        // Today's mid-stream size change (the "a size change" row of pull errors): Error,
        // pipeline.shape, "Run::pull: the camera's stream is not carried by the Dataflow backend:
        // its frame size changed mid-stream from the 1280x720 frames this Run was built for."
        PullError size_change;
        rt::Error decoder_size = rt::make_error(rt::ErrorCode::Unsupported, rt::Phase::Process,
                                                "DecodeOp: the camera's frame size changed");
        decoder_size.origin = rt::Origin::Codecs;
        require(runtime::dataflow_camera_pull_failure(decoder_size, 1280, 720, "Run::pull",
                                                      size_change) == PullStatus::Error,
                "camera ends: today's size change");
        PullError resized;
        require(ended(m::Fault::Resized, 0, 0, resized) == PullStatus::Error &&
                    resized.code == error_codes::kPipelineShape &&
                    resized.code == size_change.code && resized.message == size_change.message &&
                    resized.message.find(
                        "Run::pull: the camera's stream is not carried by the Dataflow backend: "
                        "its frame size changed mid-stream from the 1280x720 frames this Run was "
                        "built for.") != std::string::npos,
                "camera ends: back at another size: " + resized.code + " " + resized.message);
        PullError silent;
        require(ended(m::Fault::UdpSilent, 3, 4000, silent) == PullStatus::Closed &&
                    silent.code == error_codes::kRtspConnectionFailed &&
                    silent.source == "front-door" &&
                    silent.message == std::string("RTSP source front-door: ") +
                                          m::fault_text(m::Fault::UdpSilent) +
                                          ". 3 RTP datagrams larger than 2048 bytes were dropped "
                                          "(the largest 4000 bytes), which RTP over TCP "
                                          "(RTSPInput::tcp = true) carries",
                "camera ends: a loss over UDP with oversize datagrams: " + silent.message);
        std::cout << "[OK] camera ends\n";
      }
      {
        struct Row {
          const char* what;
          std::optional<QueueOptions> queue;
          OverflowPolicy policy;
          std::uint32_t depth; // with an Output link 4 deep
        };
        const Row rows[] = {
            {"no Queue: the newest kept", std::nullopt, OverflowPolicy::KeepLatest, 4U},
            {"Queue KeepLatest, 1", QueueOptions{1, OverflowPolicy::KeepLatest},
             OverflowPolicy::KeepLatest, 1U},
            {"Queue Block", QueueOptions{}, OverflowPolicy::Block, 4U},
            {"Queue Auto, 2", QueueOptions{2, OverflowPolicy::Auto}, OverflowPolicy::Block, 2U},
            {"Queue DropIncoming, 3", QueueOptions{3, OverflowPolicy::DropIncoming},
             OverflowPolicy::DropIncoming, 3U},
        };
        for (const Row& row : rows) {
          runtime::DataflowCameraConfig config;
          config.frames_queue = row.queue;
          require(runtime::dataflow_camera_frames_policy(config) == row.policy &&
                      runtime::dataflow_camera_frames_depth(config, 4U) == row.depth,
                  std::string("frames: ") + row.what);
        }
        std::cout << "[OK] frames\n";
      }
    }));
