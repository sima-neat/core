// A camera's session opened as a Dataflow build opens it (try_open_dataflow_camera), against
// the runtime's scripted RTSP server (tests/support/rtsp_script_server.h of the runtime) on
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
//   no H.264     the SDP has no H.264 video (audio only): misconfig.media_caps, GStreamer's code;
//                an H.265 or Motion JPEG camera of an SDP without that codec: the same code (the
//                codec reaches the source)
//   merge codecs a merge of an H.264 and an H.265 camera: a failed pull has the code of the camera
//                it names (its own Output's camera, or behind the merge the operator the error
//                names), the first camera's when it names none (dataflow_camera_codec)
//   build errors a format not carried (H.265, Motion JPEG) and a JPEG of another chroma:
//                misconfig.media_format with Expected / Received
//   opened       a camera set up (open ends at SETUP; PLAY comes when a Session starts it): the
//                session's description; the options' stated size against it; released unplayed,
//                the session is torn down without a PLAY
//   caps filter  output_caps (or the program's CapsRaw) against the camera, once, when it answers:
//                its size and a rate less than 1 frame/s from the stream's carried (30 for
//                30000/1001, one of width and height alone, a stream that states no rate, in front
//                of a Queue(KeepLatest), behind a graphs::Branch of the units); another size or
//                rate fails the build with misconfig.media_caps and both values, or the pull of a
//                camera that answers after the build; a late camera of a merge has its size checked
//   pull errors  what a camera Run's pull returns for each runtime Error it can meet
//                (dataflow_camera_pull_failure): a silent camera (the runtime's code for it is
//                Timeout, as a pull's deadline is) and a lost one are io.rtsp_connection_failed, a
//                stream without a keyframe codec.invalid_h264_stream, the pull's own deadline
//                Timeout, the stream's end Closed with io.source_ended, a mid-stream size change
//                the not-carried form, a decoder failure codec.decode_failed
//   caps            an encoded pull's caps text as GStreamer 1.26's h264parse states it.
//   codecs          step A: the plan of a Motion JPEG and an H.265 chain that ends encoded, the
//                caps text and durations of their units, a USB camera's JPEG caps text and the
//                name of a camera's frames (alone, merged), and a scripted Motion JPEG camera's
//                pulls (one JPEG picture each, image/jpeg) to its end (Closed io.source_ended)
//   parameter sets  RtspSource::Options::parameter_set_interval per chain:
//                -1 for a decoded chain; h264parse's config-interval for one that ends encoded
//                (H264Depacketize's -1 -> 0, a parser behind it as given); two timers refused
//   options      tcp and the reconnect options as the runtime's source takes them: interval 0
//                (the default) is no automatic reconnect, as on GStreamer;
//                attempts 0 turns it off too; an interval the program sets is develop's (silence
//                = interval)
//   build table  what the build does after a failed first attempt (dataflow_camera_build_next,
//                ADDENDUM-2 9.3): refused (Connect) Retry; 404 FailBuild without an interval,
//                Retry with one; 401, no H.264 media, transport, no keyframe, a format not
//                carried FailBuild; no parameter sets in the budget Retry with reconnect on,
//                FailBuild with it off (the default). The camera graph's build turns Retry into
//                the pending camera (lost at once with reconnect off)
//   source label the label of a camera's events and of its loss, per source: the plan's first
//                label for one segment; else the segment or fused branch that holds that source
//   lost camera  a camera that plays, then its connection closes (attempts 0: no reconnect): its
//   Disconnected
//                is queued when the pull finds the end, and the end is Closed with
//                io.rtsp_connection_failed and the source's label (dataflow_camera_on_event,
//                dataflow_camera_end); no event, PullError or label names the URL's user or
//                password
//   local camera every CameraFault as Core's code, text and hint (dataflow_camera_fault_error: None
//                no code, keeps the table's row), the runtime's text without its class name; the
//                USB probe's texts as its source writes them (dataflow_usb_probe_error); a local
//                camera's Disconnected (a USB Event of Closed, a MIPI Event of Timeout): one event
//                under its label, and its Output's end Closed io.camera_not_found "<where>: camera
//                <label>: <why>"
//                ("[io.camera_not_found] " first in a graph Run); an RTSP camera's end keeps its
//                own branch
//   camera ends  the other terminal answers: the server's end Closed io.source_ended; a camera back
//                at another size (Disconnected(Resized)) on a camera with its own Output the
//                mid-stream size error (Error, pipeline.shape, the text quoted below); a loss over
//                UDP with datagrams dropped as too large one sentence more; a stream that stopped
//                being carried (no keyframe, units too large, a format not carried: an invalid
//                stream) Error, codec.invalid_h264_stream, the label and the fault's text
//   reconnect    an interval of 5 s: the camera plays, then the server goes (its listener too),
//                attempts 1: Reconnecting, one attempt refused, Disconnected(Connect), Closed
//                io.rtsp_connection_failed under the label; one warning line at the outage's start
//                and one at the Disconnected, with the label and no URL or credential
//   stream ends  a BYE (attempts 0): with an advertised end (a=range:npt=0-60) Closed
//                io.source_ended and no event; open-ended Disconnected(UnadvertisedEnd) and Closed
//                io.rtsp_connection_failed "RTSP source <label>: <its text>"
//   running rule Run::running() after an Output's first end answer, as GStreamer's by the Run's
//                shape (dataflow_camera_end_stops_run): a plain linear Run (a lone camera, its
//                default Output) stops at any end answer: io.source_ended, a lost camera's
//                io.rtsp_connection_failed, or an Error (resized, not carried); a graph Run (one
//                camera with two named Outputs, two cameras) never stops at an Output's end.
//                Checked with each end above (lost, exhausted reconnect, both BYEs, the camera
//                ends); the shape (DataflowRunConfig::graph_run) is the board stage's
//   export       the plan run_to_json and the run exports draw a camera Run's topology from names
//   the
//                source without its credentials (redact_dataflow_camera_plan)
//   frames       what happens to the decoded frames: the policy and depth of the
//                frames' link for no Queue behind the decoder and a Queue of each policy
//                (dataflow_camera_frames_policy, dataflow_camera_frames_depth)
//   goes pending a camera that does not answer at the build is pending with reconnect on and a
//                fault the build retries (dataflow_camera_build_next: Retry); reconnect off
//                (interval 0, the default, or attempts 0) fails the build without parameter sets;
//                the attempt's bounds: the answer within 2 s and the 20 s budget, reconnect on
//                or off
//   server late  the pending camera (DataflowPendingCamera) behind a camera address that refuses,
//                then forwards to the scripted server: pull(0) at once, a pull waits its deadline,
//                Reconnecting once, two waiters see Running, Recovered at the publish, warning
//                lines without URL or credential, close() at once
//   parameter sets late  a pending camera's attempt that connected waits for in-band parameter
//                sets up to the no-media budget, not the interval
//   build bounds the build's first attempt: parameter sets 3 s after PLAY with
//                interval 1 s, the camera answers at the build; none by the deadline, reconnect
//                on pending, reconnect off (interval 0, or attempts 0) the codec error; a camera
//                that answers after 3 s: Timeout at the 2 s answer bound and pending, reconnect
//                on or off
//   exhausted    interval 1 s, attempts 2: Disconnected, then Closed io.rtsp_connection_failed with
//                the last fault (both shapes); attempts 0 and reconnect off: Disconnected at once
//   pending codecs  a pending H.265 / Motion JPEG camera is tried with its own codec: an H.264
//                answer fails it with its build's misconfig.media_caps; an H.265 answer is Running
//   fail run     an attempt's answer with no H.264 stream: Failed with the build's error; a plan
//                that throws: Failed with its error, no Recovered (a NeatError, its own; any other
//                exception, runtime.element_failed with its text); close() after Failed or
//                Exhausted keeps the state
//   close        during an attempt (a silent host) < 0.2 s; during a plan < 3 s, its component
//                kept; raced against a waiter twenty times, each < 0.5 s; raced against the last
//                attempt's Retry twenty times: Exhausted with Disconnected, or Closed without
//   404 later    a 404 at a later attempt (an interval of 1 s) is retried: still pending
//   merge late   a camera of a merge of three that does not answer at the build:
//                its planned description (the first answered camera of its codec, the
//                highest level, reorder-free only if all are); reconnect on, as camera 1 and as
//                camera 0: the build returns, the merged pull(0) Timeout, Reconnecting, Recovered
//                when its server comes; reconnect off: one Disconnected, no second attempt; another
//                frame size: Disconnected, its own Output the size error; a late H.265 camera
//                beside H.264 cameras: its own error and why (a merge needs every codec)
//   merge all offline  no camera of a merge of three answers at the build:
//                the component is pending; reconnect on: three Reconnecting, the merged pull(0)
//                Timeout, a camera whose server comes Recovered, the others late and still tried;
//                attempts 2: three Disconnected, a camera's Output Closed
//                io.rtsp_connection_failed, the merged Output Closed io.source_ended;
//                defaults: three Disconnected at the build, never tried again; mixed: Reconnecting
//                and two Disconnected, no second event once it runs; a round ends 200 ms after
//                its first answer: one silent camera, Recovered within 2.5 s;
//                two answering together, Recovered in one round; a cut last attempt is given
//                back, its source Recovers it; a late camera of a codec nobody answered with: its
//                own error and why; close() < 0.5 s, also in a round's grace; with a pushed Input:
//                the build fails
//   cut          no interval and a camera that neither answers nor refuses
//                (reconnect_attempts has no effect without an interval): the build returns within
//                3 s; a lone silent camera Disconnected about 20 s after the build began, its
//                Output lost; one that answers at 4 s starts, no event (attempts 0 too); a
//                refusing one, or one with an interval and attempts 0, lost at once; a silent
//                camera merged with an answered one late, its source's one attempt, one
//                Disconnected (attempts 0 too); a merge nobody answered starts 200 ms after its
//                first answer, the other camera's source makes its one attempt and reports one
//                Disconnected about 20 s later; with an interval:
//                Reconnecting, pending
#include "graphs/Fragments.h"
#include "nodes/common/Caps.h"
#include "nodes/common/EncodedCapsFixup.h"
#include "nodes/common/JpegParse.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/rtp/H264Depacketize.h"
#include "nodes/rtp/H265Depacketize.h"
#include "nodes/rtp/RTPJpegDepacketize.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/internal/RtspReconnect.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "test_main.h"
#include "test_utils.h"

#include "dataflow/media/fault.h"
#include "support/rtsp_script_server.h"

#include <arpa/inet.h>
#include <poll.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace simaai::neat;
namespace t = simaai::dataflow::test;

using Codec = runtime::DataflowCameraConfig::Codec;
constexpr Codec kH264 = Codec::H264;
constexpr const char* kUser = "camuser";
constexpr const char* kPassword = "s3cret";
// The first sentence of the error of an H.265 camera of a merge that did not answer while no
// H.265 camera did (a refused connection): the camera's own, and why it fails the build.
constexpr const char* kLateOtherCodec =
    "Neat could not connect to the RTSP source. This camera feeds a merge, and on the Dataflow "
    "backend a merge needs a camera of every codec in it to answer at the build: no camera of "
    "this one's codec (H.265) answered, which its decoder is planned from. Make this camera "
    "answer at the build, or use the GStreamer backend. To run this program on the GStreamer "
    "backend, call simaai::neat::set_backend(";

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
// An H.265 Main 8-bit 4:2:0 camera's SDP, its VPS, SPS and PPS (the runtime's media_source_test's).
const std::string kH265Sdp =
    "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H265/90000\r\n"
    "a=fmtp:96 sprop-vps=QAEMAf//AWAAAAMAkAAAAwAAAwB4lZgJ;"
    "sprop-sps=QgEBAWAAAAMAkAAAAwAAAwA8oAsIBIWWSpJMrwFoCAAAAwAIAAADAPBA;sprop-pps=RAHBcrRiQA==\r\n"
    "a=control:stream=0\r\n";
// The same stream with no parameter sets in its SDP: the camera sends them in band.
const std::string kSdpNoSets = "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\n"
                               "a=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1\r\n"
                               "a=control:stream=0\r\n";

// One NAL unit in an RTP packet (payload type 96) interleaved on channel 0.
std::string rtp_nal(const std::string& nal, std::uint16_t seq, std::uint32_t ts, bool marker) {
  std::string p;
  p += static_cast<char>(0x80);
  p += static_cast<char>((marker ? 0x80 : 0x00) | 96);
  p += static_cast<char>(seq >> 8);
  p += static_cast<char>(seq & 0xffU);
  for (int i = 3; i >= 0; --i) {
    p += static_cast<char>((ts >> (8 * i)) & 0xffU);
  }
  p += std::string("\x00\x00\x00\x01", 4); // SSRC
  p += nal;
  std::string frame = "$";
  frame += '\0';
  frame += static_cast<char>(p.size() >> 8);
  frame += static_cast<char>(p.size() & 0xffU);
  return frame + p;
}

// kSdp's SPS and PPS in band, an IDR slice's first bytes, then a second picture's: the stream's
// parameter sets as a camera without sprop-parameter-sets sends them.
std::string in_band_sets() {
  const std::string sps("\x67\x64\x00\x1f\xac\xb2\x00\xa0\x0b\x76\x02\x20\x00\x00\x03\x00\x20"
                        "\x00\x00\x07\x81\xe3\x06\x49",
                        24);
  const std::string pps("\x68\xeb\xcc\xb2\x2c", 5);
  return rtp_nal(sps, 1, 0, false) + rtp_nal(pps, 2, 0, false) +
         rtp_nal(std::string("\x65\x88\x84\x00\x33", 5), 3, 0, true) +
         rtp_nal(std::string("\x41\x9a\x02\x04", 4), 4, 3000, true);
}

// A Motion JPEG camera (RTP payload type 26) with its a=framerate.
const std::string kJpegSdp = "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 26\r\n"
                             "a=rtpmap:26 JPEG/90000\r\na=framerate:20\r\na=control:stream=0\r\n";

// One RFC 2435 picture in one RTP packet (payload type 26, marker set) interleaved on channel 0:
// type 1 (4:2:0), Q 80 (the standard tables), 160x120, `scan` as its entropy-coded data.
std::string rtp_jpeg(std::uint16_t seq, std::uint32_t ts, const std::string& scan) {
  std::string p;
  p += static_cast<char>(0x80);
  p += static_cast<char>(0x80 | 26);
  p += static_cast<char>(seq >> 8);
  p += static_cast<char>(seq & 0xffU);
  for (int i = 3; i >= 0; --i) {
    p += static_cast<char>((ts >> (8 * i)) & 0xffU);
  }
  p += std::string("\x51\x57\xA1\x1E", 4); // SSRC (the BYE rows')
  // Type-specific 0, fragment offset 0, type 1, Q 80, width 160 / 8, height 120 / 8.
  p += std::string("\x00\x00\x00\x00\x01\x50\x14\x0f", 8);
  p += scan;
  std::string frame = "$";
  frame += '\0';
  frame += static_cast<char>(p.size() >> 8);
  frame += static_cast<char>(p.size() & 0xffU);
  return frame + p;
}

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
runtime::DataflowCameraConfig camera(const std::string& url, int width = -1, int height = -1,
                                     int attempts = -1) {
  const std::vector<std::shared_ptr<Node>> chain{
      nodes::RTSPInput(url, 200, true, true, "", 0, attempts),
      nodes::H264Depacketize(96, -1, 30, width, height, width > 0), nodes::SimaDecode()};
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

// The camera's session as the build opens it (one attempt, try_open_dataflow_camera, no answer
// bound), or the build's error for it (throw_dataflow_camera_error).
simaai::dataflow::media::RtspSession
open_camera(const runtime::DataflowCameraConfig& config,
            std::chrono::steady_clock::time_point deadline, std::uint32_t stream = 0,
            std::function<void(const simaai::dataflow::media::RtspSource::Event&)> on_event = {}) {
  simaai::dataflow::Result<simaai::dataflow::media::RtspSession> opened =
      runtime::try_open_dataflow_camera(config, deadline, stream, std::move(on_event), -1,
                                        simaai::dataflow::kNoDeadline);
  if (const simaai::dataflow::Error* error = simaai::dataflow::failure(opened)) {
    runtime::throw_dataflow_camera_error(config, *error);
  }
  return std::get<simaai::dataflow::media::RtspSession>(std::move(opened));
}

// Whether a lone camera whose first attempt failed with `error` is pending after the build
// (start_dataflow_cameras: the build's table says Retry).
bool goes_pending(const runtime::DataflowCameraConfig& config,
                  const simaai::dataflow::Error& error) {
  return runtime::dataflow_camera_build_next(config, error) == simaai::dataflow::media::Next::Retry;
}

// The build's error for `config`'s camera, exactly as GStreamer's build renders it with this
// backend's Diagnostic ID.
void fails(const std::string& row, const runtime::DataflowCameraConfig& config,
           const std::string& code, const std::string& title,
           const std::vector<std::string>& actions, const std::string& id) {
  std::string what;
  std::string report;
  try {
    (void)open_camera(config, in(std::chrono::seconds(10)));
  } catch (const NeatError& e) {
    what = e.what();
    report = e.report().to_json();
    require(e.report().error_code == code, row + ": code " + e.report().error_code);
  }
  // The location is the Source fact of GStreamer's RTSP source failures (connection,
  // credentials) only; its invalid-stream form has none.
  const bool source = code == error_codes::kRtspConnectionFailed || code == error_codes::kIoOpen;
  std::string body = "[" + code + "] " + title + "\n\nStage: n0_rtspsrc_1" +
                     (source ? "\nSource: " + config.source_url : std::string()) +
                     "\n\nHow to fix:";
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

// The build's error `call` throws for a camera of `config` (no session: the error alone), exactly
// `body`.
void thrown(const std::string& row, const std::function<void()>& call, const std::string& code,
            const std::string& body) {
  std::string what;
  try {
    call();
  } catch (const NeatError& e) {
    what = e.what();
    require(e.report().error_code == code, row + ": code " + e.report().error_code);
  }
  require(what == body, row + ": the error is\n" + what + "\nwhere\n" + body + "\nis expected");
  std::cout << "[OK] " << row << "\n";
}

// a format the decoder does not take is GStreamer's misconfig.media_format,
// its Stage the decoder's element and its Expected / Received facts; the Motion JPEG form names
// the GStreamer backend. The chroma refusal as GStreamer's build gives it.
void codec_build_errors() {
  runtime::DataflowCameraConfig config = camera("rtsp://127.0.0.1:1/cam");
  const std::string head = "[misconfig.media_format] A pipeline stage received a media format it "
                           "does not support.\n\nStage: n5_decoder_1";
  const std::string configure =
      "\n\nHow to fix:\n- Configure the connected stages to use a supported media format.\n- Add "
      "an explicit media-format conversion stage when the formats differ.";
  const std::string id = "\n\nDiagnostic ID: dataflow.media_format_incompatible";
  const simaai::dataflow::Error format = simaai::dataflow::media::make_fault_error(
      simaai::dataflow::media::Fault::FormatNotCarried, simaai::dataflow::Phase::Start);
  const std::string received =
      "\nReceived format: RTSP: the stream's format is not carried (the codec asked for, or the "
      "stream's profile, chroma, bit depth or size)";
  config.codec = Codec::H265;
  thrown(
      "build errors: H.265 not Main", [&] { runtime::throw_dataflow_camera_error(config, format); },
      error_codes::kMediaFormat,
      head + "\nExpected format: H.265 Main, 8-bit 4:2:0" + received + configure + id);
  config.codec = Codec::Jpeg;
  thrown(
      "build errors: a Motion JPEG type not carried",
      [&] { runtime::throw_dataflow_camera_error(config, format); }, error_codes::kMediaFormat,
      head + "\nExpected format: Motion JPEG (RFC 2435) of type 0, 1, 64 or 65 with a size" +
          received + configure +
          "\n- To run this program on the GStreamer backend, call "
          "simaai::neat::set_backend(simaai::neat::RunBackend::GStreamer) (Python: "
          "pyneat.set_backend(pyneat.RunBackend.GStreamer)) before the program constructs its "
          "first Model or builds its first Graph." +
          id);
  thrown(
      "build errors: a 4:2:2 camera, out_format NV12",
      [&] {
        runtime::throw_dataflow_camera_format(
            config, "JPEG 4:2:0 for out_format=NV12", "JPEG 4:2:2",
            {"Configure the connected stages to use a supported media format."});
      },
      error_codes::kMediaFormat,
      head + "\nExpected format: JPEG 4:2:0 for out_format=NV12\nReceived format: JPEG 4:2:2" +
          "\n\nHow to fix:\n- Configure the connected stages to use a supported media format." +
          id);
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

// What fd 2 receives between its construction and take() (the warning lines of a camera's events).
class StderrCapture {
public:
  StderrCapture() : file_(std::tmpfile()), saved_(::dup(2)) {
    std::fflush(stderr);
    require(file_ != nullptr && saved_ >= 0 && ::dup2(::fileno(file_), 2) == 2, "stderr captured");
  }
  ~StderrCapture() {
    (void)take();
  }
  StderrCapture(const StderrCapture&) = delete;
  StderrCapture& operator=(const StderrCapture&) = delete;
  std::string take() {
    std::string out;
    if (saved_ < 0) {
      return out;
    }
    std::fflush(stderr);
    ::dup2(saved_, 2);
    ::close(saved_);
    saved_ = -1;
    std::rewind(file_);
    char buf[4096];
    for (std::size_t n; (n = std::fread(buf, 1, sizeof(buf), file_)) > 0;) {
      out.append(buf, n);
    }
    std::fclose(file_);
    return out;
  }

private:
  std::FILE* file_;
  int saved_;
};

std::size_t count_of(const std::string& text, const std::string& what) {
  std::size_t n = 0;
  for (std::size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1)) {
    ++n;
  }
  return n;
}

// A camera Run's one Output as the lost camera row builds it, under the label "front-door": the
// session of `config` opened and started, `after_start` called, its units pulled until the end;
// then the events queued and the Output's terminal answer (dataflow_camera_end).
struct Ended {
  std::vector<SourceStatus> events;
  PullStatus status = PullStatus::Ok;
  PullError answer;
};
Ended play_to_end(const runtime::DataflowCameraConfig& config,
                  const std::function<void()>& after_start = {}) {
  namespace rt = simaai::dataflow;
  namespace m = simaai::dataflow::media;
  auto events = std::make_shared<pipeline_internal::SourceEvents>();
  auto end = std::make_shared<runtime::DataflowCameraEnd>();
  end->label = "front-door";
  end->reconnect_interval_ms = config.reconnect_interval_ms;
  m::RtspSession session = open_camera(config, in(std::chrono::seconds(10)), 0,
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
          "play to end: the Net");
  rt::Result<rt::Plan> compiled = std::move(net).compile(rt::CompileOptions{});
  require(rt::failure(compiled) == nullptr, "play to end: the Plan");
  rt::Result<rt::Session> made =
      std::get<rt::Plan>(std::move(compiled)).instantiate(rt::SessionOptions{});
  require(rt::failure(made) == nullptr, "play to end: the Session");
  rt::Session& running = std::get<rt::Session>(made);
  require(!running.start(), "play to end: started");
  if (after_start) {
    after_start();
  }
  rt::Result<rt::Message> pulled = running.pull(rt::FetchRef{fetch}, in(std::chrono::seconds(30)));
  while (rt::failure(pulled) == nullptr) {
    pulled = running.pull(rt::FetchRef{fetch}, in(std::chrono::seconds(30)));
  }
  PullError fetched;
  require(runtime::dataflow_camera_pull_failure(*rt::failure(pulled), 1280, 720, kH264, "Run::pull",
                                                fetched) == PullStatus::Closed,
          "play to end: the Fetch ends (" + std::string(rt::failure(pulled)->message) + ")");
  Ended out;
  for (std::optional<SourceEvent> e = events->pop(); e; e = events->pop()) {
    require(e->source == "front-door", "play to end: the event's label " + e->source);
    out.events.push_back(e->status);
  }
  out.status = runtime::dataflow_camera_end(*end, 1280, 720, kH264, "Run::pull", false, out.answer);
  (void)running.stop(in(std::chrono::seconds(5)));
  return out;
}

// A local camera's failures: the build's mapping of every CameraFault, then its Disconnected.
void local_camera_rows() {
  namespace m = simaai::dataflow::media;
  using F = m::CameraFault;
  struct Row {
    F fault;
    const char* code;
    bool not_carried;
  };
  const Row rows[] = {
      {F::None, nullptr, false},
      {F::Absent, error_codes::kCameraNotFound, false},
      {F::InUse, error_codes::kIoOpen, false},
      {F::Mode, error_codes::kMediaCaps, false},
      {F::Library, error_codes::kPluginMissing, true},
      {F::Gone, error_codes::kCameraNotFound, false},
      {F::ZeroCopy, error_codes::kPipelineShape, true},
      {F::Bandwidth, error_codes::kIoOpen, false},
      {F::Pool, error_codes::kOptionOutOfRange, false},
      {F::Lost, error_codes::kCameraNotFound, false},
      {F::Silent, error_codes::kCameraNotFound, false},
  };
  require(std::size(rows) == static_cast<std::size_t>(m::kLastCameraFault) + 1U,
          "local camera: a row per CameraFault");
  for (const Row& row : rows) {
    const std::string name = "local camera fault " + std::to_string(static_cast<int>(row.fault));
    const runtime::DataflowCameraFaultError mapped = runtime::dataflow_camera_fault_error(
        row.fault, "UvcSource: the runtime's text", "Graph::build", "node CameraInput 'cam'");
    if (!row.code) {
      require(mapped.code == nullptr, name + ": no code");
      continue;
    }
    require(mapped.code && std::string(mapped.code) == row.code,
            name + ": code " + (mapped.code ? mapped.code : "none"));
    const std::string text =
        row.not_carried
            ? "Graph::build: node CameraInput 'cam' is not carried by the Dataflow backend: "
              "the runtime's text."
            : "Graph::build: node CameraInput 'cam': the runtime's text";
    require(mapped.text == text, name + ": text " + mapped.text);
    require(row.fault == F::Pool || !mapped.hint.empty(), name + ": a hint");
  }
  // The runtime's class name leaves its texts; any other text stays as it is.
  const std::pair<const char*, const char*> texts[] = {
      {"UvcSource: the USB camera is in use by another process",
       "the USB camera is in use by another process"},
      {"CameraSource: the camera is in use by another process",
       "the camera is in use by another process"},
      {"media::CameraSource: the camera library is not installed",
       "the camera library is not installed"},
      {"the camera was disconnected", "the camera was disconnected"},
      {"Uvc: a text of another prefix", "Uvc: a text of another prefix"},
  };
  for (const auto& [in, out] : texts) {
    require(runtime::dataflow_camera_runtime_text(in) == out,
            std::string("local camera text without the class name: ") + in);
  }
  std::cout << "[OK] local camera faults\n";
  // The USB probe's failures, one row per text its source writes (UvcCamera.cpp,
  // UvcCaptureFacts.cpp, CameraInput.cpp): a changed text fails here, never becomes io.open.
  struct ProbeRow {
    const char* text;
    bool connected;
    const char* code;
  };
  const ProbeRow probe_rows[] = {
      {"CameraInput: no USB camera with ID 'usb-x'; connected USB camera IDs: usb-y", false,
       error_codes::kCameraNotFound},
      {"CameraInput: USB camera 'usb-x' is in use by another process", true, error_codes::kIoOpen},
      {"CameraInput: USB camera 'usb-x' (/dev/video0) is in use by another process", true,
       error_codes::kIoOpen},
      {"CameraInput: USB camera 'usb-x' has no MJPEG mode 1280x720 at 60/1 fps; its MJPEG modes "
       "are: 640x480@30/1",
       true, error_codes::kMediaCaps},
      {"CameraInput: USB camera 'usb-x' has no YUYV mode 1280x720 at 60/1 fps; YUYV modes: "
       "640x480@30/1",
       true, error_codes::kMediaCaps},
      {"CameraInput: USB camera 'usb-x' adjusted MJPEG 1280x720 to 640x480", true,
       error_codes::kMediaCaps},
      {"CameraInput: USB camera 'usb-x' (/dev/video0) adjusted MJPEG 1280x720 to 640x480", true,
       error_codes::kMediaCaps},
      {"CameraInput: USB camera 'usb-x' adjusted the requested progressive YUYV mode; select an "
       "advertised mode",
       true, error_codes::kMediaCaps},
      {"CameraInput: USB camera 'usb-x' did not accept 60/1 fps (got 30/1)", true,
       error_codes::kMediaCaps},
      {"CameraInput: USB camera 'usb-x' did not accept 60/1 fps", true, error_codes::kMediaCaps},
      {"CameraInput: USB camera 'usb-x' sends 4:2:0 JPEGs, which decode to NV12; set format to "
       "\"NV12\"",
       true, error_codes::kMediaFormat},
      {"CameraInput: USB camera 'usb-x' (/dev/video0) cannot be opened: Permission denied", true,
       error_codes::kIoOpen},
  };
  for (const ProbeRow& row : probe_rows) {
    const runtime::DataflowCameraFaultError mapped = runtime::dataflow_usb_probe_error(
        row.text, row.connected, "Graph::build", "node CameraInput 'cam'");
    require(mapped.code && std::string(mapped.code) == row.code &&
                mapped.text == std::string("Graph::build: node CameraInput 'cam': ") + row.text,
            std::string("USB probe: ") + row.text + ": " + (mapped.code ? mapped.code : "none"));
  }
  std::cout << "[OK] USB probe failures\n";
  // A MIPI camera's pool above what the camera takes: the numbers and what to lower.
  {
    const runtime::DataflowCameraFaultError above =
        runtime::dataflow_mipi_pool_error(34, 30, "Graph::build", "node CameraInput 'camera'");
    require(above.code && std::string(above.code) == error_codes::kOptionOutOfRange &&
                above.text == "Graph::build: node CameraInput 'camera': this graph holds 34 "
                              "frames of its camera at once (30 capture buffers and 4 in the "
                              "links behind it), more than the camera's driver gives: lower "
                              "capture_buffer_count or queue_depth" &&
                above.hint.find("capture_buffer_count") != std::string::npos,
            "MIPI pool: " + above.text);
    const runtime::DataflowCameraFaultError own =
        runtime::dataflow_mipi_pool_error(40, 0, "Graph::build", "node CameraInput 'camera'");
    require(own.text.find("holds 40 frames of its camera at once (8 capture buffers and 32 in "
                          "the links behind it)") != std::string::npos,
            "MIPI pool, the camera's own buffers: " + own.text);
  }
  std::cout << "[OK] MIPI pool\n";
  // A local camera's size no camera gives (0 or odd), either bus: the same code, words and hint.
  {
    struct Row {
      std::uint32_t width;
      std::uint32_t height;
    };
    for (const Row row :
         {Row{1001, 701}, Row{1280, 721}, Row{641, 480}, Row{0, 720}, Row{1280, 0}}) {
      const std::string size = std::to_string(row.width) + "x" + std::to_string(row.height);
      const runtime::DataflowCameraFaultError odd = runtime::dataflow_local_camera_size_error(
          row.width, row.height, "Graph::build", "node CameraInput 'cam'");
      require(odd.code && std::string(odd.code) == error_codes::kMediaCaps &&
                  odd.text == "Graph::build: node CameraInput 'cam': a frame size of " + size +
                                  ": a camera gives an even width and height, not 0" &&
                  odd.hint == "Ask for an even width and height, such as 1280x720.",
              "local camera size " + size + ": " + odd.text);
    }
    require(!runtime::dataflow_local_camera_size_error(1000, 700, "Graph::build", "node").code,
            "local camera size 1000x700 is one a camera may give");
  }
  std::cout << "[OK] local camera size\n";
  // A local camera's Disconnected, as each source sends it: one event, then its Output's end.
  const auto ended = [](const std::string& row, auto event, const char* why, const char* printed,
                        bool graph_run) {
    using Event = decltype(event);
    auto events = std::make_shared<pipeline_internal::SourceEvents>();
    auto end = std::make_shared<runtime::DataflowCameraEnd>();
    end->label = "n1_camera_src";
    end->bus = runtime::DataflowCameraConfig::Bus::Usb;
    end->node = "CameraInput 'cam'";
    simaai::dataflow::Error error;
    error.message = why;
    event.why = error;
    runtime::dataflow_local_camera_on_event<Event>(events, end)(event);
    std::vector<SourceEvent> got;
    for (std::optional<SourceEvent> e = events->pop(); e; e = events->pop()) {
      got.push_back(*e);
    }
    require(got.size() == 1U && got[0].source == "n1_camera_src" &&
                got[0].status == SourceStatus::Disconnected,
            row + ": one Disconnected under the label");
    PullError answer;
    require(runtime::dataflow_camera_end(*end, 1280, 720, Codec::Jpeg, "Run::pull", graph_run,
                                         answer) == PullStatus::Closed,
            row + ": Closed");
    const std::string message = std::string(graph_run ? "[io.camera_not_found] " : "") +
                                "Run::pull: camera n1_camera_src (CameraInput 'cam'): " + printed;
    require(answer.code == error_codes::kCameraNotFound && answer.source == "n1_camera_src" &&
                answer.message == message,
            row + ": " + answer.code + " " + answer.message);
  };
  ended("local camera unplugged (USB)", m::UvcSource::Event{},
        "UvcSource: the USB camera was disconnected", "the USB camera was disconnected", false);
  ended("local camera silent (MIPI), graph Run", m::CameraSource::Event{},
        "CameraSource: the camera sent no frame for max(2 s, 10 frame periods) (lost camera)",
        "the camera sent no frame for max(2 s, 10 frame periods) (lost camera)", true);
  std::cout << "[OK] local camera ends\n";
}

// Run::running() after an Output's first end answer `end` (dataflow_camera_end_stops_run): a plain
// linear Run stops iff `linear_stops`, a graph Run never.
void running_rule(const std::string& row, PullStatus end, bool linear_stops) {
  require(runtime::dataflow_camera_end_stops_run(false, end) == linear_stops,
          "running rule: " + row + ": a linear Run " + (linear_stops ? "stops" : "keeps running"));
  require(!runtime::dataflow_camera_end_stops_run(true, end),
          "running rule: " + row + ": a graph Run keeps running");
}

// A camera's address that is down, then answers: a listener of its own on 127.0.0.1 whose
// connections are, by its mode, closed at once (Refuse: the camera's port answers nothing), held
// open and never read (Hold: a silent host), or forwarded to `target`'s port (Forward: the camera
// is up). One thread; a forwarded connection is pumped both ways until either side closes.
class LateCamera {
public:
  enum class Mode { Refuse, Hold, Forward };
  explicit LateCamera(Mode mode) : mode_(mode) {
    listen_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    require(listen_ >= 0 && ::bind(listen_, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0 &&
                ::listen(listen_, 8) == 0,
            "late camera: listens");
    socklen_t len = sizeof(a);
    ::getsockname(listen_, reinterpret_cast<sockaddr*>(&a), &len);
    port_ = ntohs(a.sin_port);
    require(::pipe2(wake_, O_CLOEXEC) == 0, "late camera: pipe");
    thread_ = std::thread([this] { run(); });
  }
  ~LateCamera() {
    stop_.store(true);
    const char b = 1;
    (void)!::write(wake_[1], &b, 1);
    thread_.join();
    for (const int fd : held_) {
      ::close(fd);
    }
    ::close(listen_);
    ::close(wake_[0]);
    ::close(wake_[1]);
  }
  LateCamera(const LateCamera&) = delete;
  LateCamera& operator=(const LateCamera&) = delete;

  std::string url(const std::string& path, const std::string& user) const {
    return "rtsp://" + user + "@127.0.0.1:" + std::to_string(port_) + path;
  }
  // From now on, connections go to `port` (the scripted server), each `delay` after it was
  // accepted and not before `from` (a camera slow to answer, or one that answers from a time on;
  // the loop waits, one connection at a time).
  void forward_to(std::uint16_t port,
                  std::chrono::milliseconds delay = std::chrono::milliseconds(0),
                  std::chrono::steady_clock::time_point from = {}) {
    delay_ms_.store(delay.count());
    from_.store(from);
    target_.store(port);
    mode_.store(Mode::Forward);
  }
  std::size_t accepted() const noexcept {
    return accepted_.load();
  }
  std::uint16_t port_of() const noexcept {
    return port_;
  }

private:
  void run() {
    std::vector<std::pair<int, int>> pairs; // client, server
    while (!stop_.load()) {
      std::vector<pollfd> p{{listen_, POLLIN, 0}, {wake_[0], POLLIN, 0}};
      for (const auto& [c, t] : pairs) {
        p.push_back({c, POLLIN, 0});
        p.push_back({t, POLLIN, 0});
      }
      if (::poll(p.data(), p.size(), -1) <= 0 || (p[1].revents & POLLIN) != 0) {
        continue;
      }
      if ((p[0].revents & POLLIN) != 0) {
        const int fd = ::accept4(listen_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd >= 0) {
          ++accepted_;
          switch (mode_.load()) {
          case Mode::Refuse:
            ::close(fd);
            break;
          case Mode::Hold:
            held_.push_back(fd);
            break;
          case Mode::Forward: {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms_.load()));
            std::this_thread::sleep_until(from_.load());
            // A client that gave up while the camera was slow is not forwarded (its request
            // would take a step of the scripted server).
            pollfd gone{fd, POLLRDHUP, 0};
            if (::poll(&gone, 1, 0) > 0 && (gone.revents & (POLLRDHUP | POLLHUP | POLLERR)) != 0) {
              ::close(fd);
              break;
            }
            const int t = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            a.sin_port = htons(target_.load());
            if (::connect(t, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0) {
              pairs.emplace_back(fd, t);
            } else {
              ::close(t);
              ::close(fd);
            }
            break;
          }
          }
        }
      }
      for (std::size_t i = 0; i < pairs.size();) {
        const auto [c, t] = pairs[i];
        bool done = false;
        for (const auto& [from, to, at] :
             {std::tuple{c, t, 2 + 2 * i}, std::tuple{t, c, 3 + 2 * i}}) {
          if (done || (p[at].revents & (POLLIN | POLLHUP | POLLERR)) == 0) {
            continue;
          }
          char buf[16384];
          const ssize_t n = ::read(from, buf, sizeof(buf));
          done = n <= 0 || ::send(to, buf, static_cast<std::size_t>(n), MSG_NOSIGNAL) != n;
        }
        if (done) {
          ::close(c);
          ::close(t);
          pairs.erase(pairs.begin() + static_cast<std::ptrdiff_t>(i));
          p.erase(p.begin() + static_cast<std::ptrdiff_t>(2 + 2 * i),
                  p.begin() + static_cast<std::ptrdiff_t>(4 + 2 * i));
        } else {
          ++i;
        }
      }
    }
    for (const auto& [c, t] : pairs) {
      ::close(c);
      ::close(t);
    }
  }

  std::atomic<Mode> mode_;
  std::atomic<std::uint16_t> target_{0};
  std::atomic<long long> delay_ms_{0};
  std::atomic<std::chrono::steady_clock::time_point> from_{};
  std::atomic<bool> stop_{false};
  std::atomic<std::size_t> accepted_{0};
  int listen_ = -1;
  int wake_[2] = {-1, -1};
  std::uint16_t port_ = 0;
  std::vector<int> held_;
  std::thread thread_;
};

// The camera chain with an explicit reconnect interval (develop's semantics) and `attempts`.
runtime::DataflowCameraConfig reconnecting_camera(const std::string& url, int interval_sec,
                                                  int attempts) {
  const std::vector<std::shared_ptr<Node>> chain{
      nodes::RTSPInput(url, 200, true, true, "", interval_sec, attempts),
      nodes::H264Depacketize(96), nodes::SimaDecode()};
  pipeline_internal::DataflowNotCarried why;
  std::optional<runtime::DataflowCameraConfig> out =
      runtime::plan_dataflow_camera(chain, std::vector<std::size_t>{0, 2, 5}, "", "_1", &why);
  require(out.has_value(), "the chain plans: " + why.subject + ": " + why.fact);
  return *out;
}

// A pending component's Plan's arguments (DataflowPendingCamera::Plan): the round's sessions and
// the late cameras, by camera.
using Sessions = std::vector<std::optional<simaai::dataflow::media::RtspSession>>;
using Lates = std::vector<std::optional<runtime::DataflowLateCamera>>;

// A pending camera as the build makes one (DataflowPendingCamera) under the label "front-door",
// its events queued; its plan keeps the opened session (its description read) and stands for the
// component (a pointer the camera never reads), or runs `plan` instead when one is given. It keeps
// its own copy of the camera's config: the camera reads it until it is closed (it outlives the
// camera, as a Run's config does), so a row may hand over a temporary.
struct Pending {
  runtime::DataflowCameraConfig config;
  std::shared_ptr<pipeline_internal::SourceEvents> events =
      std::make_shared<pipeline_internal::SourceEvents>();
  std::shared_ptr<runtime::DataflowCameraEnd> end = std::make_shared<runtime::DataflowCameraEnd>();
  std::atomic<std::uint32_t> planned_width{0};
  std::unique_ptr<runtime::DataflowPendingCamera> camera;

  Pending(const runtime::DataflowCameraConfig& camera_config, const simaai::dataflow::Error& first,
          std::chrono::steady_clock::time_point first_at,
          runtime::DataflowPendingCamera::Plan plan = {})
      : config(camera_config) {
    end->label = "front-door";
    end->reconnect_interval_ms = config.reconnect_interval_ms;
    if (!plan) {
      plan = [this](Sessions sessions, Lates) {
        planned_width.store(sessions.front()->description().width);
        auto holder = std::make_shared<std::optional<simaai::dataflow::media::RtspSession>>(
            std::move(sessions.front()));
        return std::shared_ptr<runtime::DataflowCameraRun>(
            holder, reinterpret_cast<runtime::DataflowCameraRun*>(holder.get()));
      };
    }
    std::vector<runtime::DataflowPendingCamera::Camera> cameras;
    cameras.push_back({.config = &config,
                       .stream = 0U,
                       .on_event = runtime::dataflow_camera_on_event(events, end),
                       .last = first});
    camera = std::make_unique<runtime::DataflowPendingCamera>(std::move(cameras), std::move(plan),
                                                              first_at);
  }
  std::vector<SourceStatus> drained() {
    std::vector<SourceStatus> out;
    for (std::optional<SourceEvent> e = events->pop(); e; e = events->pop()) {
      out.push_back(e->status);
    }
    return out;
  }
};

simaai::dataflow::Deadline after_ms(int ms) {
  return std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The runtime's media tests' 1920x1080 camera (level 4.0): another frame size than kSdp's.
const std::string kSdp1080 = "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\n"
                             "a=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1;"
                             "sprop-parameter-sets=Z2QAKKyyAPAET8uAiAAAAwAIAAADAeB4wZJA,aOvMsiw="
                             "\r\na=control:stream=0\r\n";

// Cameras into one merge, into the Output "merged"; camera 1 also into its own Output "camera1"
// when `own` (its decoder fans out).
Graph merge_of(const std::vector<nodes::groups::RtspDecodedInputOptions>& cameras, bool own) {
  Graph into("merged");
  into.add(nodes::Input("merged_frame"));
  into.add(nodes::Output("merged"));
  Graph g;
  for (std::size_t k = 0; k < cameras.size(); ++k) {
    Graph chain = nodes::groups::RtspDecodedInput(cameras[k]);
    g.connect(chain, into);
    if (own && k == 1U) {
      g.connect(chain, nodes::Output("camera1"));
    }
  }
  return g;
}

nodes::groups::RtspDecodedInputOptions merged_camera(const std::string& url) {
  nodes::groups::RtspDecodedInputOptions o;
  o.url = url;
  o.source_fps = 30;
  return o;
}

// The Run's source events until `count` came or `ms` passed; each names one source, none the
// URL or a credential.
std::vector<SourceEvent> events_of(Run& run, std::size_t count, int ms) {
  std::vector<SourceEvent> out;
  const auto t0 = std::chrono::steady_clock::now();
  while (out.size() < count && seconds_since(t0) * 1000.0 < ms) {
    if (std::optional<SourceEvent> e = run.poll_source_event()) {
      require(!e->source.empty() && e->source.find("rtsp://") == std::string::npos &&
                  e->source.find(kUser) == std::string::npos,
              "merge late: an event's source: " + e->source);
      out.push_back(*e);
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  return out;
}

// A merge's events of the cameras after camera 0 (camera 0's source label is "fragment0", the
// merge's first chain) for up to `ms`, until 1 s after the first; `at` = the first one's time since
// `t0`, `seen` = every event. Camera 0's own events are not counted: its scripted server plays and
// sends no keyframe, so the runtime's "no keyframe" rule ends that source about 20 s after it
// started, whatever its reconnect options: the test camera's own end, not the late camera's.
std::vector<SourceEvent> others_of(Run& run, std::chrono::steady_clock::time_point t0, int ms,
                                   double& at, std::string& seen) {
  std::vector<SourceEvent> out;
  while (seconds_since(t0) * 1000.0 < ms && (out.empty() || seconds_since(t0) < at + 1.0)) {
    if (std::optional<SourceEvent> e = run.poll_source_event()) {
      seen += " " + e->source + ":" + std::to_string(static_cast<int>(e->status));
      if (e->source != "fragment0") {
        at = out.empty() ? seconds_since(t0) : at;
        out.push_back(*e);
      }
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  return out;
}

std::vector<SourceStatus> statuses(const std::vector<SourceEvent>& events) {
  std::vector<SourceStatus> out;
  for (const SourceEvent& e : events) {
    out.push_back(e.status);
  }
  return out;
}

// The merged Output's pull(0) while the answered cameras send nothing after PLAY: Timeout, the
// Run up (the build returned with the late camera in it).
void merged_waits(const std::string& row, Run& run) {
  Sample sample;
  PullError err;
  const PullStatus status = run.pull("merged", 0, sample, &err);
  require(status == PullStatus::Timeout && run.running(),
          row + ": the merged Output's pull(0) answers " +
              std::to_string(static_cast<int>(status)) + " " + err.code + " " + err.message);
}

// A camera of a merge that does not answer at the build: the build returns
// with the cameras that answered; the late camera's source starts without a session and is tried
// by the runtime (RtspSource's late constructor). The answered cameras' servers play and send
// nothing (no decodable stream on this host: the merged frames are checked on a board).
void merge_late_rows() {
  namespace m = simaai::dataflow::media;
  {
    // The planned description of a late camera (dataflow_late_description): the first answered
    // camera of its codec's description (coded size, crop, chroma, unit bound, rate), with the
    // highest level of that codec and reorder-free only if every camera of that codec is; an
    // answered camera of another codec gives nothing (its coded size and crop are its codec's);
    // none of its codec: nothing.
    m::StreamDescription h265;
    h265.codec = simaai::dataflow::MediaRow::Codec::H265;
    h265.width = h265.coded_width = 1280;
    h265.height = h265.coded_height = 720;
    h265.level_idc = 153;
    h265.reorder_free = true;
    h265.max_unit_bytes = 692224;
    m::StreamDescription a;
    a.codec = simaai::dataflow::MediaRow::Codec::H264;
    a.coded_width = 1280;
    a.coded_height = 736;
    a.width = 1280;
    a.height = 720;
    a.level_idc = 31;
    a.reorder_free = true;
    a.framerate_milli = 25000;
    a.max_unit_bytes = 708608;
    m::StreamDescription b = a;
    b.level_idc = 40;
    b.reorder_free = false;
    b.framerate_milli = 30000;
    b.max_unit_bytes = 1 << 20;
    const std::vector<m::StreamDescription> answered{h265, a, b};
    runtime::DataflowCameraConfig late = camera("rtsp://127.0.0.1:1/cam");
    const std::optional<m::StreamDescription> p =
        runtime::dataflow_late_description(late, answered);
    require(p && p->codec == simaai::dataflow::MediaRow::Codec::H264 && p->coded_width == 1280 &&
                p->coded_height == 736 && p->crop_top == 0 && p->width == 1280 &&
                p->height == 720 && p->chroma_format == 1 && p->level_idc == 40 &&
                !p->reorder_free && p->framerate_milli == 25000 && p->max_unit_bytes == 708608,
            "merge late plan: an H.265 camera first, then H.264 of levels 3.1 and 4.0: the first "
            "H.264 camera's coded size and crop, level 4.0, not reorder-free");
    const std::vector<m::StreamDescription> reorder_free{h265, a, a};
    const std::optional<m::StreamDescription> q =
        runtime::dataflow_late_description(late, reorder_free);
    require(q && q->level_idc == 31 && q->reorder_free,
            "merge late plan: two reorder-free cameras of level 3.1");
    late.codec = Codec::Jpeg;
    require(!runtime::dataflow_late_description(late, answered),
            "merge late plan: no answered camera of its codec");
    std::cout << "[OK] merge late plan\n";
  }
  const auto held = [](t::ScriptStream& stream) { stream.hold(); };
  // Reconnect on for the late camera (interval 1 s); the others reconnect off (no silence bound
  // under 20 s while they send nothing). Reconnecting at its start, Recovered when its server comes
  // and its first keyframe is published. Late as camera 1, and as camera 0 (the merge's frame then
  // planned from camera 1, the first that answered).
  for (const std::size_t at : {std::size_t{1}, std::size_t{0}}) {
    const std::string row = at == 1U ? "merge late" : "merge late, camera 0";
    t::ScriptServer a(played(kSdp, held));
    t::ScriptServer b(played(kSdp, held));
    LateCamera late(LateCamera::Mode::Refuse);
    nodes::groups::RtspDecodedInputOptions lo = merged_camera(late.url("/cam", userinfo()));
    lo.reconnect_interval_sec = 1;
    std::vector<nodes::groups::RtspDecodedInputOptions> cameras{merged_camera(a.url("/cam")),
                                                                merged_camera(b.url("/cam"))};
    cameras.insert(cameras.begin() + static_cast<std::ptrdiff_t>(at), lo);
    const auto t0 = std::chrono::steady_clock::now();
    Run run = merge_of(cameras, false).build();
    const double built = seconds_since(t0);
    merged_waits(row, run);
    const std::vector<SourceEvent> first = events_of(run, 1, 2000);
    require(statuses(first) == std::vector<SourceStatus>{SourceStatus::Reconnecting},
            row + ": Reconnecting at the start, " + std::to_string(first.size()) + " events");
    t::ScriptServer comes(played(kSdp, [](t::ScriptStream& stream) {
      if (stream.send(in_band_sets())) {
        stream.hold();
      }
    }));
    const auto up = std::chrono::steady_clock::now();
    late.forward_to(comes.port());
    const std::vector<SourceEvent> back = events_of(run, 1, 5000);
    require(statuses(back) == std::vector<SourceStatus>{SourceStatus::Recovered} &&
                back.front().source == first.front().source,
            row + ": Recovered for the same source after its server came");
    std::cout << "[OK] " << row << ": build " << built << " s, Recovered " << seconds_since(up)
              << " s after the server came\n";
  }
  {
    // The default options (reconnect off): one Disconnected at its start, the merge goes on.
    t::ScriptServer cam0(played(kSdp, held));
    t::ScriptServer cam2(played(kSdp, held));
    LateCamera late(LateCamera::Mode::Refuse);
    Run run =
        merge_of({merged_camera(cam0.url("/cam")), merged_camera(late.url("/cam", userinfo())),
                  merged_camera(cam2.url("/cam"))},
                 false)
            .build();
    const std::vector<SourceEvent> events = events_of(run, 2, 2000);
    require(statuses(events) == std::vector<SourceStatus>{SourceStatus::Disconnected},
            "merge late off: one Disconnected, " + std::to_string(events.size()) + " events");
    merged_waits("merge late off", run);
    require(late.accepted() == 1U, "merge late off: only the build's attempt, " +
                                       std::to_string(late.accepted()) + " connections");
    std::cout << "[OK] merge late off\n";
  }
  {
    // The late camera answers with another frame size: Disconnected; its own Output answers the
    // size error (dataflow_camera_end: Resized); the merge goes on.
    t::ScriptServer cam0(played(kSdp, held));
    t::ScriptServer cam2(played(kSdp, held));
    t::ScriptServer cam1(played(kSdp1080, held));
    LateCamera late(LateCamera::Mode::Refuse);
    nodes::groups::RtspDecodedInputOptions o1 = merged_camera(late.url("/cam", userinfo()));
    o1.reconnect_interval_sec = 1;
    Run run = merge_of({merged_camera(cam0.url("/cam")), o1, merged_camera(cam2.url("/cam"))}, true)
                  .build();
    require(statuses(events_of(run, 1, 2000)) ==
                std::vector<SourceStatus>{SourceStatus::Reconnecting},
            "merge late other size: Reconnecting");
    late.forward_to(cam1.port());
    require(statuses(events_of(run, 1, 5000)) ==
                std::vector<SourceStatus>{SourceStatus::Disconnected},
            "merge late other size: Disconnected");
    Sample sample;
    PullError err;
    const PullStatus own = run.pull("camera1", 2000, sample, &err);
    require(own == PullStatus::Error && err.code == error_codes::kPipelineShape &&
                err.message.find("its frame size changed") != std::string::npos &&
                err.message.find(kUser) == std::string::npos,
            "merge late other size: its own Output answers " +
                std::to_string(static_cast<int>(own)) + " " + err.code + " " + err.message);
    merged_waits("merge late other size", run);
    std::cout << "[OK] merge late other size\n";
  }
  {
    // A late H.265 camera beside two H.264 cameras that answered: no level of its codec to plan
    // its decoder from: the build fails with the camera's own error, as a lone camera's names it
    // (its stage, its URL with the credentials redacted), and says why: a merge needs a camera of
    // every codec in it to answer at the build on this backend, or the GStreamer backend.
    t::ScriptServer cam0(played(kSdp, held));
    t::ScriptServer cam2(played(kSdp, held));
    LateCamera late(LateCamera::Mode::Refuse);
    nodes::groups::RtspDecodedInputOptions o1 = merged_camera(late.url("/cam", userinfo()));
    o1.codec = nodes::groups::RtspCodec::H265;
    o1.reconnect_interval_sec = 1;
    std::string what;
    std::string code;
    try {
      (void)merge_of({merged_camera(cam0.url("/cam")), o1, merged_camera(cam2.url("/cam"))}, false)
          .build();
    } catch (const NeatError& e) {
      what = e.what();
      code = e.report().error_code;
    }
    require(code == error_codes::kRtspConnectionFailed &&
                what.find("[" + code + "] " + kLateOtherCodec) != std::string::npos &&
                what.find("on the GStreamer backend, call simaai::neat::set_backend(") !=
                    std::string::npos &&
                what.find("\nStage: ") != std::string::npos &&
                what.find("\nSource: rtsp://<redacted>@127.0.0.1:") != std::string::npos &&
                what.find(kUser) == std::string::npos && what.find(kPassword) == std::string::npos,
            "merge late, other codec: " + code + " " + what);
    std::cout << "[OK] merge late, other codec\n";
  }
}

// `count` cameras into "merged" (camera 1 also into "camera1" in merge_of(.., true)), each behind
// a LateCamera that refuses (none answers at the build), reconnect on with an interval of 1 s and
// `attempts`, except the cameras `off` names, which keep the defaults (reconnect off).
struct Offline {
  std::vector<std::unique_ptr<LateCamera>> cameras;
  std::vector<nodes::groups::RtspDecodedInputOptions> options;
  Offline(std::size_t count, int attempts, const std::vector<bool>& off = {}) {
    for (std::size_t k = 0; k < count; ++k) {
      cameras.push_back(std::make_unique<LateCamera>(LateCamera::Mode::Refuse));
      options.push_back(merged_camera(cameras.back()->url("/cam", userinfo())));
      if (k >= off.size() || !off[k]) {
        options.back().reconnect_interval_sec = 1;
        options.back().reconnect_attempts = attempts;
      }
    }
  }
};

std::size_t count_status(const std::vector<SourceEvent>& events, SourceStatus status) {
  std::size_t n = 0;
  for (const SourceEvent& e : events) {
    n += e.status == status ? 1U : 0U;
  }
  return n;
}

// The Output `name`'s end as a lost lone camera's: Closed io.rtsp_connection_failed, no URL; the
// merged Output's as a running merge's whose cameras all ended: Closed io.source_ended.
void lost_end(const std::string& row, Run& run, const std::string& name) {
  Sample sample;
  PullError err;
  const PullStatus status = run.pull(name, 3000, sample, &err);
  const std::string code(name == "merged" ? error_codes::kSourceEnded
                                          : error_codes::kRtspConnectionFailed);
  require(status == PullStatus::Closed && err.code == code &&
              err.message.find("rtsp://") == std::string::npos &&
              err.message.find(kUser) == std::string::npos,
          row + ": the Output '" + name + "' answers " + std::to_string(static_cast<int>(status)) +
              " " + err.code + " " + err.message);
}

// A merge whose cameras all fail to answer at the build (last part): the
// component is pending as a whole; each round opens every camera still to be tried; the first
// round in which one answers plans and starts it, the others late.
void merge_all_offline_rows() {
  const auto held = [](t::ScriptStream& stream) { stream.hold(); };
  {
    // Reconnect on: the build returns, Reconnecting per camera, the merged Output waits; camera
    // 1's server comes: Recovered for it, the component runs, cameras 0 and 2 late (their own
    // sources go on trying, no second event).
    Offline off(3, -1);
    const auto t0 = std::chrono::steady_clock::now();
    Run run = merge_of(off.options, true).build();
    const double built = seconds_since(t0);
    require(built < 3.0, "merge all offline: build " + std::to_string(built) + " s");
    const std::vector<SourceEvent> first = events_of(run, 3, 2000);
    require(statuses(first) == std::vector<SourceStatus>(3, SourceStatus::Reconnecting),
            "merge all offline: three Reconnecting, " + std::to_string(first.size()) + " events");
    merged_waits("merge all offline", run);
    t::ScriptServer comes(played(kSdp, held));
    const auto up = std::chrono::steady_clock::now();
    off.cameras[1]->forward_to(comes.port());
    const std::vector<SourceEvent> back = events_of(run, 1, 5000);
    require(statuses(back) == std::vector<SourceStatus>{SourceStatus::Recovered} &&
                back.front().source == first[1].source,
            "merge all offline: Recovered for camera 1 after its server came");
    const double recovered = seconds_since(up);
    merged_waits("merge all offline", run);
    const std::size_t tried = off.cameras[0]->accepted();
    // Camera 1's server sends nothing after PLAY: with its interval of 1 s that silence is a lost
    // camera (develop's "seconds without media"), so its own source may report it and come back;
    // the late cameras 0 and 2 report nothing more.
    for (const SourceEvent& e : events_of(run, 100, 2500)) {
      require(e.source == first[1].source &&
                  (e.status == SourceStatus::Reconnecting || e.status == SourceStatus::Recovered),
              "merge all offline: an event of " + e.source + " after the start");
    }
    require(off.cameras[0]->accepted() > tried && off.cameras[2]->accepted() > 1U,
            "merge all offline: cameras 0 and 2 still tried by their sources");
    std::cout << "[OK] merge all offline: build " << built << " s, Recovered " << recovered
              << " s after the server came\n";
  }
  {
    // Two attempts after the build's: every camera Disconnected once they are used up; a
    // camera's Output ends as a lost lone camera's, the merged Output as the merge's end.
    Offline off(3, 2);
    Run run = merge_of(off.options, true).build();
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<SourceEvent> events = events_of(run, 6, 6000);
    require(count_status(events, SourceStatus::Reconnecting) == 3U &&
                count_status(events, SourceStatus::Disconnected) == 3U && events.size() == 6U,
            "merge all offline, attempts: three Reconnecting and three Disconnected, " +
                std::to_string(events.size()) + " events");
    const double lost = seconds_since(t0);
    lost_end("merge all offline, attempts", run, "merged");
    lost_end("merge all offline, attempts", run, "camera1");
    for (const auto& c : off.cameras) {
      require(c->accepted() == 3U, "merge all offline, attempts: " + std::to_string(c->accepted()) +
                                       " connections, not 3");
    }
    std::cout << "[OK] merge all offline, attempts: Disconnected " << lost
              << " s after the build\n";
  }
  {
    // The default options (reconnect off): one Disconnected per camera at the build, the Outputs
    // ended, never tried again.
    Offline off(3, -1, {true, true, true});
    Run run = merge_of(off.options, true).build();
    const std::vector<SourceEvent> events = events_of(run, 3, 2000);
    require(statuses(events) == std::vector<SourceStatus>(3, SourceStatus::Disconnected),
            "merge all offline off: three Disconnected, " + std::to_string(events.size()) +
                " events");
    lost_end("merge all offline off", run, "merged");
    lost_end("merge all offline off", run, "camera1");
    require(events_of(run, 1, 2000).empty(), "merge all offline off: no second event");
    for (const auto& c : off.cameras) {
      require(c->accepted() == 1U,
              "merge all offline off: " + std::to_string(c->accepted()) + " connections, not 1");
    }
    std::cout << "[OK] merge all offline off\n";
  }
  {
    // Camera 0 with an interval, cameras 1 and 2 with the defaults: Reconnecting for camera 0,
    // Disconnected for the others at the build; camera 0 comes: Recovered; the others, late with
    // reconnect off, report nothing more. Camera 0's interval (4 s) is its silence bound: its
    // server serves one connection, so the row ends before camera 0 is lost.
    Offline off(3, -1, {false, true, true});
    off.options[0].reconnect_interval_sec = 4;
    Run run = merge_of(off.options, false).build();
    const std::vector<SourceEvent> first = events_of(run, 3, 2000);
    require(count_status(first, SourceStatus::Reconnecting) == 1U &&
                count_status(first, SourceStatus::Disconnected) == 2U && first.size() == 3U,
            "merge all offline, mixed: one Reconnecting, two Disconnected, " +
                std::to_string(first.size()) + " events");
    std::string source0;
    for (const SourceEvent& e : first) {
      if (e.status == SourceStatus::Reconnecting) {
        source0 = e.source;
      }
    }
    merged_waits("merge all offline, mixed", run);
    t::ScriptServer comes(played(kSdp, held));
    off.cameras[0]->forward_to(comes.port());
    const std::vector<SourceEvent> back = events_of(run, 1, 7000);
    require(statuses(back) == std::vector<SourceStatus>{SourceStatus::Recovered} &&
                back.front().source == source0,
            "merge all offline, mixed: Recovered for camera 0");
    // The late cameras 1 and 2 (reconnect off) report nothing.
    for (const SourceEvent& e : events_of(run, 100, 2000)) {
      require(e.source == source0 &&
                  (e.status == SourceStatus::Reconnecting || e.status == SourceStatus::Recovered),
              "merge all offline, mixed: an event of " + e.source + " after the start");
    }
    merged_waits("merge all offline, mixed", run);
    require(off.cameras[1]->accepted() == 1U && off.cameras[2]->accepted() == 1U,
            "merge all offline, mixed: cameras 1 and 2 tried only at the build");
    std::cout << "[OK] merge all offline, mixed\n";
  }
  {
    // In the round after the build, camera 0 goes to a playing server and camera 1 to a host that
    // accepts and never answers: the round ends kDataflowCameraRoundGrace after camera 0's answer;
    // camera 0 is Recovered within 2.5 s of its server coming (the next round
    // within the 1 s interval, the 200 ms grace and the merge's start: about 1.3-1.4 s). Before
    // 134 the round waited for the silent camera's 2 s answer bound: the Recovered came no sooner
    // than about 3.0 s after the server came (1 s to the round + 2 s). Camera 1 is late, no event
    // of it.
    Offline off(3, -1);
    Run run = merge_of(off.options, false).build();
    const std::vector<SourceEvent> first = events_of(run, 3, 2000);
    require(first.size() == 3U, "merge all offline, one silent: three Reconnecting");
    LateCamera silent(LateCamera::Mode::Hold);
    t::ScriptServer comes(played(kSdp, held));
    const auto up = std::chrono::steady_clock::now();
    off.cameras[0]->forward_to(comes.port()); // first: a round between the two still passes
    off.cameras[1]->forward_to(silent.port_of());
    const std::vector<SourceEvent> back = events_of(run, 1, 2500);
    const double recovered = seconds_since(up);
    require(statuses(back) == std::vector<SourceStatus>{SourceStatus::Recovered} &&
                back.front().source == first[0].source,
            "merge all offline, one silent: Recovered for camera 0 within 2.5 s, " +
                std::to_string(back.size()) + " events at " + std::to_string(recovered) + " s");
    merged_waits("merge all offline, one silent", run);
    for (const SourceEvent& e : events_of(run, 100, 1500)) {
      require(e.source == first[0].source,
              "merge all offline, one silent: an event of " + e.source + " after the start");
    }
    std::cout << "[OK] merge all offline, one silent: Recovered " << recovered
              << " s after the server came\n";
  }
  {
    // Two servers come at the same time (cameras 0 and 1), camera 2 still refuses: both answer
    // within the round's grace and are Recovered in the same round (real-camera row A1); camera
    // 2 is late, no event of it.
    Offline off(3, -1);
    Run run = merge_of(off.options, false).build();
    const std::vector<SourceEvent> first = events_of(run, 3, 2000);
    require(first.size() == 3U, "merge all offline, two answer together: three Reconnecting");
    t::ScriptServer comes0(played(kSdp, held));
    t::ScriptServer comes1(played(kSdp, held));
    const auto up = std::chrono::steady_clock::now();
    off.cameras[0]->forward_to(comes0.port());
    off.cameras[1]->forward_to(comes1.port());
    // Polled every millisecond: when both servers have their connection (the later camera's
    // answer follows on loopback within milliseconds), and when each Recovered comes. Both
    // cameras are in the round, none cut: a camera cut in the round would be Recovered only by
    // its late source, at least one interval (1 s) later and through a second connection to its
    // server. So each server has one connection when both Recovered have come, and they come
    // < 0.8 s after both connections (the time to plan and start the merge varies with the load,
    // 100-170 ms on the board).
    std::vector<SourceEvent> back;
    double both = -1.0;
    double recovered = -1.0;
    while (back.size() < 2U && seconds_since(up) < 2.5) {
      if (both < 0.0 && comes0.connections() != 0U && comes1.connections() != 0U) {
        both = seconds_since(up);
      }
      if (std::optional<SourceEvent> e = run.poll_source_event()) {
        back.push_back(*e);
        recovered = seconds_since(up);
      } else {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    require(statuses(back) == std::vector<SourceStatus>(2, SourceStatus::Recovered) &&
                back[0].source != back[1].source && back[0].source != first[2].source &&
                back[1].source != first[2].source && both >= 0.0 && recovered - both < 0.8 &&
                comes0.connections() == 1U && comes1.connections() == 1U,
            "merge all offline, two answer together: two Recovered (cameras 0 and 1) < 0.8 s "
            "after both servers had their connection, one connection each (both at " +
                std::to_string(both) + " s), " + std::to_string(back.size()) +
                " events, the last at " + std::to_string(recovered) + " s, connections " +
                std::to_string(comes0.connections()) + " and " +
                std::to_string(comes1.connections()));
    merged_waits("merge all offline, two answer together", run);
    for (const SourceEvent& e : events_of(run, 100, 1500)) {
      require(e.source != first[2].source,
              "merge all offline, two answer together: an event of camera 2 after the start");
    }
    std::cout << "[OK] merge all offline, two answer together: Recovered " << recovered - both
              << " s after both servers had their connection\n";
  }
  {
    // Interval 1 s, reconnect_attempts 1, two cameras: the round after the build is each one's
    // last attempt; camera 0 answers in it, camera 1 answers 0.5 s after its connection, so the
    // round's grace cuts it. A cut attempt is given back: camera 1 is late with one attempt, not
    // Disconnected; its own source makes it one interval after its start and is Recovered.
    // Camera 0's server keeps sending: a held one is lost by silence after 1 s and its reconnect
    // to the same one-connection server gets no SDP, which fails the Run (its sources end silent).
    Offline off(2, 1);
    Run run = merge_of(off.options, false).build();
    const std::vector<SourceEvent> first = events_of(run, 2, 2000);
    require(statuses(first) == std::vector<SourceStatus>(2, SourceStatus::Reconnecting),
            "merge all offline, cut last attempt: two Reconnecting");
    t::ScriptServer comes0(played(kSdp, [](t::ScriptStream& stream) {
      if (!stream.send(in_band_sets())) {
        return;
      }
      for (std::uint32_t i = 0; i < 100U; ++i) { // a P every 200 ms for 20 s
        if (!stream.sleep(std::chrono::milliseconds(200)) ||
            !stream.send(rtp_nal(std::string("\x41\x9a\x02\x04", 4),
                                 static_cast<std::uint16_t>(5U + i), 3000U * (i + 2U), true))) {
          return;
        }
      }
      stream.hold();
    }));
    // Camera 1 is Recovered by its late source, whose Recovered comes with the stream's parameter
    // sets (as "merge late"'s camera): a camera that plays and sends nothing stops sending.
    t::ScriptServer comes1(played(kSdp, [](t::ScriptStream& stream) {
      if (stream.send(in_band_sets())) {
        stream.hold();
      }
    }));
    off.cameras[1]->forward_to(comes1.port(), std::chrono::milliseconds(500));
    off.cameras[0]->forward_to(comes0.port());
    const std::vector<SourceEvent> back = events_of(run, 1, 2500);
    require(statuses(back) == std::vector<SourceStatus>{SourceStatus::Recovered} &&
                back.front().source == first[0].source,
            "merge all offline, cut last attempt: Recovered for camera 0");
    const auto planned = std::chrono::steady_clock::now();
    std::vector<SourceEvent> camera1;
    std::string seen; // every event after camera 0's Recovered, for the failure's text
    while (camera1.empty() && seconds_since(planned) < 4.0) {
      for (const SourceEvent& e : events_of(run, 1, 20)) {
        seen += " " + e.source + ":" + std::to_string(static_cast<int>(e.status)) + "@" +
                std::to_string(seconds_since(planned));
        if (e.source == first[1].source) {
          camera1.push_back(e);
        }
      }
    }
    // Measured 1.54 s on the board: the late source starts with the component (at camera 0's
    // Recovered), makes its attempt one interval (1 s) later, the forwarder passes it on 0.5 s
    // after, and the answer and first unit take tens of ms.
    const double recovered = seconds_since(planned);
    require(statuses(camera1) == std::vector<SourceStatus>{SourceStatus::Recovered} &&
                recovered < 3.0 && comes1.connections() == 1U,
            "merge all offline, cut last attempt: camera 1 " +
                (camera1.empty() ? std::string("no event")
                                 : std::to_string(static_cast<int>(camera1.front().status))) +
                " at " + std::to_string(recovered) + " s after camera 0's start, " +
                std::to_string(comes1.connections()) + " connections of its server, " +
                std::to_string(comes0.connections()) + " of camera 0's, running " +
                std::to_string(static_cast<int>(run.running())) + ", events" + seen);
    std::cout << "[OK] merge all offline, cut last attempt: camera 1 Recovered " << recovered
              << " s after camera 0's start\n";
  }
  {
    // The round's answered camera is H.264; camera 0, H.265, did not answer: no level to plan its
    // decoder from: Failed, the merged Output answers the camera's own error and why.
    Offline off(3, -1);
    off.options[0].codec = nodes::groups::RtspCodec::H265;
    Run run = merge_of(off.options, false).build();
    require(events_of(run, 3, 2000).size() == 3U, "merge all offline, other codec: Reconnecting");
    t::ScriptServer comes(played(kSdp, held));
    off.cameras[1]->forward_to(comes.port());
    Sample sample;
    PullError err;
    const PullStatus status = run.pull("merged", 5000, sample, &err);
    require(status == PullStatus::Error && err.code == error_codes::kRtspConnectionFailed &&
                err.message.find(kLateOtherCodec) != std::string::npos &&
                err.message.find(kUser) == std::string::npos &&
                err.message.find(kPassword) == std::string::npos,
            "merge all offline, other codec: " + std::to_string(static_cast<int>(status)) + " " +
                err.code + " " + err.message);
    std::cout << "[OK] merge all offline, other codec\n";
  }
  // close() while the component is pending, between rounds and during a round's open of a host
  // that never answers: it returns at once.
  for (const bool mid_round : {false, true}) {
    Offline off(3, -1);
    LateCamera silent(LateCamera::Mode::Hold);
    Run run = merge_of(off.options, false).build();
    (void)events_of(run, 3, 2000);
    if (mid_round) {
      off.cameras[2]->forward_to(silent.port_of());
      std::this_thread::sleep_for(std::chrono::milliseconds(1300)); // inside the next round
    }
    const auto t0 = std::chrono::steady_clock::now();
    run.close();
    const double took = seconds_since(t0);
    require(took < 0.5, "merge all offline, close: " + std::to_string(took) + " s");
    std::cout << "[OK] merge all offline, close" << (mid_round ? " mid-round: " : ": ") << took
              << " s\n";
  }
  {
    // close() in a round whose first answer came and whose grace runs (camera 0 answers, camera
    // 1 held silent): it returns at once.
    Offline off(3, -1);
    LateCamera silent(LateCamera::Mode::Hold);
    t::ScriptServer comes(played(kSdp, held));
    Run run = merge_of(off.options, false).build();
    (void)events_of(run, 3, 2000);
    off.cameras[1]->forward_to(silent.port_of());
    off.cameras[0]->forward_to(comes.port());
    for (int i = 0; i < 300 && comes.connections() == 0U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(60)); // the answer in, the grace runs
    const auto t0 = std::chrono::steady_clock::now();
    run.close();
    const double took = seconds_since(t0);
    require(comes.connections() == 1U && took < 0.5,
            "merge all offline, close in the grace: " + std::to_string(took) + " s, " +
                std::to_string(comes.connections()) + " answers");
    std::cout << "[OK] merge all offline, close in the grace: " << took << " s\n";
  }
  {
    // A merge with a pushed Input and no camera answering: the build fails as before (the
    // merge's frame is not known).
    Offline off(2, -1);
    InputOptions in;
    in.payload_type = PayloadType::Image;
    in.format = FormatTag::NV12;
    in.width = 1280;
    in.height = 720;
    Graph into("merged");
    into.add(nodes::Input("merged_frame"));
    into.add(nodes::Output("merged"));
    Graph app("app_source");
    app.add(nodes::Input("app", in));
    Graph g;
    for (const auto& o : off.options) {
      g.connect(nodes::groups::RtspDecodedInput(o), into);
    }
    g.connect(app, into);
    std::string code;
    std::string what;
    try {
      (void)g.build();
    } catch (const NeatError& e) {
      code = e.report().error_code;
      what = e.what();
    }
    require(code == error_codes::kRtspConnectionFailed && what.find(kUser) == std::string::npos,
            "merge all offline, pushed Input: the build answers " + code + " " + what);
    std::cout << "[OK] merge all offline, pushed Input\n";
  }
}

// One camera into the Output "camera".
Graph lone_of(const nodes::groups::RtspDecodedInputOptions& camera) {
  Graph g;
  g.connect(nodes::groups::RtspDecodedInput(camera), nodes::Output("camera"));
  return g;
}

// A 1280x720 H.264 camera that states no frame rate: no a=framerate, and an SPS without timing.
const std::string kSdpNoRate = "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\n"
                               "a=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1;"
                               "sprop-parameter-sets=Z0LAH9oBQBbk,aM48gA==\r\n"
                               "a=control:stream=0\r\n";

// The same camera with an SPS that states 25 frames a second, and one that states 30000/1001.
std::string with_sps(const std::string& sps) {
  const std::string none = "Z0LAH9oBQBbk";
  std::string sdp = kSdpNoRate;
  return sdp.replace(sdp.find(none), none.size(), sps);
}
const std::string kSdp25 = with_sps("Z0LAH9oBQBboQAAAAwBAAAAMoQ==");
const std::string kSdp2997 = with_sps("Z0LAH9oBQBboQAAA+kAAOpgh");
// An H.265 camera whose parameter sets state no frame rate.
const std::string kH265SdpNoRate =
    "v=0\r\ns=x\r\nt=0 0\r\na=control:*\r\nm=video 0 RTP/AVP 96\r\na=rtpmap:96 H265/90000\r\n"
    "a=fmtp:96 sprop-vps=QAEMAf//AWAAAAMAkAAAAwAAAwBakoCQ;"
    "sprop-sps=QgEBAWAAAAMAkAAAAwAAAwBaoAUCAeFlkqSTK8BaACA=;sprop-pps=RAHBcrRiQA==\r\n"
    "a=control:stream=0\r\n";

// `sdp` with its stream's a=framerate stated as `rate`.
std::string rated(std::string sdp, const std::string& rate) {
  sdp.insert(sdp.rfind("a=control:"), "a=framerate:" + rate + "\r\n");
  return sdp;
}

// The caps filter behind a decoder (output_caps), compared once with the camera's own size and
// rate; GStreamer's caps filter converts nothing, and the backend answers with both values.
void caps_filter_rows() {
  const auto held = [](t::ScriptStream& stream) { stream.hold(); };
  const auto stating = [](const std::string& url, int width, int height, int fps) {
    nodes::groups::RtspDecodedInputOptions o = merged_camera(url);
    o.source_fps = -1; // only the filter states a rate
    o.output_caps.enable = true;
    o.output_caps.width = width;
    o.output_caps.height = height;
    o.output_caps.fps = fps;
    return o;
  };
  const std::string caps = "the group's option output_caps";
  const std::string the_hint = std::string("Hint: ") + runtime::kDataflowCameraSizeHint;
  // The build of `g` for `server`'s camera: carried when `text` is empty, else refused with `text`.
  const auto built = [&](const std::string& row, Graph graph, t::ScriptServer& server,
                         const std::string& text) {
    std::string what;
    std::string code;
    try {
      Run run = graph.build();
      PullError err;
      Sample sample;
      const std::vector<std::string> outputs = run.output_names();
      const PullStatus status = run.pull(outputs.front(), 0, sample, &err);
      require(status == PullStatus::Timeout && run.running(),
              row + ": pull(0) of the camera answers " + std::to_string(static_cast<int>(status)) +
                  " " + err.code + " " + err.message);
    } catch (const NeatError& e) {
      what = e.what();
      code = e.report().error_code;
    }
    require(server.connections() == 1U, row + ": the camera answered");
    if (text.empty()) {
      require(what.empty(), row + ": " + what);
    } else {
      require(code == error_codes::kMediaCaps &&
                  what.find(": " + text + ".") != std::string::npos &&
                  what.find(the_hint) != std::string::npos && what.find(kUser) == std::string::npos,
              row + ": " + code + " " + what);
    }
    std::cout << "[OK] caps filter, " << row << "\n";
  };
  const std::string by_caps = " (" + caps + ") = ";
  struct Row {
    const char* what;
    std::string sdp;
    int width;
    int height;
    int fps;
    std::string text;
  };
  const std::vector<Row> rows = {
      {"its size and rate", rated(kSdp, "30"), 1280, 720, 30, ""},
      {"30 for 30000/1001", kSdp2997, 1280, 720, 30, ""},
      {"29 for 30000/1001", kSdp2997, -1, -1, 29, ""},
      {"25 for 30000/1001", kSdp2997, 1280, 720, 25,
       "option CapsRaw fps" + by_caps +
           "25 is not the camera's rate: its frames are stated at 29.97 frames per second"},
      {"29 for 30", rated(kSdp, "30"), -1, -1, 29,
       "option CapsRaw fps" + by_caps +
           "29 is not the camera's rate: its frames are stated at 30 frames per second"},
      {"another size", rated(kSdp, "30"), 1920, 1080, 30,
       "option CapsRaw width, height" + by_caps +
           "1920x1080 is not the camera's frame size: its frames are 1280x720"},
      {"its width alone", kSdp, 1280, -1, -1, ""},
      {"its height alone", kSdp, -1, 720, -1, ""},
      {"another width alone", kSdp, 1920, -1, -1,
       "option CapsRaw width" + by_caps +
           "1920 is not the camera's frame size: its frames are 1280x720"},
      {"another height alone", kSdp, -1, 1080, -1,
       "option CapsRaw height" + by_caps +
           "1080 is not the camera's frame size: its frames are 1280x720"},
      {"its width and another height", kSdp, 1280, 1080, -1,
       "option CapsRaw width, height" + by_caps +
           "1280x1080 is not the camera's frame size: its frames are 1280x720"},
      {"0 as open values", rated(kSdp, "30"), 0, 0, 0, ""},
  };
  for (const Row& row : rows) {
    t::ScriptServer server(played(row.sdp, held));
    built(row.what,
          lone_of(stating(server.url("/cam", userinfo()), row.width, row.height, row.fps)), server,
          row.text);
  }
  // The rate compared is the one GStreamer's decoder is told: the SPS's; the SDP's when an H.264
  // SPS states no whole one (h265parse does not read it); else the options'. A rate the options
  // state beside the filter does not stand for the stream's.
  struct Rates {
    const char* what;
    std::string sdp;
    int source_fps;
    int dec_fps;
    int fps;
    const char* refused; // the frames' rate in the refusal; empty: carried
  };
  const std::vector<Rates> rates = {
      {"30 stated twice, an SPS of 25", kSdp25, 30, -1, 30, "25"},
      {"30 stated twice, an SDP of 25", rated(kSdpNoRate, "25"), 30, -1, 30, "25"},
      {"30 stated twice, no rate in the stream", kSdpNoRate, 30, -1, 30, ""},
      {"30 beside a dec_fps of 25, no rate in the stream", kSdpNoRate, -1, 25, 30, "25"},
      {"25 alone, no rate in the stream", kSdpNoRate, -1, -1, 25, ""},
      {"25 alone, an SPS of 25", kSdp25, -1, -1, 25, ""},
      {"25 alone, an SPS of 30", kSdp, -1, -1, 25, "30"},
      {"30 alone, an SPS of 30 and an SDP of 25", rated(kSdp, "25"), -1, -1, 30, ""},
      {"25 alone, an SPS of 30 and an SDP of 25", rated(kSdp, "25"), -1, -1, 25, "30"},
      {"30 stated twice, an SPS of 30000/1001", kSdp2997, 30, -1, 30, ""},
      {"H.265, 25 alone, an SPS of 30", kH265Sdp, -1, -1, 25, "30"},
      {"H.265, 30 stated twice, an SDP of 25", rated(kH265SdpNoRate, "25"), 30, -1, 30, ""},
      {"H.265, 30 alone, an SDP of 25", rated(kH265SdpNoRate, "25"), -1, -1, 30, ""},
      {"H.265, 30 beside a dec_fps of 25", rated(kH265SdpNoRate, "25"), -1, 25, 30, "25"},
  };
  for (const Rates& row : rates) {
    t::ScriptServer server(played(row.sdp, held));
    nodes::groups::RtspDecodedInputOptions o =
        stating(server.url("/cam", userinfo()), -1, -1, row.fps);
    if (std::string(row.what).starts_with("H.265")) {
      o.codec = nodes::groups::RtspCodec::H265;
    }
    o.source_fps = row.source_fps;
    o.dec_fps = row.dec_fps;
    const std::string refused = row.refused;
    built(row.what, lone_of(o), server,
          refused.empty() ? ""
                          : "option CapsRaw fps" + by_caps + std::to_string(row.fps) +
                                " is not the camera's rate: its frames are stated at " + refused +
                                " frames per second");
  }
  for (const int fps : {15, 30, 31}) { // a VideoRate's: no more than the camera gives
    t::ScriptServer server(played(rated(kSdp, "30"), held));
    nodes::groups::RtspDecodedInputOptions o = stating(server.url("/cam", userinfo()), -1, -1, -1);
    o.use_videorate = true;
    o.video_rate_fps = fps;
    built("a limit of " + std::to_string(fps), lone_of(o), server,
          fps <= 30 ? ""
                    : "option CapsRaw fps" + by_caps +
                          "31 is above the camera's rate: its frames are stated at 30 frames per "
                          "second");
  }
  for (const int fps : {30, 25}) {
    // In front of a Queue(KeepLatest), and behind the program's own decoder on a branch of the
    // units: the same check.
    const std::string text =
        fps == 30
            ? ""
            : "option CapsRaw fps" + by_caps +
                  "25 is not the camera's rate: its frames are stated at 30 frames per second";
    {
      t::ScriptServer server(played(rated(kSdp, "30"), held));
      Graph g;
      g.add(
          nodes::groups::RtspDecodedInput(stating(server.url("/cam", userinfo()), 1280, 720, fps)));
      g.add(nodes::Queue(QueueOptions{1, OverflowPolicy::KeepLatest}));
      g.add(nodes::Output("camera"));
      built("in front of a Queue(KeepLatest), " + std::to_string(fps), std::move(g), server, text);
    }
    {
      t::ScriptServer server(played(rated(kSdp, "30"), held));
      nodes::groups::RtspEncodedInputOptions o;
      o.url = server.url("/cam", userinfo());
      Graph units("units");
      units.add(nodes::Input("units"));
      units.add(nodes::Output("units_out"));
      Graph frames("decode");
      frames.add(nodes::Input("decode"));
      frames.add(nodes::SimaDecode());
      frames.add(nodes::CapsRaw("NV12", 1280, 720, fps));
      frames.add(nodes::Output("frames"));
      Graph split = graphs::Branch("encoded", {"units", "decode"});
      Graph g;
      g.connect(nodes::groups::RtspEncodedInput(o), split);
      g.connect(split, units);
      g.connect(split, frames);
      built("behind a Branch of the units, " + std::to_string(fps), std::move(g), server, text);
    }
  }
  {
    // A camera that answers after the build: the same answer, from the pull.
    t::ScriptServer server(played(rated(kSdp, "30"), held));
    LateCamera late(LateCamera::Mode::Refuse);
    nodes::groups::RtspDecodedInputOptions o = stating(late.url("/cam", userinfo()), 1280, 720, 25);
    o.reconnect_interval_sec = 1;
    Run run = lone_of(o).build();
    late.forward_to(server.port());
    Sample sample;
    PullError err;
    const PullStatus status = run.pull("camera", 10000, sample, &err);
    require(
        status == PullStatus::Error && err.code == error_codes::kMediaCaps &&
            err.message.find("option CapsRaw fps" + by_caps +
                             "25 is not the camera's rate: its frames are stated at 30 frames per "
                             "second.") != std::string::npos &&
            err.message.find(kUser) == std::string::npos,
        "caps filter, a pending camera: the pull answers " +
            std::to_string(static_cast<int>(status)) + " " + err.code + " " + err.message);
    std::cout << "[OK] caps filter, a pending camera at another rate\n";
  }
  {
    // A late camera of a merge has not said its rate: the description it is planned with is
    // another camera's, whose 25 frames/s are no answer for its 30.
    t::ScriptServer answered(played(kSdp25, held));
    LateCamera late(LateCamera::Mode::Refuse);
    nodes::groups::RtspDecodedInputOptions o = stating(late.url("/cam", userinfo()), 1280, 720, 30);
    o.reconnect_interval_sec = 1;
    Run run = merge_of({stating(answered.url("/cam"), 1280, 720, 25), o}, false).build();
    merged_waits("caps filter, a late camera of a merge", run);
    std::cout << "[OK] caps filter, a late camera of a merge\n";
  }
}

// Reconnect off (the defaults) and a camera that neither answers nor refuses at the build:
// every build's attempt waits for the answer 2 s; a cut attempt goes on in the
// background until the 20 s budget from the build's start is used, with no Reconnecting and no
// Recovered; a camera that refuses is lost at once as before. Two rows wait out the whole budget
// (the silent lone camera, the merge nobody answered): the budget's end is what they check.
void cut_rows() {
  const auto held = [](t::ScriptStream& stream) { stream.hold(); };
  {
    // Silent, lone, off: the build returns within 3 s; no event until one Disconnected about
    // 20 s after the build began; the Output ends as a lost camera's.
    LateCamera silent(LateCamera::Mode::Hold);
    const auto t0 = std::chrono::steady_clock::now();
    Run run = lone_of(merged_camera(silent.url("/cam", userinfo()))).build();
    const double built = seconds_since(t0);
    require(built < 3.0, "cut, silent lone: build " + std::to_string(built) + " s");
    const std::vector<SourceEvent> events = events_of(run, 1, 23000);
    const double lost = seconds_since(t0);
    require(statuses(events) == std::vector<SourceStatus>{SourceStatus::Disconnected} &&
                lost >= 19.0 && lost < 22.0,
            "cut, silent lone: one Disconnected " + std::to_string(lost) + " s after the call, " +
                std::to_string(events.size()) + " events");
    lost_end("cut, silent lone", run, "camera");
    require(silent.accepted() == 2U && events_of(run, 1, 1000).empty(),
            "cut, silent lone: the build's attempt and one more, " +
                std::to_string(silent.accepted()) + " connections; no second event");
    std::cout << "[OK] cut, silent lone: build " << built << " s, Disconnected " << lost
              << " s after the call\n";
  }
  // Late answer, lone, off: the camera answers from 4 s after the build began; the build
  // returns within 3 s, the component starts when it answers, no event at all. Attempts 0 the
  // same: without an interval reconnect_attempts has no effect.
  const auto late_answer = [&](const std::string& row, int attempts) {
    t::ScriptServer server(played(kSdp, held));
    LateCamera late(LateCamera::Mode::Forward);
    nodes::groups::RtspDecodedInputOptions o = merged_camera(late.url("/cam", userinfo()));
    o.reconnect_attempts = attempts;
    const auto t0 = std::chrono::steady_clock::now();
    late.forward_to(server.port(), std::chrono::milliseconds(0), t0 + std::chrono::seconds(4));
    Run run = lone_of(o).build();
    const double built = seconds_since(t0);
    require(built < 3.0, row + ": build " + std::to_string(built) + " s");
    for (int i = 0; i < 800 && server.connections() == 0U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const double came = seconds_since(t0);
    require(server.connections() == 1U && came >= 3.9 && came < 6.0,
            row + ": answered " + std::to_string(came) + " s after the call");
    const std::vector<SourceEvent> events = events_of(run, 1, 4000);
    Sample sample;
    PullError err;
    const PullStatus status = run.pull("camera", 0, sample, &err);
    require(events.empty() && status == PullStatus::Timeout && run.running(),
            row + ": no event (" + std::to_string(events.size()) + "), pull(0) answers " +
                std::to_string(static_cast<int>(status)) + " " + err.code);
    std::cout << "[OK] " << row << ": build " << built << " s, answered " << came
              << " s after the call, no event\n";
  };
  late_answer("cut, late answer lone", -1);
  {
    // Refused, lone, off: unchanged, lost at once (one Disconnected, Closed
    // io.rtsp_connection_failed), never tried again.
    LateCamera refusing(LateCamera::Mode::Refuse);
    const auto t0 = std::chrono::steady_clock::now();
    Run run = lone_of(merged_camera(refusing.url("/cam", userinfo()))).build();
    const double built = seconds_since(t0);
    const std::vector<SourceEvent> events = events_of(run, 2, 1500);
    require(built < 1.0 &&
                statuses(events) == std::vector<SourceStatus>{SourceStatus::Disconnected},
            "cut, refused lone: build " + std::to_string(built) + " s, " +
                std::to_string(events.size()) + " events");
    lost_end("cut, refused lone", run, "camera");
    require(refusing.accepted() == 1U,
            "cut, refused lone: " + std::to_string(refusing.accepted()) + " connections, not 1");
    std::cout << "[OK] cut, refused lone: build " << built << " s\n";
  }
  late_answer("cut, late answer lone, attempts 0", 0);
  {
    // Silent, lone, interval 1 s and attempts 0 (reconnect off: no further attempt of any kind):
    // the build returns within 3 s, the camera given up at the 2 s cut: one Disconnected at once,
    // never tried again.
    LateCamera silent(LateCamera::Mode::Hold);
    nodes::groups::RtspDecodedInputOptions o = merged_camera(silent.url("/cam", userinfo()));
    o.reconnect_interval_sec = 1;
    o.reconnect_attempts = 0;
    const auto t0 = std::chrono::steady_clock::now();
    Run run = lone_of(o).build();
    const double built = seconds_since(t0);
    const std::vector<SourceEvent> events = events_of(run, 2, 1500);
    require(built < 3.0 &&
                statuses(events) == std::vector<SourceStatus>{SourceStatus::Disconnected},
            "silent lone, interval 1 s, attempts 0: build " + std::to_string(built) + " s, " +
                std::to_string(events.size()) + " events");
    lost_end("silent lone, interval 1 s, attempts 0", run, "camera");
    require(silent.accepted() == 1U, "silent lone, interval 1 s, attempts 0: " +
                                         std::to_string(silent.accepted()) + " connections, not 1");
    std::cout << "[OK] silent lone, interval 1 s, attempts 0: build " << built << " s\n";
  }
  // Silent, merge with an answered camera, off: the build returns within 3 s; the silent camera
  // is late with why = the build's timeout and its own source makes one attempt (the server sees a
  // second connection) and reports one Disconnected about 20 s after that source started, nothing
  // else; nothing from the build; the merge goes on. Camera 0's events are its own and not counted
  // (others_of: its server sends no keyframe).
  const auto silent_merged = [&](const std::string& row, int attempts) {
    t::ScriptServer cam0(played(kSdp, held));
    LateCamera silent(LateCamera::Mode::Hold);
    nodes::groups::RtspDecodedInputOptions o1 = merged_camera(silent.url("/cam", userinfo()));
    o1.reconnect_attempts = attempts;
    const auto t0 = std::chrono::steady_clock::now();
    Run run = merge_of({merged_camera(cam0.url("/cam")), o1}, false).build();
    const double built = seconds_since(t0);
    require(built < 3.0, row + ": build " + std::to_string(built) + " s");
    merged_waits(row, run);
    double lost = 0.0;
    std::string seen;
    const std::vector<SourceEvent> events = others_of(run, t0, 27000, lost, seen);
    // A SourceEvent carries no reason text: the merged Output's answer gives the fault's text.
    Sample merged_sample;
    PullError merged_err;
    const PullStatus merged_status = run.pull("merged", 0, merged_sample, &merged_err);
    seen += "; merged pull(0) " + std::to_string(static_cast<int>(merged_status)) + " " +
            merged_err.code + " " + merged_err.message;
    require(statuses(events) == std::vector<SourceStatus>{SourceStatus::Disconnected} &&
                lost - built >= 19.0 && silent.accepted() == 2U,
            row + ": one Disconnected about 20 s after its source started, " +
                std::to_string(events.size()) + " events (" + seen + " ) at " +
                std::to_string(lost) + " s, build " + std::to_string(built) +
                " s, its source's attempts " + std::to_string(silent.accepted()));
    std::cout << "[OK] " << row << ": build " << built << " s, Disconnected " << lost
              << " s after the call, its source's attempts " << silent.accepted() << "\n";
  };
  silent_merged("cut, silent merged with an answered camera", -1);
  silent_merged("cut, silent merged with an answered camera, attempts 0", 0);
  {
    // Silent, merge nobody answered, one answers, off: the build returns within 3 s, no event;
    // camera 0 answers from 4 s, camera 1 stays silent: the round ends kDataflowCameraRoundGrace
    // after camera 0's answer, the merge starts with camera 0 and camera 1's
    // attempt is cut: camera 1 is late with the build's timeout and its own source makes its one
    // attempt at once (its server sees a third connection within 1.5 s of camera 0's), then one
    // Disconnected about 20 s after that source started; no Reconnecting, no Recovered. Camera 0
    // ends then too (its server sends nothing): the merged Output ends, io.source_ended.
    t::ScriptServer comes(played(kSdp, held));
    LateCamera cam0(LateCamera::Mode::Forward);
    LateCamera silent(LateCamera::Mode::Hold);
    const auto t0 = std::chrono::steady_clock::now();
    cam0.forward_to(comes.port(), std::chrono::milliseconds(0), t0 + std::chrono::seconds(4));
    Run run = merge_of({merged_camera(cam0.url("/cam", userinfo())),
                        merged_camera(silent.url("/cam", userinfo()))},
                       true)
                  .build();
    const double built = seconds_since(t0);
    const std::string row = "cut, merge nobody answered, one answers";
    require(built < 3.0, row + ": build " + std::to_string(built) + " s");
    require(events_of(run, 1, 1000).empty(), row + ": no event at the build");
    merged_waits(row, run);
    for (int i = 0; i < 800 && comes.connections() == 0U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const double answered = seconds_since(t0);
    for (int i = 0; i < 300 && silent.accepted() < 3U; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const double started = seconds_since(t0);
    require(comes.connections() == 1U && answered >= 3.9 && answered < 6.0 &&
                silent.accepted() == 3U && started - answered < 1.5,
            row + ": camera 0 answered " + std::to_string(answered) + " s, camera 1's source " +
                std::to_string(silent.accepted()) + " connections at " + std::to_string(started) +
                " s");
    double lost = 0.0;
    std::string seen;
    const std::vector<SourceEvent> events = others_of(run, t0, 29000, lost, seen);
    require(statuses(events) == std::vector<SourceStatus>{SourceStatus::Disconnected} &&
                lost - started >= 19.0 && lost - started < 22.0 && silent.accepted() == 3U,
            row + ": one Disconnected " + std::to_string(lost) + " s after the call, " +
                std::to_string(events.size()) + " events (" + seen + " ), camera 1 " +
                std::to_string(silent.accepted()) + " connections");
    // Camera 0 (held, reconnect off) ends by itself about 20 s after it started, as camera 1's
    // source does: both started with the merge, so the merged Output ends with them.
    lost_end(row, run, "merged");
    std::cout << "[OK] " << row << ": build " << built << " s, started " << started - answered
              << " s after camera 0's answer, Disconnected " << lost - started
              << " s after camera 1's source started\n";
  }
  {
    // Silent, lone, an interval (reconnect on): unchanged, Reconnecting, pending.
    LateCamera silent(LateCamera::Mode::Hold);
    nodes::groups::RtspDecodedInputOptions o = merged_camera(silent.url("/cam", userinfo()));
    o.reconnect_interval_sec = 1;
    const auto t0 = std::chrono::steady_clock::now();
    Run run = lone_of(o).build();
    const double built = seconds_since(t0);
    const std::vector<SourceEvent> events = events_of(run, 2, 2000);
    Sample sample;
    PullError err;
    const PullStatus status = run.pull("camera", 0, sample, &err);
    require(built < 3.0 &&
                statuses(events) == std::vector<SourceStatus>{SourceStatus::Reconnecting} &&
                status == PullStatus::Timeout,
            "cut, silent lone, interval: build " + std::to_string(built) + " s, " +
                std::to_string(events.size()) + " events, pull(0) " +
                std::to_string(static_cast<int>(status)));
    std::cout << "[OK] cut, silent lone, interval: build " << built << " s, Reconnecting\n";
  }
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
        fails("no H.264", camera(server.url("/cam", userinfo())), error_codes::kMediaCaps,
              "The RTSP server offers no H.264 video stream: requested H264 payload_type=96.",
              {"Confirm that the RTSP mount serves H.264 video, not only audio or another codec, "
               "and that the camera's payload_type option is the one its stream has.",
               "Verify the host, port, and mount path of the camera's stream."},
              "dataflow.media_caps");
      }
      {
        // The camera's own video, asked for by another payload type (its stream has 96).
        t::ScriptServer server(handshake(kSdp));
        runtime::DataflowCameraConfig config = camera(server.url("/cam", userinfo()));
        config.payload_type = 97;
        fails("another payload type", config, error_codes::kMediaCaps,
              "The RTSP server offers no H.264 video stream: requested H264 payload_type=97.",
              {"Confirm that the RTSP mount serves H.264 video, not only audio or another codec, "
               "and that the camera's payload_type option is the one its stream has.",
               "Verify the host, port, and mount path of the camera's stream."},
              "dataflow.media_caps");
      }
      for (const Codec codec : {Codec::H265, Codec::Jpeg}) {
        // The codec reaches the source (its SDP is searched for that codec's video), and an
        // H.265 or Motion JPEG camera without it has GStreamer's code, as an H.264 one
        // (misconfig.media_caps).
        t::ScriptServer server(handshake(kSdp));
        runtime::DataflowCameraConfig config = camera(server.url("/cam", userinfo()));
        config.codec = codec;
        const bool h265 = codec == Codec::H265;
        fails(h265 ? "no H.265" : "no Motion JPEG", config, error_codes::kMediaCaps,
              std::string("The RTSP server offers no ") + (h265 ? "H.265" : "Motion JPEG") +
                  " video stream: requested " + (h265 ? "H265" : "JPEG") + " payload_type=96.",
              {std::string("Confirm that the RTSP mount serves ") +
                   (h265 ? "H.265" : "Motion JPEG") +
                   " video, not only audio or another codec, and that the camera's payload_type "
                   "option is the one its stream has.",
               "Verify the host, port, and mount path of the camera's stream."},
              "dataflow.media_caps");
      }
      {
        t::ScriptServer server(handshake(kSdp));
        const runtime::DataflowCameraConfig config = camera(server.url("/cam"), 640, 360);
        std::optional<simaai::dataflow::media::RtspSession> session(
            open_camera(config, in(std::chrono::seconds(10))));
        const auto d = session->description();
        require(d.width > 0 && d.height > 0 && d.coded_width >= d.width &&
                    d.coded_height >= d.height && d.max_unit_bytes > 0,
                "opened: the camera's description");
        require(server.errors().empty(), "opened: the server saw what it expected");
        const std::string size = runtime::dataflow_camera_size_check(config, d.width, d.height);
        const std::string expected =
            "option H264Depacketize::h264_width, h264_height = 640x360 is not the camera's frame "
            "size: its frames are " +
            std::to_string(d.width) + "x" + std::to_string(d.height);
        require(size == expected, "opened: a stated size that is not the camera's: " + size);
        require(
            runtime::dataflow_camera_size_check(
                camera(server.url("/cam"), static_cast<int>(d.width), static_cast<int>(d.height)),
                d.width, d.height)
                .empty(),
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
          Codec codec = kH264;
        };
        rt::Error size = rt::make_error(rt::ErrorCode::Unsupported, rt::Phase::Process,
                                        "DecodeOp: the camera's frame size changed");
        size.origin = rt::Origin::Codecs;
        rt::Error decoder = rt::make_error(rt::ErrorCode::Internal, rt::Phase::Process,
                                           "DecodeOp: the decoder failed");
        decoder.origin = rt::Origin::Codecs;
        // The decoder's JPEG refusals (soc::DecodeOp: its two static texts).
        rt::Error chroma = rt::make_error(
            rt::ErrorCode::InvalidArgument, rt::Phase::Process,
            "DecodeOp: the JPEG's chroma is not Options::chroma (4:2:0 for Yuv420, 4:2:2 for "
            "Yuv422)");
        chroma.origin = rt::Origin::Codecs;
        rt::Error sampling = rt::make_error(
            rt::ErrorCode::Unsupported, rt::Phase::Process,
            "DecodeOp: this JPEG is not carried: use baseline 8-bit 4:2:0 (Y 2x2, Cb 1x1, Cr 1x1) "
            "or 4:2:2 (Y 2x1, Cb 1x1, Cr 1x1)");
        sampling.origin = rt::Origin::Codecs;
        rt::Error interlaced = rt::make_error(
            rt::ErrorCode::Unsupported, rt::Phase::Process,
            "DecodeOp: the decoder made no picture of the stream: is it interlaced? Only "
            "progressive video is decoded");
        interlaced.origin = rt::Origin::Codecs;
        const Row rows[] = {
            {"a silent camera", m::make_fault_error(m::Fault::Silence, rt::Phase::Process),
             PullStatus::Error, error_codes::kRtspConnectionFailed,
             "Run::pull: Neat lost the connection to the RTSP source (RTSP: the source stopped "
             "sending)"},
            {"a lost camera", m::make_fault_error(m::Fault::SessionLost, rt::Phase::Process),
             PullStatus::Error, error_codes::kRtspConnectionFailed,
             "Run::pull: Neat lost the connection to the RTSP source (RTSP: the connection to "
             "the source was lost)"},
            {"no keyframe", m::make_fault_error(m::Fault::NoKeyframe, rt::Phase::Process),
             PullStatus::Error, error_codes::kInvalidH264Stream,
             "Run::pull: RTSP: no keyframe arrived from the source in time"},
            {"the pull's deadline",
             rt::make_error(rt::ErrorCode::Timeout, rt::Phase::Process, "Fetch: deadline passed"),
             PullStatus::Timeout, "", ""},
            {"the stream's end (a closed Fetch)",
             rt::make_error(rt::ErrorCode::Closed, rt::Phase::Process, "Fetch: closed"),
             PullStatus::Closed, error_codes::kSourceEnded,
             "Run::pull: input source reached end of stream"},
            {"a size change", size, PullStatus::Error, error_codes::kPipelineShape,
             "Run::pull: the stream is not carried by the Dataflow backend: its frame "
             "size changed mid-stream from the 1280x720 frames this Run was built for."},
            {"a decoder failure", decoder, PullStatus::Error, error_codes::kDecodeFailed,
             "Run::pull: DecodeOp: the decoder failed"},
            // H.265 and Motion JPEG streams that are not readable have the
            // codec-neutral code; a format the decoder does not take, GStreamer's media format.
            {"H.265 without parameter sets",
             m::make_fault_error(m::Fault::ParameterSetsUnread, rt::Phase::Process),
             PullStatus::Error, error_codes::kInvalidStream,
             "Run::pull: RTSP: the camera sent video, but no readable parameter sets", Codec::H265},
            {"Motion JPEG, no keyframe",
             m::make_fault_error(m::Fault::NoKeyframe, rt::Phase::Process), PullStatus::Error,
             error_codes::kInvalidStream,
             "Run::pull: RTSP: no keyframe arrived from the source in time", Codec::Jpeg},
            {"H.264, a format not carried",
             m::make_fault_error(m::Fault::FormatNotCarried, rt::Phase::Process), PullStatus::Error,
             error_codes::kMediaFormat, "Run::pull: RTSP: the stream's format is not carried"},
            {"H.265, a format not carried",
             m::make_fault_error(m::Fault::FormatNotCarried, rt::Phase::Process), PullStatus::Error,
             error_codes::kMediaFormat, "Run::pull: RTSP: the stream's format is not carried",
             Codec::H265},
            {"a JPEG of another chroma", chroma, PullStatus::Error, error_codes::kMediaFormat,
             "Run::pull: DecodeOp: the JPEG's chroma is not Options::chroma", Codec::Jpeg},
            {"a JPEG not carried", sampling, PullStatus::Error, error_codes::kMediaFormat,
             "Run::pull: DecodeOp: this JPEG is not carried", Codec::Jpeg},
            {"an interlaced camera", interlaced, PullStatus::Error, error_codes::kMediaFormat,
             "is it interlaced? Only progressive video is decoded (Dataflow backend)\nHint: Set "
             "the "
             "camera to progressive video."},
        };
        for (const Row& row : rows) {
          PullError out;
          const PullStatus status = runtime::dataflow_camera_pull_failure(
              row.error, 1280, 720, row.codec, "Run::pull", out);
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
        // A merge of an H.264 and an H.265 camera (one Session): a failed pull names the codec of
        // the camera it is about, by the Fetch's camera or, behind the merge, by the operator the
        // error names (dataflow_camera_codec), so each camera keeps its own invalid-stream code.
        namespace rt = simaai::dataflow;
        namespace m = simaai::dataflow::media;
        const runtime::DataflowCameraCodec cameras[] = {{kH264, 0, 1}, {Codec::H265, 2, 3}};
        constexpr std::uint32_t kMerged = static_cast<std::uint32_t>(-1);
        rt::Error unread = m::make_fault_error(m::Fault::ParameterSetsUnread, rt::Phase::Process);
        const auto code_of = [&](std::uint32_t camera, std::uint16_t op) {
          rt::Error error = unread;
          error.op = op;
          PullError out;
          (void)runtime::dataflow_camera_pull_failure(
              error, 1280, 720, runtime::dataflow_camera_codec(cameras, camera, error), "Run::pull",
              out);
          return out.code;
        };
        require(code_of(1, rt::kNoOperator) == error_codes::kInvalidStream,
                "merge codecs: the H.265 camera's own Output");
        require(code_of(0, 3) == error_codes::kInvalidH264Stream,
                "merge codecs: the H.264 camera's own Output (another operator named)");
        require(code_of(kMerged, 2) == error_codes::kInvalidStream,
                "merge codecs: behind the merge, the H.265 camera's source");
        require(code_of(kMerged, 1) == error_codes::kInvalidH264Stream,
                "merge codecs: behind the merge, the H.264 camera's decoder");
        require(code_of(kMerged, rt::kNoOperator) == error_codes::kInvalidH264Stream,
                "merge codecs: behind the merge, no camera named: the first camera's");
        require(runtime::dataflow_camera_codec({}, kMerged, unread) == kH264,
                "merge codecs: no camera");
        std::cout << "[OK] merge codecs\n";
      }
      codec_build_errors();
      local_camera_rows();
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
        // (RtspSource::Options::tcp, reconnect_interval_ms, reconnect_attempts, silence_ms):
        // interval 0 is no reconnect whatever the attempts.
        struct Row {
          bool tcp;
          int interval_sec;
          int attempts;
          std::uint32_t interval_ms;
          std::uint32_t silence_ms;
        };
        for (const Row row : {Row{true, 0, -1, 0U, 0U}, Row{true, 0, 4, 0U, 0U},
                              Row{true, 0, 0, 0U, 0U}, Row{false, 5, 3, 5000U, 0U},
                              Row{true, 1, 0, 1000U, 0U}, Row{true, 7, -1, 7000U, 0U}}) {
          const std::vector<std::shared_ptr<Node>> chain{
              nodes::RTSPInput("rtsp://127.0.0.1:1/cam", 200, row.tcp, true, "", row.interval_sec,
                               row.attempts),
              nodes::H264Depacketize(96), nodes::SimaDecode()};
          pipeline_internal::DataflowNotCarried why;
          const std::optional<runtime::DataflowCameraConfig> config =
              runtime::plan_dataflow_camera(chain, std::vector<std::size_t>{4, 5, 6}, "", "", &why);
          require(config && config->tcp == row.tcp &&
                      config->reconnect_interval_ms == row.interval_ms &&
                      config->reconnect_attempts == row.attempts &&
                      config->silence_ms == row.silence_ms && config->source_vertex == 4U,
                  "options: tcp " + std::to_string(row.tcp) + ", interval " +
                      std::to_string(row.interval_sec) + ", attempts " +
                      std::to_string(row.attempts) + ": " + why.subject + " " + why.fact);
        }
        std::cout << "[OK] options\n";
      }
      {
        // The build's table (ADDENDUM-2 9.3) for the first attempt's failures, the default
        // (interval 0: reconnect off) and an interval of 5 s (reconnect on: a
        // camera without parameter sets in the budget is pending).
        namespace m = simaai::dataflow::media;
        struct Row {
          const char* name;
          m::Fault fault;
          m::Next by_default;
          m::Next by_explicit;
        };
        const runtime::DataflowCameraConfig by_default_config = camera("rtsp://127.0.0.1:1/cam");
        const runtime::DataflowCameraConfig interval_config =
            reconnecting_camera("rtsp://127.0.0.1:1/cam", 5, -1);
        for (const Row& row :
             {Row{"refused", m::Fault::Connect, m::Next::Retry, m::Next::Retry},
              Row{"no answer", m::Fault::Timeout, m::Next::Retry, m::Next::Retry},
              Row{"404", m::Fault::NotFound, m::Next::FailBuild, m::Next::Retry},
              Row{"401", m::Fault::Unauthorized, m::Next::FailBuild, m::Next::FailBuild},
              Row{"no H.264", m::Fault::NoMedia, m::Next::FailBuild, m::Next::FailBuild},
              Row{"transport", m::Fault::Transport, m::Next::FailBuild, m::Next::FailBuild},
              Row{"no keyframe", m::Fault::NoKeyframe, m::Next::FailBuild, m::Next::FailBuild},
              Row{"format", m::Fault::FormatNotCarried, m::Next::FailBuild, m::Next::FailBuild},
              Row{"no parameter sets", m::Fault::ParameterSetsUnread, m::Next::FailBuild,
                  m::Next::Retry}}) {
          const simaai::dataflow::Error error =
              m::make_fault_error(row.fault, simaai::dataflow::Phase::Prepare);
          const m::Next by_default = runtime::dataflow_camera_build_next(by_default_config, error);
          const m::Next by_explicit = runtime::dataflow_camera_build_next(interval_config, error);
          require(by_default == row.by_default && by_explicit == row.by_explicit,
                  std::string("build table: ") + row.name);
        }
        std::cout << "[OK] build table\n";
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
        several.pipeline_segments.back()
            .fused_realtime_ingress->branches.emplace_back()
            .source_node = 6;
        several.node_labels = {"graph",     "front-door", "decoder", "out",
                               "back-door", "decoder2",   "yard",    ""};
        several.public_nodes.resize(9);
        several.public_nodes[0].runtime_node = 1; // vertex 0: the front door's source
        several.public_nodes[3].runtime_node = 4; // vertex 3: the back door's
        several.public_nodes[5].runtime_node = 6; // vertex 5: a fused branch's source
        several.public_nodes[8].runtime_node = 7; // vertex 8: a source without a label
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
        t::ScriptServer server(played(kSdp, [](t::ScriptStream& stream) { stream.close(); }));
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
        m::RtspSession session = open_camera(camera(url, -1, -1, 0), in(std::chrono::seconds(10)),
                                             0, runtime::dataflow_camera_on_event(events, end));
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
        rt::Result<rt::Message> pulled =
            running.pull(rt::FetchRef{fetch}, in(std::chrono::seconds(30)));
        while (rt::failure(pulled) == nullptr) {
          pulled = running.pull(rt::FetchRef{fetch}, in(std::chrono::seconds(30)));
        }
        // What the Run's pull reads of the Fetch: the end, as a server's end would be.
        PullError fetched;
        require(runtime::dataflow_camera_pull_failure(*rt::failure(pulled), 1280, 720, kH264,
                                                      "Run::pull", fetched) == PullStatus::Closed,
                "lost camera: the Fetch ends (" + std::string(rt::failure(pulled)->message) + ")");
        // The event is in the queue when the pull finds the end: it came first.
        const std::optional<SourceEvent> event = events->pop();
        require(event && event->source == end->label &&
                    event->status == SourceStatus::Disconnected && !events->pop(),
                "lost camera: one Disconnected under the source's label, before the end");
        PullError lost;
        const PullStatus status =
            runtime::dataflow_camera_end(*end, 1280, 720, kH264, "Run::pull", false, lost);
        const std::string expected =
            "RTSP source " + end->label + ": " + m::fault_text(m::Fault::SessionLost);
        require(status == PullStatus::Closed && lost.code == error_codes::kRtspConnectionFailed &&
                    lost.source == end->label && lost.message == expected,
                "lost camera: Closed " + lost.code + " source '" + lost.source +
                    "': " + lost.message);
        // A graph Run's message carries the code in front, as GStreamer's graph path decorates its
        // sources' close (RunCore::graph_pipeline_completed); a linear Run's does not.
        PullError graph_lost;
        require(runtime::dataflow_camera_end(*end, 1280, 720, kH264, "Run::pull", true,
                                             graph_lost) == PullStatus::Closed &&
                    graph_lost.code == error_codes::kRtspConnectionFailed &&
                    graph_lost.source == end->label &&
                    graph_lost.message == "[io.rtsp_connection_failed] " + expected,
                "lost camera, graph Run: " + graph_lost.message);
        require(end->label == "rtsp://<redacted>@" + url.substr(url.find('@') + 1),
                "lost camera: the label is the redacted URL: " + end->label);
        for (const std::string& text : {event->source, lost.message, lost.source, end->label}) {
          require(text.find(kPassword) == std::string::npos &&
                      text.find(kUser) == std::string::npos,
                  "lost camera: a credential in: " + text);
        }
        (void)running.stop(in(std::chrono::seconds(5)));
        running_rule("lost camera", status, true);
        std::cout << "[OK] lost camera: " << lost.message << "\n";
      }
      {
        namespace m = simaai::dataflow::media;
        // Reconnect every 5 s, one attempt: the camera plays, then the server goes with its
        // listener; the attempt at once is refused, and after the interval the source ends.
        std::optional<t::ScriptServer> server;
        server.emplace(played(kSdp, [](t::ScriptStream& stream) { stream.hold(); }));
        const runtime::DataflowCameraConfig config =
            reconnecting_camera(server->url("/cam", userinfo()), 5, 1);
        require(config.reconnect_interval_ms == 5000U, "reconnect: on, every 5 s");
        StderrCapture capture;
        const auto t0 = std::chrono::steady_clock::now();
        const Ended ended = play_to_end(config, [&server] {
          std::this_thread::sleep_for(std::chrono::milliseconds(300));
          server.reset();
        });
        const auto took = std::chrono::steady_clock::now() - t0;
        const std::string lines = capture.take();
        require(ended.events == std::vector<SourceStatus>{SourceStatus::Reconnecting,
                                                          SourceStatus::Disconnected},
                "reconnect: Reconnecting, then Disconnected");
        require(ended.status == PullStatus::Closed &&
                    ended.answer.code == error_codes::kRtspConnectionFailed &&
                    ended.answer.source == "front-door" &&
                    ended.answer.message ==
                        std::string("RTSP source front-door: ") + m::fault_text(m::Fault::Connect),
                "reconnect: Closed " + ended.answer.code + " " + ended.answer.message);
        require(took >= std::chrono::seconds(4) && took < std::chrono::seconds(15),
                "reconnect: one interval of 5 s");
        require(
            count_of(lines, "[WARN] camera 'front-door' does not answer (") == 1U &&
                count_of(lines, "); retrying every 5 s\n") == 1U &&
                count_of(lines, "[WARN] camera 'front-door' is disconnected (" +
                                    std::string(m::fault_text(m::Fault::Connect)) + ")\n") == 1U &&
                count_of(lines, "[WARN] camera") == 2U && lines.find(kUser) == std::string::npos &&
                lines.find(kPassword) == std::string::npos &&
                lines.find("rtsp://") == std::string::npos,
            "reconnect: the warning lines:\n" + lines);
        running_rule("reconnect, exhausted", ended.status, true);
        std::cout << "[OK] reconnect: " << ended.answer.message << "\n";
      }
      {
        // The server's BYE, reconnect off: with an advertised end the stream's end; without one
        // a lost camera (GStreamer: "RTSP stream ended without an advertised end time").
        const auto bye = [](t::ScriptStream& stream) {
          // RTCP BYE on the interleaved RTCP channel: V2, SC 1, PT 203, length 1.
          const std::string b = {
              '$', 1, 0,    8,    static_cast<char>(0x81), static_cast<char>(203),
              0,   1, 0x51, 0x57, static_cast<char>(0xA1), 0x1E};
          if (stream.send(b)) {
            stream.hold();
          }
        };
        std::string ranged = kSdp;
        ranged.insert(ranged.find("m=video"), "a=range:npt=0-60\r\n");
        {
          t::ScriptServer server(played(ranged, bye));
          const Ended ended = play_to_end(camera(server.url("/cam", userinfo()), -1, -1, 0));
          require(ended.events.empty() && ended.status == PullStatus::Closed &&
                      ended.answer.code == error_codes::kSourceEnded && ended.answer.source.empty(),
                  "stream ends: advertised end: " + ended.answer.code + " " + ended.answer.message);
          running_rule("stream ends: advertised end", ended.status, true);
        }
        {
          t::ScriptServer server(played(kSdp, bye));
          StderrCapture capture;
          const Ended ended = play_to_end(camera(server.url("/cam", userinfo()), -1, -1, 0));
          const std::string lines = capture.take();
          require(ended.events == std::vector<SourceStatus>{SourceStatus::Disconnected} &&
                      ended.status == PullStatus::Closed &&
                      ended.answer.code == error_codes::kRtspConnectionFailed &&
                      ended.answer.source == "front-door" &&
                      ended.answer.message == "RTSP source front-door: RTSP stream ended "
                                              "without an advertised end time",
                  "stream ends: open-ended: " + ended.answer.code + " " + ended.answer.message);
          require(count_of(lines, "[WARN] camera") == 1U &&
                      count_of(lines, "[WARN] camera 'front-door' is disconnected (") == 1U,
                  "stream ends: one warning line:\n" + lines);
          running_rule("stream ends: open-ended", ended.status, true);
          std::cout << "[OK] stream ends: " << ended.answer.message << "\n";
        }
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
          return runtime::dataflow_camera_end(*end, 1280, 720, kH264, "Run::pull", false, out);
        };
        PullError bye;
        require(ended(m::Fault::None, 0, 0, bye) == PullStatus::Closed &&
                    bye.code == error_codes::kSourceEnded &&
                    bye.message.find("Run::pull: input source reached end of stream") !=
                        std::string::npos &&
                    bye.source.empty(),
                "camera ends: the server's end: " + bye.code + " " + bye.message);
        // Today's mid-stream size change (the "a size change" row of pull errors): Error,
        // pipeline.shape, "Run::pull: the stream is not carried by the Dataflow backend:
        // its frame size changed mid-stream from the 1280x720 frames this Run was built for."
        PullError size_change;
        rt::Error decoder_size = rt::make_error(rt::ErrorCode::Unsupported, rt::Phase::Process,
                                                "DecodeOp: the camera's frame size changed");
        decoder_size.origin = rt::Origin::Codecs;
        require(runtime::dataflow_camera_pull_failure(decoder_size, 1280, 720, kH264, "Run::pull",
                                                      size_change) == PullStatus::Error,
                "camera ends: today's size change");
        PullError resized;
        require(ended(m::Fault::Resized, 0, 0, resized) == PullStatus::Error &&
                    resized.code == error_codes::kPipelineShape &&
                    resized.code == size_change.code && resized.message == size_change.message &&
                    resized.message.find(
                        "Run::pull: the stream is not carried by the Dataflow backend: "
                        "its frame size changed mid-stream from the 1280x720 frames this Run was "
                        "built for.") != std::string::npos,
                "camera ends: back at another size: " + resized.code + " " + resized.message);
        // Of a graph that GStreamer does not run, the hint is to build it again.
        const auto again = pipeline_internal::DataflowRemedy::BuildAgain;
        PullError rebuilt;
        (void)runtime::dataflow_camera_pull_failure(decoder_size, 1280, 720, kH264, "Run::pull",
                                                    rebuilt, again);
        require(rebuilt.message.find("Hint: Build the Graph again") != std::string::npos &&
                    size_change.message.find("GStreamer") != std::string::npos,
                "camera ends: another size, and what to do: " + rebuilt.message);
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
        // A playing stream that stopped being carried ends only its source (Disconnected with the
        // fault): the code a pull gives that fault (an H.264 camera's invalid stream, a format not
        // carried misconfig.media_format), the label, the fault's text.
        for (const m::Fault why :
             {m::Fault::NoKeyframe, m::Fault::UnitTooLarge, m::Fault::FormatNotCarried}) {
          const std::string code = why == m::Fault::FormatNotCarried
                                       ? error_codes::kMediaFormat
                                       : error_codes::kInvalidH264Stream;
          PullError invalid;
          require(ended(why, 0, 0, invalid) == PullStatus::Error && invalid.code == code &&
                      invalid.source == "front-door" &&
                      invalid.message.find(std::string("Run::pull: RTSP source front-door: ") +
                                           m::fault_text(why)) != std::string::npos,
                  "camera ends: not carried: " + invalid.code + " " + invalid.message);
        }
        running_rule("camera ends: resized", PullStatus::Error, true);
        running_rule("camera ends: not carried", PullStatus::Error, true);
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
      {
        // The parameter sets of a chain's units: RtspSource::Options::
        // parameter_set_interval as each chain gives it. The decoded chain keeps -1 (the
        // decoder's contract); an encoded chain takes h264parse's config-interval as GStreamer's
        // chain runs it: H264Depacketize's -1 is the property unset (h264parse's default, 0).
        struct Row {
          const char* what;
          int depacketize;
          std::optional<int> parse; // an H264ParseAu behind H264Depacketize
          bool decoder;
          int expected;
        };
        const Row rows[] = {
            {"decoded, H264Depacketize(96, -1): -1", -1, std::nullopt, true, -1},
            {"decoded, H264Depacketize(96, 2): -1", 2, std::nullopt, true, -1},
            {"encoded, H264Depacketize(96, -1) (RtspEncodedInput's default): 0", -1, std::nullopt,
             false, 0},
            {"encoded, H264Depacketize(96, 0): 0", 0, std::nullopt, false, 0},
            {"encoded, H264Depacketize(96, 2): 2", 2, std::nullopt, false, 2},
            {"encoded, then H264ParseAu(-1): -1", -1, -1, false, -1},
            {"encoded, then H264ParseAu(1): 1", -1, 1, false, 1},
            {"encoded, H264Depacketize(96, 0) then H264ParseAu(3): 3", 0, 3, false, 3},
            {"encoded, H264Depacketize(96, 2) then H264ParseAu(2): 2", 2, 2, false, 2},
        };
        for (const Row& row : rows) {
          std::vector<std::shared_ptr<Node>> chain{nodes::RTSPInput("rtsp://127.0.0.1:9/cam"),
                                                   nodes::H264Depacketize(96, row.depacketize)};
          std::vector<std::size_t> vertices{0, 1};
          if (row.parse) {
            chain.push_back(nodes::H264ParseAu(*row.parse));
            vertices.push_back(2);
          }
          if (row.decoder) {
            chain.push_back(nodes::SimaDecode());
            vertices.push_back(vertices.size());
          }
          pipeline_internal::DataflowNotCarried why;
          const std::optional<runtime::DataflowCameraConfig> config =
              runtime::plan_dataflow_camera(chain, vertices, "", "", &why);
          require(config.has_value() && config->encoded == !row.decoder &&
                      config->codec == runtime::DataflowCameraConfig::Codec::H264 &&
                      config->parameter_set_interval == row.expected,
                  std::string("parameter sets: ") + row.what + ": " +
                      (config ? std::to_string(config->parameter_set_interval)
                              : why.subject + ": " + why.fact));
          if (!row.decoder) {
            const std::string parser = row.parse ? "n2_h264parse" : "n1_h264parse";
            require(config->stream_name == parser,
                    std::string("parameter sets: ") + row.what + ": stream " + config->stream_name);
          }
        }
        // Two timers on one stream, and a framing the encoded Output does not give: not carried.
        const auto refused = [](std::shared_ptr<Node> parse, const std::string& subject) {
          const std::vector<std::shared_ptr<Node>> chain{nodes::RTSPInput("rtsp://127.0.0.1:9/cam"),
                                                         nodes::H264Depacketize(96, 1),
                                                         std::move(parse)};
          const std::vector<std::size_t> vertices{0, 1, 2};
          pipeline_internal::DataflowNotCarried why;
          require(!runtime::plan_dataflow_camera(chain, vertices, "", "", &why) &&
                      why.subject == subject,
                  "parameter sets: refused " + subject + ": " + why.subject);
        };
        refused(nodes::H264ParseAu(2), "node H264Parse");
        H264ParseOptions avc;
        avc.config_interval = 1;
        avc.enforce_caps = true;
        avc.stream_format = H264ParseOptions::StreamFormat::AVC;
        refused(std::make_shared<H264Parse>(avc),
                "option H264ParseOptions::stream_format = AVC of node H264Parse");
        std::cout << "[OK] parameter sets\n";
      }
      {
        // The caps text of an encoded pull: GStreamer's, byte for byte, for
        // libx264 streams (u1g/caps-*.h264) behind rtspsrc ! rtph264depay ! h264parse as Core's
        // H264Depacketize builds it; the facts are the runtime's media_rtp_test rows of the same
        // SPSs. Expectations: gst-launch-1.0 -v of that chain (1.24.2 on the host), the last field
        // lcevc=(boolean)false as 1.26.2's h264parse adds it (the board's version).
        namespace m = simaai::dataflow::media;
        struct Caps {
          const char* what;
          std::uint32_t width, height, coded_width, coded_height;
          std::uint8_t level, chroma;
          m::ParameterSetFacts f;
          const char* gst;
        };
        const auto facts = [](std::uint8_t profile, std::uint8_t flags, bool frames,
                              std::uint16_t sar_w, std::uint16_t sar_h, bool colour,
                              std::uint8_t prim, std::uint8_t trc, std::uint8_t mat, bool full,
                              std::uint32_t tick, std::uint32_t scale) {
          m::ParameterSetFacts f;
          f.profile_idc = profile;
          f.constraint_flags = flags;
          f.bit_depth_luma = 8;
          f.bit_depth_chroma = 8;
          f.frames_only = frames;
          f.sar_width = sar_w;
          f.sar_height = sar_h;
          f.colour_described = colour;
          f.colour_primaries = prim;
          f.transfer_characteristics = trc;
          f.matrix_coefficients = mat;
          f.full_range = full;
          f.num_units_in_tick = tick;
          f.time_scale = scale;
          return f;
        };
        const Caps rows[] = {
            {"constrained-baseline 1b", 176, 144, 176, 144, 11, 1,
             facts(66, 0xD0, true, 12, 11, true, 6, 6, 6, false, 1, 30),
             "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au, "
             "pixel-aspect-ratio=(fraction)12/11, width=(int)176, height=(int)144, "
             "framerate=(fraction)15/1, coded-picture-structure=(string)frame, "
             "chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, "
             "colorimetry=(string)bt601, parsed=(boolean)true, "
             "profile=(string)constrained-baseline, "
             "level=(string)1b, lcevc=(boolean)false"},
            {"main 2.1", 320, 240, 320, 240, 21, 1,
             facts(77, 0x40, true, 5, 3, true, 1, 1, 1, true, 1001, 60000),
             "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au, "
             "pixel-aspect-ratio=(fraction)5/3, width=(int)320, height=(int)240, "
             "framerate=(fraction)30000/1001, coded-picture-structure=(string)frame, "
             "chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, "
             "colorimetry=(string)1:3:5:1, parsed=(boolean)true, profile=(string)main, "
             "level=(string)2.1, lcevc=(boolean)false"},
            {"high 3", 640, 360, 640, 368, 30, 1,
             facts(100, 0x00, true, 1, 1, false, 2, 2, 2, false, 1, 50),
             "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au, "
             "pixel-aspect-ratio=(fraction)1/1, width=(int)640, height=(int)360, "
             "framerate=(fraction)25/1, coded-picture-structure=(string)frame, "
             "chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, "
             "parsed=(boolean)true, profile=(string)high, level=(string)3, lcevc=(boolean)false"},
            {"high 3 field-coded", 640, 360, 640, 384, 30, 1,
             facts(100, 0x00, false, 4, 3, false, 2, 2, 2, false, 1, 50),
             "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au, "
             "pixel-aspect-ratio=(fraction)4/3, width=(int)640, height=(int)360, "
             "framerate=(fraction)25/1, coded-picture-structure=(string)field, "
             "chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, "
             "parsed=(boolean)true, profile=(string)high, level=(string)3, lcevc=(boolean)false"},
            // Baseline without constraint_set1; no VUI: no aspect ratio, no rate (0/1).
            {"baseline, no VUI", 176, 144, 176, 144, 11, 1,
             facts(66, 0x80, true, 0, 0, false, 2, 2, 2, false, 0, 0),
             "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au, "
             "width=(int)176, height=(int)144, framerate=(fraction)0/1, "
             "coded-picture-structure=(string)frame, chroma-format=(string)4:2:0, "
             "bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, parsed=(boolean)true, "
             "profile=(string)baseline, level=(string)1.1, lcevc=(boolean)false"},
            // A rate above twice the level's limit (A.3.4): no rate.
            {"rate above the level", 1920, 1080, 1920, 1088, 30, 1,
             facts(100, 0x00, true, 0, 0, false, 2, 2, 2, false, 1, 120),
             "video/x-h264, stream-format=(string)byte-stream, alignment=(string)au, "
             "width=(int)1920, height=(int)1080, framerate=(fraction)0/1, "
             "coded-picture-structure=(string)frame, chroma-format=(string)4:2:0, "
             "bit-depth-luma=(uint)8, bit-depth-chroma=(uint)8, parsed=(boolean)true, "
             "profile=(string)high, level=(string)3, lcevc=(boolean)false"},
        };
        for (const Caps& row : rows) {
          m::StreamDescription d;
          d.width = row.width;
          d.height = row.height;
          d.coded_width = row.coded_width;
          d.coded_height = row.coded_height;
          d.level_idc = row.level;
          d.chroma_format = row.chroma;
          d.parameter_sets = row.f;
          const std::string caps = runtime::dataflow_encoded_caps(d, EncodedSpec::Codec::H264, -1);
          require(caps == row.gst, std::string("caps: ") + row.what + ": " + caps);
        }
        {
          // A rate of 30000/1001 (main 2.1 on the board): h264parse states the fraction and its
          // duration; the chain's H264CapsFixup turns the rate into the SDP's a=framerate,
          // rounded (30/1), else into its fallback fps; without a fixup the fraction stays.
          // Without a=framerate the description's rate is the stream's own, and the fraction
          // stays (the board's rows nr and nrc).
          m::StreamDescription d;
          d.width = d.coded_width = 320;
          d.height = d.coded_height = 240;
          d.level_idc = 21;
          d.parameter_sets.profile_idc = 77;
          d.parameter_sets.num_units_in_tick = 1001;
          d.parameter_sets.time_scale = 60000;
          d.framerate_milli = 29970;
          d.sdp_framerate_milli = 29970;
          const auto has = [&](int fixup, const char* rate) {
            return runtime::dataflow_encoded_caps(d, EncodedSpec::Codec::H264, fixup)
                       .find(std::string("framerate=(fraction)") + rate + ",") != std::string::npos;
          };
          require(has(-1, "30000/1001") && has(0, "30/1"), "caps: a 30000/1001 rate and the fixup");
          d.sdp_framerate_milli = 0;
          require(has(-1, "30000/1001") && has(0, "30000/1001"),
                  "caps: no a=framerate, the stream's own 30000/1001 stays");
          require(has(25, "25/1"), "caps: no a=framerate, the fixup's fallback fps");
          d.framerate_milli = 0;
          require(has(0, "30000/1001") && has(25, "25/1"), "caps: the fixup's fallback fps");
          require(runtime::dataflow_encoded_unit_duration(d, EncodedSpec::Codec::H264, -1) ==
                      33366666,
                  "caps: h264parse's duration of a 30000/1001 unit");
        }
        std::cout << "[OK] caps\n";
      }
      {
        // Step A: an encoded chain of Motion JPEG (both shapes rtsp_reconnect_test builds) and of
        // H.265 plans as GStreamer's chain runs it: the units' parameter sets, their stream's
        // name, the caps facts.
        const auto plan = [](std::vector<std::shared_ptr<Node>> chain) {
          std::vector<std::size_t> vertices;
          for (std::size_t k = 0; k < chain.size(); ++k) {
            vertices.push_back(k);
          }
          pipeline_internal::DataflowNotCarried why;
          std::optional<runtime::DataflowCameraConfig> out =
              runtime::plan_dataflow_camera(chain, vertices, "", "", &why);
          require(out.has_value(), "codecs: the chain plans: " + why.subject + ": " + why.fact);
          return *out;
        };
        const std::string url = "rtsp://127.0.0.1:9/cam";
        const runtime::DataflowCameraConfig raw =
            plan({nodes::RTSPInput(url), nodes::RTPJpegDepacketize(26)});
        require(raw.encoded && raw.codec == Codec::Jpeg && raw.parameter_set_interval == 0 &&
                    !raw.jpeg_parsed && raw.caps_fixup_fps == -1 &&
                    raw.stream_name == "n1_rtpjpegdepay",
                "codecs: RTPJpegDepacketize to an Output: " + raw.stream_name);
        EncodedCapsFixupOptions fixup{"image/jpeg", 20};
        const runtime::DataflowCameraConfig parsed =
            plan({nodes::RTSPInput(url), nodes::Queue(), nodes::RTPJpegDepacketize(26),
                  nodes::JpegParse(), nodes::Queue(), nodes::EncodedCapsFixup(fixup)});
        require(parsed.encoded && parsed.codec == Codec::Jpeg && parsed.jpeg_parsed &&
                    parsed.caps_fixup_fps == 20 && parsed.stream_name == "n3_jpegparse",
                "codecs: RtspEncodedInput MJPEG's chain: " + parsed.stream_name);
        const runtime::DataflowCameraConfig h265 =
            plan({nodes::RTSPInput(url), nodes::H265Depacketize(96, 25)});
        require(h265.encoded && h265.codec == Codec::H265 && h265.parameter_set_interval == -1 &&
                    h265.caps_fixup_fps == 25 && h265.stream_name == "n1_h265parse",
                "codecs: H265Depacketize to an Output: " + h265.stream_name);

        // The caps text and durations (the board's GStreamer rows).
        namespace m = simaai::dataflow::media;
        m::StreamDescription j;
        j.width = j.coded_width = 160;
        j.height = j.coded_height = 120;
        j.chroma_format = 1;
        j.framerate_milli = 20000;
        const auto caps = [](const m::StreamDescription& d, EncodedSpec::Codec c, int fixup,
                             bool jpeg_parsed) {
          return runtime::dataflow_encoded_caps(d, c, fixup, jpeg_parsed);
        };
        const auto JPEG = EncodedSpec::Codec::JPEG;
        require(caps(j, JPEG, 20, true) ==
                    "image/jpeg, parsed=(boolean)true, width=(int)160, height=(int)120, "
                    "sof-marker=(int)0, colorspace=(string)sYUV, sampling=(string)YCbCr-4:2:0, "
                    "interlace-mode=(string)progressive, framerate=(fraction)20/1, "
                    "pixel-aspect-ratio=(fraction)1/1",
                "codecs: jpegparse's caps: " + caps(j, JPEG, 20, true));
        require(caps(j, JPEG, -1, false) == "image/jpeg, parsed=(boolean)true, "
                                            "framerate=(fraction)20/1, width=(int)160, "
                                            "height=(int)120",
                "codecs: rtpjpegdepay's caps: " + caps(j, JPEG, -1, false));
        require(runtime::dataflow_encoded_unit_duration(j, JPEG, 7) == -1,
                "codecs: a JPEG's duration (none, with an SDP rate too)");
        // So a network camera's decoded Motion JPEG frames have none; a USB camera's and a file's
        // have, and every H.264 frame.
        using Bus = runtime::DataflowCameraConfig::Bus;
        const auto states = runtime::dataflow_picture_states_duration;
        require(!states(Codec::Jpeg, Bus::Rtsp) && !states(Codec::Jpeg, Bus::Http) &&
                    states(Codec::Jpeg, Bus::Usb) && states(Codec::Jpeg, Bus::File) &&
                    states(Codec::H264, Bus::Rtsp) && states(Codec::H265, Bus::Rtsp),
                "codecs: whose decoded frames have a duration");
        // A USB camera's JPEG pictures: GStreamer's UsbCameraInput caps of a webcam's 1280x720
        // MJPEG mode (v4l2src's fields behind its capsfilter), and with no colorimetry stated.
        const std::string usb = runtime::dataflow_usb_jpeg_caps(1280, 720, 30, 1, "2:4:7:1");
        require(usb == "image/jpeg, width=(int)1280, height=(int)720, framerate=(fraction)30/1, "
                       "parsed=(boolean)true, pixel-aspect-ratio=(fraction)1/1, "
                       "interlace-mode=(string)progressive, colorimetry=(string)2:4:7:1",
                "codecs: a USB camera's JPEGs: " + usb);
        const std::string plain = runtime::dataflow_usb_jpeg_caps(640, 480, 30000, 1001, "");
        require(plain == "image/jpeg, width=(int)640, height=(int)480, "
                         "framerate=(fraction)30000/1001, parsed=(boolean)true, "
                         "pixel-aspect-ratio=(fraction)1/1, interlace-mode=(string)progressive",
                "codecs: a USB camera's JPEGs, no colorimetry: " + plain);
        // A USB camera's YUYV frames: GStreamer's UsbCameraInput caps of a webcam's 640x480 YUYV
        // mode (its capsfilter's fields, then v4l2src's square pixels).
        const std::string yuyv = runtime::dataflow_usb_yuyv_caps(640, 480, 30, 1, "2:4:7:1");
        require(yuyv == "video/x-raw, format=(string)YUY2, interlace-mode=(string)progressive, "
                        "width=(int)640, height=(int)480, framerate=(fraction)30/1, "
                        "colorimetry=(string)2:4:7:1, chroma-site=(string)jpeg, "
                        "pixel-aspect-ratio=(fraction)1/1",
                "codecs: a USB camera's YUYV frames: " + yuyv);
        // The name of a camera's pulled frames (Sample::stream_label, segment_name, stream_id,
        // Stamp::stream_name), as GStreamer's CameraInput (MIPI) and UsbCameraInput (YUYV) stamp
        // them at their source: alone, the buffer name ("camera" unless the program names it) and
        // no stream name; in a merge (into an Output, or beside a Model), the buffer name and the
        // merge's stream id. A USB camera's JPEGs (to a SimaDecode or an Output) carry no stream
        // name alone (GStreamer's carry no stream id) and no label; a SimaDecode's frames and an IP
        // camera keep their stream's name.
        const auto name_is = [](const runtime::DataflowCameraConfig& camera, bool merged,
                                const std::string& label, bool unnamed, const std::string& row,
                                bool units_unnamed = false) {
          const runtime::DataflowCameraFramesName got =
              runtime::dataflow_camera_frames_name(camera, merged);
          require(got.label == label && got.unnamed == unnamed &&
                      got.units_unnamed == units_unnamed,
                  "codecs: the name of " + row + (merged ? " in a merge" : " alone") + ": label '" +
                      got.label + "', unnamed " + (got.unnamed ? "yes" : "no") + ", units " +
                      (got.units_unnamed ? "unnamed" : "named"));
        };
        CameraInputOptions webcam;
        webcam.transport = CameraTransport::USB;
        webcam.camera_name = "usb-x";
        webcam.width = 640;
        webcam.height = 480;
        for (const char* format : {"YUYV", "NV16", "NV12"}) {
          const std::string row = std::string("a USB camera's ") + format + " frames";
          webcam.format = format;
          webcam.buffer_name = "webcam";
          const runtime::DataflowCameraConfig named = plan({nodes::CameraInput(webcam)});
          webcam.buffer_name.clear();
          const runtime::DataflowCameraConfig unnamed = plan({nodes::CameraInput(webcam)});
          name_is(named, false, "webcam", true, row);
          name_is(unnamed, false, "camera", true, row + " (no buffer_name)");
          name_is(named, true, "webcam", false, row);
        }
        CameraInputOptions mipi;
        mipi.buffer_name = "mipi_imx";
        const runtime::DataflowCameraConfig mipi_named = plan({nodes::CameraInput(mipi)});
        mipi.buffer_name.clear();
        const runtime::DataflowCameraConfig mipi_unnamed = plan({nodes::CameraInput(mipi)});
        name_is(mipi_named, false, "mipi_imx", true, "a MIPI camera's frames");
        name_is(mipi_unnamed, false, "camera", true, "a MIPI camera's frames (no buffer_name)");
        name_is(mipi_named, true, "mipi_imx", false, "a MIPI camera's frames");
        webcam.format = "MJPEG";
        webcam.buffer_name = "webcam";
        // Alone to its Outputs the JPEGs end encoded: the camera's own Run (one chain), which
        // takes the name of its JPEGs alone, as a SimaDecode's tap takes it.
        const runtime::DataflowCameraConfig jpegs = plan({nodes::CameraInput(webcam)});
        require(jpegs.encoded && jpegs.local_units &&
                    jpegs.bus == runtime::DataflowCameraConfig::Bus::Usb,
                "codecs: a USB camera's JPEGs to an Output end encoded");
        for (const bool merged : {false, true}) {
          name_is(jpegs, merged, "", false, "a USB camera's JPEGs", !merged);
          name_is(raw, merged, "", false, "an IP camera's JPEGs");
          name_is(parsed, merged, "", false, "an IP camera's parsed JPEGs");
        }
        j.chroma_format = 2;
        j.framerate_milli = 0;
        require(caps(j, JPEG, 15, true) ==
                    "image/jpeg, parsed=(boolean)true, width=(int)160, height=(int)120, "
                    "sof-marker=(int)0, colorspace=(string)sYUV, sampling=(string)YCbCr-4:2:2, "
                    "interlace-mode=(string)progressive, framerate=(fraction)15/1, "
                    "pixel-aspect-ratio=(fraction)1/1",
                "codecs: jpegparse's caps, 4:2:2, the fixup's rate: " + caps(j, JPEG, 15, true));
        require(caps(j, JPEG, -1, false) == "image/jpeg, parsed=(boolean)true, "
                                            "framerate=(fraction)0/1, width=(int)160, "
                                            "height=(int)120",
                "codecs: rtpjpegdepay's caps, no rate: " + caps(j, JPEG, -1, false));
        m::StreamDescription h;
        h.width = h.coded_width = 1280;
        h.height = h.coded_height = 720;
        h.level_idc = 93;
        h.parameter_sets.profile_idc = 1;
        h.parameter_sets.bit_depth_luma = h.parameter_sets.bit_depth_chroma = 8;
        h.parameter_sets.num_units_in_tick = 1;
        h.parameter_sets.time_scale = 25;
        require(caps(h, EncodedSpec::Codec::H265, 0, false) ==
                    "video/x-h265, stream-format=(string)byte-stream, alignment=(string)au, "
                    "width=(int)1280, height=(int)720, framerate=(fraction)25/1, "
                    "chroma-format=(string)4:2:0, bit-depth-luma=(uint)8, "
                    "bit-depth-chroma=(uint)8, parsed=(boolean)true, profile=(string)main, "
                    "tier=(string)main, level=(string)3.1",
                "codecs: h265parse's caps: " + caps(h, EncodedSpec::Codec::H265, 0, false));
        require(runtime::dataflow_encoded_unit_duration(h, EncodedSpec::Codec::H265, 7) == 40000000,
                "codecs: h265parse's duration");
        std::cout << "[OK] codecs: plans, caps, durations\n";
      }
      {
        // A scripted Motion JPEG camera through Graph::build (rtsp_reconnect_test's standalone
        // shape, reconnect off): two pictures, one JPEG each (SOI ... EOI), then the stream's
        // end (an RTCP BYE of a stream with a range): Closed with io.source_ended.
        const std::string scan(64, '\x11');
        std::string ranged = kJpegSdp;
        ranged.insert(ranged.find("m=video"), "a=range:npt=0-60\r\n");
        t::ScriptServer server(played(ranged, [&scan](t::ScriptStream& stream) {
          const std::string bye = {
              '$', 1, 0,    8,    static_cast<char>(0x81), static_cast<char>(203),
              0,   1, 0x51, 0x57, static_cast<char>(0xA1), 0x1E};
          if (stream.send(rtp_jpeg(1, 0, scan) + rtp_jpeg(2, 4500, scan) + bye)) {
            stream.hold();
          }
        }));
        Graph g;
        g.add(nodes::RTSPInput("rtsp://127.0.0.1:" + std::to_string(server.port()) + "/cam", 200,
                               true, true, "", 0, 0));
        g.add(nodes::RTPJpegDepacketize(26));
        g.add(nodes::Output("recording", OutputOptions::EveryFrame()));
        Run run = g.build();
        for (int k = 0; k < 2; ++k) {
          Sample sample;
          PullError err;
          const PullStatus status = run.pull("recording", 5000, sample, &err);
          require(status == PullStatus::Ok, "codecs: scripted JPEG picture " + std::to_string(k) +
                                                ": " + std::to_string(static_cast<int>(status)) +
                                                " " + err.code + " " + err.message);
          require(sample.media_type == "image/jpeg" &&
                      sample.payload_type == PayloadType::Encoded && sample.tensors.size() == 1U &&
                      sample.tensors[0].semantic.encoded &&
                      sample.tensors[0].semantic.encoded->codec == EncodedSpec::Codec::JPEG &&
                      sample.caps_string == "image/jpeg, parsed=(boolean)true, "
                                            "framerate=(fraction)20/1, width=(int)160, "
                                            "height=(int)120",
                  "codecs: scripted JPEG picture's Sample: " + sample.media_type + " | " +
                      sample.caps_string);
          const std::vector<std::uint8_t> bytes = sample.tensors[0].copy_dense_bytes_tight();
          require(bytes.size() > scan.size() + 4U && bytes[0] == 0xFFU && bytes[1] == 0xD8U &&
                      bytes[bytes.size() - 2U] == 0xFFU && bytes.back() == 0xD9U,
                  "codecs: scripted JPEG picture is one JFIF (SOI ... EOI): " +
                      std::to_string(bytes.size()) + " bytes");
        }
        Sample sample;
        PullError err;
        const PullStatus end = run.pull("recording", 5000, sample, &err);
        require(end == PullStatus::Closed && err.code == error_codes::kSourceEnded,
                "codecs: the scripted JPEG camera's end: " + std::to_string(static_cast<int>(end)) +
                    " " + err.code + " " + err.message);
        run.close();
        std::cout << "[OK] codecs: a scripted Motion JPEG camera\n";
      }
      {
        // A camera that does not answer at the build is pending when the build retries its fault,
        // with reconnect off too (then lost at once, as GStreamer's build returns with
        // it lost); a definite refusal fails the build. The default (interval 0) is reconnect off.
        namespace m = simaai::dataflow::media;
        const auto fault = [](m::Fault f) {
          return m::make_fault_error(f, simaai::dataflow::Phase::Prepare);
        };
        const runtime::DataflowCameraConfig config = camera("rtsp://127.0.0.1:1/cam");
        require(config.reconnect_interval_ms == 0U &&
                    goes_pending(config, fault(m::Fault::Connect)) &&
                    goes_pending(config, fault(m::Fault::Timeout)) &&
                    !goes_pending(config, fault(m::Fault::NotFound)) &&
                    !goes_pending(config, fault(m::Fault::Unauthorized)) &&
                    !goes_pending(config, fault(m::Fault::NoMedia)) &&
                    !goes_pending(config, fault(m::Fault::ParameterSetsUnread)),
                "goes pending: the default (reconnect off)");
        const runtime::DataflowCameraConfig with_interval =
            reconnecting_camera("rtsp://127.0.0.1:1/cam", 5, -1);
        require(goes_pending(with_interval, fault(m::Fault::NotFound)) &&
                    goes_pending(with_interval, fault(m::Fault::ParameterSetsUnread)) &&
                    !goes_pending(with_interval, fault(m::Fault::Unauthorized)),
                "goes pending: an interval");
        const runtime::DataflowCameraConfig off = camera("rtsp://127.0.0.1:1/cam", -1, -1, 0);
        require(off.reconnect_interval_ms == 0U && goes_pending(off, fault(m::Fault::Connect)) &&
                    !goes_pending(off, fault(m::Fault::NotFound)) &&
                    !goes_pending(off, fault(m::Fault::Unauthorized)) &&
                    !goes_pending(off, fault(m::Fault::ParameterSetsUnread)),
                "goes pending: attempts 0, as the default; no parameter sets fail it");
        // Reconnect off is interval 0 or attempts 0: an interval with
        // attempts 0 is off too.
        const runtime::DataflowCameraConfig none_left =
            reconnecting_camera("rtsp://127.0.0.1:1/cam", 1, 0);
        require(none_left.reconnect_interval_ms == 1000U &&
                    goes_pending(none_left, fault(m::Fault::Connect)) &&
                    !goes_pending(none_left, fault(m::Fault::ParameterSetsUnread)),
                "goes pending: interval 1 s, attempts 0 is reconnect off");
        const auto now = std::chrono::steady_clock::now();
        const runtime::DataflowCameraAttemptBounds by_default =
            runtime::dataflow_camera_attempt_bounds(camera("rtsp://127.0.0.1:1/cam"), now);
        const runtime::DataflowCameraAttemptBounds bounds_off =
            runtime::dataflow_camera_attempt_bounds(off, now);
        const runtime::DataflowCameraAttemptBounds bounds_none_left =
            runtime::dataflow_camera_attempt_bounds(none_left, now);
        const runtime::DataflowCameraAttemptBounds bounds_interval =
            runtime::dataflow_camera_attempt_bounds(
                reconnecting_camera("rtsp://127.0.0.1:1/cam", 1, -1), now);
        // Reconnect on or off (the default too): the answer within 2 s, the
        // parameter sets within the 20 s budget, whatever the interval.
        require(by_default.deadline == now + std::chrono::seconds(20) &&
                    by_default.answer_by == now + std::chrono::seconds(2) &&
                    bounds_interval.deadline == now + std::chrono::seconds(20) &&
                    bounds_interval.answer_by == now + std::chrono::seconds(2) &&
                    bounds_off.deadline == now + std::chrono::seconds(20) &&
                    bounds_off.answer_by == now + std::chrono::seconds(2) &&
                    bounds_none_left.deadline == now + std::chrono::seconds(20) &&
                    bounds_none_left.answer_by == now + std::chrono::seconds(2),
                "goes pending: the attempt's bounds");
        std::cout << "[OK] goes pending\n";
      }
      {
        // Offline at the build, the server up later: pulls wait (pull(0) at once), the camera is
        // tried every interval, two waiters wake when its component is published; Reconnecting
        // once, then Recovered at the publish; close() at once after.
        namespace m = simaai::dataflow::media;
        LateCamera late(LateCamera::Mode::Refuse);
        const runtime::DataflowCameraConfig config =
            reconnecting_camera(late.url("/cam", userinfo()), 1, -1);
        StderrCapture capture;
        const auto t0 = std::chrono::steady_clock::now();
        Pending pending(
            config, m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare), t0);
        using State = runtime::DataflowPendingCamera::State;
        require(pending.camera->wait(simaai::dataflow::Deadline{}) == State::Pending &&
                    seconds_since(t0) < 0.1,
                "server late: pull(0) answers at once");
        require(pending.camera->wait(after_ms(300)) == State::Pending && seconds_since(t0) >= 0.25,
                "server late: a pull waits up to its deadline");
        require(pending.drained() == std::vector<SourceStatus>{SourceStatus::Reconnecting},
                "server late: Reconnecting once");
        std::this_thread::sleep_for(std::chrono::milliseconds(1500)); // an attempt or two refused
        t::ScriptServer server(handshake(kSdp));
        std::atomic<int> running{0};
        std::vector<std::thread> waiters;
        for (int i = 0; i < 2; ++i) {
          waiters.emplace_back([&] {
            if (pending.camera->wait(after_ms(8000)) == State::Running) {
              ++running;
            }
          });
        }
        const auto up = std::chrono::steady_clock::now();
        late.forward_to(server.port());
        for (std::thread& w : waiters) {
          w.join();
        }
        const double came = seconds_since(up);
        require(running.load() == 2 && came < 3.0 && pending.camera->published() != nullptr &&
                    pending.planned_width.load() == 1280U && late.accepted() >= 2U,
                "server late: both waiters see Running after " + std::to_string(came) + " s, " +
                    std::to_string(late.accepted()) + " connections");
        require(pending.drained() == std::vector<SourceStatus>{SourceStatus::Recovered},
                "server late: Recovered at the publish");
        const auto c0 = std::chrono::steady_clock::now();
        pending.camera->close();
        require(seconds_since(c0) < 0.2 && pending.camera->run() != nullptr &&
                    pending.camera->wait(simaai::dataflow::Deadline{}) == State::Running,
                "server late: close() at once, the component kept for its owner");
        const std::string lines = capture.take();
        require(count_of(lines, "[WARN] camera 'front-door' does not answer (") == 1U &&
                    count_of(lines, "[WARN] camera 'front-door' is back after ") == 1U &&
                    lines.find(kUser) == std::string::npos &&
                    lines.find(kPassword) == std::string::npos &&
                    lines.find("rtsp://") == std::string::npos,
                "server late: the warning lines:\n" + lines);
        std::cout << "[OK] server late: running " << came << " s after the server came\n";
      }
      {
        // A camera that plays before its parameter sets come in band, later than the interval
        // (1 s): an attempt that connected waits for them up to the no-media budget (20 s), not
        // the interval, so the one connection brings the camera up.
        namespace m = simaai::dataflow::media;
        using State = runtime::DataflowPendingCamera::State;
        t::ScriptServer server(played(kSdpNoSets, [](t::ScriptStream& stream) {
          if (stream.sleep(std::chrono::milliseconds(1500)) && stream.send(in_band_sets())) {
            stream.hold();
          }
        }));
        const auto t0 = std::chrono::steady_clock::now();
        Pending pending(reconnecting_camera(
                            "rtsp://127.0.0.1:" + std::to_string(server.port()) + "/cam", 1, -1),
                        m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                        t0);
        const State state = pending.camera->wait(after_ms(10000));
        require(state == State::Running && pending.planned_width.load() == 1280U &&
                    server.connections() == 1U && seconds_since(t0) >= 2.4 &&
                    seconds_since(t0) < 6.0,
                "parameter sets late: Running after " + std::to_string(seconds_since(t0)) + " s, " +
                    std::to_string(server.connections()) + " connections, state " +
                    std::to_string(static_cast<int>(state)));
        pending.camera->close();
        std::cout << "[OK] parameter sets late: running " << seconds_since(t0) << " s\n";
      }
      {
        // The build's first attempt with its bounds (dataflow_camera_attempt_bounds) at a camera
        // that plays before its parameter sets come in band, 3 s after PLAY (later than the
        // interval, 1 s): reconnect on, the attempt waits for them and the camera answers at the
        // build.
        namespace m = simaai::dataflow::media;
        const std::string slice("\x41\x9a\x02\x04", 4);
        {
          t::ScriptServer server(played(kSdpNoSets, [](t::ScriptStream& stream) {
            if (stream.sleep(std::chrono::milliseconds(3000)) && stream.send(in_band_sets())) {
              stream.hold();
            }
          }));
          const runtime::DataflowCameraConfig on = reconnecting_camera(
              "rtsp://127.0.0.1:" + std::to_string(server.port()) + "/cam", 1, -1);
          const auto t0 = std::chrono::steady_clock::now();
          const runtime::DataflowCameraAttemptBounds bounds =
              runtime::dataflow_camera_attempt_bounds(on, t0);
          simaai::dataflow::Result<m::RtspSession> opened =
              runtime::try_open_dataflow_camera(on, bounds.deadline, 0, {}, -1, bounds.answer_by);
          const double took = seconds_since(t0);
          require(simaai::dataflow::failure(opened) == nullptr &&
                      std::get<m::RtspSession>(opened).description().width == 1280U &&
                      took >= 2.9 && took < 8.0,
                  "build, parameter sets late: the camera answers at the build after " +
                      std::to_string(took) + " s");
        }
        // No parameter sets by the attempt's deadline (here 1.5 s, standing for the 20 s budget
        // the bounds row checks): reconnect on, the camera is pending; reconnect off (interval 0,
        // or attempts 0), the build's codec error.
        for (const int variant : {0, 1, 2}) {
          t::ScriptServer server(played(kSdpNoSets, [slice](t::ScriptStream& stream) {
            if (stream.send(rtp_nal(slice, 1, 0, true))) {
              stream.hold();
            }
          }));
          const std::string url = "rtsp://127.0.0.1:" + std::to_string(server.port()) + "/cam";
          const runtime::DataflowCameraConfig config =
              variant == 0   ? reconnecting_camera(url, 1, -1)
              : variant == 1 ? camera(url, -1, -1, 0)
                             : reconnecting_camera(url, 1, 0);
          const char* const name[] = {"reconnect on", "reconnect off", "interval 1 s, attempts 0"};
          simaai::dataflow::Result<m::RtspSession> opened = runtime::try_open_dataflow_camera(
              config, std::chrono::steady_clock::now() + std::chrono::milliseconds(1500), 0, {}, -1,
              std::chrono::steady_clock::now() + std::chrono::seconds(2));
          const simaai::dataflow::Error* error = simaai::dataflow::failure(opened);
          require(error != nullptr && m::fault_of(*error) == m::Fault::ParameterSetsUnread,
                  std::string("build, no parameter sets, ") + name[variant] + ": the fault");
          std::string code;
          if (variant == 0) {
            require(goes_pending(config, *error),
                    "build, no parameter sets, reconnect on: the camera is pending");
          } else {
            try {
              runtime::throw_dataflow_camera_error(config, *error);
            } catch (const NeatError& e) {
              code = e.report().error_code;
            }
            require(!goes_pending(config, *error) && code == error_codes::kInvalidH264Stream,
                    std::string("build, no parameter sets, ") + name[variant] +
                        ": the build's codec error " + code);
          }
        }
        // A camera slow to answer (3 s): reconnect on, or interval 1 s and attempts 0 (reconnect
        // off), the answer bound (2 s) passes: Fault::Timeout, a fault the build
        // retries (the camera is pending; with reconnect off its attempt goes on there).
        for (const bool on : {false, true}) {
          t::ScriptServer server(handshake(kSdp));
          LateCamera slow(LateCamera::Mode::Forward);
          slow.forward_to(server.port(), std::chrono::milliseconds(3000));
          const runtime::DataflowCameraConfig config =
              reconnecting_camera(slow.url("/cam", userinfo()), 1, on ? -1 : 0);
          const auto t0 = std::chrono::steady_clock::now();
          const runtime::DataflowCameraAttemptBounds bounds =
              runtime::dataflow_camera_attempt_bounds(config, t0);
          simaai::dataflow::Result<m::RtspSession> opened = runtime::try_open_dataflow_camera(
              config, bounds.deadline, 0, {}, -1, bounds.answer_by);
          const double took = seconds_since(t0);
          const simaai::dataflow::Error* error = simaai::dataflow::failure(opened);
          require(error != nullptr && m::fault_of(*error) == m::Fault::Timeout &&
                      goes_pending(config, *error) && took < 2.6,
                  std::string("slow answer, ") +
                      (on ? "reconnect on" : "interval 1 s, attempts 0") + ": pending after " +
                      std::to_string(took) + " s");
        }
        std::cout << "[OK] build: parameter sets late, none, a slow answer\n";
      }
      {
        // A camera that answers 3 s after each connection, reconnect on (interval 1 s): the
        // build's attempt gives up at the answer bound (2 s) and the camera is pending; a later
        // attempt has the whole 20 s budget, as rtspsrc waits, so the next one brings it up.
        namespace m = simaai::dataflow::media;
        using State = runtime::DataflowPendingCamera::State;
        t::ScriptServer server(handshake(kSdp));
        LateCamera slow(LateCamera::Mode::Forward);
        slow.forward_to(server.port(), std::chrono::milliseconds(3000));
        const runtime::DataflowCameraConfig config =
            reconnecting_camera(slow.url("/cam", userinfo()), 1, -1);
        const auto t0 = std::chrono::steady_clock::now();
        const runtime::DataflowCameraAttemptBounds bounds =
            runtime::dataflow_camera_attempt_bounds(config, t0);
        simaai::dataflow::Result<m::RtspSession> opened =
            runtime::try_open_dataflow_camera(config, bounds.deadline, 0, {}, -1, bounds.answer_by);
        const double gave_up = seconds_since(t0);
        const simaai::dataflow::Error* error = simaai::dataflow::failure(opened);
        require(error != nullptr && goes_pending(config, *error) && gave_up < 2.6,
                "slow answer, later attempt: pending after " + std::to_string(gave_up) +
                    " s at the build");
        Pending pending(config, *error, t0);
        const State state = pending.camera->wait(after_ms(15000));
        const double came = seconds_since(t0);
        require(state == State::Running && pending.planned_width.load() == 1280U &&
                    server.connections() == 1U && came >= 4.5 && came < 12.0,
                "slow answer, later attempt: Running after " + std::to_string(came) + " s, " +
                    std::to_string(server.connections()) + " connections forwarded, state " +
                    std::to_string(static_cast<int>(state)));
        pending.camera->close();
        std::cout << "[OK] slow answer, later attempt: running " << came << " s\n";
      }
      {
        // The budget out (interval 1 s, attempts 2), and none allowed (attempts 0): Disconnected,
        // then every pull's Closed io.rtsp_connection_failed with the last fault, as GStreamer's.
        namespace m = simaai::dataflow::media;
        using State = runtime::DataflowPendingCamera::State;
        const std::string url = "rtsp://" + userinfo() + "@127.0.0.1:1/cam";
        const auto t0 = std::chrono::steady_clock::now();
        Pending pending(reconnecting_camera(url, 1, 2),
                        m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                        t0);
        require(pending.camera->wait(after_ms(10000)) == State::Exhausted &&
                    seconds_since(t0) >= 1.5 && seconds_since(t0) < 6.0,
                "exhausted: after two attempts (" + std::to_string(seconds_since(t0)) + " s)");
        require(pending.drained() == std::vector<SourceStatus>{SourceStatus::Reconnecting,
                                                               SourceStatus::Disconnected},
                "exhausted: Reconnecting, Disconnected");
        pending.camera->close();
        require(pending.camera->wait(simaai::dataflow::Deadline{}) == State::Exhausted &&
                    !pending.camera->failure() && pending.drained().empty(),
                "exhausted: close() after it, the state stays");
        const std::string expected =
            std::string("RTSP source front-door: ") + m::fault_text(m::Fault::Connect);
        for (const bool graph_run : {false, true}) {
          PullError answer;
          require(runtime::dataflow_camera_end(*pending.end, 0, 0, kH264, "Run::pull", graph_run,
                                               answer) == PullStatus::Closed &&
                      answer.code == error_codes::kRtspConnectionFailed &&
                      answer.source == "front-door" &&
                      answer.message ==
                          (graph_run ? "[io.rtsp_connection_failed] " + expected : expected),
                  "exhausted: Closed " + answer.code + " " + answer.message);
        }
        Pending none(reconnecting_camera(url, 1, 0),
                     m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                     std::chrono::steady_clock::now());
        require(none.camera->wait(simaai::dataflow::Deadline{}) == State::Exhausted &&
                    none.drained() == std::vector<SourceStatus>{SourceStatus::Disconnected},
                "attempts 0: Disconnected at once, no Reconnecting");
        // Reconnect off (RTSPInput's interval 0 and attempts 0 on this backend): lost at once as
        // well, GStreamer's build with an unreachable camera (its Outputs Closed
        // io.rtsp_connection_failed, the Run built).
        Pending off(camera(url, -1, -1, 0),
                    m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                    std::chrono::steady_clock::now());
        PullError answer;
        require(
            off.config.reconnect_interval_ms == 0U &&
                off.camera->wait(simaai::dataflow::Deadline{}) == State::Exhausted &&
                off.drained() == std::vector<SourceStatus>{SourceStatus::Disconnected} &&
                runtime::dataflow_camera_end(*off.end, 0, 0, kH264, "Run::pull", false, answer) ==
                    PullStatus::Closed &&
                answer.code == error_codes::kRtspConnectionFailed && answer.message == expected,
            "reconnect off: Disconnected at once, Closed " + answer.code + " " + answer.message);
        std::cout << "[OK] exhausted\n";
      }
      {
        // A pending camera of another codec than H.264 is tried as an H.264 one, with its own
        // codec (the chain's, as the opener's attempt and its plan take it): an H.265 or Motion
        // JPEG camera that comes up offering H.264 video only fails as its build fails it
        // (misconfig.media_caps, its codec named), and an H.265 camera that comes up offering
        // H.265 video is Running with that stream's description.
        namespace m = simaai::dataflow::media;
        using State = runtime::DataflowPendingCamera::State;
        using Codec = runtime::DataflowCameraConfig::Codec;
        for (const Codec codec : {Codec::H265, Codec::Jpeg}) {
          const std::string name = codec == Codec::H265 ? "H.265" : "Motion JPEG";
          LateCamera late(LateCamera::Mode::Refuse);
          runtime::DataflowCameraConfig config =
              reconnecting_camera(late.url("/cam", userinfo()), 1, -1);
          config.codec = codec;
          std::string expected;
          try {
            runtime::throw_dataflow_camera_error(
                config, m::make_fault_error(m::Fault::NoMedia, simaai::dataflow::Phase::Prepare));
          } catch (const NeatError& e) {
            expected = e.what();
          }
          Pending pending(config,
                          m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                          std::chrono::steady_clock::now());
          t::ScriptServer h264(handshake(kSdp));
          late.forward_to(h264.port());
          require(pending.camera->wait(after_ms(5000)) == State::Failed,
                  "pending " + name + ": an H.264 answer fails it");
          const std::optional<PullError> failed = pending.camera->failure();
          require(failed && failed->code == error_codes::kMediaCaps &&
                      failed->message == expected &&
                      expected.find("offers no " + name + " video") != std::string::npos,
                  "pending " + name + ": the build's error for its codec: " +
                      (failed ? failed->message : std::string()));
        }
        LateCamera late(LateCamera::Mode::Refuse);
        runtime::DataflowCameraConfig config =
            reconnecting_camera(late.url("/cam", userinfo()), 1, -1);
        config.codec = Codec::H265;
        Pending pending(config,
                        m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                        std::chrono::steady_clock::now());
        t::ScriptServer h265(handshake(kH265Sdp));
        late.forward_to(h265.port());
        require(pending.camera->wait(after_ms(5000)) == State::Running &&
                    pending.planned_width.load() > 0U,
                "pending H.265: an H.265 answer is Running (width " +
                    std::to_string(pending.planned_width.load()) + ")");
        pending.camera->close();
        std::cout << "[OK] pending codecs: H.265 and Motion JPEG tried with their own codec\n";
      }
      {
        // A fault an attempt does not retry (an answer with no H.264 stream: FailRun), and a plan
        // that throws: Failed, every pull the error the build gives the same failure today.
        namespace m = simaai::dataflow::media;
        using State = runtime::DataflowPendingCamera::State;
        LateCamera late(LateCamera::Mode::Refuse);
        const runtime::DataflowCameraConfig config =
            reconnecting_camera(late.url("/cam", userinfo()), 1, -1);
        std::string expected;
        std::string expected_code;
        try {
          runtime::throw_dataflow_camera_error(
              config, m::make_fault_error(m::Fault::NoMedia, simaai::dataflow::Phase::Prepare));
        } catch (const NeatError& e) {
          expected = e.what();
          expected_code = e.report().error_code;
        }
        Pending pending(config,
                        m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                        std::chrono::steady_clock::now());
        t::ScriptServer audio(handshake(kAudioSdp));
        late.forward_to(audio.port());
        require(pending.camera->wait(after_ms(5000)) == State::Failed, "fail run: Failed");
        const std::optional<PullError> failed = pending.camera->failure();
        require(failed && !expected.empty() && failed->message == expected &&
                    failed->code == expected_code &&
                    failed->message.find(kPassword) == std::string::npos &&
                    failed->message.find(kUser) == std::string::npos,
                "fail run: the build's error: " + (failed ? failed->message : std::string()));
        t::ScriptServer video(handshake(kSdp));
        LateCamera up(LateCamera::Mode::Forward);
        up.forward_to(video.port());
        Pending refused(reconnecting_camera(up.url("/cam", userinfo()), 1, -1),
                        m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                        std::chrono::steady_clock::now(),
                        [](Sessions, Lates) -> std::shared_ptr<runtime::DataflowCameraRun> {
                          GraphReport report;
                          report.error_code = error_codes::kPipelineShape;
                          throw NeatError("[pipeline.shape] the plan refuses it", report);
                        });
        require(refused.camera->wait(after_ms(5000)) == State::Failed &&
                    refused.camera->failure() &&
                    refused.camera->failure()->code == error_codes::kPipelineShape &&
                    refused.camera->failure()->message == "[pipeline.shape] the plan refuses it" &&
                    refused.drained() == std::vector<SourceStatus>{SourceStatus::Reconnecting},
                "planning fails: Failed with the plan's error, no Recovered");
        refused.camera->close();
        require(refused.camera->wait(simaai::dataflow::Deadline{}) == State::Failed &&
                    refused.camera->failure() &&
                    refused.camera->failure()->code == error_codes::kPipelineShape,
                "planning fails: close() after it, the state and its error stay");
        // Its own server: a scripted server's steps are one sequence across its connections.
        t::ScriptServer video2(handshake(kSdp));
        LateCamera up2(LateCamera::Mode::Forward);
        up2.forward_to(video2.port());
        Pending thrown_plan(
            reconnecting_camera(up2.url("/cam", userinfo()), 1, -1),
            m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
            std::chrono::steady_clock::now(),
            [](Sessions, Lates) -> std::shared_ptr<runtime::DataflowCameraRun> {
              throw std::runtime_error("the plan ran out of something");
            });
        const std::optional<PullError> other =
            thrown_plan.camera->wait(after_ms(5000)) == State::Failed
                ? thrown_plan.camera->failure()
                : std::nullopt;
        require(other && other->code == error_codes::kRuntimeElementFailed &&
                    other->message.find("the plan ran out of something") != std::string::npos &&
                    thrown_plan.drained() == std::vector<SourceStatus>{SourceStatus::Reconnecting},
                "planning throws a std::exception: Failed " + (other ? other->code : "") +
                    ", no Recovered");
        std::cout << "[OK] fail run, planning fails\n";
      }
      {
        // close(): during an attempt (a silent host) at once; during a plan once the plan is done
        // (its component kept for the owner to stop); raced against a waiter, twenty times.
        namespace m = simaai::dataflow::media;
        using State = runtime::DataflowPendingCamera::State;
        const auto lost = m::make_fault_error(m::Fault::Timeout, simaai::dataflow::Phase::Prepare);
        {
          LateCamera silent(LateCamera::Mode::Hold);
          const runtime::DataflowCameraConfig config =
              reconnecting_camera(silent.url("/cam", userinfo()), 10, -1);
          Pending pending(config, lost,
                          std::chrono::steady_clock::now() - std::chrono::seconds(10));
          std::this_thread::sleep_for(std::chrono::milliseconds(600));
          require(silent.accepted() == 1U, "close: an attempt in progress");
          const auto c0 = std::chrono::steady_clock::now();
          pending.camera->close();
          require(seconds_since(c0) < 0.2 &&
                      pending.camera->wait(simaai::dataflow::Deadline{}) == State::Closed &&
                      pending.camera->run() == nullptr,
                  "close: during an attempt in " + std::to_string(seconds_since(c0)) + " s");
        }
        {
          t::ScriptServer server(handshake(kSdp));
          LateCamera up(LateCamera::Mode::Forward);
          up.forward_to(server.port());
          std::atomic<bool> planning{false};
          Pending pending(
              reconnecting_camera(up.url("/cam", userinfo()), 1, -1), lost,
              std::chrono::steady_clock::now() - std::chrono::seconds(1),
              [&planning](Sessions sessions, Lates) {
                planning.store(true);
                std::this_thread::sleep_for(std::chrono::milliseconds(1000));
                auto holder =
                    std::make_shared<std::optional<m::RtspSession>>(std::move(sessions.front()));
                return std::shared_ptr<runtime::DataflowCameraRun>(
                    holder, reinterpret_cast<runtime::DataflowCameraRun*>(holder.get()));
              });
          for (int i = 0; i < 500 && !planning.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
          }
          require(planning.load(), "close: a plan in progress");
          const auto c0 = std::chrono::steady_clock::now();
          pending.camera->close();
          require(seconds_since(c0) < 3.0 &&
                      pending.camera->wait(simaai::dataflow::Deadline{}) == State::Closed &&
                      pending.camera->run() != nullptr && pending.camera->published() == nullptr &&
                      pending.drained() == std::vector<SourceStatus>{SourceStatus::Reconnecting},
                  "close: during a plan in " + std::to_string(seconds_since(c0)) + " s");
        }
        for (int round = 0; round < 20; ++round) {
          LateCamera silent(round % 2 == 0 ? LateCamera::Mode::Hold : LateCamera::Mode::Refuse);
          Pending pending(reconnecting_camera(silent.url("/cam", userinfo()), 1, -1), lost,
                          std::chrono::steady_clock::now() - std::chrono::seconds(1));
          std::atomic<int> answer{-1};
          std::thread waiter(
              [&] { answer.store(static_cast<int>(pending.camera->wait(after_ms(5000)))); });
          std::this_thread::sleep_for(std::chrono::milliseconds(5 * (round % 10)));
          const auto c0 = std::chrono::steady_clock::now();
          pending.camera->close();
          waiter.join();
          require(seconds_since(c0) < 0.5 && answer.load() == static_cast<int>(State::Closed),
                  "close race " + std::to_string(round) + ": " + std::to_string(seconds_since(c0)) +
                      " s, state " + std::to_string(answer.load()));
        }
        // close() racing the last attempt's Retry (attempts 1, the attempt at once, refused): the
        // camera is either Exhausted with its Disconnected, or Closed with none (a camera
        // stopped, not lost), never Closed with a Disconnected.
        int exhausted = 0;
        for (int round = 0; round < 20; ++round) {
          LateCamera refusing(LateCamera::Mode::Refuse);
          Pending pending(reconnecting_camera(refusing.url("/cam", userinfo()), 1, 1), lost,
                          std::chrono::steady_clock::now() - std::chrono::seconds(1));
          std::this_thread::sleep_for(std::chrono::microseconds(500 * (round % 10)));
          pending.camera->close();
          const State state = pending.camera->wait(simaai::dataflow::Deadline{});
          const std::vector<SourceStatus> events = pending.drained();
          const bool disconnected = !events.empty() && events.back() == SourceStatus::Disconnected;
          exhausted += state == State::Exhausted ? 1 : 0;
          require((state == State::Exhausted && disconnected) ||
                      (state == State::Closed && !disconnected),
                  "close vs the last Retry " + std::to_string(round) + ": state " +
                      std::to_string(static_cast<int>(state)) + ", Disconnected " +
                      std::to_string(disconnected));
        }
        std::cout << "[INFO] close vs the last Retry: " << exhausted << " of 20 Exhausted first\n";
        std::cout << "[OK] close\n";
      }
      {
        // A 404 at a later attempt (an interval of 1 s): the attempt retries it (When::Attempt),
        // the camera stays pending, Reconnecting once.
        namespace m = simaai::dataflow::media;
        using State = runtime::DataflowPendingCamera::State;
        // One OPTIONS and 404 per attempt (a scripted server's steps are one sequence across its
        // connections).
        std::vector<t::ScriptStep> steps;
        for (int i = 0; i < 4; ++i) {
          steps.push_back(
              {"OPTIONS", reply("200 OK", "Public: OPTIONS, DESCRIBE\r\n"), "", false, ""});
          steps.push_back({"DESCRIBE", reply("404 Not Found"), "", false, ""});
        }
        t::ScriptServer server(steps);
        LateCamera late(LateCamera::Mode::Forward);
        late.forward_to(server.port());
        const runtime::DataflowCameraConfig config =
            reconnecting_camera(late.url("/cam", userinfo()), 1, -1);
        Pending pending(config,
                        m::make_fault_error(m::Fault::Connect, simaai::dataflow::Phase::Prepare),
                        std::chrono::steady_clock::now() - std::chrono::seconds(1));
        for (int i = 0; i < 600 && server.connections() < 2U; ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        require(server.connections() >= 2U &&
                    pending.camera->wait(simaai::dataflow::Deadline{}) == State::Pending &&
                    pending.drained() == std::vector<SourceStatus>{SourceStatus::Reconnecting},
                "404 at a later attempt: retried, still pending after " +
                    std::to_string(server.connections()) + " answers");
        pending.camera->close();
        std::cout << "[OK] 404 at a later attempt\n";
      }
      merge_late_rows();
      merge_all_offline_rows();
      cut_rows();
      caps_filter_rows();
    }));
