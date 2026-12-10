#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// An IP camera on the Dataflow backend (media/PLAN-rtsp-decode.md, steps C1 and C2): the chain of
// nodes nodes::groups::RtspDecodedInput adds (or the same nodes added by hand), read as the native
// path runs it:
//
//   RTSPInput -> Queue* -> H264Depacketize -> (Queue | H264CapsFixup)* -> SimaDecode | H264Decode
//     -> [Queue] -> [the stages of a Model] -> Output
//
// The one Queue behind the decoder, when there is one, decides what happens to the decoded frames
// the stages after it cannot take yet (DECISIONS.md 70): its QueueOptions::overflow_policy, as
// GStreamer's queue there does (leaky downstream, none, leaky upstream). Without it the newest
// frame is kept.
//
//   media::RtspSource (the RTSP session, the H.264 access units) -> soc::DecodeOp (NV12 frames in
//   EV74 memory) -> [the model route] -> the Output's Fetch
//
// Here: which nodes belong to such a chain, what each node's options become (each one carried,
// accepted with no effect because it names GStreamer's mechanics, or refused in the one form of
// DataflowNotCarried.h), and whether this build and this board have a decoder. The camera's URL is
// never kept: it is read from the source node when the session is opened, and a text that names the
// source names it without its credentials. Nothing here touches GStreamer, the network or a device.

#include "builder/Node.h"
#include "nodes/common/Queue.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/internal/DataflowNotCarried.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace simaai::neat {
class RTSPInput;
} // namespace simaai::neat

namespace simaai::neat::runtime {

struct ExecutionGraphPlan; // ExecutionGraphPlan.h

#pragma GCC visibility push(hidden)

// What a node is in a camera's chain.
enum class DataflowCameraNode : unsigned char {
  None,        ///< not a node of the chain
  Source,      ///< RTSPInput
  Queue,       ///< Queue: a thread boundary on GStreamer, nothing here
  Depacketize, ///< H264Depacketize
  CapsFixup,   ///< H264CapsFixup
  Decoder,     ///< SimaDecode, or the deprecated H264Decode
};
DataflowCameraNode dataflow_camera_node(const Node& node);

// In a graph with a camera: the fact of a node that is a media or video node the camera's chain
// does not carry (another codec's depacketiser, a parser of pushed bytes, a video conversion, a
// caps filter, a GStreamer fragment); empty for any other node.
std::string dataflow_camera_node_fact(const Node& node);

// The camera chain's options as the native path takes them.
struct DataflowCameraConfig {
  /// The source node: its URL is read from it when the session is opened, and kept nowhere else.
  std::shared_ptr<const RTSPInput> source;
  std::string source_text; ///< the source as a text names it, its credentials removed
  std::string source_url;  ///< its URL, its credentials removed (an error's Source)
  /// The name GStreamer gives the source's element (an error's Stage): "n<vertex>_rtspsrc", with
  /// the Graph's element-name prefix and suffix.
  std::string source_element;
  std::uint32_t latency_ms = 200;
  bool drop_on_latency = true;
  std::uint8_t payload_type = 96; ///< 0: any dynamic payload type
  bool tcp = true; ///< RTSPInput::tcp; false: RTP over UDP, no fallback to TCP (as rtspsrc's udp)
  /// RTSPInput::reconnect_interval_sec in ms (0: a lost camera ends its stream, no reconnect) and
  /// RTSPInput::reconnect_attempts (per outage; negative: unlimited), as the runtime takes them.
  std::uint32_t reconnect_interval_ms = 0;
  std::int32_t reconnect_attempts = -1;
  /// SimaDecodeOptions::decoder_tuning: Stream when it is empty (the decoder's low-latency tuning
  /// when the stream's SPS rules out reordering, DECISIONS.md 36), else the preset it names.
  enum class Tuning : unsigned char { Stream, Default, LowMemory, ThroughputLowLatency, Auto };
  Tuning tuning = Tuning::Stream;
  std::uint32_t output_buffers = 0; ///< num_buffers; 0: the least the decoder needs
  std::uint32_t input_buffers = 0;  ///< the decoder's input buffers; 0: its default
  bool memory_opt = false;
  /// A frame size the options state (H264Depacketize's enforced caps, the decoder's dec_width
  /// and dec_height), which must be the stream's: 0 when none; `stated_by` names the option.
  int stated_width = 0;
  int stated_height = 0;
  std::string stated_by;
  /// The frame rate the options state (the decoder's dec_fps, else H264Depacketize's h264_fps),
  /// for the caps text of a pulled frame; 0 when none.
  int stated_fps = 0;
  /// The name GStreamer gives the decoder's element, which its frames carry as their stream
  /// (Sample::stream_id, stream_label, segment_name, Stamp::stream_name): SimaDecodeOptions::
  /// decoder_name, or "n<vertex>_decoder", with the Graph's element-name prefix and suffix.
  std::string stream_name;
  std::string decoder_text; ///< the decoder as a text names it
  /// The Model's stages behind the decoder as GStreamer's segment holds them (an Input of NV12
  /// frames, the stages, the Output) and the Graph's options: the route planned again for the
  /// decoder's frames once the camera is connected. Empty: the camera feeds its Output.
  std::vector<std::shared_ptr<Node>> model_route;
  GraphOptions graph_options;
  /// The options of the Queue right behind the decoder; none when the chain has no Queue there.
  std::optional<QueueOptions> frames_queue;
};

// One component of a camera graph (DataflowCameraGraph.h): what one Session runs. Its cameras'
// chains, in the component's order, and the Outputs it feeds (indexes into the Run's outputs).
struct DataflowCameraComponentConfig {
  std::vector<DataflowCameraConfig> chains;
  std::vector<std::size_t> outputs;
};

// What a camera Run does with the decoded frames its stages cannot take yet (DECISIONS.md 70): the
// policy of the Queue behind the decoder (KeepLatest; Block, which Auto is for a Queue;
// DropIncoming), and KeepLatest without one. The frames' link is that Queue's max_buffers deep when
// it sets one, else `output_depth`.
OverflowPolicy dataflow_camera_frames_policy(const DataflowCameraConfig& camera);
std::uint32_t dataflow_camera_frames_depth(const DataflowCameraConfig& camera,
                                           std::uint32_t output_depth);

// The camera chain `chain` (its nodes from the source to the decoder, in order, each one a
// DataflowCameraNode other than None) as the native path takes it, or nullopt and `why` when an
// option is not carried. `vertices` are the nodes' vertices in the Graph and `prefix` and
// `suffix` the Graph's element-name transform: what GStreamer names the elements.
std::optional<DataflowCameraConfig>
plan_dataflow_camera(std::span<const std::shared_ptr<Node>> chain,
                     std::span<const std::size_t> vertices, const std::string& prefix,
                     const std::string& suffix, pipeline_internal::DataflowNotCarried* why);

// The frame size the options state against the camera's visible `width` x `height`: empty when they
// agree or none is stated; otherwise the not-carried answer naming the option.
pipeline_internal::DataflowNotCarried dataflow_camera_size_check(const DataflowCameraConfig& camera,
                                                                 std::uint32_t width,
                                                                 std::uint32_t height);

// What run_to_json and the run exports draw of a camera Run's topology (the plan GStreamer's build
// compiles for the Graph) names the source without its credentials: each RTSPInput of `plan` is
// replaced by a copy whose URL has them removed, and every label of the plan is redacted.
void redact_dataflow_camera_plan(ExecutionGraphPlan& plan);

// The label GStreamer's start gives a camera's source in its SourceEvents (Run::poll_source_event),
// from the same plan: RunCoreGraphStart.cpp, RunCore::start for a Run of one pipeline segment
// (is_simple_linear_plan: source_monitor.label = plan.node_labels.front()), and start_graph_plan's
// source segment otherwise (source_monitor.label = node_labels.at(segment.node_ids.front()) of the
// segment without an input). A copy of that rule: the two change together. "" for an empty plan.
std::string dataflow_camera_source_label(const ExecutionGraphPlan& plan);

// Whether this process can run the camera's decoder: "" when it can, else the fact about the
// decoder node (this build of libsima_neat has no hardware video decoder, or the board has no codec
// package). Cold.
std::string dataflow_camera_decoder_fact();

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA)

#include "pipeline/internal/DataflowRuntime.h"

#include <chrono>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

// How long the build waits for the camera: connected, playing and its SPS known (rtspsrc's TCP
// timeout, which bounds what GStreamer's build waits for a camera that does not answer).
inline constexpr std::chrono::seconds kDataflowCameraOpenBudget{20};

// The camera's RTSP session (media::RtspSession::open), opened before `deadline` with the chain's
// options (its units stamped with `stream`): connected, playing, its SPS read. The URL is read from
// the source node into the session's options, which are wiped when this returns, whatever it
// returns. Throws the build's NeatError when the camera cannot be opened, in the form GStreamer's
// build gives the same failure (its code, title, Stage, Source without credentials and actions; the
// Diagnostic ID names this backend):
//   could not connect (no answer, refused, not found, redirects, transport)
//                                   io.rtsp_connection_failed, dataflow.rtsp_connection_failed
//   credentials missing or rejected io.open, dataflow.authentication_failed
//   no H.264 stream, a malformed reply, no keyframe in time
//                                   codec.invalid_h264_stream, dataflow.invalid_h264_stream
simaai::dataflow::media::RtspSession
open_dataflow_camera(const DataflowCameraConfig& camera,
                     std::chrono::steady_clock::time_point deadline, std::uint32_t stream = 0);

// What a camera Run's pull returns for a runtime Error, and with PullStatus::Error its PullError
// (`out`), naming `where`. An error media::failure_of names is the camera's own and never the
// pull's deadline: a lost or silent camera, or one that cannot be reached,
// io.rtsp_connection_failed (DECISIONS.md 37: GStreamer gives a plain Closed); a stream that is not
// H.264 or has no keyframe, codec.invalid_h264_stream; the stream's end, Closed with GStreamer's
// io.source_ended (a closed Fetch, or the media error of the end), in `out` too. Any other error is
// the table's row (DataflowErrorMap.h): the pull's own deadline Timeout; a frame size that changed
// mid-stream (the decoder's Unsupported) the one not-carried form naming the GStreamer backend and
// the `width` x `height` the Run was built for; the decoder's failures codec.decode_failed; the
// rest the row's code.
PullStatus dataflow_camera_pull_failure(const simaai::dataflow::Error& error, std::uint32_t width,
                                        std::uint32_t height, const std::string& where,
                                        PullError& out);

// The build's error for a media Error of the camera (the table above; a lost connection, a
// silent camera and anything else the runtime says: io.rtsp_connection_failed). Throws.
[[noreturn]] void throw_dataflow_camera_error(const DataflowCameraConfig& camera,
                                              const simaai::dataflow::Error& error);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW_MEDIA
