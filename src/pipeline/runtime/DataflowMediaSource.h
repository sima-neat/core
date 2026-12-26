#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A camera, or an MP4 or MOV file, on the Dataflow backend. For an IP camera: the chain of
// nodes nodes::groups::RtspDecodedInput adds (or the same nodes added by hand), read as the native
// path runs it:
//
//   RTSPInput -> Queue* -> H264Depacketize -> (Queue | H264CapsFixup)* -> SimaDecode | H264Decode
//     -> [Queue] -> [the stages of a Model] -> Output
//
// The one Queue behind the decoder, when there is one, decides what happens to the decoded frames
// the stages after it cannot take yet: its QueueOptions::overflow_policy, as
// GStreamer's queue there does (leaky downstream, none, leaky upstream). Without it the newest
// frame is kept.
//
//   media::RtspSource (the RTSP session, the H.264 access units) -> soc::DecodeOp (NV12 frames in
//   EV74 memory) -> [the model route] -> the Output's Fetch
//
// A file (nodes::groups::VideoInputGroup) is one more source of the same chain: its FileInput
// stands where RTSPInput does and its VideoTrackSelect where the depacketizer does, and
// DataflowMediaReader.h reads it. Behind the decoder nothing differs from a camera, but that no
// frame is dropped unless the program asks for it (dataflow_camera_frames_policy).
//
// An HTTP camera (nodes::groups::HttpMjpegDecodedInput) is one too: its HttpSource stands where
// RTSPInput does and its MultipartJpegDemux where the depacketizer does. DataflowMediaReader.h
// reads it, and the newest of its JPEGs goes on to the decoder, as a USB camera's.
//
// Here: which nodes belong to such a chain, what each node's options become (each one carried,
// accepted with no effect because it names GStreamer's mechanics, or refused in the one form of
// DataflowNotCarried.h), and whether this build and this board have a decoder. The camera's URL is
// never kept: it is read from the source node when the session is opened, and a text that names the
// source names it without its credentials. Nothing here touches GStreamer, the network or a device.

#include "builder/Node.h"
#include "builder/OutputSpec.h"
#include "nodes/common/Queue.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/runtime/DataflowSender.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace simaai::neat {
class FileInput;
class HttpSource;
class RTSPInput;
struct CameraInputOptions;
} // namespace simaai::neat

namespace simaai::neat::runtime {

struct ExecutionGraphPlan; // ExecutionGraphPlan.h

#pragma GCC visibility push(hidden)

// What a node is in a camera's chain.
enum class DataflowCameraNode : unsigned char {
  None,        ///< not a node of the chain
  Source,      ///< RTSPInput, CameraInput, FileInput or HttpSource
  Queue,       ///< Queue: a thread boundary on GStreamer, nothing here
  Depacketize, ///< H264Depacketize, H265Depacketize or RTPJpegDepacketize; a file's
               ///< VideoTrackSelect, an HTTP camera's MultipartJpegDemux
  CapsFixup,   ///< H264CapsFixup; a Motion JPEG chain's JpegParse and EncodedCapsFixup
  Parse,       ///< H264Parse (H264ParseAu): a chain that ends encoded, or a file's
  Decoder,     ///< SimaDecode, or the deprecated H264Decode
};
DataflowCameraNode dataflow_camera_node(const Node& node);

// The label of a node as a text names it, without credentials: of an HttpSource its server alone,
// for the rest of its URL may hold a login too.
std::string dataflow_node_label(const Node& node);

// In a graph with a camera: the fact of a node that is a media or video node the camera's chain
// does not carry (another codec's depacketiser, a parser of pushed bytes, a video conversion, a
// caps filter, a GStreamer fragment), naming the chain's `frames` (dataflow_camera_frames of its
// decoder); empty for any other node.
std::string dataflow_camera_node_fact(const Node& node, std::string_view frames);

// What a CapsRaw states, each value it leaves open as OutputSpec's default; nullopt for another
// node, and for the CapsRaw of a loaded Graph (Graph::load), which knows only its fragment.
std::optional<OutputSpec> dataflow_camera_caps(const Node& node);

// Whether `node` is of a frame rate behind a decoder: a VideoRate, or such a CapsRaw.
bool dataflow_rate_node(const Node& node);

// The frames a camera chain's decoder node gives: "NV16" for a Motion JPEG SimaDecode with
// out_format = NV16 (a 4:2:2 camera) or a USB CameraInput of format "NV16", "YUYV" for a USB
// CameraInput of format "YUYV", "NV12" otherwise.
std::string_view dataflow_camera_frames(const Node& decoder);

// A local camera's format as this backend compares it: CameraInputOptions::format in upper case
// ("NV12", "NV16", "MJPEG", "YUYV"), in any case as written.
std::string dataflow_local_camera_format(const CameraInputOptions& opt);

// The camera chain's options as the native path takes them.
struct DataflowCameraConfig {
  /// The camera's bus: an IP camera (RTSPInput's chain), or a local CameraInput, a MIPI camera or a
  /// USB camera (CameraInputOptions::transport). A local camera's chain is its CameraInput alone,
  /// both its source and the node whose frames go on (decoder_text names it): it has no `source`,
  /// URL, reconnect or tuning; codec Jpeg and yuv422 are a USB camera's decoder's. A USB camera of
  /// format "MJPEG" (`local_units`) is the source of a chain that goes on as an IP camera's.
  /// File: no camera, an MP4 or MOV file (`file`). Http: a camera's Motion JPEG over HTTP (`http`).
  enum class Bus : unsigned char { Rtsp, Mipi, Usb, File, Http };
  Bus bus = Bus::Rtsp;
  /// A local camera's CameraInput node: its options (and CameraInfo, capture buffer count) are read
  /// from it when the camera is opened at the build, as an IP camera's URL from `source`.
  std::shared_ptr<const Node> local;
  /// The source node: its URL is read from it when the session is opened, and kept nowhere else.
  std::shared_ptr<const RTSPInput> source;
  /// A file's FileInput, and which of its video tracks is read (VideoTrackSelect), from 0.
  std::shared_ptr<const FileInput> file;
  int video_track = 0;
  /// An HTTP camera's node: its URL is read from it when the camera is opened, as `source`'s.
  std::shared_ptr<const HttpSource> http;
  std::string source_text; ///< the source as a text names it, its credentials removed
  std::string source_url;  ///< its URL, its credentials removed (an error's Source)
  /// The name GStreamer gives the source's element (an error's Stage): "n<vertex>_rtspsrc", with
  /// the Graph's element-name prefix and suffix.
  std::string source_element;
  std::size_t source_vertex = 0; ///< the source's vertex in the Graph (its plan node's label)
  std::uint32_t latency_ms = 200;
  bool drop_on_latency = true;
  std::uint8_t payload_type = 96; ///< 0: any dynamic payload type
  /// The camera's codec, as its depacketizer and its decoder name it (RtspCodec), and the chroma
  /// its decoder writes: SimaDecodeOptions::out_format NV12 4:2:0, NV16 4:2:2 (Motion JPEG only).
  enum class Codec : unsigned char { H264, H265, Jpeg };
  Codec codec = Codec::H264;
  bool yuv422 = false;
  /// A USB camera of format "YUYV": its frames as the camera captures them (packed 4:2:2, one
  /// plane at the camera's row pitch), no decoder; its codec and yuv422 have no meaning.
  bool yuyv = false;
  /// The chain ends encoded: its Outputs take the camera's units (no decoder). Set by
  /// plan_dataflow_camera when the chain has no decoder (the compiler's qualifier decides the
  /// shape).
  bool encoded = false;
  /// A USB camera of format "MJPEG": its source hands the camera's JPEGs on as units, to its
  /// Outputs (`encoded`), to the chain's SimaDecode (type MJPEG), or to both (a tap,
  /// `unit_outputs`), as an IP camera's depacketizer hands them on.
  bool local_units = false;
  /// Which keyframes carry the stream's SPS and PPS in front (RtspSource::Options::
  /// parameter_set_interval): -1 every one (a decoded chain: the decoder's contract); for an
  /// encoded chain the config-interval of h264parse as GStreamer's chain runs it:
  ///   H264Depacketize(pt, X) alone          X < 0 -> 0 (h264parse's default), X -> X
  ///   H264Parse / H264ParseAu(Y) behind it   Y, when X is 0 (or below) or X = Y; else not carried
  /// H.265: -1 (H265Depacketize's h265parse config-interval=-1); Motion JPEG: 0 (no parameter
  /// sets).
  std::int32_t parameter_set_interval = -1;
  /// The chain's caps fixup: H264CapsFixup's fallback fps, EncodedCapsFixup's (Motion JPEG), or
  /// H265Depacketize's source_fps (its caps filter's rate); 0: none; -1 when the chain has none.
  /// An encoded pull's caps text follows it (dataflow_encoded_caps).
  int caps_fixup_fps = -1;
  /// A Motion JPEG chain's JpegParse: its units' caps text is jpegparse's, else rtpjpegdepay's
  /// (the bytes are the same).
  bool jpeg_parsed = false;
  bool tcp = true; ///< RTSPInput::tcp; false: RTP over UDP, no fallback to TCP (as rtspsrc's udp)
  /// Reconnect as the runtime's source takes it (RtspSource::Options), from
  /// RTSPInput::reconnect_interval_sec and reconnect_attempts, as on GStreamer
  /// (interval 0, the default, is no automatic reconnect):
  ///   interval_sec, attempts   reconnect_interval_ms  reconnect_attempts  silence_ms
  ///   0, a (the default 0, -1) 0 (off: a lost camera ends its stream)  a  0 (20 s)
  ///   N > 0, a                 N * 1000               a                   0 (= the interval:
  ///                                                                       develop's "seconds
  ///                                                                       without media")
  /// `reconnect_interval_ms` 0: no reconnect, else the program set the interval (develop's
  /// semantics exactly, also at the build: dataflow_camera_build_next); `reconnect_attempts` per
  /// outage, negative unlimited, 0 reconnect off; `silence_ms` the silence that counts as a lost
  /// camera (0: the runtime's rule).
  std::uint32_t reconnect_interval_ms = 0;
  std::int32_t reconnect_attempts = -1;
  std::uint32_t silence_ms = 0;
  /// SimaDecodeOptions::decoder_tuning: Stream when it is empty (the decoder's low-latency tuning
  /// when the stream's SPS rules out reordering), else the preset it names.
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
  /// What the CapsRaws behind the decoder state (0 or below: nothing), for check_camera.
  OutputSpec caps;
  /// The highest rate that a CapsRaw behind a VideoRate limits frames to; 0: none.
  int limit_fps = 0;
  /// The most frames per second that go into its Model and into its merge; 0: all.
  int model_fps = 0;
  int merge_fps = 0;
  /// The frame rate the options state (the decoder's dec_fps, else H264Depacketize's h264_fps,
  /// else caps.fps_num), for the caps text of a pulled frame; 0 when none.
  int stated_fps = 0;
  /// A local camera's frame rate as its options ask it (framerate_num / framerate_den), for the
  /// caps text (that fraction) and each frame's duration; 0 / 0 for an IP camera.
  std::uint32_t local_fps_num = 0;
  std::uint32_t local_fps_den = 0;
  /// The name GStreamer gives the decoder's element, which its frames carry as their stream
  /// (Sample::stream_id, stream_label, segment_name, Stamp::stream_name): SimaDecodeOptions::
  /// decoder_name, or "n<vertex>_decoder", with the Graph's element-name prefix and suffix.
  std::string stream_name;
  /// The stream_label of its frames when the link into the decoder names their stream: the
  /// decoder's name; empty: the stream's.
  std::string frames_label;
  std::string decoder_text;       ///< the decoder as a text names it
  std::size_t decoder_vertex = 0; ///< its vertex in the Graph
  /// The Model's stages behind the decoder as GStreamer's segment holds them (an Input of NV12
  /// frames, the stages, the Output) and the Graph's options: the route planned again for the
  /// decoder's frames once the camera is connected. Empty: the camera feeds its Output.
  std::vector<std::shared_ptr<Node>> model_route;
  std::vector<std::size_t> model_nodes; ///< those stages' vertices in the Graph
  GraphOptions graph_options;
  /// That route as the build plans it. Null: its result depends on the frame size, not known yet.
  std::shared_ptr<const DataflowModelRoute> planned;
  /// The options of the Queue right behind the decoder; none when the chain has no Queue there.
  std::optional<QueueOptions> frames_queue;
  /// The Outputs it feeds (indexes into the Run's outputs): those of its decoded frames, and those
  /// behind its Model's last stage.
  std::vector<std::size_t> frame_outputs;
  std::vector<std::size_t> route_outputs;
  /// Of its decoded frames, or (DataflowSender::forwards) of its access units: the source then
  /// runs with a parameter_set_interval of -1, also for an Output of the units.
  std::vector<DataflowSender> senders;
  /// A decoded chain's tap: the Outputs that take its access units (an IP camera's units, a USB
  /// camera's JPEG pictures) beside the decoder (indexes into the Run's outputs), and the
  /// parameter_set_interval of those units as GStreamer's chain hands them on (H264Depacketize's
  /// h264parse: X < 0 -> 0, X -> X; H265Depacketize's h265parse: -1; a JPEG has none). With a tap
  /// the source runs with that interval, unless a sender forwards the units: the decoder restarts
  /// from the parameter sets it holds.
  std::vector<std::size_t> unit_outputs;
  std::int32_t units_parameter_set_interval = 0;
};

// One component of a camera graph (DataflowCameraGraph.h): what one Session runs. Its cameras'
// chains, in the component's order, and the Outputs it feeds (indexes into the Run's outputs).
struct DataflowCameraMergeConfig {
  std::uint32_t max_inflight_per_stream = 4; ///< resolved as GStreamer resolves its links' caps
  std::uint32_t max_inflight_total = 8;
  /// The Model's stages behind the merge as a lone camera's (DataflowCameraConfig::model_route);
  /// empty: the merged frames go to Outputs.
  std::vector<std::shared_ptr<Node>> model_route;
  std::vector<std::size_t> model_nodes; ///< those stages' vertices in the Graph
  GraphOptions graph_options;
  std::vector<std::size_t> frame_outputs; ///< Outputs of the merged frames
  std::vector<std::size_t> route_outputs; ///< Outputs behind the Model's last stage
  /// Public Inputs joined into the merge, indexes into DataflowRunConfig::inputs: the
  /// merge's inputs after the cameras', in order, none counted against the caps. Each declares
  /// NV12 frames of one size (`pushed_sizes`: width, height), the cameras' size; its stream id is
  /// its DataflowInputConfig::default_stream.
  std::vector<std::size_t> pushed_inputs;
  std::vector<std::pair<std::uint32_t, std::uint32_t>> pushed_sizes;
};
struct DataflowCameraComponentConfig {
  std::vector<DataflowCameraConfig> chains;
  std::vector<std::size_t> outputs;
  /// Several cameras into one consumer (GraphLinkPolicy::RealtimeLatestByStream): the chains, in
  /// order, are the merge's inputs; each chain's stream_name is its link's stream id. Absent: one
  /// camera, its own Outputs.
  std::optional<DataflowCameraMergeConfig> merge;
  /// The matches its cameras are branches of (into DataflowRunConfig::matched): the chains are all
  /// the cameras of those matches, and `outputs` the ones they feed beside them. Never with
  /// `merge`.
  std::optional<std::size_t> matched;
};

// What a camera Run does with the decoded frames its stages cannot take yet: the
// policy of the Queue behind the decoder (KeepLatest; Block, which Auto is for a Queue;
// DropIncoming), and KeepLatest without one (a file: Block). The frames' link is that Queue's
// max_buffers deep when it sets one, else `output_depth`.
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

// Takes what `caps`, a CapsRaw behind the decoder of `camera`, states into it; `limits`: its rate
// is that of a VideoRate in front of it. False and `why` for another format than the decoder's; the
// frames are in its memory either way.
bool state_dataflow_camera_caps(const Node& caps, bool limits, DataflowCameraConfig& camera,
                                pipeline_internal::DataflowNotCarried* why);

// How a camera's pulled frames name themselves when not by their stream's name (DataflowCameraRun::
// Chain). GStreamer stamps the frames of a CameraInput (a MIPI camera's, a USB camera's YUYV
// frames) at its source with the node's buffer name and no stream id, and its pull reads
// Sample::stream_label and segment_name from that buffer name and Sample::stream_id (so
// Stamp::stream_name) from that stream id; behind a merge its frames keep the buffer name and take
// the merge's stream id (the link's, edge<from>_to_<to>_<port>).
struct DataflowCameraFramesName {
  /// The stream_label and segment_name: CameraInputOptions::buffer_name ("camera" unless the
  /// program names it); empty: the stream's name.
  std::string label;
  /// No stream name (Sample::stream_id and Stamp::stream_name empty, Stamp::stream 0): the frames
  /// of a camera of its own (no merge).
  bool unnamed = false;
  /// The same for the JPEG units of a USB camera of format "MJPEG" of its own, which GStreamer's
  /// UsbCameraInput hands without a stream id (its source stamps no metadata on JPEGs).
  bool units_unnamed = false;
};

// The name of the frames of `camera` (`merged`: it feeds a merge): a CameraInput whose frames are
// its own (MIPI; USB YUYV, or the JPEGs it decodes) gives its buffer name, and no stream name when
// it is not merged; a USB camera's JPEGs (format "MJPEG") no stream name when it is not merged, no
// label (its units and a SimaDecode's frames keep their own); any other camera (an IP camera) none.
DataflowCameraFramesName dataflow_camera_frames_name(const DataflowCameraConfig& camera,
                                                     bool merged);

// The frame size the options state against the camera's visible `width` x `height`: empty when they
// agree or none is stated; otherwise the sentence naming the option and the camera's size, which
// the build fails with as misconfig.media_caps (GStreamer's code: its caps negotiation refuses the
// stated size on both backends), with kDataflowCameraSizeHint.
std::string dataflow_camera_size_check(const DataflowCameraConfig& camera, std::uint32_t width,
                                       std::uint32_t height);
inline constexpr const char* kDataflowCameraSizeHint =
    "State the camera's own frame size and rate (30 for 30000/1001) in the options, or none.";
// The same for the rate the CapsRaw behind the decoder states: any less than 1 from the frames',
// which is that of `units_caps`, the decoder's input caps as on GStreamer, else the options'; and
// for the camera's limit_fps, which is not above it.
std::string dataflow_camera_rate_check(const DataflowCameraConfig& camera,
                                       const std::string& units_caps);

// What run_to_json and the run exports draw of a camera Run's topology (the plan GStreamer's build
// compiles for the Graph) names the source without its credentials: each RTSPInput and
// HttpSource of `plan` is replaced by a copy whose URL has them removed, and every label of the
// plan is redacted.
void redact_dataflow_camera_plan(ExecutionGraphPlan& plan);

// The label GStreamer's start gives the camera source at Graph vertex `source_vertex` in its
// SourceEvents (Run::poll_source_event) and in a lost camera's PullError::source, from the same
// plan: RunCoreGraphStart.cpp, RunCore::start for a Run of one pipeline segment
// (runs_as_one_segment: source_monitor.label = plan.node_labels.front()); otherwise the source's
// own: the branch of a fused realtime ingress it starts (branch_labels: node_labels.at
// (branch.source_node)), else the segment that holds it (source_monitor.label =
// node_labels.at(segment.node_ids.front())), a label left empty named "node<id>" as
// populate_node_labels names it. A plan that does not place the vertex: the first source segment's.
// A copy of that rule: the two change together. "" for an empty plan.
std::string dataflow_camera_source_label(const ExecutionGraphPlan& plan, std::size_t source_vertex);

// Whether this process can run the camera's decoder: "" when it can, else the fact about the
// decoder node (this build of libsima_neat has no hardware video decoder, or the board has no codec
// package). Cold.
std::string dataflow_camera_decoder_fact();

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA)

#include "pipeline/internal/DataflowRuntime.h"
#include "pipeline/internal/RtspReconnect.h"

#include <chrono>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <thread>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowCameraRun; // DataflowCameraRun.h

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
//   no H.264 video offered (audio only, another codec or payload type)
//                                   misconfig.media_caps, dataflow.media_caps (GStreamer's code,
//                                   this backend's title and actions)
//   a malformed reply, no readable parameter sets within the budget
//                                   codec.invalid_h264_stream, dataflow.invalid_h264_stream
// `on_event` is the source's handler (RtspSource::Options::on_event; dataflow_camera_on_event).
// What the build does when its first attempt to open `camera` fails with `error` (a media Error):
// the runtime's table (media::next_after at When::Build, explicit when the program set an interval:
// `camera.reconnect_interval_ms` other than 0): FailBuild, the camera answered
// with a definite refusal; Retry, it did not answer, or (an interval) an answer develop's GStreamer
// retries, or with reconnect on (an interval and attempts allowed) it answered and sent no
// parameter sets within the budget (with reconnect off, the default, that is the
// build's codec error). The camera graph's build (start_dataflow_cameras) turns Retry into the
// pending camera (DataflowPendingCamera), which with reconnect off is lost at once (its Outputs
// Closed, io.rtsp_connection_failed), as GStreamer's build returns with it lost; FailBuild fails it
// on both.
simaai::dataflow::media::Next dataflow_camera_build_next(const DataflowCameraConfig& camera,
                                                         const simaai::dataflow::Error& error);

// One attempt to open `camera`'s session, without throwing: the session or the media Error (the
// build's error for it: throw_dataflow_camera_error). `wake` (-1: none) ends the attempt with
// Fault::Stopped when it turns readable; `answer_by` bounds the connection and the camera's answer
// to OPTIONS (RtspSession::open).
simaai::dataflow::Result<simaai::dataflow::media::RtspSession> try_open_dataflow_camera(
    const DataflowCameraConfig& camera, std::chrono::steady_clock::time_point deadline,
    std::uint32_t stream,
    std::function<void(const simaai::dataflow::media::RtspSource::Event&)> on_event, int wake,
    std::chrono::steady_clock::time_point answer_by);

// A camera of a merge that did not answer at the build while another camera of the merge did:
// its source starts without a session (RtspSource's late constructor) and the
// runtime tries it as a lost camera. `planned` is what its source and decoder are planned from
// (dataflow_late_description), `why` its build attempt's error, `stream` and `on_event` its
// source's as for a camera that answered. A camera of a pending merge (DataflowPendingCamera) that
// did not answer in the round that started it: `why` its last attempt's error, `attempts` the
// attempts it has left (negative: unlimited; none: its options'; a camera late at the build, or
// cut by a pending merge's round, with no interval: -1, so that its source finishes the cut
// attempt), and `reported` when the pending merge already sent the event the source sends at its
// start (Reconnecting, or Disconnected without an attempt left), which its source's first event
// then is and is not sent again.
struct DataflowLateCamera {
  simaai::dataflow::media::StreamDescription planned;
  simaai::dataflow::Error why;
  std::uint32_t stream = 0;
  std::function<void(const simaai::dataflow::media::RtspSource::Event&)> on_event;
  std::optional<std::int32_t> attempts;
  bool reported = false;
};

// A late camera's planned description from the descriptions of its merge's cameras that answered,
// in order: the first of `camera`'s codec (its coded size, crop, chroma, unit bound and rate: the
// merge's frame, which every answered camera gives), with the highest level of that codec, and
// reorder-free only if every one of that codec is. None of its codec answered: nullopt.
std::optional<simaai::dataflow::media::StreamDescription>
dataflow_late_description(const DataflowCameraConfig& camera,
                          std::span<const simaai::dataflow::media::StreamDescription> answered);

// Adds a late camera's source to `net`, with the options try_open_dataflow_camera opens a camera
// with; the URL is read from the source node into those options and wiped when this returns.
simaai::dataflow::OperatorRef<simaai::dataflow::media::RtspSource>
add_dataflow_late_camera(simaai::dataflow::Net& net, std::string name,
                         const DataflowCameraConfig& camera, const DataflowLateCamera& late);

// The first attempt's bounds at the build: every camera, reconnect on or
// off, answers within kDataflowCameraAnswerBy, so that a camera that does not answer costs the
// build 2 s, and once it has answered it has kDataflowCameraOpenBudget for its parameter sets (the
// frame's size plans its route), whatever the interval. Without an interval (reconnect_interval
// 0; reconnect_attempts then has no effect, as on GStreamer) an attempt cut at that bound
// (Fault::Timeout) goes on in the background until kDataflowCameraOpenBudget from the build's
// start is used, as GStreamer's camera may still come in that time (DataflowPendingCamera; a
// merge's late camera: its source, with reconnect_attempts -1). With an interval and
// reconnect_attempts 0 (no further attempt of any kind) it is given up at the cut. A pending
// camera's later attempts have no answer bound: each has the whole kDataflowCameraOpenBudget for
// the answer and the parameter sets, as rtspsrc waits; only the build's attempt bounds the answer,
// to keep build() short.
inline constexpr std::chrono::seconds kDataflowCameraAnswerBy{2};
// How long a pending merge's round waits for its other cameras after its first answer
// (DataflowPendingCamera): cameras that answer together start together.
inline constexpr std::chrono::milliseconds kDataflowCameraRoundGrace{200};
struct DataflowCameraAttemptBounds {
  std::chrono::steady_clock::time_point deadline;
  std::chrono::steady_clock::time_point answer_by;
};
DataflowCameraAttemptBounds
dataflow_camera_attempt_bounds(const DataflowCameraConfig& camera,
                               std::chrono::steady_clock::time_point at);

// Calls open(k) for every k below n, at once: on threads (at most kDataflowCameraOpensAtOnce at a
// time; a thread the system refuses: that k on the calling thread), one alone on the calling
// thread; every thread joined before it returns. `open` does not throw. The build's first attempts
// (start_dataflow_cameras) and a pending merge's rounds (DataflowPendingCamera).
inline constexpr std::size_t kDataflowCameraOpensAtOnce = 8;
void dataflow_open_cameras(std::size_t n, const std::function<void(std::size_t)>& open);

// The cameras of a component of which none answered at Graph::build:
// a lone camera, or every camera of a merge without a pushed Input, each first attempt
// failed with a fault the runtime retries (dataflow_camera_build_next: Retry). The build returns.
// A camera with reconnect off (or reconnect_attempts 0) is lost at once (Disconnected), never
// tried again, except a CUT one (no interval, whatever reconnect_attempts, its
// build attempt ended at the answer bound with Fault::Timeout): it has one attempt more, at once,
// bounded by kDataflowCameraOpenBudget from the build's start (`first_at`) with no answer bound,
// and sends neither Reconnecting nor Recovered (only a Disconnected when that attempt fails); when
// no camera is left the component is Exhausted at once, with no thread.
// Otherwise one opener thread tries each camera a reconnect interval (its own) after the START of
// its attempt before (the build's first one included), at once when that attempt took longer, as
// GStreamer's RtspReconnect times its restarts, sleeping on an eventfd between rounds. A round
// opens every camera then due in parallel (dataflow_open_cameras): a lone camera's attempt bounded
// by kDataflowCameraOpenBudget alone, a merge's camera by the build's bounds
// (dataflow_camera_attempt_bounds: an answer within kDataflowCameraAnswerBy). A round of more than
// one camera ends kDataflowCameraRoundGrace after its first answer, sooner when no other open is
// still running: its opens get a wake of the round's own, which then cuts the
// opens still running (Fault::Stopped). A cut open has not failed: its camera's last error stays,
// no event, and with an interval the attempt is given back (its late source makes it); without
// one, its late source makes the one background attempt (attempts -1). When a camera answers, its
// component is planned (`plan`, on the opener's thread: the round's sessions, every other camera
// late) and published:
//
//   Pending --round fails, Retry--> Pending (each camera's attempts left counted down; a camera
//      |                            whose attempts are out: its Disconnected)
//      |  every camera's attempts out (or none allowed) --> Exhausted: the Disconnected with each
//      |              camera's last fault, then the Outputs' end answer (dataflow_camera_end:
//      |              Closed, io.rtsp_connection_failed), as GStreamer's
//      |  another fault (FailRun) --> Failed: the error Graph::build gives it today
//      |  one opened --> Planning --plan throws--> Failed: the NeatError plan threw, as a PullError
//      |                    | published --> Running (Recovered sent at once for each camera that
//      |                                    answered; GStreamer sends it at the first media buffer)
//   close(): Pending or Planning --> Closed (the attempts in progress are woken through the eventfd
//            and end at once, except while one resolves a camera's host name: the runtime's lookup
//            cannot be woken, and close() waits for the resolver; a plan in progress finishes, its
//            component kept for the owner to stop: run()); the other states stay
//
// Events go through each camera's `on_event` (dataflow_camera_on_event): Reconnecting when it goes
// pending (start), once; Disconnected when its attempts are out; Recovered at Running. A late
// camera's source does not send its start's event again (DataflowLateCamera::reported). Pulls on
// the component's Outputs wait() on its state; no thread polls.
class DataflowPendingCamera {
public:
  enum class State : std::uint8_t { Pending, Planning, Running, Exhausted, Failed, Closed };
  /// The round's sessions and the other cameras late (DataflowLateCamera without `planned`), by
  /// camera.
  using Plan = std::function<std::shared_ptr<DataflowCameraRun>(
      std::vector<std::optional<simaai::dataflow::media::RtspSession>> sessions,
      std::vector<std::optional<DataflowLateCamera>> late)>;
  using OnEvent = std::function<void(const simaai::dataflow::media::RtspSource::Event&)>;
  /// A camera of the component: its options (which outlive it), stream and handler, and its
  /// build attempt's error; the rest is the opener's.
  struct Camera {
    const DataflowCameraConfig* config = nullptr;
    std::uint32_t stream = 0;
    OnEvent on_event;
    simaai::dataflow::Error last{}; ///< the last attempt's error
    std::int32_t attempts_left = 0; ///< negative: unlimited (the opener's thread only)
    std::chrono::steady_clock::time_point next_at{}; ///< its next attempt (the opener's only)
    bool lost = false;                               ///< its Disconnected sent
  };

  // The pending `cameras` (one, or a merge's in order), whose first attempts began at `first_at`.
  // Sends Disconnected for each camera with no attempt allowed (reconnect off and not cut), then
  // Exhausted at once with no thread when none is left, else Reconnecting for each other camera
  // with reconnect on. Throws std::system_error when no eventfd or thread can be had
  // (start_dataflow_cameras throws it as the build's resource.memory_allocation_failed).
  DataflowPendingCamera(std::vector<Camera> cameras, Plan plan,
                        std::chrono::steady_clock::time_point first_at);
  ~DataflowPendingCamera(); // close()
  DataflowPendingCamera(const DataflowPendingCamera&) = delete;
  DataflowPendingCamera& operator=(const DataflowPendingCamera&) = delete;

  // Wakes the opener (request_close) and joins it. Idempotent; returns within one attempt's wake
  // (an open ends at its eventfd at once, except during a host-name lookup, which close() waits
  // for: the resolver's own timeout) or a plan in progress.
  void close() noexcept;
  // Only the wake: several pending cameras are woken together, then each close() joins.
  void request_close() noexcept;

  // The state once it is neither Pending nor Planning, or at `deadline` (kNoDeadline: no bound;
  // a past one: at once) the state then.
  State wait(simaai::dataflow::Deadline deadline);
  // The component once Running (set once, before the state turns Running), else null.
  DataflowCameraRun* published() const noexcept;
  // The component the opener planned, Running or planned while close() waited; null when none.
  // After close() only.
  std::shared_ptr<DataflowCameraRun> run() const;
  // Failed: the pull's answer (the error the build gives it today).
  std::optional<PullError> failure() const;

private:
  void opener() noexcept;
  // False when woken (close()); throws std::system_error when it cannot wait.
  bool sleep_until(std::chrono::steady_clock::time_point at) const;
  // Disconnected for each camera whose attempts are out; Exhausted when every camera's are. False
  // when it is not Pending any more (Exhausted, or close() began).
  bool exhaust();
  void fail(PullError failure);
  void fail_with(const DataflowCameraConfig& camera, const simaai::dataflow::Error& error);

  std::vector<Camera> cameras_;
  const Plan plan_;
  const std::chrono::steady_clock::time_point first_at_; ///< the build's start: a cut one's budget
  int wake_ = -1;
  int round_wake_ = -1; ///< the round's opens' wake (its grace's end, close()); drained each round
  mutable std::mutex mu_;
  std::condition_variable cv_;
  State state_ = State::Pending; ///< Closed: close() began (request_close)
  std::shared_ptr<DataflowCameraRun> run_;
  std::atomic<DataflowCameraRun*> published_{nullptr};
  std::optional<PullError> failure_;
  std::thread thread_;
};

// What a camera's source said of its camera (RtspSource::Event), for its Output's terminal answer:
// written on the source's thread by dataflow_camera_on_event before its port finishes, read by the
// pull that finds the end (dataflow_camera_end).
struct DataflowCameraEnd {
  std::string label; ///< the source's label (dataflow_camera_source_label): no URL
  /// The camera's transport: a local camera (MIPI, USB) ends through its own branch of
  /// dataflow_camera_end, never reconnects and names no RTSP source.
  DataflowCameraConfig::Bus bus = DataflowCameraConfig::Bus::Rtsp;
  std::uint32_t reconnect_interval_ms = 0; ///< DataflowCameraConfig's: the warning's "every N s"
  /// When the outage in progress began (its Reconnecting): the source's thread only.
  std::chrono::steady_clock::time_point outage_since{};
  std::mutex mu;
  bool disconnected = false; ///< a Disconnected came: the source ended for its camera's reason
  simaai::dataflow::media::Fault why = simaai::dataflow::media::Fault::None;
  std::uint64_t oversize_datagrams = 0; ///< UDP: datagrams dropped as too large, in the session
  std::uint32_t largest_datagram = 0;
  /// A local camera's Disconnected: the static text of its source's `why`.
  const char* local_why = nullptr;
  /// A file or an HTTP camera whose reading failed (`disconnected`): why.
  std::string read_failure;
  /// A local camera's node as a text names it ("CameraInput '<id>'", DataflowCameraConfig::
  /// source_text): its warning and its Output's end name the node beside the label.
  std::string node;
};

// The source's on_event: each event pushed as {end->label, its SourceStatus} into `events`
// (Run::poll_source_event; none: not pushed), a Disconnected recorded in `end` first. It copies
// the label, takes two short locks and writes one warning line to stderr per event, on the source's
// thread (GStreamer's path writes none; these are the only lines of an outage, label only):
//   Reconnecting (once per outage)  [WARN] camera '<label>' does not answer (<reason>); retrying
//   every N s Recovered                       [WARN] camera '<label>' is back after N s
//   Disconnected                    [WARN] camera '<label>' is disconnected (<reason>)
std::function<void(const simaai::dataflow::media::RtspSource::Event&)>
dataflow_camera_on_event(std::shared_ptr<pipeline_internal::SourceEvents> events,
                         std::shared_ptr<DataflowCameraEnd> end);

// A local camera's Disconnected (its source's `why`, a static text): recorded in `end` first, then
// one warning line on stderr, "[WARN] camera '<label>' (<node>) is disconnected (<why>)" (without
// " (<node>)" when `end.node` is empty), then {end.label, SourceStatus::Disconnected}
// pushed into `events` (none: not pushed). A local camera has no reconnect: its source sends this
// once, for an unplugged or failing camera (Closed) and for a silent one (Timeout).
void dataflow_local_camera_disconnected(pipeline_internal::SourceEvents* events,
                                        DataflowCameraEnd& end,
                                        const simaai::dataflow::Status& why);

// The on_event of a local camera's source (media::CameraSource or media::UvcSource: both Events
// have one Kind, Disconnected, and a static `why`), as dataflow_local_camera_disconnected handles
// it.
template <class Event>
std::function<void(const Event&)>
dataflow_local_camera_on_event(std::shared_ptr<pipeline_internal::SourceEvents> events,
                               std::shared_ptr<DataflowCameraEnd> end) {
  return [events = std::move(events), end = std::move(end)](const Event& e) {
    dataflow_local_camera_disconnected(events.get(), *end, e.why);
  };
}

// The terminal answer of a camera Output's pull once its stream has ended and drained, from what
// its source said (`end`), naming `where`, in `out`, by the Run's shape (`graph_run`):
//   no Disconnected (the server's BYE, a file's end)  Closed, io.source_ended
//   a file, an HTTP camera not read     Error, io.open, PullError::source the label
//   a local camera's Disconnected       Closed, io.camera_not_found, PullError::source the label,
//                                       message "<where>: camera <label> (<node>): <why>" (a graph
//                                       Run's starts with "[io.camera_not_found] ")
//   a lost camera (any other reason)    Closed, io.rtsp_connection_failed, PullError::source the
//                                       label, message "RTSP source <label>: <reason>" as
//                                       GStreamer's (RtspReconnect.cpp), with one sentence on the
//                                       datagrams dropped as too large when there were any; a
//                                       graph Run's message starts with
//                                       "[io.rtsp_connection_failed] " as GStreamer's graph path
//                                       decorates its sources' close
//                                       (RunCore::graph_pipeline_completed), a linear Run's not
//                                       (InputStream's source close detail is handed as it is)
//   Resized (back at another size)      Error: the mid-stream size change, whose hint is `resized`
//   dataflow_camera_pull_failure
//                                       gives, from the `width` x `height` the Run was built for
//   a stream that stopped being carried Error: the code dataflow_camera_pull_failure gives it for
//   (media::Failure::InvalidStream:     the camera's `codec`, PullError::source the label,
//   no keyframe, units too large, a     message "<where>: RTSP source <label>: <the fault's text>"
//   format not carried)
PullStatus dataflow_camera_end(
    DataflowCameraEnd& end, std::uint32_t width, std::uint32_t height,
    DataflowCameraConfig::Codec codec, const std::string& where, bool graph_run, PullError& out,
    pipeline_internal::DataflowRemedy resized = pipeline_internal::DataflowRemedy::Backend);

// Whether a camera Output's first end answer (`end`, from dataflow_camera_end) stops its Run:
// Run::running() as GStreamer's, by the Run's shape (`graph_run`, DataflowRunConfig::graph_run).
// A plain linear Run (one pipeline segment, its one default Output) stops at any end answer: a
// Closed one, io.source_ended or a lost camera's io.rtsp_connection_failed alike (GStreamer's
// source sends its end of stream in both cases, its InputStream ends (InputStream::running) and
// RunCore::pull stops the Run), and an Error one, a resized or not carried camera (GStreamer's
// InputStream stops at an error). A graph Run (named Outputs, several cameras) never stops at an
// Output's end: a camera whose stream stops being carried ends only itself (decided), and
// GStreamer's graph path never stops at a source's end (RunCore::graph_pipeline_completed).
bool dataflow_camera_end_stops_run(bool graph_run, PullStatus end);

// What a camera Run's pull returns for a runtime Error, and with PullStatus::Error its PullError
// (`out`), naming `where`. An error media::failure_of names is the camera's own and never the
// pull's deadline: a lost or silent camera, or one that cannot be reached,
// io.rtsp_connection_failed (GStreamer gives a plain Closed); a stream of a format
// the decoder does not take, misconfig.media_format; one without a keyframe or parameter sets,
// the camera `codec`'s invalid stream (H.264 codec.invalid_h264_stream, H.265 and Motion JPEG
// codec.invalid_stream); the stream's end, Closed with GStreamer's
// io.source_ended (a closed Fetch, or the media error of the end), in `out` too. Any other error is
// the table's row (DataflowErrorMap.h): the pull's own deadline Timeout; a frame size that changed
// mid-stream (the decoder's Unsupported) the one not-carried form naming the GStreamer backend and
// the `width` x `height` the Run was built for; a JPEG the decoder refuses (its chroma, its
// sampling) misconfig.media_format; the decoder's failures codec.decode_failed; the rest the row's
// code.
PullStatus dataflow_camera_pull_failure(
    const simaai::dataflow::Error& error, std::uint32_t width, std::uint32_t height,
    DataflowCameraConfig::Codec codec, const std::string& where, PullError& out,
    pipeline_internal::DataflowRemedy resized = pipeline_internal::DataflowRemedy::Backend);

// A camera of a component (one Session) as a failed pull names it: its codec and its RtspSource's
// and DecodeOp's operator indices, which a failure's Error::op names.
struct DataflowCameraCodec {
  DataflowCameraConfig::Codec codec = DataflowCameraConfig::Codec::H264;
  std::uint32_t source = 0;
  std::uint32_t decoder = 0;
  DataflowCameraConfig::Bus bus = DataflowCameraConfig::Bus::Rtsp; ///< its source's
  std::string file = {};   ///< a file's node as a text names it; empty: a camera
  bool frames_only = true; ///< a file's: its header rules out interlaced video
};

// What a pull returns when the decoder made no picture of a file (dataflow_no_picture):
// misconfig.media_format, naming the file and what to do.
PullStatus dataflow_file_without_picture(const DataflowCameraCodec& file, const std::string& where,
                                         PullError& out);

// The camera a failed pull names: `camera` (the component's camera the Fetch takes) when it is one
// of `cameras`, else the one whose source or decoder `error` names, else the first; null: none.
const DataflowCameraCodec* dataflow_failed_camera(std::span<const DataflowCameraCodec> cameras,
                                                  std::uint32_t camera,
                                                  const simaai::dataflow::Error& error) noexcept;

// The codec of the camera a failed pull names (the `codec` of dataflow_camera_pull_failure and
// dataflow_camera_end): `camera` (the component's camera the Fetch takes) when it is one of
// `cameras`; for a Fetch behind a merge of cameras of different codecs (any other `camera`), the
// camera whose source or decoder `error` names, else the first camera's.
DataflowCameraConfig::Codec dataflow_camera_codec(std::span<const DataflowCameraCodec> cameras,
                                                  std::uint32_t camera,
                                                  const simaai::dataflow::Error& error) noexcept;

// The build's error for a media Error of the camera (the table above; a format not carried
// misconfig.media_format with the format expected and the runtime's text; a lost connection, a
// silent camera and anything else the runtime says: io.rtsp_connection_failed). `note`, when not
// empty, follows the error's first sentence (why the error fails the build: a camera of a merge).
// Throws.
[[noreturn]] void throw_dataflow_camera_error(const DataflowCameraConfig& camera,
                                              const simaai::dataflow::Error& error,
                                              const std::string& note = {});

// What a local camera's failure becomes on Core's surface (build and pull alike), by the runtime's
// CameraFault of it (media::camera_fault_of), never by its text, for MIPI and USB cameras alike.
// `text` is "<where>: <subject>: <runtime_text>", or the not-carried form for what the camera stack
// of this board cannot give this backend:
//   Absent, Gone, Lost, Silent  io.camera_not_found      the camera is not there (any more)
//   InUse, Bandwidth            io.open                  it is there and cannot be opened now
//   Mode                        misconfig.media_caps     it does not offer the asked mode
//   Pool                        misconfig.option_out_of_range  the frame links' depth
//   Library                     build.plugin_missing     not carried: the camera library
//   ZeroCopy                    misconfig.pipeline_shape not carried: no capture into DMA-BUFs
// CameraFault::None gives a null `code`: the error is not a camera's, and the table's row
// (DataflowErrorMap.h) maps it by its ErrorCode as before.
struct DataflowCameraFaultError {
  const char* code = nullptr;
  std::string text;
  std::string hint;
};
DataflowCameraFaultError dataflow_camera_fault_error(simaai::dataflow::media::CameraFault fault,
                                                     std::string_view runtime_text,
                                                     std::string_view where,
                                                     std::string_view subject);

// A MIPI camera's Pool fault as the build states it, with the numbers: the graph holds `slots`
// frames of the camera at once (its frames port's pool: the camera's capture buffers, `buffers`,
// 0 for the camera's own 8, plus each link's depth behind it and what its consumers hold), more
// than the camera's driver gives (the driver decides how many). misconfig.option_out_of_range:
//   "<where>: <subject>: this graph holds <slots> frames of its camera at once (<B> capture
//    buffers and <slots - B> in the links behind it), more than the camera's driver gives: lower
//    capture_buffer_count or queue_depth"
// `matched`: the camera is a branch of a match, which keeps most of them: the text says so, and to
// use fewer matches of the camera.
DataflowCameraFaultError dataflow_mipi_pool_error(std::uint64_t slots, std::uint32_t buffers,
                                                  std::string_view where, std::string_view subject,
                                                  bool matched = false);

// A local camera's (MIPI or USB) width x height that no camera gives: 0 or odd (an NV12 or NV16
// frame's chroma covers 2x2 or 2x1 pixels). Read from the options before any camera is opened, the
// same words for both buses. misconfig.media_caps, as the size a camera does not give:
//   "<where>: <subject>: a frame size of <W>x<H>: a camera gives an even width and height, not 0"
// with "Ask for an even width and height, such as 1280x720." A null code: a size a camera may give.
DataflowCameraFaultError dataflow_local_camera_size_error(std::uint32_t width, std::uint32_t height,
                                                          std::string_view where,
                                                          std::string_view subject);

// The runtime's text of a local camera's failure without the runtime class name it starts with
// ("UvcSource: ", "CameraSource: ", "media::CameraSource: "): what Core prints says what failed,
// not which of the runtime's classes saw it. Any other text as it is. The result is a suffix of
// `text`.
std::string_view dataflow_camera_runtime_text(std::string_view text);

// A failure of the USB probe (resolve_usb_camera_input, capture_facts: the GStreamer node's probe
// too, which gives no code) as Core's code, text "<where>: <subject>: <probe_text>" and hint. The
// probe's fixed words decide, as its source writes them:
//   a camera not connected (`connected` false, read again by the caller)  io.camera_not_found
//   " JPEGs, which decode to " (the other chroma)          misconfig.media_format
//   " is in use by another process"                         io.open (InUse)
//   " has no MJPEG mode ", " has no YUYV mode ", " adjusted ", " did not accept "
//                                                           misconfig.media_caps (Mode)
//   any other text                                          io.open, no hint
DataflowCameraFaultError dataflow_usb_probe_error(std::string_view probe_text, bool connected,
                                                  std::string_view where, std::string_view subject);

// Throws the NeatError of dataflow_camera_fault_error, if `error` is a local camera's (its
// CameraFault is not None); else returns.
void throw_dataflow_camera_fault(const simaai::dataflow::Error& error, std::string_view where,
                                 std::string_view subject);

// GStreamer's media-format refusal of the camera's decoder (misconfig.media_format, the decoder's
// element as its Stage, its "Expected format" and "Received format" facts, `actions`), as its
// build gives it for a JPEG of another chroma than the decoder's out_format. Throws.
[[noreturn]] void throw_dataflow_camera_format(const DataflowCameraConfig& camera,
                                               const std::string& expected,
                                               const std::string& received,
                                               std::initializer_list<std::string> actions);

#pragma GCC visibility pop

// The caps text of an encoded chain's units, byte for byte as GStreamer 1.26 states it: H.264
// as h264parse behind rtph264depay (gst_h264_parse_update_src_caps), H.265 as h265parse behind
// rtph265depay, every field the stream's SPS decides, from its description
// (StreamDescription::parameter_sets), in the parser's order and with its names for the profile,
// the level and the colorimetry; Motion JPEG as rtpjpegdepay, or as jpegparse behind it when
// `jpeg_parsed`. "" for a codec without a case.
// `caps_fixup_fps` (DataflowCameraConfig::caps_fixup_fps): the chain's caps fixup fallback fps
// (0: none), -1 when the chain has none. H.264: with one, a rate that is not whole frames a
// second becomes the SDP's, rounded. Motion JPEG: EncodedCapsFixup's rate when the stream states
// none. H.265: H265Depacketize's source_fps, the rate when the SPS states none.
std::string dataflow_encoded_caps(const simaai::dataflow::media::StreamDescription& d,
                                  EncodedSpec::Codec codec, int caps_fixup_fps,
                                  bool jpeg_parsed = false);

// The caps text of a USB camera's JPEG pictures, byte for byte as GStreamer's UsbCameraInput
// states it (v4l2src's caps for the mode behind its capsfilter): image/jpeg, the asked size and
// rate, then parsed, square pixels, progressive and the mode's `colorimetry` (no field when it is
// empty: CaptureFacts::colorimetry), in that order.
std::string dataflow_usb_jpeg_caps(std::uint32_t width, std::uint32_t height, std::uint32_t fps_num,
                                   std::uint32_t fps_den, std::string_view colorimetry);

// The caps text of a USB camera's YUYV frames, byte for byte as GStreamer's UsbCameraInput states
// it: its capsfilter's fields in its order (format YUY2, progressive, the size and rate, the
// probe's `colorimetry`, chroma-site jpeg), then v4l2src's square pixels.
std::string dataflow_usb_yuyv_caps(std::uint32_t width, std::uint32_t height, std::uint64_t fps_num,
                                   std::uint64_t fps_den, std::string_view colorimetry);

// A unit's duration as the chain's last element states it: H.264 and H.265 from the SPS's timing
// (the rate the caps text states before any caps fixup), else `otherwise`; Motion JPEG none (-1),
// as neither rtpjpegdepay nor jpegparse states one.
std::int64_t dataflow_encoded_unit_duration(const simaai::dataflow::media::StreamDescription& d,
                                            EncodedSpec::Codec codec, std::int64_t otherwise);

// Whether a source's encoded pictures state how long they last, which their decoded frames repeat:
// not the Motion JPEG of a network camera (rtpjpegdepay, multipartdemux and jpegparse state none,
// whatever rate the caps say); v4l2src gives a USB camera's its period.
constexpr bool dataflow_picture_states_duration(DataflowCameraConfig::Codec codec,
                                                DataflowCameraConfig::Bus bus) noexcept {
  return codec != DataflowCameraConfig::Codec::Jpeg ||
         (bus != DataflowCameraConfig::Bus::Rtsp && bus != DataflowCameraConfig::Bus::Http);
}

// The codec of an encoded pull's units (EncodedSpec), from the camera's.
EncodedSpec::Codec dataflow_encoded_codec(DataflowCameraConfig::Codec codec) noexcept;

} // namespace simaai::neat::runtime

#endif // SIMANEAT_WITH_DATAFLOW_MEDIA
