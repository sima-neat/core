#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A camera graph's Run on the Dataflow backend, built where
// the camera's decoder is in this build (SIMANEAT_WITH_DATAFLOW_SOC_DECODE):
//
//   media::RtspSource "camera" --units (Block)--> soc::DecodeOp "decoder" --frames--> [the model
//   route's operators] --> Fetch "output"
//   media::RtspSource "camera" --units (Block)--> Fetch "output"   (a chain that ends encoded)
//   media::RtspSource "camera" --units (Block)--> Fetch "output<k>" beside the decoder (a tap)
//
// The camera is connected at the build (try_open_dataflow_camera, DataflowMediaSource.h); the
// decoder's options are the stream's (its SPS: the coded size, the crop, the level, whether it
// reorders) and the chain's; the model route is planned again for the decoder's frames
// (DataflowDecodedFrame). The Run pulls from the one Fetch; nothing is pushed.
//
// The cameras whose frames or results are branches of a match (OutputOptions::match_within) are in
// one Session with it, and with every Input and camera of the matches they share
// (DataflowMatchRun.h: its part of the Net, `matched` here):
//
//   "camera0" -> "decoder0" -+-> its own Outputs
//                            +-- 4, drops ----------------------> TimeMatch -> Fetch per Output
//                            +-- 1, drops -> [the Model] -- 1 --> TimeMatch
//   "camera1" -> ... the same              an Input's Feed -----> TimeMatch
//
// Every link out of a decoder drops (its Queue may ask otherwise), so neither a slow Model nor a
// match whose Output is full holds a camera.

#include "nodes/io/CameraInput.h"
#include "pipeline/runtime/DataflowInputBinding.h"
#include "pipeline/runtime/DataflowMatchRun.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowRoutePlan.h"
#include "pipeline/runtime/DataflowRun.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)

#include "pipeline/internal/DataflowRuntime.h"

#include "dataflow/media/video_sender.h"

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowModelRoute;
struct DataflowPulledTensor; // DataflowModelRoute.h
struct DataflowCameraConfig; // DataflowMediaSource.h
class DataflowPendingCamera; // DataflowMediaSource.h

// A camera's running Session and what a pull reads of it.
struct DataflowCameraRun {
  std::optional<pipeline_internal::df::Session> session;
  /// The camera of a Fetched entry that is fed by the merge of every camera of the component.
  static constexpr std::uint32_t kMerged = static_cast<std::uint32_t>(-1);
  /// Each Output it feeds, in DataflowCameraComponentConfig::outputs order (one each): the Run's
  /// output index, its Fetch's operator index, whether the Fetch takes the Model route's results
  /// (else decoded frames), and the camera (the component's chain) whose frames or results it
  /// takes, or kMerged.
  struct Fetched {
    std::size_t output = 0;
    std::uint32_t fetch = 0;
    bool routed = false;
    std::uint32_t camera = 0;
    bool units = false; ///< the Fetch takes the source's access units (encoded chain, tap)
    /// A pull copies its message out of the source's slot (a USB camera's tap beside its
    /// decoder): the slot goes back to the camera at the pull, whatever OutputMemory says.
    bool copied = false;
  };
  std::vector<Fetched> fetches;
  std::uint32_t source = 0;      ///< the first camera's RtspSource operator index (its report row)
  std::uint32_t decoder = 0;     ///< the first camera's DecodeOp operator index
  std::uint32_t merge = kMerged; ///< the LatestMerge's operator index; kMerged: none
  /// The Feed operator of each pushed Input of the merge (DataflowCameraMergeConfig::
  /// pushed_inputs order), into which that Input's port pushes (DataflowInputPort::bind_borrowed).
  std::vector<std::uint32_t> pushed_feeds;
  /// The matches its cameras are branches of (DataflowCameraComponentConfig::matched); null: none.
  std::unique_ptr<DataflowMatchRun> matched;
  /// The chain ends encoded: each pull is one access unit (no decoder; `decoder` is the source,
  /// `frame` holds only the stream's visible size).
  bool encoded = false;
  /// The access units an encoded chain or a tap hands out.
  struct Units {
    EncodedSpec::Codec codec = EncodedSpec::Codec::H264; ///< its config's
    /// The units' caps text, made at the start from the stream's description
    /// (dataflow_encoded_caps), or a USB camera's mode.
    std::string caps;
    /// A unit's duration: h264parse's, from the SPS's timing (dataflow_encoded_unit_duration); -1
    /// when none.
    std::int64_t duration_ns = -1;
  };
  /// A Model's route behind a camera's frames or behind the merge.
  struct Route {
    std::shared_ptr<const DataflowModelRoute> model; ///< null: no Model there
    std::shared_ptr<void> loaded;                    ///< its loaded model and kernels
    /// Behind a merge of unlike cameras: per layout, its route and its streams, and the route's
    /// pulled tensor with each stream's facts (DataflowPulledTensor::stream_preprocess).
    std::vector<DataflowLayoutRoute> layouts;
    std::shared_ptr<DataflowPulledTensor> pulled;
    /// What a pulled message of its results is: the route's output (`binding.pulled`, which points
    /// to `pulled` when there is one).
    DataflowInputBinding binding;
  };
  DataflowDecodedFrame frame; ///< the decoder's frame layout
  /// The first answered camera's colorimetry (Chain::colorimetry), the run's own.
  std::string colorimetry;
  /// The layout of every camera's frames (a late camera's: as it is planned), the one owner of
  /// them; `frame` is the first answered camera's.
  DataflowMergeLayouts layouts;
  /// Per camera (its chains, in order): its stream id, which its frames' Stamp::stream states, and
  /// the frame rate and colorimetry a pull of its frames states (as framerate_milli, caps_fps_num,
  /// caps_fps_den and colorimetry state the first answered camera's, the run's own).
  struct Chain {
    std::uint32_t stream = 0;
    std::uint32_t framerate_milli = 0;
    std::uint32_t caps_fps_num = 0;
    std::uint32_t caps_fps_den = 0;
    /// A YUYV camera's colorimetry as the probe negotiated it (CameraInfo::colorimetry), which the
    /// caps text of its pulled frames states as UsbCameraInput's does; empty for another camera.
    std::string colorimetry;
    /// The stream_label and segment_name of the camera's pulled frames when they are not its
    /// stream's name, and whether they carry no stream name (dataflow_camera_frames_name: a
    /// CameraInput's buffer name; no stream name unless merged).
    DataflowCameraFramesName name;
    Units units; ///< its encoded chain's or its tap's
    Route route; ///< its own Model's
  };
  std::vector<Chain> chains;
  Route merged_route; ///< the Model's behind the merge
  /// The route whose results a Fetch of camera `camera` (Fetched::camera) takes.
  [[nodiscard]] const Route& route_of(std::uint32_t camera) const noexcept {
    return camera == kMerged ? merged_route : chains[camera].route;
  }
  /// Each camera of the component (its chains, in order): what a failed pull names of it
  /// (dataflow_camera_codec).
  std::vector<DataflowCameraCodec> cameras;
  /// Each video sender of its cameras (media::VideoSender).
  struct Sender {
    std::string name;
    std::string text;     ///< with its frames' size and how many of them its encoder holds
    std::uint32_t op = 0; ///< its operator index
    std::shared_ptr<pipeline_internal::df::media::VideoSender::Options::Seen> seen;
  };
  std::vector<Sender> senders;
  /// The frame rate the caps text of a pulled frame states, frames per 1000 s (the options' rate,
  /// else the stream's); 0 when neither says one.
  std::uint32_t framerate_milli = 0;
  /// A local camera's rate as asked (DataflowCameraConfig::local_fps_num/den): the caps text's
  /// fraction exactly (30000/1001 stays so); 0 / 0: the fraction of framerate_milli.
  std::uint32_t caps_fps_num = 0;
  std::uint32_t caps_fps_den = 0;
};

// The frames link behind the decoder: its overflow, the one place that decides
// it. The Queue behind the decoder chooses (dataflow_camera_frames_policy): KeepLatest is
// DropOldest, the newest frame kept by the flow limit (also without a Queue); Block every frame,
// the decoder waiting; DropIncoming the waiting frames kept. Neither the Run's policy nor the
// Output's drop decides it: they keep their own links.
pipeline_internal::df::Overflow dataflow_camera_frames_overflow(const DataflowCameraConfig& camera);

// A component of the camera graph after the build: its started Run, or its pending cameras (a
// lone camera, or a merge without a pushed Input, of which no camera answered at the build,
// DataflowPendingCamera), whose Run is planned when a camera answers.
struct DataflowCameraComponent {
  std::shared_ptr<DataflowCameraRun> run;
  std::unique_ptr<DataflowPendingCamera> pending;
};

// Every component of the camera graph started: every camera's first attempt at once
// (dataflow_open_cameras, each bounded by dataflow_camera_attempt_bounds from one start), then
// each component whose cameras answered planned and started in order (plan_camera_component).
// Every opening thread is joined before this returns, whatever it returns. A camera whose attempt
// failed with a fault the build retries (dataflow_camera_build_next: Retry) is late when another
// camera of its merge answered (DataflowLateCamera, its component planned with
// it, a late camera of a codec no answered camera has not carried); when none of its component
// answered and the component is a lone camera or a merge without a pushed Input, the component's
// cameras are pending (DataflowPendingCamera). Any other failed attempt fails the build: every
// session already opened is closed (TEARDOWN) and the error of the first such camera, in the
// graph's order, is thrown as throw_dataflow_camera_error throws it. Throws as
// plan_camera_component throws for a component whose cameras answered. A camera of a match is
// never late or pending: its failed attempt fails the build. `ports` are the Run's, one per Input,
// which a component with matches binds. `streams` are the cameras'
// stream ids (a merged camera's is its link's stream id, a lone camera's its decoder's name),
// `on_events` their sources' handlers, one per camera in the components' order.
struct DataflowCameraOnEvent;
std::vector<DataflowCameraComponent> start_dataflow_cameras(
    const DataflowRunConfig& config, std::span<const std::unique_ptr<DataflowInputPort>> ports,
    std::span<const std::uint32_t> streams, std::vector<DataflowCameraOnEvent> on_events);

// A camera's source handler: an IP camera's (dataflow_camera_on_event), or a local camera's, one
// for the source of its transport (dataflow_local_camera_on_event). No RtspSource handler is made
// for a local camera.
struct DataflowCameraOnEvent {
  std::function<void(const pipeline_internal::df::media::RtspSource::Event&)> rtsp;
  std::function<void(const pipeline_internal::df::media::UvcSource::Event&)> usb;
  std::function<void(const pipeline_internal::df::media::CameraSource::Event&)> mipi;
};

// A camera as the build opened it, which its component's source takes: an IP camera's RTSP
// session, a MIPI camera acquired and configured, or a USB camera's checked options (the UvcSource
// opens the node). None of them: a camera whose units are pushed, or a late camera.
struct DataflowOpenedCamera {
  std::optional<pipeline_internal::df::media::RtspSession> rtsp;
  std::optional<pipeline_internal::df::media::CameraSource::Camera> mipi;
  std::optional<pipeline_internal::df::media::UvcSource::Options> usb;
  /// A USB camera as the probe resolved it: a YUYV camera's colour and colorimetry; an MJPEG
  /// camera's colorimetry is its mode's (capture_facts), for its JPEGs' caps.
  CameraInfo usb_info;
  [[nodiscard]] bool opened() const noexcept {
    return rtsp || mipi || usb;
  }
};

// A camera's stream as its component is planned from it: the coded size and crop, the visible size,
// the level and whether the SPS rules out reordering, and the frame rate. It comes from a camera's
// open (dataflow_stream_description of its session's Description) or, for pushed units, from the
// first push that holds an SPS: one planning path for both (plan_camera_component).
struct DataflowStreamDescription {
  std::uint32_t coded_width = 0;
  std::uint32_t coded_height = 0;
  std::uint32_t crop_left = 0;
  std::uint32_t crop_top = 0;
  std::uint32_t width = 0;  ///< visible
  std::uint32_t height = 0; ///< visible
  std::uint8_t level_idc = 0;
  bool reorder_free = false;
  std::uint32_t framerate_milli = 0; ///< frames per 1000 s; 0 when the stream states none
  std::uint8_t chroma_format = 1;    ///< 1 4:2:0, 2 4:2:2 (a Motion JPEG stream of type 0 or 64)
};
DataflowStreamDescription
dataflow_stream_description(const pipeline_internal::df::media::RtspSession::Description& d);

// Component `component` of the camera graph (DataflowRunConfig::cameras) planned from its cameras'
// stream descriptions and started (at the build, or on a pending camera's opener when it
// answers): each size checked against what the options state, each decoder of its own camera's
// codec and chroma (cameras of different codecs merge), for a merge one frame size and format of
// every camera (the first's), the Model's route planned again for the decoders' frames, the Net
// compiled, instantiated and started:
//   each camera: RtspSource -> DecodeOp -> [its own Outputs]
//   one camera:  its DecodeOp -> [the route] -> its Outputs
//   a merge:     every DecodeOp -> depth 1 DropOldest -> LatestMerge (the component's caps)
//                  -> [the route] -> its Outputs
//                and each pushed Input of it: a Feed of the merge's frame spec -> depth 1
//                  DropOldest -> the merge's next input, not counted against the caps
//   matches:     every camera's frames and its Model's results -> their matches (above)
// `sessions` are the cameras as the build opened them (DataflowOpenedCamera), which the Net's
// sources take: an IP camera's RTSP session, a USB camera's options (its source, then its
// DecodeOp, as an IP camera's), or a MIPI camera's opened Camera (its CameraSource gives the
// frames: no decoder; the camera's NV12 layout, Camera::frame_spec(), is the frame); a camera
// whose units are pushed has none, nor does a late camera (`late`, by camera; its description is
// its planned one), whose source starts without a session. The first camera with a session gives
// the frame, the frame rate and the route. `streams` are the cameras' stream ids. Throws the
// build's NeatError: what the stream is that the backend does not carry (a frame size the options
// state that is not the camera's, a stream the decoder refuses, merged cameras of different frame
// sizes, a pushed Input of the merge that declares another size, a model route not carried for the
// decoders' frames), and the runtime's errors of the compile, the instantiation and the start
// (DataflowErrorMap.h).
std::unique_ptr<DataflowCameraRun>
plan_camera_component(const DataflowRunConfig& config, std::size_t component,
                      std::span<const std::unique_ptr<DataflowInputPort>> ports,
                      std::span<const DataflowStreamDescription> descriptions,
                      std::span<const std::uint32_t> streams,
                      std::vector<DataflowOpenedCamera> sessions,
                      std::vector<std::optional<DataflowLateCamera>> late = {});

// "<where>: <the sender's name>" when `error` is of a video sender of `run`; else `where`.
std::string dataflow_sender_where(const DataflowCameraRun& run,
                                  const pipeline_internal::df::Error& error, std::string where);

// The frames that the video senders of `run` dropped or did not send whole; `text`, when given,
// gets a line about each sender.
std::uint64_t dataflow_senders_dropped(const DataflowCameraRun& run, std::string* text = nullptr);

// The camera whose frame a pull gives, from the Fetch's camera (DataflowCameraRun::Fetched::
// camera) and the message's Stamp::stream: that camera, or behind the merge (kMerged) the camera of
// that stream (one look-up); kMerged for a frame of no camera (a pushed Input's), which the first
// answered camera describes.
std::uint32_t dataflow_frame_camera(const DataflowCameraRun& run, std::uint32_t camera,
                                    std::uint32_t stream) noexcept;
// The layout of camera `camera`'s frames (DataflowCameraRun::layouts); for kMerged, `frame`.
const DataflowDecodedFrame& dataflow_camera_layout(const DataflowCameraRun& run,
                                                   std::uint32_t camera) noexcept;
// The caps text of a pulled frame of camera `camera` (kMerged: the first answered camera's), as
// GStreamer's Sample::caps_string states a decoded frame ("video/x-raw, format=(string)NV12,
// width=(int)W, height=(int)H, framerate=(fraction)N/D"): its layout's format and size, its own
// rate; a YUYV camera's frame as UsbCameraInput states it (dataflow_usb_yuyv_caps: format YUY2,
// its colorimetry); or for a chain that ends encoded its access units' (DataflowCameraRun::caps).
std::string dataflow_camera_caps(const DataflowCameraRun& run,
                                 std::uint32_t camera = DataflowCameraRun::kMerged);
// An encoded chain's codec as a pull states it (DataflowCameraConfig::codec): the media type (a
// GStreamer pull of h264parse's units states no payload tag). H.264 only; a second codec adds its
// cases.
const char* dataflow_encoded_media_type(EncodedSpec::Codec codec) noexcept;
// A frame's duration from the frame rate of camera `camera` (kMerged: the run's own), ns; -1 when
// no rate is known.
std::int64_t
dataflow_camera_frame_duration(const DataflowCameraRun& run,
                               std::uint32_t camera = DataflowCameraRun::kMerged) noexcept;

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#endif
