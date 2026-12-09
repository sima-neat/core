#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A camera graph's Run on the Dataflow backend (media/PLAN-rtsp-decode.md, step C2), built where
// the camera's decoder is in this build (SIMANEAT_WITH_DATAFLOW_SOC_DECODE):
//
//   media::RtspSource "camera" --units (Block)--> soc::DecodeOp "decoder" --frames--> [the model
//   route's operators] --> Fetch "output"
//
// The camera is connected at the build (open_dataflow_camera, DataflowMediaSource.h); the
// decoder's options are the stream's (its SPS: the coded size, the crop, the level, whether it
// reorders) and the chain's; the model route is planned again for the decoder's frames
// (DataflowDecodedFrame). The Run pulls from the one Fetch; nothing is pushed.

#include "pipeline/runtime/DataflowInputBinding.h"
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

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowModelRoute;
struct DataflowCameraConfig; // DataflowMediaSource.h

// A camera's running Session and what a pull reads of it.
struct DataflowCameraRun {
  std::optional<pipeline_internal::df::Session> session;
  /// Each Output it feeds: the Run's output index, its Fetch's operator index, and whether the
  /// Fetch takes the Model route's results (else the decoder's frames).
  struct Fetched {
    std::size_t output = 0;
    std::uint32_t fetch = 0;
    bool routed = false;
  };
  std::vector<Fetched> fetches;
  [[nodiscard]] const Fetched& fetched(std::size_t output) const {
    for (const Fetched& f : fetches) {
      if (f.output == output) {
        return f;
      }
    }
    return fetches.front();
  }
  std::uint32_t source = 0;  ///< RtspSource's operator index (its report row)
  std::uint32_t decoder = 0; ///< DecodeOp's operator index (its source port's report row)
  /// What a pulled message is: the model route's output (`binding.pulled`), or the decoder's frame.
  DataflowInputBinding binding;
  DataflowDecodedFrame frame; ///< the decoder's frame layout
  /// The frame rate the caps text of a pulled frame states, frames per 1000 s (the options' rate,
  /// else the stream's); 0 when neither says one.
  std::uint32_t framerate_milli = 0;
  std::shared_ptr<const DataflowModelRoute> model; ///< the route behind the decoder, or null
  std::shared_ptr<void> loaded;                    ///< its loaded model and kernels
};

// The frames link behind the decoder (DECISIONS.md 70): its overflow, the one place that decides
// it. The Queue behind the decoder chooses (dataflow_camera_frames_policy): KeepLatest is
// DropOldest, the newest frame kept by the flow limit (also without a Queue); Block every frame,
// the decoder waiting; DropIncoming the waiting frames kept. Neither the Run's policy nor the
// Output's drop decides it: they keep their own links.
pipeline_internal::df::Overflow dataflow_camera_frames_overflow(const DataflowCameraConfig& camera);

// Component `component`'s Run (DataflowRunConfig::cameras; one Session): its camera connected
// (open_dataflow_camera), then plan_camera_component. `stream` is the stream id the camera's
// messages carry (the decoder's name, as GStreamer names its frames' stream); `on_event` the
// camera source's handler (dataflow_camera_on_event).
// Throws the build's NeatError: the camera's open (DataflowMediaSource.h), what the stream is that
// the backend does not carry (a frame size the options state that is not the camera's, a stream
// the decoder refuses, a model route not carried for the decoder's frames), and the runtime's
// errors of the compile, the instantiation and the start (DataflowErrorMap.h).
std::unique_ptr<DataflowCameraRun>
start_dataflow_camera(const DataflowRunConfig& config, std::size_t component, std::uint32_t stream,
                      std::function<void(const pipeline_internal::df::media::RtspSource::Event&)>
                          on_event);

// Every component of the camera graph started: their cameras opened at once (at most
// kDataflowCameraOpensAtOnce at a time, all under one deadline, kDataflowCameraOpenBudget from
// now, as one camera's), then each component planned and started in order. Every opening thread
// is joined before this returns, whatever it returns; when one camera cannot be opened, every
// session already opened is closed (TEARDOWN) and the error of the first such camera, in the
// graph's order, is thrown as open_dataflow_camera throws it. `streams` are the components'
// stream ids, `on_events` their camera sources' handlers (dataflow_camera_on_event), one each.
// One camera opens on the calling thread, as start_dataflow_camera does.
inline constexpr std::size_t kDataflowCameraOpensAtOnce = 8;
std::vector<std::unique_ptr<DataflowCameraRun>>
start_dataflow_cameras(const DataflowRunConfig& config, std::span<const std::uint32_t> streams,
                       std::vector<std::function<
                           void(const pipeline_internal::df::media::RtspSource::Event&)>>
                           on_events);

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
};
DataflowStreamDescription
dataflow_stream_description(const pipeline_internal::df::media::RtspSession::Description& d);

// Component `component` of the camera graph (DataflowRunConfig::cameras) planned from its stream's
// description and started: the size checked against what the options state, the decoder, the
// Model's route planned again for the decoder's frames, the Net compiled, instantiated and started.
// `session` is the camera's opened RTSP session, which the Net's source takes; a component whose
// units are pushed has none. Throws the build's NeatError as start_dataflow_camera does.
std::unique_ptr<DataflowCameraRun>
plan_camera_component(const DataflowRunConfig& config, std::size_t component,
                      const DataflowStreamDescription& description,
                      std::optional<pipeline_internal::df::media::RtspSession> session,
                      std::uint32_t stream);

// The caps text of a pulled frame, as GStreamer's Sample::caps_string states a decoded NV12 frame
// ("video/x-raw, format=(string)NV12, width=(int)W, height=(int)H, framerate=(fraction)N/D").
std::string dataflow_camera_caps(const DataflowCameraRun& run);
// A frame's duration from the frame rate, ns; -1 when no rate is known.
std::int64_t dataflow_camera_frame_duration(const DataflowCameraRun& run) noexcept;

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#endif
