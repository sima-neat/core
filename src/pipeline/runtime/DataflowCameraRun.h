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
#include <memory>
#include <optional>
#include <string>

#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)

#include "pipeline/internal/DataflowRuntime.h"

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowModelRoute;

// A camera's running Session and what a pull reads of it.
struct DataflowCameraRun {
  std::optional<pipeline_internal::df::Session> session;
  std::uint32_t fetch = 0;   ///< the Fetch's operator index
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

// The frames link behind the decoder (plan D5, still the owner's to decide): its overflow. The one
// place that decides it. As built: the Run's own policy, as the link from a pushed Input into a
// model route or an Output has it (Block under the default preset; DropOldest, the newest frame
// kept by the flow limit, under KeepLatest or an Output that drops).
pipeline_internal::df::Overflow dataflow_camera_frames_overflow(const DataflowRunConfig& config);

// The camera's Run: connected, the Net compiled, instantiated and started. `stream` is the stream
// id the camera's messages carry (the decoder's name, as GStreamer names its frames' stream).
// Throws the build's NeatError: the camera's open (DataflowMediaSource.h), what the stream is that
// the backend does not carry (a frame size the options state that is not the camera's, a stream
// the decoder refuses, a model route not carried for the decoder's frames), and the runtime's
// errors of the compile, the instantiation and the start (DataflowErrorMap.h).
std::unique_ptr<DataflowCameraRun> start_dataflow_camera(const DataflowRunConfig& config,
                                                         std::uint32_t stream);

// The caps text of a pulled frame, as GStreamer's Sample::caps_string states a decoded NV12 frame
// ("video/x-raw, format=(string)NV12, width=(int)W, height=(int)H, framerate=(fraction)N/D").
std::string dataflow_camera_caps(const DataflowCameraRun& run);
// A frame's duration from the frame rate, ns; -1 when no rate is known.
std::int64_t dataflow_camera_frame_duration(const DataflowCameraRun& run) noexcept;

// What a pull says of a runtime Error of a camera's Run: its error_codes family and its text, which
// names `where`. A lost or silent camera is io.rtsp_connection_failed (DECISIONS.md 37: GStreamer
// gives a plain Closed); a stream that is not H.264 or has no keyframe, codec.invalid_h264_stream; a
// frame size that changed mid-stream, the one not-carried form naming the GStreamer backend (the
// size the build planned for in its fact); a decoder failure, codec.decode_failed (the table's
// Codecs rows); anything else, the table's row (DataflowErrorMap.h).
void dataflow_camera_pull_error(const DataflowCameraRun& run, const pipeline_internal::df::Error& error,
                                const std::string& where, PullError& out);

#pragma GCC visibility pop

} // namespace simaai::neat::runtime

#endif
