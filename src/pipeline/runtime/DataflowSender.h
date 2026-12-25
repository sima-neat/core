#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A video sender on the Dataflow backend: the line of nodes that groups::VideoSender adds, or the
// same nodes placed by hand, run as one operator that ends a camera's or an Input's branch.
// One encodes frames (VideoSenderOptions::FromRaw); one forwards a camera's own H.264 or H.265
// (VideoSenderOptions::Passthrough).
//
//   Queue* -> [VideoSenderRawIngress] -> SimaEncode (H.264) | H264EncodeSima
//     -> H264Parse -> H264Packetize -> UdpOutput
//   Queue* -> [H264Parse] -> H264Packetize -> UdpOutput, and the same nodes for H.265
//
//   camera -> decoder -+-> the Model, Outputs
//                      +-- depth 1 (its Queues': theirs), drops the oldest --> media::VideoSender
//
//   camera -+-> decoder -> ...
//           +-- blocks --> media::UnitSender, which takes every access unit at once
//
//   pushed NV12 -> the Input's Feed (a copy in the encoder's layout) -> media::VideoSender+
//   pushed RGB, BGR -> Feed -> ColorConvert, or own Nodes (EV74) -> media::VideoSender+
//
// A sender that is slower than its camera loses frames of its own and holds nothing else back: one
// that encodes in front of the encoder, one that forwards when more units wait for the network than
// it keeps. An Input that feeds senders feeds nothing else, and the Run's overflow policy is their
// links'.

#include "nodes/sima/SimaEncode.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/runtime/DataflowRoutePlan.h"
#include "pipeline/runtime/DataflowRun.h"

// Cameras and video senders are built together: where the runtime has the media operators and the
// codec package.
#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)
#define SIMANEAT_DATAFLOW_CAMERA 1
#include "pipeline/internal/DataflowRuntime.h"

#include "dataflow/media/unit_sender.h"
#include "dataflow/media/video_sender.h"
#endif

#include <atomic>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowSender {
  std::vector<std::size_t> vertices; ///< its nodes, the one its branch ends at first
  std::size_t encoder_vertex = 0;    ///< of them, the encoder's
  std::size_t convert_vertex = 0;    ///< and the one that takes RGB frames; else the encoder's
  std::string name;                  ///< "VideoSender to <host>:<port>", no other sender's
  std::string host;
  std::uint16_t port = 0;
  std::uint8_t payload_type = 96;
  bool forwards = false; ///< a camera's access units as they are: no encoder, no size
  EncodedSpec::Codec codec = EncodedSpec::Codec::H264; ///< H264, or H265 when it forwards
  SimaEncodeOptions encoder;     ///< its H.264 options, as the program set them
  std::uint8_t profile_idc = 66; ///< the numbers of its profile and its level (10 x the level)
  std::uint8_t level10 = 40;
  int width = 0, height = 0;        ///< the frame size its nodes state; 0: that of what feeds it
  std::optional<std::size_t> input; ///< the public Input that feeds it; none: a camera does
  std::vector<std::size_t> stages;  ///< the program's own image Nodes between the Input and it
  DataflowQueues queues;            ///< in front of it
  bool drops = false;               ///< one of them drops frames
  int limit_fps = 0;                ///< the most frames per second that a VideoRate leaves; 0: all
  bool drops_incoming = false; ///< the last of them drops the new frame; else the oldest one goes
};

// An edge of the Graph; `plain`: without a link policy and a stream id.
struct DataflowSenderEdge {
  std::size_t from = 0;
  std::size_t to = 0;
  bool plain = true;
};

// Every sender among `vertices`: one per hardware encoder, then one per packetizer that has none in
// front of it; `why` set when one is not carried.
std::vector<DataflowSender> dataflow_senders(std::span<const std::shared_ptr<Node>> vertices,
                                             std::span<const DataflowSenderEdge> edges,
                                             pipeline_internal::DataflowNotCarried* why);

// The level (10 x) that frames are encoded with: `stated`, or more. The rule of GStreamer's encoder
// element, which raises a level that is too low for its frames: per frame size the highest rate of
// each level. A size without a row keeps the stated level.
constexpr std::uint8_t dataflow_sender_level(std::uint8_t stated, std::uint32_t width,
                                             std::uint32_t height, int fps) noexcept {
  int least = 0;
  if (width == 1920U && height == 1080U) {
    least = fps <= 30 ? 40 : fps <= 60 ? 42 : fps <= 90 ? 51 : 52;
  } else if (width == 1280U && height == 720U) {
    least = fps <= 60 ? 40 : fps <= 120 ? 42 : 50;
  }
  return least > stated ? static_cast<std::uint8_t>(least) : stated;
}

// The frames of `width` x `height` as the encoder reads them: rows of a multiple of 64 bytes, and
// the chroma plane behind a multiple of 8 luma rows.
constexpr DataflowDecodedFrame dataflow_encoder_frame(std::uint32_t width, std::uint32_t height) {
  const std::uint32_t pitch = (width + 63U) / 64U * 64U;
  const std::uint64_t luma = std::uint64_t{pitch} * ((height + 7U) / 8U * 8U);
  return {width, height, pitch, 0U, luma, luma + luma / 2U};
}

#if defined(SIMANEAT_DATAFLOW_CAMERA)
// What a sender that encodes does with a frame (DataflowNodeTime::work): until it is sent.
inline constexpr const char* kDataflowSending = "encoding and sending";

// A sender in a Session.
struct DataflowSenderOp {
  std::string name;
  std::string text;     ///< with its frames' size and how many of them its encoder holds
  std::uint32_t op = 0; ///< its operator index
  std::shared_ptr<const std::atomic<std::uint64_t>> unsent; ///< taken, and not sent whole
  /// What its encoder said; null: it forwards.
  std::shared_ptr<pipeline_internal::df::media::VideoSender::Options::Seen> seen;
};

// Adds `sender` to `net` for frames laid out as `frame`, of the colour `colour` when it is known;
// the caller connects it. Throws NeatError.
DataflowSenderOp add_dataflow_sender(
    pipeline_internal::df::Net& net, const DataflowSender& sender,
    const pipeline_internal::df::soc::DecodeOp::FrameSpec& frame,
    const std::optional<pipeline_internal::df::media::VideoSender::Options::Colour>& colour,
    const char* where);

// Adds `sender`, which forwards, to `net` for the access units that the port `units` describes; the
// caller connects it.
DataflowSenderOp add_dataflow_sender(pipeline_internal::df::Net& net, const DataflowSender& sender,
                                     const pipeline_internal::df::PortSpec& units);

// "<where>: <the sender's name>" when `error` is of one of `senders`; else `where`.
std::string dataflow_sender_where(std::span<const DataflowSenderOp> senders,
                                  const pipeline_internal::df::Error& error, std::string where);

// The frames and access units that `senders`, of the Session that `report` is of, did not send
// whole, and, with `links`, that they dropped; `text`, when given, gets a line about each sender.
std::uint64_t dataflow_senders_dropped(std::span<const DataflowSenderOp> senders,
                                       const pipeline_internal::df::SessionReport& report,
                                       bool links, std::string* text = nullptr);
#endif

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
