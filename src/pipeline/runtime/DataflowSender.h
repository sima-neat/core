#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// A video sender on the Dataflow backend: the line of nodes that groups::VideoSender adds, or the
// same nodes placed by hand, run as one operator that ends a camera's branch as an Output does.
//
//   Queue* -> [VideoSenderRawIngress] -> SimaEncode (H.264) | H264EncodeSima
//     -> H264Parse -> H264Packetize -> UdpOutput
//
//   camera -> decoder -+-> the Model, Outputs
//                      +-- depth 1 (its Queues': theirs), drops the oldest --> media::VideoSender
//
// A sender that is slower than its camera loses frames of its own and holds nothing else back.

#include "nodes/sima/SimaEncode.h"
#include "pipeline/internal/DataflowNotCarried.h"
#include "pipeline/runtime/DataflowRun.h"

// Cameras and video senders are built together: where the runtime has the media operators and the
// codec package.
#if defined(SIMANEAT_WITH_DATAFLOW_MEDIA) && defined(SIMANEAT_WITH_DATAFLOW_SOC_DECODE)
#define SIMANEAT_DATAFLOW_CAMERA 1
#include "pipeline/internal/DataflowRuntime.h"

#include "dataflow/media/video_sender.h"
#endif

#include <span>
#include <string>
#include <vector>

namespace simaai::neat::runtime {

#pragma GCC visibility push(hidden)

struct DataflowSender {
  std::vector<std::size_t> vertices; ///< its nodes, the one its branch ends at first
  std::string name;                  ///< "VideoSender to <host>:<port>", no other sender's
  std::string host;
  std::uint16_t port = 0;
  std::uint8_t payload_type = 96;
  SimaEncodeOptions encoder;     ///< its H.264 options, as the program set them
  std::uint8_t profile_idc = 66; ///< the numbers of its profile and its level (10 x the level)
  std::uint8_t level10 = 40;
  int width = 0, height = 0;   ///< the frame size its nodes state; 0: the camera's
  DataflowQueues queues;       ///< in front of it
  bool drops_incoming = false; ///< the last of them does; else the oldest frame goes
};

// An edge of the Graph; `plain`: without a link policy and a stream id.
struct DataflowSenderEdge {
  std::size_t from = 0;
  std::size_t to = 0;
  bool plain = true;
};

// Every sender among `vertices`, one per hardware encoder; `why` set when one is not carried.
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

#if defined(SIMANEAT_DATAFLOW_CAMERA)
// A sender in a Session.
struct DataflowSenderOp {
  std::string name;
  std::string text;     ///< with its frames' size and how many of them its encoder holds
  std::uint32_t op = 0; ///< its operator index
  std::shared_ptr<pipeline_internal::df::media::VideoSender::Options::Seen> seen;
};

// Adds `sender` to `net` for frames laid out as `frame`, of the colour `colour` when it is known;
// the caller connects it. Throws NeatError.
DataflowSenderOp add_dataflow_sender(
    pipeline_internal::df::Net& net, const DataflowSender& sender,
    const pipeline_internal::df::soc::DecodeOp::FrameSpec& frame,
    const std::optional<pipeline_internal::df::media::VideoSender::Options::Colour>& colour,
    const char* where);

// "<where>: <the sender's name>" when `error` is of one of `senders`; else `where`.
std::string dataflow_sender_where(std::span<const DataflowSenderOp> senders,
                                  const pipeline_internal::df::Error& error, std::string where);

// The frames that `senders`, of the Session that `report` is of, dropped or did not send whole;
// `text`, when given, gets a line about each sender.
std::uint64_t dataflow_senders_dropped(std::span<const DataflowSenderOp> senders,
                                       const pipeline_internal::df::SessionReport& report,
                                       std::string* text = nullptr);
#endif

#pragma GCC visibility pop

} // namespace simaai::neat::runtime
