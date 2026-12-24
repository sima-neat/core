#include "pipeline/runtime/DataflowSender.h"

#include "nodes/common/internal/QueueOptionsAccess.h"
#include "nodes/groups/internal/VideoSenderRawIngress.h"
#include "nodes/io/Input.h"
#include "nodes/io/UdpOutput.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Packetize.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>

namespace simaai::neat::runtime {
namespace {

using pipeline_internal::DataflowNotCarried;

// The nodes of the sender around `encoder`; `fact` set when they are not one line.
std::vector<std::size_t> sender_line(std::span<const std::shared_ptr<Node>> vertices,
                                     std::span<const DataflowSenderEdge> edges, std::size_t encoder,
                                     std::string& fact) {
  // The only edge that `end` of an edge is `vertex` of; null for none and for several.
  const auto only = [edges](std::size_t DataflowSenderEdge::*end, std::size_t vertex) {
    const auto is = [&](const DataflowSenderEdge& edge) { return edge.*end == vertex; };
    const auto at = std::find_if(edges.begin(), edges.end(), is);
    return std::count_if(edges.begin(), edges.end(), is) == 1 ? &*at : nullptr;
  };
  std::vector<std::size_t> line{encoder};
  for (const char* const kind : {"H264Parse", "H264Packetize", "UdpOutput"}) {
    const DataflowSenderEdge* const next = only(&DataflowSenderEdge::from, line.back());
    if (!next || !next->plain || !only(&DataflowSenderEdge::to, next->to) ||
        vertices[next->to]->kind() != kind) {
      fact = "this backend encodes video to send it, in one line of nodes, and right behind node " +
             vertices[line.back()]->kind() + " it takes a " + kind +
             " and nothing else: use groups::VideoSender, put a Queue or a link's options in front "
             "of it, and connect what else needs the frames to the camera";
      return line;
    }
    line.push_back(next->to);
  }
  // In front of the encoder: its raw input, then the Queues whose frames go nowhere else. An inner
  // Input of a connected Graph on the way to a Queue is passed.
  std::vector<std::size_t> passed;
  for (const DataflowSenderEdge* in = only(&DataflowSenderEdge::to, encoder);
       in && in->plain && only(&DataflowSenderEdge::from, in->from);
       in = only(&DataflowSenderEdge::to, in->from)) {
    const Node& node = *vertices[in->from];
    passed.insert(passed.begin(), in->from);
    if (node.kind().starts_with("VideoSenderRawIngress") || nodes_internal::queue_of(node)) {
      line.insert(line.begin(), passed.begin(), passed.end());
      passed.clear();
    } else if (!dynamic_cast<const Input*>(&node)) {
      break;
    }
  }
  return line;
}

// What the nodes of `sender` say, into it; what is not carried.
DataflowNotCarried read_options(std::span<const std::shared_ptr<Node>> vertices,
                                DataflowSender& sender) {
  const auto bad = [&sender](const std::string& option, std::string fact) {
    return DataflowNotCarried{error_codes::kOptionOutOfRange,
                              "option " + option + " of " + sender.name, std::move(fact)};
  };
  int payload_type = 96;
  for (const std::size_t vertex : sender.vertices) {
    const std::shared_ptr<Node>& node = vertices[vertex];
    if (const auto* const packets = dynamic_cast<const H264Packetize*>(node.get())) {
      payload_type = packets->pt();
    } else if (const auto raw = nodes::groups::internal::video_sender_raw_ingress_config(*node)) {
      sender.width = raw->width;
      sender.height = raw->height;
    } else if (const auto* const sized = dynamic_cast<const H264EncodeSima*>(node.get())) {
      sender.width = sized->width();
      sender.height = sized->height();
    } else if (sender.queues.add(*node)) {
      sender.drops_incoming =
          nodes_internal::queue_of(*node)->overflow_policy == OverflowPolicy::DropIncoming;
    }
  }
  // H264Parse's options and config_interval need nothing: every IDR picture is sent with its
  // parameter sets, and each picture whole.
  const SimaEncodeOptions& encoder = sender.encoder;
  if (static_cast<const UdpOutput&>(*vertices[sender.vertices.back()]).options().sync) {
    return bad("VideoSenderOptions::sync", "it paces the packets by GStreamer's pipeline clock, "
                                           "and this backend sends each frame as soon as it is "
                                           "encoded: leave it false");
  }
  if (encoder.input_policy == EncoderInputPolicy::RequireDirect) {
    return bad("SimaEncodeOptions::input_policy = RequireDirect",
               "it is a check of GStreamer's pipeline, and this backend encodes every camera's "
               "frames in place: set EncoderInputPolicy::Compatible");
  }
  static const std::map<std::string, std::uint8_t> profiles{
      {"baseline", 66}, {"BASELINE", 66}, {"main", 77}, {"MAIN", 77}, {"high", 100}, {"HIGH", 100}};
  static const std::map<std::string, std::uint8_t> levels{{"4.0", 40}, {"4.1", 41}, {"4.2", 42},
                                                          {"5.0", 50}, {"5.1", 51}, {"5.2", 52}};
  const auto profile = profiles.find(encoder.profile.value_or("baseline"));
  const auto level = levels.find(encoder.level.value_or("4.0"));
  if (profile == profiles.end() || level == levels.end() || encoder.fps < 1 ||
      encoder.bitrate_kbps.value_or(1) < 1 || payload_type < 0 || payload_type > 127) {
    return bad("profile, level, fps, bitrate_kbps or payload_type",
               "the encoder takes the profiles baseline, main and high, the levels 4.0, 4.1, 4.2, "
               "5.0, 5.1 and 5.2, and a rate and a bitrate above 0, and RTP the types 0 to 127");
  }
  sender.profile_idc = profile->second;
  sender.level10 = level->second;
  sender.payload_type = static_cast<std::uint8_t>(payload_type);
  return {};
}

std::optional<SimaEncodeOptions> encoder_options(const Node* node) {
  if (const auto* const encoder = dynamic_cast<const SimaEncode*>(node)) {
    return encoder->options();
  }
  if (const auto* const encoder = dynamic_cast<const H264EncodeSima*>(node)) {
    return SimaEncodeOptions{.fps = encoder->fps(),
                             .bitrate_kbps = encoder->bitrate_kbps(),
                             .profile = encoder->profile(),
                             .level = encoder->level()};
  }
  return std::nullopt;
}

} // namespace

std::vector<DataflowSender> dataflow_senders(std::span<const std::shared_ptr<Node>> vertices,
                                             std::span<const DataflowSenderEdge> edges,
                                             DataflowNotCarried* why) {
  std::vector<DataflowSender> out;
  for (std::size_t vertex = 0; vertex < vertices.size() && !*why; ++vertex) {
    const std::optional<SimaEncodeOptions> encoder = encoder_options(vertices[vertex].get());
    if (!encoder) {
      continue;
    }
    std::string fact;
    DataflowSender sender{.encoder = *encoder};
    if (encoder->type != SimaEncodeType::H264) {
      fact = "this backend encodes H.264 only: set SimaEncodeOptions::type to SimaEncodeType::H264";
    } else {
      sender.vertices = sender_line(vertices, edges, vertex, fact);
    }
    if (!fact.empty()) {
      *why = {nullptr, "node " + vertices[vertex]->kind(), std::move(fact)};
      return out;
    }
    const UdpOutputOptions& to =
        static_cast<const UdpOutput&>(*vertices[sender.vertices.back()]).options();
    sender.host = to.host; // a Graph takes no UdpOutput without a host and a port
    sender.port = static_cast<std::uint16_t>(to.port);
    const auto same = std::count_if(out.begin(), out.end(), [&to](const DataflowSender& other) {
      return other.host == to.host && other.port == to.port;
    });
    sender.name = "VideoSender " + (same > 0 ? std::to_string(same + 1) + " " : std::string()) +
                  "to " + to.host + ":" + std::to_string(to.port);
    *why = read_options(vertices, sender);
    out.push_back(std::move(sender));
  }
  return out;
}

#if defined(SIMANEAT_DATAFLOW_CAMERA)
namespace df = pipeline_internal::df;
using df::media::VideoSender;

DataflowSenderOp add_dataflow_sender(df::Net& net, const DataflowSender& sender,
                                     const df::soc::DecodeOp::FrameSpec& frame,
                                     const std::optional<VideoSender::Options::Colour>& colour,
                                     const char* where) {
  if (sender.width > 0 && (static_cast<std::uint32_t>(sender.width) != frame.width ||
                           static_cast<std::uint32_t>(sender.height) != frame.height)) {
    pipeline_internal::error_util::throw_session_error(
        error_codes::kMediaCaps,
        std::string(where) + ": " + sender.name + " states " + std::to_string(sender.width) + "x" +
            std::to_string(sender.height) + " frames, and its camera gives " +
            std::to_string(frame.width) + "x" + std::to_string(frame.height) + ".",
        {}, "Use VideoSenderOptions::FromRaw, which takes the size of the camera's frames.");
  }
  const SimaEncodeOptions& encoder = sender.encoder;
  VideoSender::Options options;
  options.frame = frame;
  options.fps = static_cast<std::uint32_t>(encoder.fps);
  options.bitrate_kbps = static_cast<std::uint32_t>(encoder.bitrate_kbps.value_or(4000));
  options.gop = static_cast<std::uint32_t>(encoder.gop_length.value_or(0));
  options.idr_interval = static_cast<std::uint32_t>(encoder.idr_interval.value_or(0));
  options.profile = static_cast<VideoSender::Options::Profile>(sender.profile_idc);
  options.level10 = dataflow_sender_level(sender.level10, frame.width, frame.height, encoder.fps);
  options.constant_bitrate = encoder.rate_control == "cbr";
  options.host = sender.host;
  options.port = sender.port;
  options.payload_type = sender.payload_type;
  if (encoder.num_buffers > 0) {
    options.jobs = std::min<std::uint32_t>(static_cast<std::uint32_t>(encoder.num_buffers),
                                           VideoSender::kMaxJobs);
  }
  options.blocks = &df::runner::block_source();
  options.seen = std::make_shared<VideoSender::Options::Seen>();
  options.colour = colour;
  if (const df::Status refused = VideoSender::check(options)) {
    pipeline_internal::throw_dataflow_not_carried(
        where, {error_codes::kOptionOutOfRange, sender.name,
                std::string("its encoder refuses the camera's frames (") + refused->message + ")"});
  }
  std::string text = sender.name + " (" + std::to_string(frame.width) + "x" +
                     std::to_string(frame.height) +
                     ", num_buffers = " + std::to_string(options.jobs);
  if (encoder.num_buffers > static_cast<int>(options.jobs)) {
    text += ", at most, for " + std::to_string(encoder.num_buffers);
  }
  const auto op = net.add<VideoSender>(sender.name, options);
  return {sender.name, text + ")", op.index, options.seen};
}

std::string dataflow_sender_where(std::span<const DataflowSenderOp> senders, const df::Error& error,
                                  std::string where) {
  for (const DataflowSenderOp& sender : senders) {
    if (sender.op == error.op) {
      where += ": " + sender.name;
    }
  }
  return where;
}

std::uint64_t dataflow_senders_dropped(std::span<const DataflowSenderOp> senders,
                                       const df::SessionReport& report, std::string* text) {
  std::uint64_t all = 0;
  for (const df::LinkReport& link : report.links) {
    for (const DataflowSenderOp& sender : senders) {
      if (link.to_op != sender.op) {
        continue;
      }
      const std::uint64_t unsent = sender.seen->unsent.load(std::memory_order_relaxed);
      const std::uint64_t dropped = std::accumulate(
          std::begin(link.stats.dropped_by), std::end(link.stats.dropped_by), std::uint64_t{0});
      all += dropped + unsent;
      if (text) {
        *text += sender.text + ": " + std::to_string(link.delivered) + " frames encoded, " +
                 std::to_string(unsent) + " of them not sent whole, " + std::to_string(dropped) +
                 " dropped in front of the encoder" +
                 (sender.seen->colour_signalled ? "\n" : ", colour not signalled\n");
      }
    }
  }
  return all;
}
#endif

} // namespace simaai::neat::runtime
