#include "pipeline/runtime/DataflowSender.h"

#include "nodes/common/internal/QueueOptionsAccess.h"
#include "nodes/groups/internal/VideoSenderRawIngress.h"
#include "nodes/io/Input.h"
#include "nodes/io/UdpOutput.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Packetize.h"
#include "pipeline/ErrorCodes.h"

#include <algorithm>
#include <map>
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

} // namespace simaai::neat::runtime
