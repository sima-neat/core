#include "nodes/groups/UdpOutputGroupG.h"

#include "nodes/io/UdpOutput.h"
#include "nodes/groups/internal/VideoSenderRawIngress.h"
#include "nodes/sima/internal/SimaEncode.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/H264Packetize.h"
#include "nodes/common/Caps.h"

#include <memory>
#include <vector>

namespace simaai::neat::nodes::groups {

simaai::neat::Graph UdpOutputGroupG(const UdpOutputGroupGOptions& opt) {
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;

  std::string render_fragment = "simaai_sampledemux name=demux "
                                "demux.bbox ! queue ! render.sink_0 "
                                "demux.image ! queue ! render.sink_1 "
                                "neatrender name=render config=\"" +
                                opt.render_config + "\"";
  nodes.push_back(nodes::Custom(render_fragment));

  if (opt.width == 0 || opt.height == 0) {
    // Rendering a shared image can produce a surface the encoder cannot import directly.
    nodes.push_back(nodes::Custom("neatencoderinput"));
    if (opt.width > 0 || opt.height > 0) {
      nodes.push_back(
          nodes::CapsRaw("NV12", opt.width > 0 ? opt.width : -1, opt.height > 0 ? opt.height : -1));
      nodes.push_back(nodes::H264EncodeSima(0, 0, opt.fps, opt.bitrate_kbps));
    } else {
      nodes.push_back(nodes::H264EncodeSima(opt.width, opt.height, opt.fps, opt.bitrate_kbps));
    }
  } else {
    nodes.push_back(internal::VideoSenderRawIngress(opt.width, opt.height, opt.fps));
    nodes.push_back(simaai::neat::internal::SimaEncodeAccess::prepared_input(
        {.fps = opt.fps, .bitrate_kbps = opt.bitrate_kbps}));
  }
  nodes.push_back(nodes::H264Parse());
  nodes.push_back(nodes::H264Packetize(opt.payload_type, opt.config_interval));

  UdpOutputOptions udp_opt;
  udp_opt.host = opt.udp_host;
  udp_opt.port = opt.udp_port;
  udp_opt.sync = opt.udp_sync;
  udp_opt.async = opt.udp_async;
  nodes.push_back(nodes::UdpOutput(udp_opt));

  simaai::neat::Graph graph;
  for (auto& node : nodes) {
    graph.add(std::move(node));
  }
  return graph;
}

} // namespace simaai::neat::nodes::groups
