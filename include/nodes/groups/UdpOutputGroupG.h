/**
 * @file
 * @ingroup nodes_groups
 * @brief Legacy rendering and H.264 RTP output over UDP.
 *
 * The group expects a paired image and bounding boxes, a renderer configuration,
 * and the sample-demux and render plugins. For new graphs, use `VideoSender` to
 * send video and `MetadataSender` to send metadata separately.
 *
 * @see UdpH264OutputGroup
 */
#pragma once

#include "pipeline/Graph.h"

#include <string>

namespace simaai::neat::nodes::groups {

/**
 * @brief Configuration for `UdpOutputGroupG`.
 *
 * Carries render-stage config, encoder geometry/bitrate, and the UDP destination
 * host/port the group sends to.
 *
 * @ingroup nodes_groups
 */
struct UdpOutputGroupGOptions {
  std::string render_config;          ///< Render-stage configuration string (group-specific).
  int width = 0;                      ///< Encoder input width (0 = inherit from upstream caps).
  int height = 0;                     ///< Encoder input height (0 = inherit from upstream caps).
  int fps = 30;                       ///< Encoder input frame rate.
  int bitrate_kbps = 4000;            ///< Target encoder bitrate in kbps.
  int payload_type = 96;              ///< RTP payload type number.
  int config_interval = 1;            ///< SPS/PPS repeat interval (seconds).
  bool sync_mode = false;             ///< If true, sink elements run in sync (real-time) mode.
  std::string udp_host = "127.0.0.1"; ///< Destination UDP host.
  int udp_port = 5000;                ///< Destination UDP port.
  bool udp_sync = false;              ///< Pass `sync` to the underlying `udpsink` element.
  bool udp_async = false;             ///< Pass `async` to the underlying `udpsink` element.
};

/**
 * @brief Build a Graph that renders, encodes, and sends frames over UDP.
 *
 * Each zero dimension inherits the corresponding input dimension. A supplied
 * dimension constrains the input caps. The group does not resize frames.
 *
 * @deprecated Build an explicit graph with VideoSender and MetadataSender as needed.
 * This legacy group requires the render and sample-demux plugins.
 *
 * @param opt Render, encoder, and UDP-sink configuration.
 * @return The configured `Graph` ready to be `add()`ed to a Graph.
 *
 * @see UdpH264OutputGroup
 * @ingroup nodes_groups
 */
simaai::neat::Graph UdpOutputGroupG(const UdpOutputGroupGOptions& opt);

} // namespace simaai::neat::nodes::groups
