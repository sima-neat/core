/**
 * @file
 * @ingroup nodes_rtp
 * @brief `H264CapsFixup` Node — fills in a missing frame rate or frame size in H.264 caps.
 *
 * Some RTP sources produce H.264 caps without a frame rate or frame size, which downstream
 * stages need. Insert this Node after `H264Depacketize`; in front of it there are no H.264
 * caps yet and the Node does nothing.
 */
#pragma once

#include "builder/Node.h"

#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/**
 * @brief Helper Node that fills in missing H.264 caps fields.
 *
 * Place after `H264Depacketize`. Fallback width and height fill only undeclared fields. The frame
 * rate is the first of these that exists:
 * - the stream's, if it is a whole number (30000/1001 counts as missing);
 * - the SDP's, rounded, unless it is more than 0.1 from a whole number;
 * - the fallback (default 30), if positive;
 * - the rate measured from buffer timestamps. It is written at about the sixth frame as a caps
 *   change, which fixed caps filters and `matroskamux` refuse; set a fallback to avoid it.
 *
 * Without `H264Depacketize` in front, the measured rate also replaces the fallback.
 *
 * @ingroup nodes_rtp
 */
class H264CapsFixup final : public Node {
public:
  /// Construct with fallback framerate and frame geometry to inject when missing.
  H264CapsFixup(int fallback_fps, int fallback_width, int fallback_height);

  /// Type label for this Node kind.
  std::string kind() const override {
    return "H264CapsFixup";
  }
  /// Whether the Node negotiates static or dynamic caps.
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  /// GStreamer fragment this Node emits.
  std::string backend_fragment(int node_index) const override;
  /// Deterministic element names this Node will create.
  std::vector<std::string> element_names(int node_index) const override;

  /// Fallback framerate, in frames per second.
  int fallback_fps() const {
    return fallback_fps_;
  }
  /// Fallback frame width, in pixels.
  int fallback_width() const {
    return fallback_width_;
  }
  /// Fallback frame height, in pixels.
  int fallback_height() const {
    return fallback_height_;
  }

private:
  int fallback_fps_ = 30;
  int fallback_width_ = 1280;
  int fallback_height_ = 720;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {

/// Convenience factory for an `H264CapsFixup` Node.
std::shared_ptr<simaai::neat::Node> H264CapsFixup(int fallback_fps = 30, int fallback_width = 1280,
                                                  int fallback_height = 720);

} // namespace simaai::neat::nodes
