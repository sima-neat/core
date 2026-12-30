/**
 * @file
 * @brief Private adaptive raw ingress for hardware encoding.
 */
#pragma once

#include "builder/Node.h"
#include "builder/OutputSpec.h"

#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace simaai::neat::nodes::groups::internal {

// The input allocation policy and the semantic node must use one identity.
inline constexpr std::string_view kVideoSenderRawIngressDirectKind =
    "VideoSenderRawIngress[direct_nv12]";
inline constexpr std::string_view kVideoSenderRawIngressMaterializeKind =
    "VideoSenderRawIngress[convert_to_nv12]";

inline constexpr std::string_view kNeatEncoderInputLayoutAwareCapability =
    "neatencoder.input-layout-aware";

/**
 * Select the native NV12 semantic route from a stable producer-memory contract.
 * The ingress element still validates actual DMA storage/layout at runtime and
 * forwards compatible allocations by reference.
 *
 * `simaai_layout_aware` is supplied by the plugin capability adapter so this
 * pure policy remains deterministic and independently testable.
 */
bool can_encode_nv12_direct(const OutputSpec& input, bool simaai_layout_aware);

struct VideoSenderRawIngressConfig {
  // Paired zero dimensions follow negotiated input geometry.
  int width;
  int height;
  int fps;
  int fps_den = 1;
  // Empty for newly-authored graphs. Loaded graphs retain the three names
  // already transformed into their serialized fallback fragment.
  std::vector<std::string> fallback_element_names;
  bool require_direct = false;
};

/// Paired zero dimensions follow the input; fixed dimensions must be positive and even for NV12.
inline bool valid_raw_ingress_geometry(int width, int height) {
  return (width == 0 && height == 0) ||
         (width > 0 && width % 2 == 0 && height > 0 && height % 2 == 0);
}

std::shared_ptr<Node> VideoSenderRawIngress(int width, int height, int fps);
std::shared_ptr<Node> VideoSenderRawIngress(VideoSenderRawIngressConfig config);

/// Return the semantic configuration for typed Graph save/load, if applicable.
std::optional<VideoSenderRawIngressConfig> video_sender_raw_ingress_config(const Node& node);

} // namespace simaai::neat::nodes::groups::internal
