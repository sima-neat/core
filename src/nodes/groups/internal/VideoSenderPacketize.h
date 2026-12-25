#pragma once

#include "builder/Node.h"

#include <optional>

namespace simaai::neat::nodes::groups::internal {

/// The RTP payload type of the H.265 packetizer that `groups::VideoSender` makes; none for any
/// other Node.
std::optional<int> h265_packetize_payload_type(const Node& node);

} // namespace simaai::neat::nodes::groups::internal
