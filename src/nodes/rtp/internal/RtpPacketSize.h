#pragma once

namespace simaai::neat::internal {

/// Largest RTP packet Neat's video packetizers send. With IPv4+UDP headers it fits a
/// 1280-byte path MTU; GStreamer's 1400 default loses keyframes there.
inline constexpr int kDefaultRtpPacketBytes = 1200;

} // namespace simaai::neat::internal
