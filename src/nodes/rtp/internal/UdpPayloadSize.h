#pragma once

namespace simaai::neat::internal {

/// Largest UDP payload Neat sends (RTP packets and MetadataSender datagrams). With IPv4+UDP
/// headers it fits a 1280-byte path MTU; GStreamer's 1400 default loses keyframes there.
inline constexpr int kMaxUdpPayloadBytes = 1200;

} // namespace simaai::neat::internal
