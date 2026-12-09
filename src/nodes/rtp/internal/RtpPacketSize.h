#pragma once

namespace simaai::neat::internal {

/// Largest UDP payload, in bytes, that Neat sends: each RTP packet from its payloaders and each
/// MetadataSender datagram. With the 28 bytes of IPv4 and UDP headers a datagram is 1228 bytes,
/// so it crosses a path whose MTU is 1280, the IPv6 minimum and a common tunnel MTU (CloudEx
/// among them). GStreamer's payloaders default to 1400 bytes: on such a path every full-size
/// packet is lost, and since a keyframe always fills its first packets, a receiver keeps getting
/// small delta frames and never a keyframe it can start decoding from.
inline constexpr int kMaxUdpPayloadBytes = 1200;

} // namespace simaai::neat::internal
