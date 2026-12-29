#pragma once

namespace simaai::neat::internal {

/// Scheduler element that packetizes JPEG frames as RTP/JPEG and sends them over UDP.
inline constexpr const char* kJpegRtpUdpSinkFactory = "neatjpegudpsink";

} // namespace simaai::neat::internal
