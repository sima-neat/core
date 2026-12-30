/**
 * @file
 * @ingroup nodes_groups
 * @brief `RtspEncodedInput` - RTSP source plus codec-specific depacketize/parse.
 *
 * Source-owned input Graph for RTSP streams. The group emits parsed encoded
 * frames suitable for `SimaDecode`, video sender paths, or app-level encoded
 * sample handoff.
 */
#pragma once

#include "pipeline/Graph.h"
#include "nodes/groups/RtspCodec.h"

#include <string>

namespace simaai::neat::nodes::groups {

/**
 * @brief Configuration for `RtspEncodedInput`.
 *
 * Controls the RTSP source and codec-specific RTP depayloading/parsing before
 * encoded frames leave the group.
 *
 * @ingroup nodes_groups
 */
struct RtspEncodedInputOptions {
  std::string url;                   ///< `rtsp://` URL to consume.
  RtspCodec codec = RtspCodec::H264; ///< Encoded RTSP path to build.

  int latency_ms = 200;        ///< Jitter-buffer latency in milliseconds.
  bool tcp = true;             ///< If true, request the RTSP TCP transport.
  bool drop_on_latency = true; ///< Ask `rtspsrc` to drop late buffers instead of stalling.
  std::string buffer_mode;     ///< Optional `rtspsrc` buffer-mode value; empty = default.
  bool insert_queue = true;    ///< Insert queues around depacketize/parse.
  bool sync_mode = false;      ///< If true, sink elements run in sync (real-time) mode.
  int h264_payload_type = 96;  ///< Deprecated; use `payload_type`. RTP payload type for H.264.
  int mjpeg_payload_type = 26; ///< Deprecated; use `payload_type`. RTP payload type for MJPEG.
  int h264_parse_config_interval =
      -1;               ///< SPS/PPS reinjection interval for H.264 parser (-1 = default).
  int h264_fps = -1;    ///< Expected H.264 FPS injected into parser caps (-1 = unspecified).
  int h264_width = -1;  ///< Expected H.264 width injected into parser caps (-1 = unspecified).
  int h264_height = -1; ///< Expected H.264 height injected into parser caps (-1 = unspecified).
  /// Fill in H.264 caps that the stream does not declare. Also off when `source_fps` or `h264_fps`
  /// is set together with `h264_width` and `h264_height`. When off, an H.264 stream must declare
  /// exactly the configured rate and size, or no frame passes.
  bool auto_caps_from_stream = true;
  /// H.264 frame rate to use when neither the stream nor the SDP gives a usable one; set it to the
  /// source's real rate. `source_fps` or `h264_fps`, when set, takes its place. With none of the
  /// three, a missing rate is measured and written at about the sixth frame, as a caps change in
  /// the running stream. `H264CapsFixup` describes the full order.
  int fallback_h264_fps = -1;
  int fallback_h264_width = -1;  ///< Fallback H.264 width used if auto-caps fails.
  int fallback_h264_height = -1; ///< Fallback H.264 height used if auto-caps fails.
  int source_fps =
      -1; ///< Declared source stream FPS for codec caps repair (-1 = use legacy FPS fields).
  /// RTP payload type filter, independent of codec. `-1` selects the codec
  /// default, `0` disables payload filtering, `> 0` selects an exact RTP
  /// payload. Takes precedence over the deprecated per-codec fields above.
  int payload_type = -1;
  int reconnect_interval_sec =
      0; ///< Seconds without media before retrying; zero disables automatic reconnect.
  int reconnect_attempts = -1; ///< Retries per outage; -1 is unlimited, 0 only reports the loss.
};

/**
 * @brief Build the live-RTSP encoded input Graph.
 *
 * H.264 chain: `rtspsrc` -> RTP H.264 depay/parse -> optional H.264 caps fixup.
 * H.265 chain: `rtspsrc` -> RTP H.265 depay/parse.
 * MJPEG chain: `rtspsrc` -> RTP JPEG depay -> `jpegparse`.
 *
 * @param opt Configuration for source, transport, queueing, and codec framing.
 * @return Configured `Graph` ready to be `add()`ed to another Graph.
 *
 * @see RtspDecodedInput
 * @see SimaDecode
 * @ingroup nodes_groups
 */
simaai::neat::Graph RtspEncodedInput(const RtspEncodedInputOptions& opt);

} // namespace simaai::neat::nodes::groups
