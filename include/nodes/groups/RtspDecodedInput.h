/**
 * @file
 * @ingroup nodes_groups
 * @brief `RtspDecodedInput` - RTSP source plus depacketize/parse plus hardware decode.
 *
 * The "live camera" preset: pulls an encoded stream from an `rtsp://` URL,
 * depacketizes and parses it, and runs SiMa hardware decode to emit raw frames
 * for downstream Nodes. H.264 is the default path for source compatibility.
 *
 * @see RtspEncodedInput
 * @see VideoInputGroup
 * @see ImageInputGroup
 * @see SimaDecode
 */
#pragma once

#include "pipeline/Graph.h"
#include "contracts/ContractTypes.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "pipeline/FormatSpec.h"

#include <string>

namespace simaai::neat::nodes::groups {

/**
 * @brief Configuration for `RtspDecodedInput`.
 *
 * Controls the RTSP source, codec-specific depacketize/parse stage, and SiMa
 * hardware-decoder output configuration. Defaults preserve the existing H.264
 * behavior.
 *
 * @ingroup nodes_groups
 */
struct RtspDecodedInputOptions {
  std::string url;      ///< `rtsp://` URL to consume.
  int latency_ms = 200; ///< Jitter-buffer latency in milliseconds.
  bool tcp = true;      ///< If true, request the RTSP TCP transport.
  /// RTP payload type filter, independent of codec. `-1` selects the codec
  /// default, `0` disables payload filtering, `> 0` selects an exact RTP
  /// payload.
  int payload_type = -1;
  int h264_parse_config_interval =
      -1;                   ///< SPS/PPS reinjection interval for the H.264 parser (-1 = default).
  int h264_fps = -1;        ///< Expected FPS injected into the parser caps (-1 = unspecified).
  int h264_width = -1;      ///< Expected width injected into the parser caps (-1 = unspecified).
  int h264_height = -1;     ///< Expected height injected into the parser caps (-1 = unspecified).
  bool insert_queue = true; ///< Insert a queue between depayloader and parser.
  bool sync_mode = false;   ///< If true, sink elements run in sync (real-time) mode.
  bool auto_caps_from_stream =
      true; ///< Try to derive caps automatically from the live stream, including RTSP MJPEG FPS.
  int fallback_h264_fps = -1;    ///< Fallback FPS used if H.264 auto-caps fails.
  int fallback_h264_width = -1;  ///< Fallback width used if auto-caps fails.
  int fallback_h264_height = -1; ///< Fallback height used if auto-caps fails.

  int sima_allocator_type = 2; ///< SiMa allocator type for decoder output buffers.
  /// Pixel format of the decoded frames. The decoder writes NV12, I420, and NV16 for 4:2:2 MJPEG;
  /// another raw video format needs `decoder_raw_output = false`.
  FormatSpec out_format = FormatTag::NV12;
  std::string decoder_name; ///< Optional element instance name for the decoder.
  /// Deliver the decoder's own output. Set to false to convert to `out_format` on the CPU, in
  /// system memory; for MJPEG this needs a 4:2:0 source. If true and the decoder cannot write
  /// `out_format`, the group raises `misconfig.option_out_of_range`.
  bool decoder_raw_output = true;
  std::string
      decoder_next_element; ///< Optional output consumer ("DSP" or "CPU") for `neatdecoder`.

  bool use_videoconvert = false; ///< Insert `videoconvert` after decode for format adaptation.
  bool use_videoscale = false;   ///< Insert `videoscale` after decode for resolution adaptation.

  /// Optional explicit output caps applied at the group's tail, only when `enable` is true. With
  /// `enable` false, the group prints a warning for a positive width, height or fps that it does
  /// not use. RTSP MJPEG uses width and height as the decoder size unless `use_videoscale` or the
  /// matching `dec_width` / `dec_height` is set, and fps as the decoder rate unless `source_fps`
  /// or `dec_fps` is set.
  struct OutputCaps {
    bool enable = false; ///< If false, only `use_videorate` adds caps (the rate alone).
    FormatSpec format = FormatTag::NV12; ///< Pixel format the group should advertise.
    int width = -1;                      ///< Output width (-1 = leave unspecified).
    int height = -1;                     ///< Output height (-1 = leave unspecified).
    int fps = -1;                        ///< Output frame rate (-1 = leave unspecified).
    simaai::neat::CapsMemory memory = simaai::neat::CapsMemory::Any; ///< Buffer memory domain.
  } output_caps; ///< Optional explicit output caps applied at the group's tail.

  /// Optional raw GStreamer fragment inserted into the group (advanced use).
  std::string extra_fragment;

  RtspCodec codec =
      RtspCodec::H264;         ///< RTSP codec path to build. Default preserves H.264 behavior.
  bool drop_on_latency = true; ///< Ask `rtspsrc` to drop late buffers instead of stalling.
  std::string buffer_mode;     ///< Optional `rtspsrc` buffer-mode value; empty = default.
  int mjpeg_payload_type = 26; ///< Deprecated; use `payload_type`. RTP payload type for MJPEG.
  int dec_width = -1;          ///< Decoded frame width override; `-1` = upstream-defined.
  int dec_height = -1;         ///< Decoded frame height override; `-1` = upstream-defined.
  int dec_fps = -1; ///< Decoded frame rate override; for MJPEG also a missing-caps FPS fallback.
  int num_buffers = -1; ///< Decoder output buffer pool size override; `-1` = element default.
  int source_fps = -1;  ///< Declared source stream FPS; feeds source caps and decoder FPS when set.
  bool use_videorate = false; ///< Insert `videorate` after decode to enforce an output FPS.
  int video_rate_fps = -1; ///< FPS requested from `videorate`; `-1` = use the resolved source FPS.

  int decoder_input_buffers = -1;  ///< Decoder input buffer count override; `-1` = element default.
  std::string decoder_tuning;      ///< Optional native decoder tuning; accepted values and
                                   ///< errors as for `SimaDecodeOptions::decoder_tuning`.
  bool decoder_memory_opt = false; ///< If true, enable the decoder memory-optimized path.
  int reconnect_interval_sec =
      0; ///< Seconds without media before retrying; zero disables automatic reconnect.
  int reconnect_attempts = -1; ///< Retries per outage; -1 is unlimited, 0 only reports the loss.
};

/**
 * @brief Build the live-RTSP input Graph: source, depayload+parse, hardware decode.
 *
 * Typical H.264 chain: `RtspEncodedInput(H264)` -> `SimaDecode(H264)`.
 * Typical H.265 chain: `RtspEncodedInput(H265)` -> `SimaDecode(H265)`.
 * Typical MJPEG chain: `RtspEncodedInput(MJPEG)` -> `SimaDecode(MJPEG)`.
 *
 * @param opt Configuration (URL, transport, parser fallback caps, decoder output).
 * @return The configured `Graph` ready to be `add()`ed to a Graph.
 *
 * @see RtspEncodedInput
 * @see SimaDecode
 * @ingroup nodes_groups
 */
simaai::neat::Graph RtspDecodedInput(const RtspDecodedInputOptions& opt);

} // namespace simaai::neat::nodes::groups
