/**
 * @file
 * @ingroup nodes_groups
 * @brief `HttpMjpegDecodedInput` - HTTP multipart MJPEG source plus native decode.
 *
 * Source-owned input Graph for HTTP/HTTPS multipart MJPEG streams. The group
 * reads from an HTTP source, frames JPEG parts, and decodes them through the
 * native SiMa decoder path.
 *
 * @see RtspDecodedInput
 * @see SimaDecode
 */
#pragma once

#include "contracts/ContractTypes.h"
#include "nodes/common/MultipartJpegDemux.h"
#include "pipeline/FormatSpec.h"
#include "pipeline/Graph.h"

#include <string>

namespace simaai::neat::nodes::groups {

/**
 * @brief Configuration for `HttpMjpegDecodedInput`.
 *
 * Controls the HTTP source, multipart framing, JPEG parsing, native MJPEG
 * decoder output, and optional tail caps.
 *
 * @ingroup nodes_groups
 */
struct HttpMjpegDecodedInputOptions {
  std::string url;                ///< HTTP/HTTPS multipart MJPEG URL to consume.
  int timeout_seconds = 15;       ///< Blocking HTTP I/O timeout in seconds; `0` disables timeout.
  int retries = 3;                ///< Maximum HTTP retries before failing; `-1` means infinite.
  bool is_live = true;            ///< Mark the HTTP source as live.
  bool do_timestamp = true;       ///< Timestamp outgoing source buffers with stream time.
  std::string user_agent;         ///< Optional HTTP User-Agent override.
  std::string multipart_boundary; ///< Optional multipart boundary override; empty = auto-detect.
  bool multipart_single_stream = false; ///< If true, assume multipart content type is stable.
  bool insert_queue = true;             ///< Insert queues around source/framing and decode.
  bool sync_mode = false;               ///< If true, sink elements run in sync mode.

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
  int dec_width = -1;       ///< Decoded frame width override; `-1` = upstream-defined.
  int dec_height = -1;      ///< Decoded frame height override; `-1` = upstream-defined.
  int dec_fps = -1;         ///< Decoded frame rate override; also fixes missing input caps.
  int num_buffers = -1;     ///< Decoder output buffer pool size override; `-1` = element default.

  bool use_videoconvert = false; ///< Insert `videoconvert` after decode for format adaptation.
  bool use_videoscale = false;   ///< Insert `videoscale` after decode for resolution adaptation.

  /// Optional explicit output caps applied at the group's tail, only when `enable` is true. With
  /// `enable` false, the group prints a warning for a positive width, height or fps.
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

  bool ssl_strict = true; ///< If false, disable strict TLS certificate validation.
  /// Declared source stream FPS; feeds caps repair and decoder FPS. Required (or `dec_fps`)
  /// unless `header_capture` is set: HTTP multipart MJPEG carries no frame rate.
  int source_fps = -1;
  bool use_videorate = false; ///< Insert `videorate` after decode to enforce an output FPS.
  int video_rate_fps = -1;    ///< FPS requested from `videorate`; `-1` = use `source_fps`.

  /// Optional per-frame capture of selected multipart part headers.
  ///
  /// Empty (the default) keeps the existing topology and behavior unchanged. When set, the
  /// selected headers appear in `Sample::attributes` on the decoded frame they arrived with,
  /// and the group rejects construction of transforms whose metadata preservation is not
  /// guaranteed (`use_videoconvert`, `use_videoscale`, `use_videorate`, `extra_fragment`).
  /// Appended to preserve positional aggregate initialization of the pre-existing options.
  ///
  /// @see MultipartHeaderCaptureOptions
  MultipartHeaderCaptureOptions header_capture;
};

/**
 * @brief Build the HTTP MJPEG input Graph: HTTP source, multipart demux, JPEG parse, decode.
 *
 * Typical chain: `souphttpsrc` -> `multipartdemux` -> `jpegparse` -> SiMa
 * native MJPEG decoder -> optional `videoconvert` / `videoscale`.
 *
 * @param opt Configuration (URL, source/framing options, decoder output, caps).
 * @return The configured `Graph` ready to be `add()`ed to a Graph.
 *
 * @see RtspDecodedInput
 * @see SimaDecode
 * @ingroup nodes_groups
 */
simaai::neat::Graph HttpMjpegDecodedInput(const HttpMjpegDecodedInputOptions& opt);

} // namespace simaai::neat::nodes::groups
