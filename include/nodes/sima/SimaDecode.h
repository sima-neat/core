/**
 * @file
 * @ingroup nodes_sima
 * @brief `SimaDecode` Node - native SiMa hardware decoder for encoded frames.
 */
#pragma once

#include "builder/Node.h"
#include "builder/OutputSpec.h"
#include "pipeline/FormatSpec.h"

#include <memory>
#include <string>
#include <vector>

namespace simaai::neat {

/// Encoded media type decoded by `SimaDecode`.
enum class SimaDecodeType {
  H264 = 0,    ///< H.264 elementary stream.
  AVC = H264,  ///< Alias for H.264.
  JPEG = 1,    ///< Single JPEG frame.
  MJPEG = 2,   ///< JPEG-frame video stream after framing/depacketization.
  H265 = 3,    ///< H.265/HEVC Main 8-bit 4:2:0 elementary stream.
  HEVC = H265, ///< Alias for H.265.
};

/**
 * @brief Configuration for `SimaDecode`.
 *
 * The node wraps `neatdecoder`. It receives encoded frames and emits raw video,
 * normally NV12 in SiMaAI memory for downstream CVU/MLA stages.
 */
struct SimaDecodeOptions {
  SimaDecodeType type = SimaDecodeType::H264; ///< Encoded input type.
  int sima_allocator_type = 2;                ///< SiMa allocator type for decoder output buffers.
  FormatSpec out_format = FormatTag::NV12;    ///< Raw output pixel format.
  std::string decoder_name;                   ///< Decoder element name override; empty = auto-pick.
  bool raw_output = true;   ///< If true, emit decoder-native raw buffers directly.
  std::string next_element; ///< Optional output consumer ("DSP" or "CPU"). Legacy "CVU"/"APU" work.
  int dec_width = -1;       ///< Decoded frame width override; `-1` = upstream-defined.
  int dec_height = -1;      ///< Decoded frame height override; `-1` = upstream-defined.
  int dec_fps = -1;         ///< Decoded frame rate override; `-1` = upstream-defined.
  int num_buffers = -1;     ///< Output buffer pool size override; `-1` = element default, sized
                            ///< from the stream. An explicit count must cover the stream's
                            ///< decoded picture buffer (its H.264 level) plus the pictures the
                            ///< decoder keeps in flight; below that the decoder warns, and the
                            ///< run fails with `misconfig.option_out_of_range` once it has
                            ///< taken in that many frames and delivered none for 3 s.
  int input_buffers = -1;   ///< Decoder input buffer count override; `-1` = element default.
  std::string decoder_tuning; ///< Optional native decoder tuning. Canonical presets: "auto",
                              ///< "default", "low-memory" and "throughput-low-latency"; the
                              ///< decoder's aliases ("low_memory", "memory", "throughput",
                              ///< "throughput_low_latency", "low-latency-throughput") are also
                              ///< accepted. Matching ignores ASCII case and surrounding
                              ///< whitespace, and the value is forwarded as written. Empty =
                              ///< decoder default (property omitted). Any other value makes
                              ///< construction throw `NeatError` with
                              ///< `misconfig.option_out_of_range`.
  bool memory_opt = false;    ///< If true, enable the decoder memory-optimized path.
};

/**
 * @brief Hardware-accelerated native decoder node.
 *
 * Use this for encoded streams that should be decoded by the SiMa native decoder.
 * Deprecated `H264Decode` remains available as the compatibility H.264 wrapper.
 *
 * @ingroup nodes_sima
 */
class SimaDecode final : public Node, public OutputSpecProvider {
public:
  explicit SimaDecode(SimaDecodeOptions opt = {});

  std::string kind() const override {
    return "SimaDecode";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Dynamic;
  }

  std::string backend_fragment(int node_index) const override;
  std::vector<std::string> element_names(int node_index) const override;
  OutputSpec output_spec(const OutputSpec& input) const override;

  const SimaDecodeOptions& options() const {
    return opt_;
  }

private:
  SimaDecodeOptions opt_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for a native `SimaDecode` node.
std::shared_ptr<simaai::neat::Node> SimaDecode(SimaDecodeOptions opt = {});
} // namespace simaai::neat::nodes
