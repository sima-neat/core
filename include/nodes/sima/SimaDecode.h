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
  int dec_width = -1;       ///< Stream width; -1 = from caps. Caps of another width fail.
  int dec_height = -1;      ///< Stream height; -1 = from caps. Caps of another height fail.
  int dec_fps = -1;         ///< Stream rate; -1 = from caps. Caps rounding up to another fail.
  /// Output pool 2..100, decoder caps at 50; <= 0 = element default. Below the stream's minimum
  /// the decoder warns and can stall; dpb_mode "no-reordering" can lower that minimum.
  int num_buffers = -1;
  int input_buffers = -1; ///< Decoder input buffer count: 2..100; <= 0 = element default.
  /// Deprecated, warns once: throughput-low-latency sets dpb_mode no-reordering (see dpb_mode) if
  /// that is empty, other values have no effect. Unknown: misconfig.option_out_of_range.
  std::string decoder_tuning;
  bool memory_opt = false; ///< Deprecated, no effect: warns once when true.
  /// "" = decoder default, "normal", "no-reordering" (the caller's promise of no reordering).
  /// Reordering: progressive H.264 decode order, HEVC any. JPEG, H.264 interlace SPS: normal, warn.
  std::string dpb_mode;
  /// Channel admission: "" = decoder default (non-realtime), "realtime" or "non-realtime".
  std::string sched;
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
  /// @throws NeatError `misconfig.option_out_of_range`: num_buffers or input_buffers above 0 and
  /// outside 2..100, unknown decoder_tuning/dpb_mode/sched, raw_output with unsupported out_format.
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
/// @throws NeatError as the SimaDecode constructor.
std::shared_ptr<simaai::neat::Node> SimaDecode(SimaDecodeOptions opt = {});
} // namespace simaai::neat::nodes
