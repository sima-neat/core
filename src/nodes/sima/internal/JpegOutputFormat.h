#pragma once

#include "pipeline/FormatSpec.h"

#include <cstdint>
#include <optional>
#include <span>

namespace simaai::neat {
struct SimaDecodeOptions;
} // namespace simaai::neat

namespace simaai::neat::internal {

// Native SimaDecode output format for a JPEG frame: NV12 for 4:2:0, NV16 for 4:2:2.
// Throws std::invalid_argument if the data is not a JPEG or uses another sampling.
FormatTag jpeg_output_format(std::span<const std::uint8_t> jpeg);

// A source node that knows its JPEG chroma sampling at build; the compiler finds it with
// dynamic_cast to check a following SimaDecode.
class JpegChromaSource {
public:
  virtual ~JpegChromaSource() = default;

  // The native SimaDecode output of this node's JPEGs (NV12 for 4:2:0, NV16 for 4:2:2), or
  // nothing when the sampling is not known.
  virtual std::optional<FormatTag> jpeg_decoded_format() const = 0;
};

// True when a JPEG SimaDecode with `opt` refuses frames of `sampling` (NV12 = 4:2:0, NV16 =
// 4:2:2). False for a raw_output format the decoder cannot write; SimaDecode refuses that itself.
bool jpeg_decode_refuses(const SimaDecodeOptions& opt, FormatTag sampling);

} // namespace simaai::neat::internal
