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

// A source node that knows, when the Graph is built, the chroma sampling of the JPEG frames it
// emits. The compiler queries it with dynamic_cast to check a following SimaDecode before any
// pipeline is created.
class JpegChromaSource {
public:
  virtual ~JpegChromaSource() = default;

  // The native SimaDecode output of this node's JPEGs (NV12 for 4:2:0, NV16 for 4:2:2), or
  // nothing when the sampling is not known.
  virtual std::optional<FormatTag> jpeg_decoded_format() const = 0;
};

// True when the decoder, configured as SimaDecode configures it for `opt` (a JPEG or MJPEG
// type), refuses JPEG frames whose native output is `sampling` (NV12 for 4:2:0, NV16 for 4:2:2).
// Zero-copy NV12 output needs 4:2:0 frames, and NV16 output needs 4:2:2 frames. False for a
// raw_output format the decoder cannot write, which SimaDecode itself refuses.
bool jpeg_decode_refuses(const SimaDecodeOptions& opt, FormatTag sampling);

} // namespace simaai::neat::internal
