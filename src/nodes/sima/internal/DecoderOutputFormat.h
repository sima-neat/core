#pragma once

#include "nodes/sima/SimaDecode.h"

namespace simaai::neat::internal {

// False when `raw_output` asks for an `out_format` the decoder cannot write itself.
bool raw_output_format_supported(const SimaDecodeOptions& opt);

} // namespace simaai::neat::internal
