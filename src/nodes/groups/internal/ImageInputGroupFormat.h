/**
 * @file
 * @brief SiMa decoder format shared by `ImageInputGroup` and its OutputSpec, so both agree.
 */
#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "nodes/groups/ImageInputGroup.h"

#include <string>

namespace simaai::neat::nodes::groups {

// With `Auto` the decoder gives its native NV12 only as raw output; otherwise it converts to RGB.
inline std::string sima_decoder_format(const ImageInputGroupOptions& opt) {
  const auto& format = opt.output_caps.format;
  return format.empty() ? (opt.sima_decoder.raw_output ? "NV12" : "RGB") : format.str();
}

} // namespace simaai::neat::nodes::groups
