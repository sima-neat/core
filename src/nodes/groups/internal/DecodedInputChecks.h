/**
 * @file
 * @brief Option checks shared by the decoded live groups (RTSP and HTTP MJPEG) and their
 * OutputSpecs.
 */
#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "contracts/ConfigurationError.h"
#include "nodes/sima/SimaDecode.h"
#include "nodes/sima/internal/DecoderOutputFormat.h"
#include "pipeline/FormatSpec.h"

#include <cstdio>
#include <string>

namespace simaai::neat::nodes::groups::internal {

/// Warn about positive `output_caps` fields that nothing uses while `output_caps.enable` is false.
inline void warn_disabled_output_caps(const char* group, bool width, bool height, bool fps) {
  std::string names;
  const auto note = [&names](bool unused, const char* name) {
    if (unused)
      names += (names.empty() ? "output_caps." : ", output_caps.") + std::string(name);
  };
  note(width, "width");
  note(height, "height");
  note(fps, "fps");
  if (!names.empty()) {
    std::fprintf(stderr,
                 "[WARN] %s: output_caps.enable=false, so these fields are not applied as output "
                 "constraints: %s. Set output_caps.enable=true to apply them or clear the unused "
                 "fields.\n",
                 group, names.c_str());
  }
}

/// Refuse an `out_format` the decoder cannot write, in terms of the group's own options.
inline void require_decoder_output_format(const SimaDecodeOptions& dec, const char* group) {
  if (simaai::neat::internal::raw_output_format_supported(dec))
    return;
  std::string remedy = "Set out_format=NV12 (the default) or I420 to request decoded video.";
  if (is_raw_video_format(dec.out_format.tag)) {
    remedy = "Set decoder_raw_output=false to request CPU conversion to system memory.";
    if (dec.type == SimaDecodeType::MJPEG)
      remedy += " This conversion requires a 4:2:0 MJPEG source.";
  }
  contracts::throw_invalid_option(std::string(group) + ": out_format=" + dec.out_format.str() +
                                  " is incompatible with decoder_raw_output=true. " + remedy);
}

} // namespace simaai::neat::nodes::groups::internal
