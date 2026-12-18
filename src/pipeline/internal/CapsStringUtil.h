#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/PayloadType.h"
#include "pipeline/TensorCore.h"

#include <string>
#include <string_view>

typedef struct _GstCaps GstCaps;

namespace simaai::neat::pipeline_internal {

std::string caps_media_type(std::string_view caps);
bool valid_input_caps(const std::string& caps);
PayloadType payload_type_from_caps_string(std::string_view caps);
// Codec of the first caps structure: exact media type and, for RTP, the whole encoding-name.
EncodedSpec::Codec codec_from_gst_caps(const GstCaps* caps);

} // namespace simaai::neat::pipeline_internal
