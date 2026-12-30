#include "pipeline/internal/CapsStringUtil.h"

#include "gst/GstInit.h"
#include "pipeline/EncodedSampleUtil.h"

#include <gst/gst.h>

#include <memory>
#include <string>
#include <string_view>

namespace simaai::neat::pipeline_internal {
namespace {

struct GstCapsUnref {
  void operator()(GstCaps* caps) const {
    if (caps) {
      gst_caps_unref(caps);
    }
  }
};

using GstCapsPtr = std::unique_ptr<GstCaps, GstCapsUnref>;

std::string trim_left(std::string_view value) {
  const std::size_t start = value.find_first_not_of(" \t\r\n");
  if (start == std::string_view::npos) {
    return {};
  }
  return std::string(value.substr(start));
}

} // namespace

std::string caps_media_type(std::string_view caps) {
  std::string caps_string = trim_left(caps);
  if (caps_string.empty()) {
    return {};
  }

  simaai::neat::gst_init_once();
  GstCapsPtr parsed(gst_caps_from_string(caps_string.c_str()));
  if (!parsed || gst_caps_is_empty(parsed.get()) || gst_caps_get_size(parsed.get()) == 0) {
    return {};
  }

  const GstStructure* structure = gst_caps_get_structure(parsed.get(), 0);
  const char* media = structure ? gst_structure_get_name(structure) : nullptr;
  return media ? std::string(media) : std::string();
}

bool valid_input_caps(const std::string& caps) {
  gst_init_once();
  GstCapsPtr parsed(gst_caps_from_string(caps.c_str()));
  if (!parsed || !gst_caps_is_fixed(parsed.get())) {
    return false;
  }
  const std::string_view name = gst_structure_get_name(gst_caps_get_structure(parsed.get(), 0));
  const auto slash = name.find('/');
  return slash != std::string_view::npos && slash != 0 && slash + 1 < name.size();
}

PayloadType payload_type_from_caps_string(std::string_view caps) {
  const std::string media = caps_media_type(caps);
  const PayloadType from_media = payload_type_from_media_type(media);
  if (from_media != PayloadType::Auto) {
    return from_media;
  }
  return caps_to_codec(std::string(caps)) != EncodedSpec::Codec::UNKNOWN ? PayloadType::Encoded
                                                                         : PayloadType::Auto;
}

EncodedSpec::Codec codec_from_gst_caps(const GstCaps* caps) {
  if (!caps || gst_caps_get_size(caps) == 0) {
    return EncodedSpec::Codec::UNKNOWN;
  }
  const GstStructure* structure = gst_caps_get_structure(caps, 0);
  const auto is = [](const char* value, const char* name) {
    return value && g_ascii_strcasecmp(value, name) == 0;
  };
  const char* media = gst_structure_get_name(structure);
  if (is(media, "application/x-rtp")) {
    // H264-SVC and x-encoding-name=H264 are not H264.
    const char* encoding = gst_structure_get_string(structure, "encoding-name");
    return is(encoding, "H264")   ? EncodedSpec::Codec::RTP_H264
           : is(encoding, "H265") ? EncodedSpec::Codec::RTP_H265
                                  : EncodedSpec::Codec::UNKNOWN;
  }
  if (is(media, "video/x-h264")) {
    return EncodedSpec::Codec::H264;
  }
  if (is(media, "video/x-h265")) {
    return EncodedSpec::Codec::H265;
  }
  return is(media, "image/jpeg") ? EncodedSpec::Codec::JPEG : EncodedSpec::Codec::UNKNOWN;
}

} // namespace simaai::neat::pipeline_internal
