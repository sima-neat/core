// src/pipeline/EncodedSampleUtil.cpp
#include "pipeline/EncodedSampleUtil.h"

#include "pipeline/Tensor.h"
#include "pipeline/internal/TensorMath.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string_view>

namespace simaai::neat {
using pipeline_internal::lower_copy;
namespace {

const char* short_tag_for_codec(simaai::neat::EncodedSpec::Codec codec) {
  switch (codec) {
  case simaai::neat::EncodedSpec::Codec::H264:
    return "H264";
  case simaai::neat::EncodedSpec::Codec::H265:
    return "H265";
  case simaai::neat::EncodedSpec::Codec::RTP_H264:
    return "RTP_H264";
  case simaai::neat::EncodedSpec::Codec::RTP_H265:
    return "RTP_H265";
  case simaai::neat::EncodedSpec::Codec::JPEG:
    return "JPEG";
  case simaai::neat::EncodedSpec::Codec::UNKNOWN:
  default:
    return "";
  }
}

// True when lower-cased caps have the field `encoding-name` with exactly this value, typed or
// quoted as gst_caps_to_string() writes it. x-encoding-name and H264-SVC do not count.
bool rtp_encoding_is(const std::string& caps, std::string_view name) {
  constexpr std::string_view field = "encoding-name";
  const auto skip_spaces = [&](std::size_t at) {
    while (at < caps.size() && std::isspace(static_cast<unsigned char>(caps[at]))) {
      ++at;
    }
    return at;
  };
  bool quoted = false;
  for (std::size_t i = 0; i < caps.size(); ++i) {
    if (caps[i] == '\\') {
      ++i;
    } else if (caps[i] == '"') {
      quoted = !quoted;
    } else if (!quoted && caps.compare(i, field.size(), field) == 0) {
      std::size_t start = i;
      while (start > 0 && std::isspace(static_cast<unsigned char>(caps[start - 1]))) {
        --start;
      }
      std::size_t at = skip_spaces(i + field.size());
      if ((start > 0 && caps[start - 1] != ',' && caps[start - 1] != ';') || at >= caps.size() ||
          caps[at] != '=') {
        continue;
      }
      at = skip_spaces(at + 1);
      if (caps.compare(at, 8, "(string)") == 0) {
        at = skip_spaces(at + 8);
      }
      const bool value_quoted = at < caps.size() && caps[at] == '"';
      at += value_quoted ? 1 : 0;
      if (caps.compare(at, name.size(), name) != 0) {
        return false;
      }
      at += name.size();
      if (value_quoted && (at >= caps.size() || caps[at++] != '"')) {
        return false;
      }
      at = skip_spaces(at);
      return at == caps.size() || caps[at] == ',' || caps[at] == ';';
    }
  }
  return false;
}

} // namespace

simaai::neat::EncodedSpec::Codec caps_to_codec(const std::string& caps_string) {
  const std::string caps = lower_copy(caps_string);
  const bool is_rtp = (caps.find("application/x-rtp") != std::string::npos);
  if (is_rtp && rtp_encoding_is(caps, "h264")) {
    return simaai::neat::EncodedSpec::Codec::RTP_H264;
  }
  if (is_rtp && rtp_encoding_is(caps, "h265")) {
    return simaai::neat::EncodedSpec::Codec::RTP_H265;
  }
  if (caps.find("video/x-h264") != std::string::npos) {
    return simaai::neat::EncodedSpec::Codec::H264;
  }
  if (caps.find("video/x-h265") != std::string::npos) {
    return simaai::neat::EncodedSpec::Codec::H265;
  }
  if (caps.find("image/jpeg") != std::string::npos) {
    return simaai::neat::EncodedSpec::Codec::JPEG;
  }
  return simaai::neat::EncodedSpec::Codec::UNKNOWN;
}

Sample make_encoded_sample(std::vector<uint8_t> bytes, std::string caps_string, int64_t pts_ns,
                           int64_t dts_ns, int64_t duration_ns) {
  if (bytes.empty()) {
    throw std::invalid_argument("make_encoded_sample: bytes are empty");
  }
  if (caps_string.empty()) {
    throw std::invalid_argument("make_encoded_sample: caps_string is empty");
  }

  Sample out;
  out.kind = SampleKind::TensorSet;
  out.payload_type = PayloadType::Encoded;
  out.caps_string = std::move(caps_string);
  out.pts_ns = pts_ns;
  out.dts_ns = dts_ns;
  out.duration_ns = duration_ns;

  auto holder = std::make_shared<std::vector<uint8_t>>(std::move(bytes));

  simaai::neat::Tensor tensor;
  tensor.storage =
      simaai::neat::make_cpu_external_storage(holder->data(), holder->size(), holder, true);
  tensor.device = {simaai::neat::DeviceType::CPU, 0};
  tensor.read_only = true;
  tensor.byte_offset = 0;
  tensor.dtype = TensorDType::UInt8;
  tensor.layout = TensorLayout::Unknown;
  tensor.shape = {static_cast<int64_t>(holder->size())};
  tensor.strides_bytes = {1};
  tensor.semantic.encoded = simaai::neat::EncodedSpec{};
  tensor.semantic.encoded->codec = caps_to_codec(out.caps_string);

  const char* tag = short_tag_for_codec(tensor.semantic.encoded->codec);
  if (tag && *tag) {
    out.payload_tag = tag;
  }

  out.tensors = TensorList{std::move(tensor)};
  return out;
}

} // namespace simaai::neat
