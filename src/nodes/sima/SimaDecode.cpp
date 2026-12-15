#include "nodes/sima/SimaDecode.h"
#include "nodes/sima/internal/DecoderNextElement.h"
#include "nodes/sima/internal/DecoderPoolCount.h"
#include "nodes/sima/internal/DeprecatedDecoderOptions.h"
#include "nodes/sima/internal/JpegOutputFormat.h"
#include "nodes/sima/internal/OptionOutOfRange.h"

#include "gst/GstHelpers.h"

#include <glib.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace simaai::neat {
namespace {

const char* decoder_type_name(SimaDecodeType type) {
  switch (type) {
  case SimaDecodeType::H264:
    return "h264";
  case SimaDecodeType::JPEG:
    return "jpeg";
  case SimaDecodeType::MJPEG:
    return "mjpeg";
  case SimaDecodeType::H265:
    return "h265";
  }
  throw std::invalid_argument("SimaDecode: unsupported decode type");
}

std::string public_output_format(const FormatSpec& format) {
  return format.empty() ? std::string("NV12") : format.str();
}

std::string native_decoder_output_format(const SimaDecodeOptions& opt) {
  const std::string out = public_output_format(opt.out_format);
  if (out == "NV12") {
    return "NV12";
  }
  if (out == "I420") {
    return "YUV420P";
  }
  // 4:2:2 JPEGs decode natively to NV16 in zero-copy output; H.264/H.265 are 4:2:0 only.
  // The copy path keeps decoding to NV12 and converting, because the codec rejects NV16
  // for a 4:2:0 stream.
  if (out == "NV16" && opt.raw_output &&
      (opt.type == SimaDecodeType::JPEG || opt.type == SimaDecodeType::MJPEG)) {
    return "NV16";
  }
  return {};
}

void require_raw_output_format_supported(const SimaDecodeOptions& opt) {
  if (!opt.raw_output || !native_decoder_output_format(opt).empty()) {
    return;
  }
  internal::throw_option_out_of_range(
      "SimaDecode: raw_output supports only NV12 or I420 (or NV16 for JPEG/MJPEG), got " +
      public_output_format(opt.out_format) + "; use raw_output=false to convert on the CPU");
}

// Presets and aliases accepted by the `neatdecoder` `decoder-tuning` property, in lower case.
constexpr std::array<std::string_view, 9> kAcceptedDecoderTunings = {
    "auto",
    "default",
    "low-memory",
    "low_memory",
    "memory",
    "throughput-low-latency",
    "throughput_low_latency",
    "throughput",
    "low-latency-throughput",
};

// Matching ignores ASCII case and surrounding whitespace; the value is not sent to neatdecoder.
void require_decoder_tuning_supported(const SimaDecodeOptions& opt) {
  if (opt.decoder_tuning.empty()) {
    return;
  }
  std::string_view trimmed = opt.decoder_tuning;
  while (!trimmed.empty() && g_ascii_isspace(trimmed.front())) {
    trimmed.remove_prefix(1);
  }
  while (!trimmed.empty() && g_ascii_isspace(trimmed.back())) {
    trimmed.remove_suffix(1);
  }
  std::string lowered(trimmed);
  std::transform(lowered.begin(), lowered.end(), lowered.begin(), g_ascii_tolower);
  if (std::find(kAcceptedDecoderTunings.begin(), kAcceptedDecoderTunings.end(), lowered) !=
      kAcceptedDecoderTunings.end()) {
    return;
  }
  internal::throw_option_out_of_range(
      "SimaDecode: decoder_tuning '" + opt.decoder_tuning +
      "' is not supported; use auto, default, low-memory or throughput-low-latency, or leave it "
      "empty for the decoder default");
}

// Matching ignores ASCII case and surrounding whitespace; returns the canonical text, or "" if
// unset.
std::string canonical_dpb_mode(const SimaDecodeOptions& opt) {
  std::string_view trimmed = opt.dpb_mode;
  while (!trimmed.empty() && g_ascii_isspace(trimmed.front())) {
    trimmed.remove_prefix(1);
  }
  while (!trimmed.empty() && g_ascii_isspace(trimmed.back())) {
    trimmed.remove_suffix(1);
  }
  std::string lowered(trimmed);
  std::transform(lowered.begin(), lowered.end(), lowered.begin(), g_ascii_tolower);
  if (lowered.empty() && opt.dpb_mode.empty()) {
    return lowered;
  }
  if (lowered == "no_reordering") {
    return "no-reordering";
  }
  if (lowered == "normal" || lowered == "no-reordering") {
    return lowered;
  }
  internal::throw_option_out_of_range("SimaDecode: dpb_mode '" + opt.dpb_mode +
                                      "' is not supported; use normal or no-reordering, or leave "
                                      "it empty for the decoder default");
}

// Spellings neatdecoder parses as its throughput-low-latency preset.
bool decoder_tuning_is_throughput_low_latency(const SimaDecodeOptions& opt) {
  std::string_view trimmed = opt.decoder_tuning;
  while (!trimmed.empty() && g_ascii_isspace(trimmed.front())) {
    trimmed.remove_prefix(1);
  }
  while (!trimmed.empty() && g_ascii_isspace(trimmed.back())) {
    trimmed.remove_suffix(1);
  }
  std::string lowered(trimmed);
  std::transform(lowered.begin(), lowered.end(), lowered.begin(), g_ascii_tolower);
  return lowered == "throughput-low-latency" || lowered == "throughput_low_latency" ||
         lowered == "throughput" || lowered == "low-latency-throughput";
}

// An explicit dpb_mode wins; otherwise throughput-low-latency selects no-reordering.
std::string effective_dpb_mode(const SimaDecodeOptions& opt) {
  std::string mode = canonical_dpb_mode(opt);
  if (mode.empty() && decoder_tuning_is_throughput_low_latency(opt)) {
    return "no-reordering";
  }
  return mode;
}

// Matching ignores ASCII case and surrounding whitespace; returns the canonical text, or "" if
// unset.
std::string canonical_sched(const SimaDecodeOptions& opt) {
  std::string_view trimmed = opt.sched;
  while (!trimmed.empty() && g_ascii_isspace(trimmed.front())) {
    trimmed.remove_prefix(1);
  }
  while (!trimmed.empty() && g_ascii_isspace(trimmed.back())) {
    trimmed.remove_suffix(1);
  }
  std::string lowered(trimmed);
  std::transform(lowered.begin(), lowered.end(), lowered.begin(), g_ascii_tolower);
  if (lowered.empty() && opt.sched.empty()) {
    return lowered;
  }
  if (lowered == "realtime") {
    return lowered;
  }
  if (lowered == "non-realtime" || lowered == "non_realtime") {
    return "non-realtime";
  }
  internal::throw_option_out_of_range("SimaDecode: sched '" + opt.sched +
                                      "' is not supported; use realtime or non-realtime, or leave "
                                      "it empty for the decoder default");
}

void append_decoder_properties(std::ostringstream& ss, const SimaDecodeOptions& opt) {
  // I420 requires conversion into the final output planes.
  ss << " zero-copy-output=" << (public_output_format(opt.out_format) == "I420" ? "false" : "true");
  ss << " sima-allocator-type=" << opt.sima_allocator_type;
  ss << " dec-type=" << decoder_type_name(opt.type);
  if (!opt.decoder_name.empty()) {
    ss << " op-buff-name=" << opt.decoder_name;
  }
  const std::string dec_fmt = native_decoder_output_format(opt);
  if (!dec_fmt.empty()) {
    ss << " dec-fmt=" << dec_fmt;
  }
  if (!opt.next_element.empty()) {
    ss << " next-element=" << internal::decoder_next_element_wire_name(opt.next_element);
  }
  if (opt.dec_width > 0) {
    ss << " dec-width=" << opt.dec_width;
  }
  if (opt.dec_height > 0) {
    ss << " dec-height=" << opt.dec_height;
  }
  if (opt.dec_fps > 0) {
    ss << " dec-fps=" << opt.dec_fps;
  }
  if (opt.num_buffers > 0) {
    ss << " num-buffers=" << opt.num_buffers;
  }
  if (opt.input_buffers > 0) {
    ss << " dec-ip-cnt=" << opt.input_buffers;
  }
  const std::string dpb_mode = effective_dpb_mode(opt);
  if (!dpb_mode.empty()) {
    ss << " dpb-mode=" << dpb_mode;
  }
  const std::string sched = canonical_sched(opt);
  if (!sched.empty()) {
    ss << " dec-sched=" << sched;
  }
}

} // namespace

FormatTag internal::jpeg_output_format(std::span<const std::uint8_t> jpeg) {
  if (jpeg.size() < 4 || jpeg[0] != 0xff || jpeg[1] != 0xd8) {
    throw std::invalid_argument("jpeg_output_format: data is not a JPEG");
  }
  // Walk marker segments to the frame header (SOF0-3, SOF9-11) and read its sampling factors.
  for (std::size_t pos = 2; pos + 4 <= jpeg.size() && jpeg[pos] == 0xff;) {
    if (jpeg[pos + 1] == 0xff) { // fill byte before a marker
      ++pos;
      continue;
    }
    const std::uint8_t marker = jpeg[pos + 1];
    if (marker == 0x01 || (marker >= 0xd0 && marker <= 0xd8)) { // TEM, RSTn, SOI: no length
      pos += 2;
      continue;
    }
    const std::size_t length = (std::size_t{jpeg[pos + 2]} << 8) | jpeg[pos + 3];
    const bool sof = (marker >= 0xc0 && marker <= 0xc3) || (marker >= 0xc9 && marker <= 0xcb);
    if (sof && length >= 17 && pos + 2 + length <= jpeg.size() && jpeg[pos + 9] == 3) {
      const std::uint8_t y = jpeg[pos + 11];
      if (jpeg[pos + 14] == 0x11 && jpeg[pos + 17] == 0x11 && (y == 0x22 || y == 0x21)) {
        return y == 0x22 ? FormatTag::NV12 : FormatTag::NV16;
      }
      throw std::invalid_argument("jpeg_output_format: only 4:2:0 and 4:2:2 JPEGs are supported");
    }
    if (marker == 0xda || length < 2) {
      break;
    }
    pos += 2 + length;
  }
  throw std::invalid_argument("jpeg_output_format: no 3-component frame header before scan data");
}

SimaDecode::SimaDecode(SimaDecodeOptions opt) : opt_(std::move(opt)) {
  require_decoder_tuning_supported(opt_);
  (void)canonical_dpb_mode(opt_);
  (void)canonical_sched(opt_);
  require_raw_output_format_supported(opt_);
  internal::require_decoder_pool_count("SimaDecode: num_buffers", opt_.num_buffers);
  internal::require_decoder_pool_count("SimaDecode: input_buffers", opt_.input_buffers);
  if (!opt_.decoder_tuning.empty()) {
    internal::warn_deprecated_decoder_tuning_once();
  }
  if (opt_.memory_opt) {
    internal::warn_deprecated_memory_opt_once();
  }
}

std::string SimaDecode::backend_fragment(int node_index) const {
  require_tensordecoder("SimaDecode::backend_fragment");
  const std::string dec = opt_.decoder_name.empty()
                              ? ("n" + std::to_string(node_index) + "_decoder")
                              : opt_.decoder_name;

  std::ostringstream ss;
  ss << "neatdecoder name=" << dec;
  append_decoder_properties(ss, opt_);
  if (opt_.raw_output) {
    return ss.str();
  }

  const std::string vc = "n" + std::to_string(node_index) + "_videoconvert";
  const std::string cap = "n" + std::to_string(node_index) + "_raw_caps";
  ss << " ! videoconvert name=" << vc << " ! capsfilter name=" << cap << " caps=\""
     << "video/x-raw(memory:SystemMemory),format="
     << normalize_caps_format_for_media("video/x-raw", public_output_format(opt_.out_format))
     << "\"";
  return ss.str();
}

std::vector<std::string> SimaDecode::element_names(int node_index) const {
  const std::string dec = opt_.decoder_name.empty()
                              ? ("n" + std::to_string(node_index) + "_decoder")
                              : opt_.decoder_name;
  if (opt_.raw_output) {
    return {dec};
  }
  return {dec, "n" + std::to_string(node_index) + "_videoconvert",
          "n" + std::to_string(node_index) + "_raw_caps"};
}

OutputSpec SimaDecode::output_spec(const OutputSpec& input) const {
  OutputSpec out;
  out.media_type = "video/x-raw";
  out.format = public_output_format(opt_.out_format);
  if (opt_.dec_width > 0) {
    out.width = opt_.dec_width;
  } else if (input.width > 0) {
    out.width = input.width;
  }
  if (opt_.dec_height > 0) {
    out.height = opt_.dec_height;
  } else if (input.height > 0) {
    out.height = input.height;
  }
  if (opt_.dec_fps > 0) {
    out.fps_num = opt_.dec_fps;
    out.fps_den = 1;
  } else if (input.fps_num > 0) {
    out.fps_num = input.fps_num;
    out.fps_den = (input.fps_den > 0) ? input.fps_den : 1;
  }
  out.layout =
      (out.format == "NV12" || out.format == "NV16" || out.format == "I420") ? "Planar" : "HWC";
  out.dtype = "UInt8";
  out.memory = opt_.raw_output ? "SimaAI" : "SystemMemory";
  out.certainty = SpecCertainty::Hint;
  out.note = "SimaDecode output";
  out.byte_size = expected_byte_size(out);
  return out;
}

} // namespace simaai::neat

namespace simaai::neat::nodes {

std::shared_ptr<simaai::neat::Node> SimaDecode(SimaDecodeOptions opt) {
  return std::make_shared<simaai::neat::SimaDecode>(std::move(opt));
}

} // namespace simaai::neat::nodes
