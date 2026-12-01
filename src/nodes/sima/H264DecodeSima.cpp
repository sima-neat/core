#include "nodes/sima/H264DecodeSima.h"
#include "nodes/sima/internal/DecoderNextElement.h"

#include "gst/GstHelpers.h"
#include "nodes/sima/internal/DecoderPoolCount.h"
#include "nodes/sima/internal/OptionOutOfRange.h"
#include "pipeline/FormatSpec.h"
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {
namespace {

// Raw video formats by any case, named as in FormatSpec.h (YUV420 and YUV420P name I420).
// Other formats are kept as given.
std::string canonical_out_format(const std::string& format) {
  const FormatTag tag = format_tag_from_string(format);
  return is_raw_video_format(tag) ? format_tag_to_string(tag) : format;
}

} // namespace

H264Decode::H264Decode(int sima_allocator_type, std::string out_format, std::string decoder_name,
                       bool raw_output, std::string next_element, int dec_width, int dec_height,
                       int dec_fps, int num_buffers)
    : sima_allocator_type_(sima_allocator_type), out_format_(canonical_out_format(out_format)),
      decoder_name_(std::move(decoder_name)), raw_output_(raw_output),
      next_element_(std::move(next_element)), dec_width_(dec_width), dec_height_(dec_height),
      dec_fps_(dec_fps), num_buffers_(num_buffers) {
  internal::require_decoder_pool_count("H264Decode: num_buffers", num_buffers_);
  if (raw_output_ && !out_format_.empty() && out_format_ != "NV12" && out_format_ != "I420") {
    internal::throw_option_out_of_range(
        "H264Decode: raw_output supports only NV12 or I420 (or YUV420, YUV420P), got " +
        out_format + "; use raw_output=false to convert on the CPU");
  }
}

std::string H264Decode::backend_fragment(int node_index) const {
  const std::string dec =
      decoder_name_.empty() ? ("n" + std::to_string(node_index) + "_decoder") : decoder_name_;
  const std::string vc = "n" + std::to_string(node_index) + "_videoconvert";
  const std::string cap = "n" + std::to_string(node_index) + "_raw_caps";
  require_tensordecoder("H264Decode::backend_fragment");
  const char* element = "neatdecoder";
  const auto next_element = internal::decoder_next_element_wire_name(next_element_);

  if (raw_output_) {
    std::ostringstream ss;
    ss << element << " name=" << dec << " sima-allocator-type=" << sima_allocator_type_;
    if (!decoder_name_.empty()) {
      ss << " op-buff-name=" << decoder_name_;
    }
    // I420: the decoder converts in its output buffer (see append_decoder_properties).
    if (out_format_ == "I420")
      ss << " dec-fmt=YUV420P zero-copy-output=false";
    else if (out_format_ == "NV12")
      ss << " dec-fmt=NV12";
    if (!next_element.empty()) {
      ss << " next-element=" << next_element;
    }
    if (dec_width_ > 0)
      ss << " dec-width=" << dec_width_;
    if (dec_height_ > 0)
      ss << " dec-height=" << dec_height_;
    if (dec_fps_ > 0)
      ss << " dec-fps=" << dec_fps_;
    if (num_buffers_ > 0)
      ss << " num-buffers=" << num_buffers_;
    return ss.str();
  }

  std::ostringstream caps;
  caps << "video/x-raw(memory:SystemMemory),format="
       << normalize_caps_format_for_media("video/x-raw", out_format_);

  std::ostringstream ss;
  ss << element << " name=" << dec << " sima-allocator-type=" << sima_allocator_type_;
  if (!decoder_name_.empty()) {
    ss << " op-buff-name=" << decoder_name_;
  }
  if (!next_element.empty()) {
    ss << " next-element=" << next_element;
  }
  if (dec_width_ > 0)
    ss << " dec-width=" << dec_width_;
  if (dec_height_ > 0)
    ss << " dec-height=" << dec_height_;
  if (dec_fps_ > 0)
    ss << " dec-fps=" << dec_fps_;
  if (num_buffers_ > 0)
    ss << " num-buffers=" << num_buffers_;
  ss << " ! videoconvert name=" << vc << " ! capsfilter name=" << cap << " caps=\"" << caps.str()
     << "\"";
  return ss.str();
}

std::vector<std::string> H264Decode::element_names(int node_index) const {
  const std::string dec =
      decoder_name_.empty() ? ("n" + std::to_string(node_index) + "_decoder") : decoder_name_;
  if (raw_output_) {
    return {dec};
  }
  return {dec, "n" + std::to_string(node_index) + "_videoconvert",
          "n" + std::to_string(node_index) + "_raw_caps"};
}

OutputSpec H264Decode::output_spec(const OutputSpec& input) const {
  OutputSpec out;
  out.media_type = "video/x-raw";
  out.format = out_format_.empty() ? "NV12" : out_format_;
  if (input.width > 0)
    out.width = input.width;
  if (input.height > 0)
    out.height = input.height;
  if (input.fps_num > 0) {
    out.fps_num = input.fps_num;
    out.fps_den = (input.fps_den > 0) ? input.fps_den : 1;
  }
  out.layout =
      (out.format == "NV12" || out.format == "NV16" || out.format == "I420") ? "Planar" : "HWC";
  out.dtype = "UInt8";
  out.memory = raw_output_ ? "SimaAI" : "SystemMemory";
  out.certainty = SpecCertainty::Hint;
  out.note = "H264Decode output";
  out.byte_size = expected_byte_size(out);
  return out;
}

} // namespace simaai::neat

namespace simaai::neat::nodes {

std::shared_ptr<simaai::neat::Node> H264Decode(int sima_allocator_type, std::string out_format,
                                               std::string decoder_name, bool raw_output,
                                               std::string next_element, int dec_width,
                                               int dec_height, int dec_fps, int num_buffers) {
  return std::make_shared<simaai::neat::H264Decode>(
      sima_allocator_type, std::move(out_format), std::move(decoder_name), raw_output,
      std::move(next_element), dec_width, dec_height, dec_fps, num_buffers);
}

} // namespace simaai::neat::nodes
