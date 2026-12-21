#include "nodes/groups/GroupOutputSpec.h"

#include "contracts/ConfigurationError.h"
#include "nodes/groups/internal/ImageInputGroupFormat.h"
#include "nodes/groups/internal/ProducibleOutputCaps.h"
#include "nodes/groups/internal/RtspCodecMapping.h"
#include "nodes/groups/internal/VideoInputSourceFps.h"
#include "nodes/sima/SimaDecode.h"
#include "pipeline/PayloadType.h"

namespace simaai::neat::nodes::groups {
namespace {

OutputSpec from_caps(const std::string& format, int width, int height, int fps,
                     simaai::neat::CapsMemory memory, const char* note, SpecCertainty certainty) {
  OutputSpec out;
  out.media_type = "video/x-raw";
  out.format = format;
  out.width = width;
  out.height = height;
  out.fps_num = fps;
  out.fps_den = (fps > 0) ? 1 : 1;
  out.memory = (memory == simaai::neat::CapsMemory::SystemMemory) ? "SystemMemory" : "Any";
  out.dtype = "UInt8";
  if (out.format == "RGB" || out.format == "BGR")
    out.layout = "HWC";
  if (out.format == "GRAY8")
    out.layout = "HW";
  if (out.format == "NV12" || out.format == "NV16" || out.format == "I420")
    out.layout = "Planar";
  out.certainty = certainty;
  out.note = note ? note : "";
  out.byte_size = expected_byte_size(out);
  return out;
}

OutputSpec with_fps(OutputSpec out, int fps, const char* note) {
  out.fps_num = fps;
  out.fps_den = 1;
  if (note) {
    out.note = note;
  }
  return out;
}

OutputSpec apply_raw_caps(OutputSpec out, const simaai::neat::FormatSpec& format, int width,
                          int height, int fps, simaai::neat::CapsMemory memory, const char* note) {
  // A changed spatial contract invalidates the decoder's cached estimate.
  // Preserve existing hints for no-op caps and cadence/memory-only overrides.
  if ((!format.empty() && format.str() != out.format) || (width > 0 && width != out.width) ||
      (height > 0 && height != out.height)) {
    out.byte_size = 0;
  }
  out.media_type = "video/x-raw";
  if (!format.empty())
    out.format = format;
  if (width > 0)
    out.width = width;
  if (height > 0)
    out.height = height;
  if (fps > 0) {
    out.fps_num = fps;
    out.fps_den = 1;
  }
  if (memory == simaai::neat::CapsMemory::SystemMemory)
    out.memory = "SystemMemory";
  out.dtype = "UInt8";
  if (out.format == "RGB" || out.format == "BGR")
    out.layout = "HWC";
  if (out.format == "GRAY8")
    out.layout = "HW";
  if (out.format == "NV12" || out.format == "NV16" || out.format == "I420")
    out.layout = "Planar";
  out.certainty = SpecCertainty::Derived;
  if (note)
    out.note = note;
  out.byte_size = expected_byte_size(out);
  return out;
}

int h264_dec_fps(const RtspDecodedInputOptions& opt) {
  if (opt.source_fps > 0)
    return opt.source_fps;
  if (opt.h264_fps > 0)
    return opt.h264_fps;
  if (opt.dec_fps > 0)
    return opt.dec_fps;
  return opt.fallback_h264_fps;
}

int mjpeg_dec_fps(const RtspDecodedInputOptions& opt) {
  if (opt.source_fps > 0)
    return opt.source_fps;
  if (opt.dec_fps > 0)
    return opt.dec_fps;
  return opt.output_caps.fps;
}

int h265_dec_fps(const RtspDecodedInputOptions& opt) {
  return (opt.source_fps > 0) ? opt.source_fps : opt.dec_fps;
}

int encoded_h264_fps(const RtspEncodedInputOptions& opt) {
  if (opt.source_fps > 0)
    return opt.source_fps;
  if (opt.h264_fps > 0)
    return opt.h264_fps;
  return opt.fallback_h264_fps;
}

int decoded_tail_fps(const RtspDecodedInputOptions& opt, int source_fps) {
  if (!opt.use_videorate)
    return opt.output_caps.fps;
  return (opt.video_rate_fps > 0) ? opt.video_rate_fps : source_fps;
}

int http_mjpeg_dec_fps(const HttpMjpegDecodedInputOptions& opt) {
  if (opt.source_fps > 0)
    return opt.source_fps;
  return opt.dec_fps;
}

int http_mjpeg_tail_fps(const HttpMjpegDecodedInputOptions& opt, int source_fps) {
  if (!opt.use_videorate)
    return opt.output_caps.fps;
  return (opt.video_rate_fps > 0) ? opt.video_rate_fps : source_fps;
}

simaai::neat::SimaDecodeOptions http_mjpeg_decoder_options(const HttpMjpegDecodedInputOptions& opt,
                                                           int source_fps) {
  simaai::neat::SimaDecodeOptions dec;
  dec.type = simaai::neat::SimaDecodeType::MJPEG;
  dec.sima_allocator_type = opt.sima_allocator_type;
  dec.out_format = opt.out_format;
  dec.decoder_name = opt.decoder_name;
  dec.raw_output = opt.decoder_raw_output;
  dec.next_element = opt.decoder_next_element;
  dec.dec_width = opt.dec_width;
  dec.dec_height = opt.dec_height;
  dec.dec_fps = source_fps;
  dec.num_buffers = opt.num_buffers;
  return dec;
}

OutputSpec http_mjpeg_decoder_spec(const simaai::neat::SimaDecodeOptions& dec) {
  simaai::neat::SimaDecode decoder(dec);
  OutputSpec out = decoder.output_spec({});
  out.note = "HttpMjpegDecodedInput (hint)";
  return out;
}

simaai::neat::SimaDecodeOptions rtsp_decoder_options(const RtspDecodedInputOptions& opt,
                                                     int source_fps) {
  simaai::neat::SimaDecodeOptions dec;
  dec.type = sima_decode_type(opt.codec, "RtspDecodedInputOutputSpec");
  dec.sima_allocator_type = opt.sima_allocator_type;
  dec.out_format = opt.out_format;
  dec.decoder_name = opt.decoder_name;
  dec.raw_output = opt.decoder_raw_output;
  dec.next_element = opt.decoder_next_element;
  dec.dec_width = (opt.codec == RtspCodec::H264)
                      ? h264_dec_width(opt)
                      : ((opt.codec == RtspCodec::H265) ? opt.dec_width : mjpeg_dec_width(opt));
  dec.dec_height = (opt.codec == RtspCodec::H264)
                       ? h264_dec_height(opt)
                       : ((opt.codec == RtspCodec::H265) ? opt.dec_height : mjpeg_dec_height(opt));
  dec.dec_fps = source_fps;
  dec.num_buffers = opt.num_buffers;
  return dec;
}

OutputSpec rtsp_decoder_spec(const RtspDecodedInputOptions& opt,
                             const simaai::neat::SimaDecodeOptions& dec, int source_fps) {
  simaai::neat::SimaDecode decoder(dec);
  OutputSpec out = decoder.output_spec(
      RtspEncodedInputOutputSpec(encoded_options_from_decoded(opt, source_fps)));
  out.note = "RtspDecodedInput (hint)";
  return out;
}

} // namespace

OutputSpec HttpMjpegDecodedInputOutputSpec(const HttpMjpegDecodedInputOptions& opt) {
  const auto& c = opt.output_caps;
  const int source_fps = http_mjpeg_dec_fps(opt);
  const simaai::neat::SimaDecodeOptions dec = http_mjpeg_decoder_options(opt, source_fps);
  OutputSpec out = http_mjpeg_decoder_spec(dec);
  if (c.enable) {
    require_producible_output_caps(opt, dec);
    const int fps = http_mjpeg_tail_fps(opt, source_fps);
    return apply_raw_caps(out, c.format, c.width, c.height, fps, c.memory,
                          "HttpMjpegDecodedInput output_caps");
  }

  if (opt.use_videorate) {
    out = with_fps(out, http_mjpeg_tail_fps(opt, source_fps),
                   "HttpMjpegDecodedInput videorate (hint)");
  }
  return out;
}

OutputSpec ImageInputGroupOutputSpec(const ImageInputGroupOptions& opt) {
  const auto& c = opt.output_caps;
  const bool has_caps = c.enable || c.width > 0 || c.height > 0 || c.fps > 0;
  // The SiMa decoder fixes the format; otherwise only applied caps do (a positive frame rate
  // applies them too), and without them the decoder or downstream chooses it.
  std::string format = opt.sima_decoder.enable ? sima_decoder_format(opt) : c.format.str();
  const bool rate_caps = opt.use_videorate && opt.fps > 0;
  if (!opt.sima_decoder.enable && (c.format.empty() || !(has_caps || rate_caps)))
    format.clear();
  if (has_caps) {
    return from_caps(format, c.width, c.height, c.fps, c.memory, "ImageInputGroup output_caps",
                     SpecCertainty::Derived);
  }

  return from_caps(format, -1, -1, opt.fps, c.memory, "ImageInputGroup (hint)",
                   SpecCertainty::Hint);
}

OutputSpec RtspEncodedInputOutputSpec(const RtspEncodedInputOptions& opt) {
  OutputSpec out;
  out.payload_type = PayloadType::Encoded;
  switch (opt.codec) {
  case RtspCodec::H264:
    out.media_type = "video/x-h264";
    out.format = "H264";
    out.width = (opt.h264_width > 0) ? opt.h264_width : opt.fallback_h264_width;
    out.height = (opt.h264_height > 0) ? opt.h264_height : opt.fallback_h264_height;
    out.fps_num = encoded_h264_fps(opt);
    out.fps_den = 1;
    out.note = "RtspEncodedInput H264 (hint)";
    break;
  case RtspCodec::MJPEG:
    out.media_type = "image/jpeg";
    out.format = "JPEG";
    out.fps_num = opt.source_fps;
    out.fps_den = 1;
    out.note = "RtspEncodedInput MJPEG (hint)";
    break;
  case RtspCodec::H265:
    out.media_type = "video/x-h265";
    out.format = "H265";
    out.fps_num = opt.source_fps;
    out.fps_den = 1;
    out.note = "RtspEncodedInput H265 (hint)";
    break;
  }
  if (out.media_type.empty()) {
    contracts::throw_invalid_option("RtspEncodedInputOutputSpec: unsupported codec");
  }
  out.certainty = SpecCertainty::Hint;
  return out;
}

OutputSpec RtspDecodedInputOutputSpec(const RtspDecodedInputOptions& opt) {
  const auto& c = opt.output_caps;
  const int source_fps =
      (opt.codec == RtspCodec::H264)
          ? h264_dec_fps(opt)
          : ((opt.codec == RtspCodec::H265) ? h265_dec_fps(opt) : mjpeg_dec_fps(opt));
  const simaai::neat::SimaDecodeOptions dec = rtsp_decoder_options(opt, source_fps);
  OutputSpec out = rtsp_decoder_spec(opt, dec, source_fps);
  if (c.enable) {
    require_producible_output_caps(opt, dec);
    const int fps = decoded_tail_fps(opt, source_fps);
    return apply_raw_caps(out, c.format, c.width, c.height, fps, c.memory,
                          "RtspDecodedInput output_caps");
  }

  if (opt.use_videorate) {
    out = with_fps(out, decoded_tail_fps(opt, source_fps), "RtspDecodedInput videorate (hint)");
  }
  return out;
}

OutputSpec VideoInputGroupOutputSpec(const VideoInputGroupOptions& opt) {
  // source_fps is not part of the spec: a rate declared by the file wins over it.
  internal::require_valid_source_fps(opt);
  SimaDecodeOptions dec;
  dec.out_format = opt.out_format;
  dec.raw_output = opt.out_format.empty() || opt.out_format.tag == FormatTag::NV12 ||
                   opt.out_format.tag == FormatTag::I420;
  simaai::neat::SimaDecode decoder(dec);
  OutputSpec out = decoder.output_spec({});
  out.note = "VideoInputGroup (hint)";
  if (opt.use_videoconvert || opt.use_videoscale) {
    // Explicit software operations may negotiate different output storage.
    out.memory = "Any";
  }
  const auto& c = opt.output_caps;
  const bool has_caps = c.enable || c.width > 0 || c.height > 0 || c.fps > 0;
  if (has_caps) {
    require_producible_output_caps(opt);
    return apply_raw_caps(out, c.format, c.width, c.height, c.fps, c.memory,
                          "VideoInputGroup output_caps");
  }
  return out;
}

} // namespace simaai::neat::nodes::groups
