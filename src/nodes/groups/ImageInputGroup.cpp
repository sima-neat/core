#include "nodes/groups/ImageInputGroup.h"

#include "contracts/ConfigurationError.h"
#include "nodes/common/Caps.h"
#include "nodes/common/FileInput.h"
#include "nodes/common/ImageDecode.h"
#include "nodes/common/ImageFreeze.h"
#include "nodes/common/VideoConvert.h"
#include "nodes/common/VideoRate.h"
#include "nodes/common/VideoScale.h"
#include "nodes/common/JpegDecode.h"
#include "nodes/sima/H264EncodeSima.h"
#include "nodes/sima/H264Parse.h"
#include "nodes/sima/SimaDecode.h"

#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gst/video/video.h>

namespace simaai::neat::nodes::groups {
namespace {

bool caps_enabled(const ImageInputGroupOptions::OutputCaps& c) {
  return c.enable || c.width > 0 || c.height > 0 || c.fps > 0;
}

// Axes that chroma subsampling requires to be even: 4:2:0 both, 4:2:2 the width.
struct SamplingGrid {
  bool even_width = false;
  bool even_height = false;
};

SamplingGrid sampling_grid(FormatTag format) {
  switch (format) {
  case FormatTag::NV12:
  case FormatTag::I420:
    return {true, true};
  case FormatTag::NV16:
  case FormatTag::YUYV:
    return {true, false};
  default:
    return {};
  }
}

bool off_grid(SamplingGrid grid, int width, int height) {
  return (grid.even_width && width > 0 && width % 2 != 0) ||
         (grid.even_height && height > 0 && height % 2 != 0);
}

// One caps structure; 2147483646 is the largest even caps int.
std::string grid_structure(const std::string& formats, SamplingGrid grid) {
  std::string caps = "video/x-raw(ANY)";
  if (!formats.empty())
    caps += ",format=(string)" + formats;
  if (grid.even_width)
    caps += ",width=(int)[2,2147483646,2]";
  if (grid.even_height)
    caps += ",height=(int)[2,2147483646,2]";
  return caps;
}

// Every raw format GStreamer knows except the four with a chroma grid, as a caps list.
const std::string& formats_without_grid() {
  static const std::string list = [] {
    std::string out;
    std::istringstream all(GST_VIDEO_FORMATS_ANY_STR);
    for (std::string name; std::getline(all, name, ',');) {
      name.erase(0, name.find_first_not_of(' '));
      if (name != "NV12" && name != "I420" && name != "NV16" && name != "YUY2")
        out += (out.empty() ? "{" : ",") + name;
    }
    return out + "}";
  }();
  return list;
}

// Caps that keep the still on the chroma grid of its tail format, applied once before
// imagefreeze; empty when there is nothing to constrain. Positive axes are pinned at the tail.
std::string grid_caps(FormatTag tail, int width, int height, bool converts) {
  if (tail != FormatTag::Auto) {
    const auto grid = sampling_grid(tail);
    const SamplingGrid inferred{grid.even_width && width <= 0, grid.even_height && height <= 0};
    return inferred.even_width || inferred.even_height ? grid_structure({}, inferred)
                                                       : std::string{};
  }
  // Without a fixed format each format family keeps its own grid, so the decoder's format or a
  // downstream choice is kept; an explicit odd axis leaves only the formats without a grid.
  std::string caps;
  for (const auto tag : {FormatTag::NV12, FormatTag::NV16}) {
    const auto grid = sampling_grid(tag);
    if (!off_grid(grid, width, height))
      caps += grid_structure(tag == FormatTag::NV12 ? "{NV12,I420}" : "{NV16,YUY2}", grid) + ";";
  }
  // Converting after an odd fixed axis, the group chooses the format, so it must be one Core
  // can deliver at that size; otherwise the lowest-loss pick can be one Core cannot wrap.
  const bool odd_axis = off_grid({true, true}, width, height);
  return caps +
         grid_structure(converts && odd_axis ? "{RGB,BGR,GRAY8}" : formats_without_grid(), {});
}

} // namespace

simaai::neat::Graph ImageInputGroup(const ImageInputGroupOptions& opt) {
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;

  nodes.push_back(nodes::FileInput(opt.path));

  switch (opt.decoder) {
  case ImageInputGroupOptions::Decoder::Auto:
    nodes.push_back(nodes::ImageDecode());
    break;
  case ImageInputGroupOptions::Decoder::ForceJpeg:
    nodes.push_back(nodes::JpegDecode());
    break;
  case ImageInputGroupOptions::Decoder::ForcePng:
    // pngdec alone ends a non-PNG file with no frame and no error; pngparse reports it.
    nodes.push_back(nodes::Custom("pngparse ! pngdec"));
    break;
  case ImageInputGroupOptions::Decoder::Custom:
    nodes.push_back(nodes::Custom(opt.custom_decoder_fragment));
    break;
  }

  if (!opt.extra_fragment.empty()) {
    nodes.push_back(nodes::Custom(opt.extra_fragment));
  }

  auto caps = opt.output_caps;
  bool want_videorate = opt.use_videorate;

  if (caps.fps > 0) {
    want_videorate = true;
  }
  if (caps.fps <= 0 && (want_videorate || opt.sima_decoder.enable)) {
    caps.fps = opt.fps;
    want_videorate = true;
  }
  const std::string size = "got " + std::to_string(caps.width) + "x" + std::to_string(caps.height);
  if (opt.sima_decoder.enable) {
    if (caps.width <= 0 || caps.height <= 0) {
      contracts::throw_invalid_caps(
          "ImageInputGroup: sima_decoder requires output_caps.width/height, " + size +
          "; set both to positive even values");
    }
    if (caps.fps <= 0) {
      contracts::throw_invalid_caps(
          "ImageInputGroup: sima_decoder requires fps or output_caps.fps, got " +
          std::to_string(caps.fps) + "; set a positive frame rate");
    }
  }

  const bool apply_output_caps = caps_enabled(caps);
  // The SiMa encoder always takes NV12; otherwise only applied caps fix the format.
  const FormatTag tail = opt.sima_decoder.enable ? FormatTag::NV12
                         : apply_output_caps     ? caps.format.tag
                                                 : FormatTag::Auto;
  const auto grid = sampling_grid(tail);
  if (off_grid(grid, caps.width, caps.height)) {
    const std::string format = format_tag_name(tail);
    contracts::throw_invalid_caps(
        grid.even_height ? "ImageInputGroup: " + format +
                               " requires even output_caps.width and output_caps.height, " + size +
                               "; set even values"
                         : "ImageInputGroup: " + format + " requires an even output_caps.width, " +
                               size + "; set an even width");
  }

  // Convert, scale and constrain the decoded still once, before imagefreeze repeats it.
  const std::string grid_filter = grid_caps(tail, caps.width, caps.height, opt.use_videoconvert);
  if (opt.use_videoconvert) {
    nodes.push_back(nodes::VideoConvert());
  }
  if (opt.use_videoscale || caps.width > 0 || caps.height > 0 || !grid_filter.empty()) {
    nodes.push_back(nodes::VideoScale());
  }
  if (!grid_filter.empty()) {
    nodes.push_back(nodes::Custom("capsfilter caps=\"" + grid_filter + "\""));
  }

  // Keep finite frame counts exact; extra repeated frames can overload the encoder path.
  nodes.push_back(nodes::ImageFreeze(opt.imagefreeze_num_buffers));

  if (want_videorate) {
    nodes.push_back(nodes::VideoRate());
  }

  if (opt.sima_decoder.enable) {
    nodes.push_back(nodes::CapsRaw("NV12", caps.width, caps.height, caps.fps,
                                   simaai::neat::CapsMemory::SystemMemory));
    if (opt.sima_decoder.use_sw_encoder) {
      nodes.push_back(nodes::H264EncodeSW(opt.sima_decoder.sw_bitrate_kbps));
    } else {
      nodes.push_back(nodes::SimaEncode({.fps = caps.fps}));
    }
    nodes.push_back(nodes::H264Parse(/*config_interval=*/1));

    const std::string out_fmt =
        caps.format.empty() ? (opt.sima_decoder.raw_output ? "NV12" : "RGB") : caps.format;
    simaai::neat::SimaDecodeOptions dec;
    dec.type = simaai::neat::SimaDecodeType::H264;
    dec.sima_allocator_type = opt.sima_decoder.sima_allocator_type;
    dec.out_format = out_fmt;
    dec.decoder_name = opt.sima_decoder.decoder_name;
    dec.raw_output = opt.sima_decoder.raw_output;
    dec.next_element = opt.sima_decoder.next_element;
    dec.dec_width = caps.width;
    dec.dec_height = caps.height;
    dec.dec_fps = caps.fps;
    nodes.push_back(nodes::SimaDecode(dec));
  }

  if (apply_output_caps) {
    nodes.push_back(nodes::CapsRaw(caps.format, caps.width, caps.height, caps.fps, caps.memory));
  }

  simaai::neat::Graph graph;
  for (auto& node : nodes) {
    graph.add(std::move(node));
  }
  return graph;
}

} // namespace simaai::neat::nodes::groups
