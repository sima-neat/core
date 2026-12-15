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
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::nodes::groups {
namespace {

bool caps_enabled(const ImageInputGroupOptions::OutputCaps& c) {
  return c.enable || c.width > 0 || c.height > 0 || c.fps > 0;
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
  const bool fixed_size = caps.width > 0 && caps.height > 0;
  if (opt.sima_decoder.enable) {
    if (!fixed_size) {
      throw std::runtime_error("ImageInputGroup: sima_decoder requires output_caps.width/height");
    }
    if (caps.fps <= 0) {
      throw std::runtime_error("ImageInputGroup: sima_decoder requires fps or output_caps.fps");
    }
  }

  const bool apply_output_caps = caps_enabled(caps);
  const bool needs_even_size =
      opt.sima_decoder.enable || (apply_output_caps && (caps.format.tag == FormatTag::NV12 ||
                                                        caps.format.tag == FormatTag::I420));
  if (needs_even_size &&
      ((caps.width > 0 && caps.width % 2 != 0) || (caps.height > 0 && caps.height % 2 != 0))) {
    const std::string format = opt.sima_decoder.enable ? "NV12" : caps.format.str();
    contracts::throw_invalid_caps("ImageInputGroup: " + format +
                                  " requires even output_caps.width and output_caps.height (got " +
                                  std::to_string(caps.width) + "x" + std::to_string(caps.height) +
                                  "). Set each specified dimension to an even value.");
  }

  const bool scale_still = needs_even_size && !fixed_size;
  if (scale_still) {
    // Scale the decoded still once, before repetition. 2147483646 is the largest even caps int.
    nodes.push_back(nodes::VideoScale());
    nodes.push_back(nodes::Custom(
        R"(capsfilter caps="video/x-raw,width=(int)[2,2147483646,2],height=(int)[2,2147483646,2]")"));
  }

  // Honor explicit finite source counts exactly.  A still-image fixture that asks for one frame
  // must not be silently inflated into a large burst before the hardware encode/decode path; burst
  // stress belongs in dedicated decoder tests, not in every finite image source.
  nodes.push_back(nodes::ImageFreeze(opt.imagefreeze_num_buffers));

  if (want_videorate) {
    nodes.push_back(nodes::VideoRate());
  }

  if (opt.use_videoconvert) {
    nodes.push_back(nodes::VideoConvert());
  }

  if (!scale_still && (opt.use_videoscale || caps.width > 0 || caps.height > 0)) {
    nodes.push_back(nodes::VideoScale());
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
