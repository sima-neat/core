#include "nodes/groups/ImageInputGroup.h"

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
#include "pipeline/ErrorCodes.h"
#include "pipeline/NeatError.h"

#include <algorithm>
#include <cerrno>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace simaai::neat::nodes::groups {
namespace {

bool caps_enabled(const ImageInputGroupOptions::OutputCaps& c) {
  return c.enable || c.width > 0 || c.height > 0 || c.fps > 0;
}

// pngdec gives no frame and posts no error for bytes that are not a PNG, so refuse such a file
// here, the way jpegdec refuses a PNG. Only a regular file is probed, so a FIFO or device cannot
// block construction; any other path, or one that cannot be read, is left to the file source.
void require_png_file(const std::string& path) {
  static constexpr char kPngSignature[8] = {'\x89', 'P', 'N', 'G', '\r', '\n', '\x1A', '\n'};
  struct stat st {};
  if (::stat(path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return;
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    return;
  }
  char head[sizeof(kPngSignature)] = {};
  ssize_t got = -1;
  if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
    // A read may return fewer bytes than asked (FUSE, network file systems), so keep reading
    // until the whole signature is in, the file ends, or a read fails.
    got = 0;
    while (got < static_cast<ssize_t>(sizeof(head))) {
      const ssize_t n = ::pread(fd, head + got, sizeof(head) - got, got);
      if (n > 0) {
        got += n;
      } else if (n == 0) {
        break;
      } else if (errno != EINTR) {
        got = -1;
        break;
      }
    }
  }
  ::close(fd);
  if (got < 0 || (got == sizeof(head) && std::equal(head, head + sizeof(head), kPngSignature))) {
    return;
  }
  const std::string note = "ImageInputGroup: decoder ForcePng needs a PNG file, but '" + path +
                           "' is not a PNG; use Decoder::Auto or the decoder that matches the file";
  GraphReport rep;
  rep.error_code = error_codes::kDecodeFailed;
  rep.repro_note = note;
  throw NeatError("[" + std::string(error_codes::kDecodeFailed) + "] " + note, std::move(rep));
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
    require_png_file(opt.path);
    nodes.push_back(nodes::Custom("pngdec"));
    break;
  case ImageInputGroupOptions::Decoder::Custom:
    nodes.push_back(nodes::Custom(opt.custom_decoder_fragment));
    break;
  }

  if (!opt.extra_fragment.empty()) {
    nodes.push_back(nodes::Custom(opt.extra_fragment));
  }

  // Honor explicit finite source counts exactly.  A still-image fixture that asks for one frame
  // must not be silently inflated into a large burst before the hardware encode/decode path; burst
  // stress belongs in dedicated decoder tests, not in every finite image source.
  nodes.push_back(nodes::ImageFreeze(opt.imagefreeze_num_buffers));

  auto caps = opt.output_caps;
  bool want_videorate = opt.use_videorate;
  bool want_videoscale = opt.use_videoscale;

  if (caps.fps > 0) {
    want_videorate = true;
  }
  if (caps.fps <= 0 && (want_videorate || opt.sima_decoder.enable)) {
    caps.fps = opt.fps;
    want_videorate = true;
  }
  if (caps.width > 0 || caps.height > 0) {
    want_videoscale = true;
  }

  if (want_videorate) {
    nodes.push_back(nodes::VideoRate());
  }

  if (opt.use_videoconvert) {
    nodes.push_back(nodes::VideoConvert());
  }

  if (want_videoscale) {
    nodes.push_back(nodes::VideoScale());
  }

  // caps configured above (may be updated to match requested rate/size)

  if (opt.sima_decoder.enable) {
    if (caps.width <= 0 || caps.height <= 0) {
      throw std::runtime_error("ImageInputGroup: sima_decoder requires output_caps.width/height");
    }
    if (caps.fps <= 0) {
      throw std::runtime_error("ImageInputGroup: sima_decoder requires fps or output_caps.fps");
    }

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

  if (caps_enabled(caps)) {
    nodes.push_back(nodes::CapsRaw(caps.format, caps.width, caps.height, caps.fps, caps.memory));
  }

  simaai::neat::Graph graph;
  for (auto& node : nodes) {
    graph.add(std::move(node));
  }
  return graph;
}

} // namespace simaai::neat::nodes::groups
