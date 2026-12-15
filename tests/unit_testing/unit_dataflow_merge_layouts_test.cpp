// The layout table of a merge of cameras on the Dataflow backend (dataflow_merge_layouts,
// DataflowRoutePlan.h): which cameras give frames of one layout, so that the merge keeps today's
// path (one spec, one route), and which give several (the merge of unlike cameras). A pure
// function of the cameras' frames: no camera, no device.
//
// Rows:
//   alike     two cameras of each bus (IP, USB, MIPI), each pair at its own size and layout: one
//             layout, every camera's index 0 (today's path)
//   unlike    another size, pitch, plane offset, byte count or format (NV16 beside NV12): two
//             layouts, each camera's index its own; equal layouts share one index (64 cameras of
//             two layouts)
//   yuyv      a USB webcam's YUYV frames (one packed plane): two cameras of one colour are one
//             layout; another colour matrix or range is another layout; YUYV cameras beside an
//             IP camera's NV12 frames, as a merge in front of a Model takes them
//   limit     16 layouts taken; 17 refused, the text stating the count and the limit

#include "pipeline/runtime/DataflowRoutePlan.h"
#include "test_main.h"
#include "test_utils.h"

#include <cstdint>
#include <string>
#include <vector>

namespace {

using simaai::neat::runtime::dataflow_merge_layouts;
using simaai::neat::runtime::DataflowDecodedFrame;
using simaai::neat::runtime::DataflowMergeLayouts;

// An NV12 (or NV16) frame of `width` x `height`, its rows at `pitch`, the chroma plane behind
// `rows` luma rows.
DataflowDecodedFrame frame(std::uint32_t width, std::uint32_t height, std::uint32_t pitch,
                           std::uint32_t rows, bool nv16 = false) {
  const std::uint64_t luma = std::uint64_t{pitch} * rows;
  DataflowDecodedFrame out{width, height, pitch, 0, luma, luma + (nv16 ? luma : luma / 2U)};
  out.format = nv16 ? DataflowDecodedFrame::Format::NV16 : DataflowDecodedFrame::Format::NV12;
  return out;
}

// The ISP's 1080p frame (pitch 1920, the UV plane right behind the Y plane); a decoder's 1080p
// frame (pitch a multiple of 256, the UV plane behind the coded height rounded up to 64 rows); a
// USB webcam's JPEGs decoded at 1280x720.
const DataflowDecodedFrame kMipi = frame(1920, 1080, 1920, 1080);
const DataflowDecodedFrame kIp = frame(1920, 1080, 2048, 1088);
const DataflowDecodedFrame kUsb = frame(1280, 720, 1280, 768);

DataflowMergeLayouts layouts_of(const std::vector<DataflowDecodedFrame>& frames) {
  DataflowMergeLayouts out;
  const std::string fact = dataflow_merge_layouts(frames, out);
  require(fact.empty(), "refused: " + fact);
  require(out.of.size() == frames.size(), "one index per camera");
  return out;
}

void alike() {
  for (const DataflowDecodedFrame& camera : {kIp, kUsb, kMipi}) {
    const DataflowMergeLayouts out = layouts_of({camera, camera});
    require(out.layouts.size() == 1U && out.layouts.front() == camera,
            "two like cameras: one layout, theirs");
    require(out.of[0] == 0U && out.of[1] == 0U, "two like cameras: both of layout 0");
  }
  const DataflowMergeLayouts one = layouts_of({kIp});
  require(one.layouts.size() == 1U && one.of[0] == 0U, "one camera: one layout");
}

void unlike() {
  DataflowDecodedFrame pitch = kIp;
  pitch.pitch = 1920;
  DataflowDecodedFrame offset = kIp;
  offset.uv_offset = std::uint64_t{2048} * 1080U;
  DataflowDecodedFrame bytes = kIp;
  bytes.bytes += 4096U;
  DataflowDecodedFrame nv16 = kIp;
  nv16.format = DataflowDecodedFrame::Format::NV16;
  for (const DataflowDecodedFrame& other : {kUsb, kMipi, pitch, offset, bytes, nv16}) {
    const DataflowMergeLayouts out = layouts_of({kIp, other});
    require(out.layouts.size() == 2U && out.layouts[0] == kIp && out.layouts[1] == other,
            "two unlike cameras: two layouts, in the cameras' order");
    require(out.of[0] == 0U && out.of[1] == 1U, "two unlike cameras: each its own index");
  }
  std::vector<DataflowDecodedFrame> many;
  for (std::size_t k = 0; k < 64U; ++k) {
    many.push_back(k % 3U == 0U ? kUsb : kIp);
  }
  const DataflowMergeLayouts out = layouts_of(many);
  require(out.layouts.size() == 2U && out.layouts[0] == kUsb && out.layouts[1] == kIp,
          "64 cameras of two layouts: two layouts");
  for (std::size_t k = 0; k < 64U; ++k) {
    require(out.of[k] == (k % 3U == 0U ? 0U : 1U), "64 cameras: each camera's layout index");
  }
}

// A USB webcam's YUYV frame at 640x480: one packed plane at its bytesperline (1280), of colour
// `matrix` and `range`.
DataflowDecodedFrame yuyv(simaai::neat::ImageColorMatrix matrix,
                          simaai::neat::ImageYuvRange range) {
  DataflowDecodedFrame out{640, 480, 1280, 0, 0, std::uint64_t{1280} * 480U};
  out.format = DataflowDecodedFrame::Format::YUYV;
  out.matrix = matrix;
  out.range = range;
  return out;
}

void yuyv_layouts() {
  using simaai::neat::ImageColorMatrix;
  using simaai::neat::ImageYuvRange;
  const DataflowDecodedFrame limited601 = yuyv(ImageColorMatrix::Bt601, ImageYuvRange::Limited);
  const DataflowDecodedFrame limited709 = yuyv(ImageColorMatrix::Bt709, ImageYuvRange::Limited);
  const DataflowDecodedFrame full601 = yuyv(ImageColorMatrix::Bt601, ImageYuvRange::Full);
  const DataflowMergeLayouts like = layouts_of({limited601, limited601});
  require(like.layouts.size() == 1U && like.layouts.front() == limited601 && like.of[1] == 0U,
          "two YUYV cameras of one colour: one layout");
  for (const DataflowDecodedFrame& other : {limited709, full601}) {
    const DataflowMergeLayouts out = layouts_of({limited601, other});
    require(out.layouts.size() == 2U && out.layouts[0] == limited601 && out.layouts[1] == other &&
                out.of[0] == 0U && out.of[1] == 1U,
            "two YUYV cameras alike but for their colour: two layouts");
  }
  // An IP camera's NV12 frames and two webcams' YUYV frames of two colours, the first webcam
  // twice: three layouts, in the cameras' order.
  const DataflowMergeLayouts mixed = layouts_of({kIp, limited601, limited709, limited601});
  require(mixed.layouts.size() == 3U && mixed.layouts[0] == kIp && mixed.layouts[1] == limited601 &&
              mixed.layouts[2] == limited709,
          "NV12 and YUYV cameras: three layouts");
  require(mixed.of[0] == 0U && mixed.of[1] == 1U && mixed.of[2] == 2U && mixed.of[3] == 1U,
          "NV12 and YUYV cameras: each camera's layout index");
  // A YUYV frame of the NV12 frame's size, pitch and bytes is still another layout (its format).
  DataflowDecodedFrame packed = kUsb;
  packed.format = DataflowDecodedFrame::Format::YUYV;
  require(layouts_of({kUsb, packed}).layouts.size() == 2U, "YUYV beside NV12: two layouts");
}

void limit() {
  std::vector<DataflowDecodedFrame> frames;
  for (std::uint32_t k = 0; k < 16U; ++k) {
    frames.push_back(frame(640 + 16 * k, 480, 640 + 16 * k, 480));
  }
  require(layouts_of(frames).layouts.size() == 16U, "16 layouts: taken");
  frames.push_back(frame(1280, 720, 1280, 720));
  DataflowMergeLayouts out;
  const std::string fact = dataflow_merge_layouts(frames, out);
  require(fact == "its cameras give frames of 17 layouts (format, size, pitch and plane "
                  "offsets), and one merge takes 16 at most on this backend",
          "17 layouts: refused with the count and the limit, got: " + fact);
}

} // namespace

RUN_TEST("unit_dataflow_merge_layouts_test", ([] {
           alike();
           unlike();
           yuyv_layouts();
           limit();
         }))
