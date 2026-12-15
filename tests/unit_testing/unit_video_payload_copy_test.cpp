// The raw-video copy reads only the visible bytes of each plane: padded rows and the gap between
// planes are zero in the destination and never the neighbour's bytes, and a source mapping that
// ends before the last visible byte is refused before anything is written.
#include "pipeline/internal/GstDataAdapter.h"
#include "test_main.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace {
using namespace simaai::neat;

constexpr uint8_t kNeighbour = 0xee;
constexpr uint8_t kUnwritten = 0xaa;

// One plane of `rows` x `row_bytes` visible bytes at `offset`, `stride` apart.
struct PlaneLayout {
  std::size_t offset;
  std::size_t rows;
  std::size_t row_bytes;
  std::size_t stride;
};

std::size_t visible_end(const std::vector<PlaneLayout>& planes) {
  std::size_t end = 0;
  for (const auto& p : planes)
    end = std::max(end, p.offset + (p.rows - 1) * p.stride + p.row_bytes);
  return end;
}

bool visible(const std::vector<PlaneLayout>& planes, std::size_t at) {
  for (const auto& p : planes) {
    if (at < p.offset)
      continue;
    const std::size_t row = (at - p.offset) / p.stride;
    if (row < p.rows && (at - p.offset) % p.stride < p.row_bytes)
      return true;
  }
  return false;
}

// Source storage that ends exactly at the last visible byte; every byte that is not visible is a
// neighbour's byte.
std::vector<uint8_t> source_for(const std::vector<PlaneLayout>& planes) {
  std::vector<uint8_t> source(visible_end(planes), kNeighbour);
  for (std::size_t at = 0; at < source.size(); ++at) {
    if (visible(planes, at))
      source[at] = static_cast<uint8_t>(1 + at % 199);
  }
  return source;
}

Tensor nv12_tensor(int height, int width, int64_t stride, int64_t uv_offset) {
  Tensor tensor;
  tensor.dtype = TensorDType::UInt8;
  tensor.layout = TensorLayout::HW;
  tensor.shape = {height, width};
  tensor.strides_bytes = {stride, 1};
  tensor.planes = {{PlaneRole::Y, {height, width}, {stride, 1}, 0},
                   {PlaneRole::UV, {height / 2, width}, {stride, 1}, uv_offset}};
  tensor.semantic.image = ImageSpec{ImageSpec::PixelFormat::NV12, ""};
  return tensor;
}

Tensor bgr_tensor(int height, int width, int64_t stride) {
  Tensor tensor;
  tensor.dtype = TensorDType::UInt8;
  tensor.layout = TensorLayout::HWC;
  tensor.shape = {height, width, 3};
  tensor.strides_bytes = {stride, 3, 1};
  tensor.semantic.image = ImageSpec{ImageSpec::PixelFormat::BGR, ""};
  return tensor;
}

Mapping mapping_of(std::vector<uint8_t>& bytes, std::size_t size) {
  Mapping mapping;
  mapping.data = bytes.data();
  mapping.size_bytes = size;
  return mapping;
}

// Copy into a destination of `dst_bytes` followed by one guard byte, then compare every byte.
void require_copy(const Tensor& tensor, const std::vector<PlaneLayout>& planes,
                  std::size_t dst_bytes, const char* label) {
  auto source = source_for(planes);
  std::vector<uint8_t> destination(dst_bytes + 1, kUnwritten);
  std::string error;
  require(pipeline_internal::copy_video_payload_to(tensor, mapping_of(source, source.size()),
                                                   destination.data(), dst_bytes, &error),
          std::string(label) + ": copy failed: " + error);
  for (std::size_t at = 0; at < dst_bytes; ++at) {
    const uint8_t expected = visible(planes, at) ? source[at] : 0;
    require(destination[at] == expected, std::string(label) + ": byte " + std::to_string(at) +
                                             " is " + std::to_string(destination[at]) +
                                             ", expected " + std::to_string(expected));
  }
  require(destination.back() == kUnwritten, std::string(label) + ": wrote past the destination");

  // One byte less of source mapping, then one byte less of destination: refused before writing.
  const std::size_t end = source.size();
  std::vector<uint8_t> untouched(dst_bytes + 1, kUnwritten);
  require(!pipeline_internal::copy_video_payload_to(tensor, mapping_of(source, end - 1),
                                                    untouched.data(), dst_bytes, &error),
          std::string(label) + ": a mapping one byte short of the last visible byte must fail");
  require(!pipeline_internal::copy_video_payload_to(tensor, mapping_of(source, end),
                                                    untouched.data(), end - 1, &error),
          std::string(label) + ": a destination one byte short must fail");
  require(
      std::all_of(untouched.begin(), untouched.end(), [](uint8_t b) { return b == kUnwritten; }),
      std::string(label) + ": a refused copy must not write");
}

void padded_nv12() {
  // 8x6 NV12 inside a 12-byte stride, as a cv::Mat ROI or a camera buffer with row padding.
  const auto tensor = nv12_tensor(6, 8, 12, 72);
  const std::vector<PlaneLayout> planes{{0, 6, 8, 12}, {72, 3, 8, 12}};
  require_copy(tensor, planes, 12 * 9, "padded NV12");
}

void nv12_plane_gap() {
  // UV starts 16 bytes after the end of Y: the gap belongs to no plane and must be zero.
  const auto tensor = nv12_tensor(6, 8, 8, 64);
  const std::vector<PlaneLayout> planes{{0, 6, 8, 8}, {64, 3, 8, 8}};
  require_copy(tensor, planes, 88, "NV12 plane gap");
}

void padded_bgr() {
  // 4x3 BGR ROI in a 16-byte stride.
  const auto tensor = bgr_tensor(3, 4, 16);
  const std::vector<PlaneLayout> planes{{0, 3, 12, 16}};
  require_copy(tensor, planes, 16 * 3, "padded BGR");
}

void tight_layouts() {
  // Tight images keep their bytes exactly; the destination may be larger, its tail is zero.
  require_copy(nv12_tensor(6, 8, 8, 48), {{0, 6, 8, 8}, {48, 3, 8, 8}}, 72, "tight NV12");
  require_copy(bgr_tensor(3, 4, 12), {{0, 3, 12, 12}}, 36, "tight BGR");
  auto contiguous = bgr_tensor(3, 4, 12);
  contiguous.strides_bytes.clear();
  require_copy(contiguous, {{0, 3, 12, 12}}, 40, "contiguous BGR with a larger destination");
}

void refused_layouts() {
  std::vector<uint8_t> source(256, 1);
  std::vector<uint8_t> destination(256, kUnwritten);
  std::string error;
  // A column slice of packed BGR is not packed pixels.
  auto columns = bgr_tensor(3, 4, 32);
  columns.strides_bytes = {32, 6, 1};
  require(!pipeline_internal::copy_video_payload_to(columns, mapping_of(source, source.size()),
                                                    destination.data(), 96, &error),
          "a column slice must be refused");
  // Planes that share bytes are not an image.
  const auto overlapping = nv12_tensor(6, 8, 8, 40);
  require(!pipeline_internal::copy_video_payload_to(overlapping, mapping_of(source, source.size()),
                                                    destination.data(), 72, &error),
          "overlapping planes must be refused");
  require(std::all_of(destination.begin(), destination.end(),
                      [](uint8_t b) { return b == kUnwritten; }),
          "a refused layout must not write");
}
} // namespace

RUN_TEST("unit_video_payload_copy_test", [] {
  padded_nv12();
  nv12_plane_gap();
  padded_bgr();
  tight_layouts();
  refused_layouts();
});
