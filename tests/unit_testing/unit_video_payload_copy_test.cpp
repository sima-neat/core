// The raw-video copy reads only the visible bytes of each plane: padded rows and the gap between
// planes are zero in the destination and never the neighbour's bytes, also when planes share rows,
// and a source mapping that ends before the last visible byte is refused before anything is
// written.
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/internal/GstDataAdapter.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "support/legacy_input_memory_policy.h"
#include "test_main.h"

#include <gst/video/gstvideometa.h>

#include <algorithm>
#include <iostream>
#include <memory>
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

// I420 with U and V side by side in one 12-byte stride: their extents interleave.
constexpr int kI420Stride = 12;
std::vector<PlaneLayout> side_by_side_layout() {
  return {{0, 4, 8, 12}, {48, 2, 4, 12}, {54, 2, 4, 12}};
}
constexpr std::size_t kSideBySideBytes = 54 + 2 * kI420Stride; // What the geometry allocates.

Tensor side_by_side_i420() {
  Tensor tensor;
  tensor.dtype = TensorDType::UInt8;
  tensor.layout = TensorLayout::HW;
  tensor.shape = {4, 8};
  tensor.strides_bytes = {kI420Stride, 1};
  tensor.planes = {{PlaneRole::Y, {4, 8}, {kI420Stride, 1}, 0},
                   {PlaneRole::U, {2, 4}, {kI420Stride, 1}, 48},
                   {PlaneRole::V, {2, 4}, {kI420Stride, 1}, 54}};
  tensor.semantic.image = ImageSpec{ImageSpec::PixelFormat::I420, ""};
  return tensor;
}

void side_by_side_planes() {
  const auto tensor = side_by_side_i420();
  // Storage covering stride * rows: the copy succeeds and keeps every visible byte.
  auto full = source_for(side_by_side_layout());
  full.resize(kSideBySideBytes, kNeighbour);
  std::vector<uint8_t> destination(kSideBySideBytes, kUnwritten);
  std::string error;
  require(pipeline_internal::copy_video_payload_to(tensor, mapping_of(full, full.size()),
                                                   destination.data(), destination.size(), &error),
          "side-by-side U and V must be copied: " + error);
  for (std::size_t at = 0; at < destination.size(); ++at) {
    if (visible(side_by_side_layout(), at))
      require(destination[at] == full[at], "visible I420 byte " + std::to_string(at) + " changed");
  }
  std::cout << "side-by-side I420 copied from full storage\n";
  // Storage ending at the last visible byte: gaps are zero and short mappings are refused.
  require_copy(tensor, side_by_side_layout(), kSideBySideBytes, "side-by-side I420");
}

// The same frame enters a graph through build and push with its layout.
void side_by_side_through_graph() {
  Graph graph;
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = FormatTag::I420;
  input.memory_policy = sima_test::legacy_input_policy::SystemMemory;
  graph.add(nodes::Input("image", input));
  graph.add(nodes::Output("frames", OutputOptions::Latest()));
  auto source = std::make_shared<std::vector<uint8_t>>(source_for(side_by_side_layout()));
  Tensor frame = side_by_side_i420();
  frame.device = {DeviceType::CPU, 0};
  frame.storage = make_cpu_external_storage(source->data(), source->size(), source, true);
  frame.read_only = true;
  Run run = graph.build(TensorList{frame});
  require(run.push(TensorList{frame}), "push of side-by-side I420 must be accepted");
  const auto outputs = run.pull_tensors(10000);
  require(outputs.size() == 1, "expected one output frame");
  const Mapping out = outputs.front().storage->map(MapMode::Read);
  require(out.data && out.size_bytes >= kSideBySideBytes, "output must hold the frame");
  const auto* bytes = static_cast<const uint8_t*>(out.data);
  for (std::size_t at = 0; at < kSideBySideBytes; ++at) {
    const uint8_t expected = visible(side_by_side_layout(), at) ? (*source)[at] : 0;
    require(bytes[at] == expected, "graph output byte " + std::to_string(at) + " is " +
                                       std::to_string(bytes[at]) + ", expected " +
                                       std::to_string(expected));
  }
  run.close();
}

// One pixel per row: the column stride is never used, so any value is accepted.
void one_pixel_rows() {
  auto tensor = bgr_tensor(4, 1, 8);
  tensor.strides_bytes = {8, 6, 1};
  require_copy(tensor, {{0, 4, 3, 8}}, 32, "one-pixel BGR rows");

  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = FormatTag::BGR;
  auto bytes = std::make_shared<std::vector<uint8_t>>(32, 1);
  tensor.storage = make_cpu_external_storage(bytes->data(), bytes->size(), bytes, true);
  const auto geometry = describe_tensor_geometry_or_throw(tensor, options, "one-pixel rows");
  require(geometry.width == 1 && geometry.height == 4, "one-pixel rows must keep their geometry");
  auto columns = bgr_tensor(3, 4, 32);
  columns.strides_bytes = {32, 6, 1};
  auto column_bytes = std::make_shared<std::vector<uint8_t>>(96, 1);
  columns.storage =
      make_cpu_external_storage(column_bytes->data(), column_bytes->size(), column_bytes, true);
  try {
    (void)describe_tensor_geometry_or_throw(columns, options, "column slice");
  } catch (const std::exception& error) {
    require_contains(error.what(), "packed video pixel stride 6", "column slice refusal");
    return;
  }
  throw std::runtime_error("a column slice must be refused by the geometry check");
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
  require(std::all_of(destination.begin(), destination.end(),
                      [](uint8_t b) { return b == kUnwritten; }),
          "a refused layout must not write");
}
} // namespace

RUN_TEST("unit_video_payload_copy_test", [] {
  side_by_side_planes();
  padded_nv12();
  nv12_plane_gap();
  padded_bgr();
  tight_layouts();
  refused_layouts();
  one_pixel_rows();
  side_by_side_through_graph();
});
