#include "pipeline/DetectionTypes.h"
#include "pipeline/FeatureTypes.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/internal/TensorMath.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>

namespace simaai::neat {
using pipeline_internal::upper_copy;
namespace {

struct RawBox {
  int32_t x = 0;
  int32_t y = 0;
  int32_t w = 0;
  int32_t h = 0;
  float score = 0.0f;
  int32_t cls = 0;
};

struct RawPosePoint {
  uint32_t x = 0;
  uint32_t y = 0;
  float visible = 0.0f;
};

struct RawPoseOut {
  RawPosePoint points[static_cast<std::size_t>(kDecodedPoseKeypoints)];
};

static_assert(sizeof(RawBox) == 24, "BoxDecode BBOX wire record must stay 24 bytes");
static_assert(sizeof(RawPoseOut) == 204, "BoxDecode pose wire record must stay 204 bytes");

struct ParsedBoxRecords {
  std::vector<Box> boxes;
  std::vector<std::size_t> record_indices;
};

std::string normalize_detection_format(std::string value) {
  value = upper_copy(std::move(value));
  for (char& c : value) {
    if (c == '-' || c == ' ')
      c = '_';
  }
  return value;
}

bool is_masks_v1_payload(const std::vector<uint8_t>& bytes) {
  std::uint32_t magic = 0;
  if (bytes.size() < sizeof(magic))
    return false;
  std::memcpy(&magic, bytes.data(), sizeof(magic));
  return magic == SegmentationMasksHeaderV1{}.magic;
}

// Complete validation before any record or mask is read. A legacy count can
// never equal the magic: its capacity is at most 65536.
SegmentationMasksHeaderV1 masks_v1_header(const std::vector<uint8_t>& bytes) {
  SegmentationMasksHeaderV1 header;
  if (bytes.size() < sizeof(header))
    throw std::invalid_argument("masks V1 header is truncated");
  std::memcpy(&header, bytes.data(), sizeof(header));
  const std::uint64_t capacity = header.capacity;
  const std::uint64_t mask_bytes = std::uint64_t(header.mask_height) * header.mask_width;
  const std::uint64_t records_end = sizeof(header) + capacity * sizeof(RawBox);
  if (header.version != 1 || header.header_bytes != sizeof(header) || header.flags != 0 ||
      capacity < 1 || capacity > 65536 || header.count > header.capacity ||
      header.mask_height < 1 || header.mask_width < 1 || header.mask_stride != mask_bytes ||
      header.records_offset != sizeof(header) || header.record_stride != sizeof(RawBox) ||
      header.masks_offset != ((records_end + 15U) & ~std::uint64_t{15}) ||
      header.total_bytes != header.masks_offset + capacity * mask_bytes ||
      header.total_bytes != bytes.size())
    throw std::invalid_argument("invalid masks V1 header or extent");
  return header;
}

bool is_masks_pose_v1_payload(const std::vector<uint8_t>& bytes) {
  std::uint32_t magic = 0;
  if (bytes.size() < sizeof(magic))
    return false;
  std::memcpy(&magic, bytes.data(), sizeof(magic));
  return magic == SegmentationPoseHeaderV1{}.magic;
}

// Complete validation before any record, pose or mask is read, as for masks V1.
SegmentationPoseHeaderV1 masks_pose_v1_header(const std::vector<uint8_t>& bytes) {
  SegmentationPoseHeaderV1 header;
  if (bytes.size() < sizeof(header))
    throw std::invalid_argument("masks-pose V1 header is truncated");
  std::memcpy(&header, bytes.data(), sizeof(header));
  const auto align16 = [](std::uint64_t value) { return (value + 15U) & ~std::uint64_t{15}; };
  const std::uint64_t capacity = header.capacity;
  const std::uint64_t mask_bytes = std::uint64_t(header.mask_height) * header.mask_width;
  const std::uint64_t poses_offset = align16(sizeof(header) + capacity * sizeof(RawBox));
  const std::uint64_t masks_offset = align16(poses_offset + capacity * sizeof(RawPoseOut));
  if (header.magic != SegmentationPoseHeaderV1{}.magic || header.version != 1 ||
      header.header_bytes != sizeof(header) || header.flags != 0 || header.reserved != 0 ||
      capacity < 1 || capacity > 65536 || header.count > header.capacity ||
      header.mask_height < 1 || header.mask_width < 1 || header.mask_stride != mask_bytes ||
      header.pose_keypoints != kDecodedPoseKeypoints || header.records_offset != sizeof(header) ||
      header.record_stride != sizeof(RawBox) || header.poses_offset != poses_offset ||
      header.pose_stride != sizeof(RawPoseOut) || header.masks_offset != masks_offset ||
      header.total_bytes != masks_offset + capacity * mask_bytes ||
      header.total_bytes != bytes.size())
    throw std::invalid_argument("invalid masks-pose V1 header or extent");
  return header;
}

std::size_t limited_v1_count(std::size_t count, int expected_topk, bool strict, int row_cap,
                             const char* kind) {
  if (expected_topk > 0 && count > static_cast<std::size_t>(expected_topk)) {
    if (strict)
      throw std::runtime_error(std::string(kind) + " count exceeds expected topk");
    count = static_cast<std::size_t>(expected_topk);
  }
  return row_cap > 0 ? std::min(count, static_cast<std::size_t>(row_cap)) : count;
}

// Reads `count` records that the caller has already bounded by the payload.
ParsedBoxRecords read_box_records(const uint8_t* base, std::size_t count, int img_w, int img_h,
                                  bool keep_empty) {
  ParsedBoxRecords out;
  out.boxes.reserve(count);
  out.record_indices.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    RawBox r{};
    std::memcpy(&r, base + i * sizeof(RawBox), sizeof(RawBox));

    float x1 = static_cast<float>(r.x);
    float y1 = static_cast<float>(r.y);
    // Add in a wider integer type before converting: public wire records may
    // contain any int32 coordinate/extent, including sums outside int32.
    float x2 = static_cast<float>(static_cast<int64_t>(r.x) + r.w);
    float y2 = static_cast<float>(static_cast<int64_t>(r.y) + r.h);

    if (img_w > 0 && img_h > 0) {
      x1 = std::max(0.0f, std::min(x1, static_cast<float>(img_w)));
      y1 = std::max(0.0f, std::min(y1, static_cast<float>(img_h)));
      x2 = std::max(0.0f, std::min(x2, static_cast<float>(img_w)));
      y2 = std::max(0.0f, std::min(y2, static_cast<float>(img_h)));
    }

    if (!keep_empty && (x2 <= x1 || y2 <= y1))
      continue;
    out.boxes.push_back(Box{x1, y1, x2, y2, r.score, static_cast<int>(r.cls)});
    out.record_indices.push_back(i);
  }
  return out;
}

ParsedBoxRecords parse_masks_v1_records(const std::vector<uint8_t>& bytes, int img_w, int img_h,
                                        int expected_topk, bool strict, int row_cap = 0) {
  const auto header = masks_v1_header(bytes);
  const auto count = limited_v1_count(header.count, expected_topk, strict, row_cap, "masks V1");
  // An empty mask publishes an all-zero box; keep its score and mask index.
  return read_box_records(bytes.data() + header.records_offset, count, img_w, img_h,
                          /*keep_empty=*/true);
}

ParsedBoxRecords parse_masks_pose_v1_records(const std::vector<uint8_t>& bytes, int img_w,
                                             int img_h, int expected_topk, bool strict,
                                             int row_cap = 0) {
  const auto header = masks_pose_v1_header(bytes);
  const auto count =
      limited_v1_count(header.count, expected_topk, strict, row_cap, "masks-pose V1");
  return read_box_records(bytes.data() + header.records_offset, count, img_w, img_h,
                          /*keep_empty=*/strict);
}

ParsedBoxRecords parse_bbox_records(const std::vector<uint8_t>& bytes, int img_w, int img_h,
                                    int expected_topk, bool strict, int row_cap = 0) {
  if (is_masks_v1_payload(bytes))
    return parse_masks_v1_records(bytes, img_w, img_h, expected_topk, strict, row_cap);
  if (is_masks_pose_v1_payload(bytes))
    return parse_masks_pose_v1_records(bytes, img_w, img_h, expected_topk, strict, row_cap);
  ParsedBoxRecords out;
  if (bytes.size() < sizeof(uint32_t)) {
    if (strict)
      throw std::runtime_error("bbox buffer too small");
    return out;
  }

  const size_t payload = bytes.size() - sizeof(uint32_t);
  if (payload < sizeof(RawBox)) {
    if (strict)
      throw std::runtime_error("bbox buffer payload too small");
    return out;
  }

  uint32_t header = 0;
  std::memcpy(&header, bytes.data(), sizeof(header));
  if (header == 0x3156424f)
    throw std::invalid_argument("BBOX_OBB_V1 requires decode_obb, not an axis-aligned parser");
  const size_t max_boxes = payload / sizeof(RawBox);
  if (header > max_boxes) {
    if (strict)
      throw std::runtime_error("bbox header exceeds payload count");
    header = static_cast<uint32_t>(max_boxes);
  }

  if (expected_topk > 0) {
    if (strict && static_cast<size_t>(header) > static_cast<size_t>(expected_topk)) {
      throw std::runtime_error("bbox header exceeds expected topk");
    }
    if (!strict) {
      header =
          static_cast<uint32_t>(std::min<std::size_t>(header, static_cast<size_t>(expected_topk)));
    }
  }
  // expected_topk is the capacity bound that strict mode enforces; row_cap is the caller's
  // optional row limit: it keeps the leading wire records and never rejects a buffer.
  if (row_cap > 0) {
    header = static_cast<uint32_t>(std::min<std::size_t>(header, static_cast<size_t>(row_cap)));
  }

  return read_box_records(bytes.data() + sizeof(uint32_t), header, img_w, img_h,
                          /*keep_empty=*/strict);
}

std::vector<uint8_t> copy_detection_payload(const simaai::neat::Tensor& tensor, const char* kind) {
  if (!tensor.storage) {
    throw std::runtime_error(std::string(kind) + " tensor missing storage");
  }
  if (!tensor.is_dense()) {
    throw std::runtime_error(std::string(kind) + " tensor must be dense");
  }
  try {
    return tensor.copy_payload_bytes();
  } catch (const std::exception& ex) {
    throw std::runtime_error(std::string(kind) + " tensor copy failed: " + ex.what());
  }
}

void validate_extended_detection_format(const simaai::neat::Tensor& tensor, const char* kind,
                                        bool (*predicate)(const std::string&)) {
  const std::string fmt = read_detection_format(tensor);
  if (!fmt.empty() && !predicate(fmt) && !detection_format_is_bbox(fmt)) {
    throw std::runtime_error(
        std::string(kind) + " tensor format mismatch: " + normalize_detection_format(fmt) +
        (detection_format_is_segmentation_pose(fmt) ? "; use decode_segmentation_pose" : ""));
  }
  if (fmt.empty() &&
      (tensor.shape.size() != 1U || tensor.dtype != simaai::neat::TensorDType::UInt8)) {
    throw std::runtime_error(std::string(kind) + " tensor is not a " + kind +
                             " tensor (no detection tag and not a rank-1 UInt8 buffer)");
  }
}

std::size_t infer_extended_capacity(const std::vector<uint8_t>& bytes,
                                    std::size_t extension_record_bytes, const char* kind,
                                    bool strict) {
  if (bytes.size() < sizeof(uint32_t)) {
    if (strict)
      throw std::runtime_error(std::string(kind) + " buffer too small");
    return 0;
  }
  const std::size_t body = bytes.size() - sizeof(uint32_t);
  const std::size_t stride = sizeof(RawBox) + extension_record_bytes;
  if (stride == 0 || body % stride != 0) {
    throw std::runtime_error(std::string(kind) + " payload size does not match BoxDecode wire "
                                                 "layout");
  }
  return body / stride;
}

// `pose_base` is the byte offset of the first pose row in the payload.
simaai::neat::Tensor keypoints_to_tensor(const std::vector<uint8_t>& bytes,
                                         const std::vector<std::size_t>& record_indices,
                                         std::size_t pose_base) {
  const int64_t n = static_cast<int64_t>(record_indices.size());
  const int64_t rows = kDecodedPoseKeypoints;
  const int64_t cols = kDecodedPoseColumns;
  const std::size_t bytes_out = static_cast<std::size_t>(n) * static_cast<std::size_t>(rows) *
                                static_cast<std::size_t>(cols) * sizeof(float);

  auto storage = simaai::neat::make_cpu_owned_storage(bytes_out);
  if (bytes_out > 0) {
    simaai::neat::Mapping dst = storage->map(simaai::neat::MapMode::Write);
    auto* out = static_cast<float*>(dst.data);
    for (std::size_t i = 0; i < record_indices.size(); ++i) {
      const std::size_t source_index = record_indices[i];
      RawPoseOut pose{};
      std::memcpy(&pose, bytes.data() + pose_base + source_index * sizeof(RawPoseOut),
                  sizeof(RawPoseOut));
      for (std::size_t point = 0; point < static_cast<std::size_t>(kDecodedPoseKeypoints);
           ++point) {
        float* row = out + (i * static_cast<std::size_t>(kDecodedPoseKeypoints) + point) *
                               static_cast<std::size_t>(kDecodedPoseColumns);
        row[0] = static_cast<float>(pose.points[point].x);
        row[1] = static_cast<float>(pose.points[point].y);
        row[2] = pose.points[point].visible;
      }
    }
  }

  simaai::neat::Tensor t;
  t.storage = std::move(storage);
  t.device = {simaai::neat::DeviceType::CPU, 0};
  t.read_only = false;
  t.byte_offset = 0;
  t.dtype = simaai::neat::TensorDType::Float32;
  t.layout = simaai::neat::TensorLayout::Unknown;
  t.shape = {n, rows, cols};
  t.strides_bytes = {rows * cols * static_cast<int64_t>(sizeof(float)),
                     cols * static_cast<int64_t>(sizeof(float)),
                     static_cast<int64_t>(sizeof(float))};
  return t;
}

simaai::neat::Tensor masks_to_tensor(const std::vector<uint8_t>& bytes,
                                     const std::vector<std::size_t>& record_indices,
                                     std::size_t mask_base, int64_t mask_height,
                                     int64_t mask_width) {
  const int64_t n = static_cast<int64_t>(record_indices.size());
  const std::size_t mask_bytes =
      static_cast<std::size_t>(mask_width) * static_cast<std::size_t>(mask_height);
  const std::size_t bytes_out = static_cast<std::size_t>(n) * mask_bytes;

  auto storage = simaai::neat::make_cpu_owned_storage(bytes_out);
  if (bytes_out > 0) {
    simaai::neat::Mapping dst = storage->map(simaai::neat::MapMode::Write);
    auto* out = static_cast<uint8_t*>(dst.data);
    for (std::size_t i = 0; i < record_indices.size(); ++i) {
      const std::size_t source_index = record_indices[i];
      std::memcpy(out + i * mask_bytes, bytes.data() + mask_base + source_index * mask_bytes,
                  mask_bytes);
    }
  }

  simaai::neat::Tensor t;
  t.storage = std::move(storage);
  t.device = {simaai::neat::DeviceType::CPU, 0};
  t.read_only = false;
  t.byte_offset = 0;
  t.dtype = simaai::neat::TensorDType::UInt8;
  t.layout = simaai::neat::TensorLayout::Unknown;
  t.shape = {n, mask_height, mask_width};
  t.strides_bytes = {mask_height * mask_width, mask_width, 1};
  return t;
}

// Headerless legacy payload: masks follow the capacity-strided box array.
simaai::neat::Tensor masks_to_tensor(const std::vector<uint8_t>& bytes,
                                     const std::vector<std::size_t>& record_indices,
                                     std::size_t capacity) {
  return masks_to_tensor(bytes, record_indices, sizeof(uint32_t) + capacity * sizeof(RawBox),
                         kDecodedMaskHeight, kDecodedMaskWidth);
}

} // namespace

bool detection_format_is_bbox(const std::string& format) {
  return normalize_detection_format(format) == kDetectionFormatBbox;
}

bool detection_format_is_pose(const std::string& format) {
  const std::string fmt = normalize_detection_format(format);
  return fmt == kDetectionFormatBboxPose || fmt == "POSE";
}

bool detection_format_is_segmentation(const std::string& format) {
  const std::string fmt = normalize_detection_format(format);
  return fmt == kDetectionFormatBboxSegmentation || fmt == "BBOX_SEG" || fmt == "SEGMENTATION" ||
         fmt == "SEG";
}

bool detection_format_is_segmentation_pose(const std::string& format) {
  const std::string fmt = normalize_detection_format(format);
  return fmt == kDetectionFormatBboxSegmentationPose || fmt == "BBOX_SEG_POSE" ||
         fmt == "SEGMENTATION_POSE" || fmt == "SEG_POSE";
}

bool detection_format_is_bbox_family(const std::string& format) {
  return detection_format_is_bbox(format) || detection_format_is_pose(format) ||
         detection_format_is_segmentation(format) || detection_format_is_segmentation_pose(format);
}

std::vector<Box> parse_bbox_bytes(const std::vector<uint8_t>& bytes, int img_w, int img_h,
                                  int expected_topk, bool strict) {
  return parse_bbox_records(bytes, img_w, img_h, expected_topk, strict).boxes;
}

namespace {
// Per-slot bytes following each box; 0 for plain BBOX, which needs no extra bound.
std::size_t extended_extension_bytes(const std::string& format) {
  const std::size_t mask_bytes =
      static_cast<std::size_t>(kDecodedMaskWidth) * static_cast<std::size_t>(kDecodedMaskHeight);
  if (detection_format_is_segmentation_pose(format)) {
    return mask_bytes + sizeof(RawPoseOut);
  }
  if (detection_format_is_segmentation(format)) {
    return mask_bytes;
  }
  if (detection_format_is_pose(format)) {
    return sizeof(RawPoseOut);
  }
  return 0;
}
BoxDecodeResult decode_bbox_tensor_impl(const simaai::neat::Tensor& tensor, int img_w, int img_h,
                                        int expected_topk, bool strict, int row_cap) {
  if (!read_feature_format(tensor).empty()) {
    throw std::runtime_error(
        "bbox tensor is a SuperPoint feature payload; use decode_superpoint_tensor");
  }
  if (!tensor.storage) {
    throw std::runtime_error("bbox tensor missing storage");
  }
  if (!tensor.is_dense()) {
    throw std::runtime_error("bbox tensor must be dense");
  }

  const std::string fmt = read_detection_format(tensor);
  if (!fmt.empty() && !detection_format_is_bbox_family(fmt)) {
    throw std::runtime_error("bbox tensor format mismatch: " + fmt);
  }

  BoxDecodeResult out;
  out.raw = copy_detection_payload(tensor, "bbox");
  // The box region is strided by the slot count, not by the buffer size: without this
  // bound a corrupt count reads mask bytes as boxes and strict mode never fires.
  int parse_topk = expected_topk;
  if (const std::size_t ext = extended_extension_bytes(fmt);
      ext > 0 && !is_masks_v1_payload(out.raw) && !is_masks_pose_v1_payload(out.raw)) {
    const std::size_t capacity = infer_extended_capacity(out.raw, ext, "bbox", strict);
    parse_topk = expected_topk > 0
                     ? static_cast<int>(
                           std::min<std::size_t>(static_cast<std::size_t>(expected_topk), capacity))
                     : static_cast<int>(std::min<std::size_t>(
                           capacity, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  }
  out.boxes = parse_bbox_records(out.raw, img_w, img_h, parse_topk, strict, row_cap).boxes;
  return out;
}
} // namespace

BoxDecodeResult decode_bbox_tensor(const simaai::neat::Tensor& tensor, int img_w, int img_h,
                                   int expected_topk, bool strict) {
  return decode_bbox_tensor_impl(tensor, img_w, img_h, expected_topk, strict, /*row_cap=*/0);
}

OrientedDecodeTensors decode_obb_tensor(const Tensor& tensor) {
  if (!tensor.semantic.detection ||
      tensor.semantic.detection->format != kDetectionFormatBboxObbV1 ||
      tensor.dtype != TensorDType::UInt8 || tensor.shape.size() != 1 || tensor.shape[0] <= 0 ||
      !tensor.is_dense())
    throw std::invalid_argument("decode_obb requires a dense rank-one UInt8 BBOX_OBB_V1 tensor");
  const auto bytes = copy_detection_payload(tensor, "oriented boxes");
  OrientedBoxesHeaderV1 header;
  if (bytes.size() < sizeof(header))
    throw std::invalid_argument("oriented header is truncated");
  std::memcpy(&header, bytes.data(), sizeof(header));
  if (header.magic != 0x3156424f || header.version != 1 || header.header_bytes != 32 ||
      header.flags != 0 || header.capacity < 1 || header.capacity > 65536 ||
      header.count > header.capacity || header.records_offset != 32 || header.record_stride != 32 ||
      header.total_bytes != 32u + 32u * header.capacity || header.total_bytes != bytes.size() ||
      header.total_bytes != static_cast<std::uint64_t>(tensor.shape[0]))
    throw std::invalid_argument("invalid oriented V1 header or extent");
  // Complete validation before allocation/publication; signed finite extents are intentional.
  for (std::uint32_t i = 0; i < header.capacity; ++i) {
    OrientedBoxRecordV1 record;
    const auto* row = bytes.data() + 32 + std::size_t(i) * 32;
    std::memcpy(&record, row, sizeof(record));
    if (i >= header.count) {
      if (std::any_of(row, row + 32, [](auto b) { return b != 0; }))
        throw std::invalid_argument("oriented unused capacity must be zero");
    } else if (!std::isfinite(record.center_x) || !std::isfinite(record.center_y) ||
               !std::isfinite(record.width) || !std::isfinite(record.height) ||
               !std::isfinite(record.angle_radians) || !std::isfinite(record.score) ||
               record.score < 0 || record.score > 1 || record.class_id < 0 ||
               record.reserved != 0) {
      throw std::invalid_argument("invalid oriented V1 record");
    }
  }
  const auto make = [count = std::int64_t(header.count)](TensorDType dtype, int columns) {
    Tensor result;
    result.storage = make_cpu_owned_storage(std::size_t(count) * columns * 4);
    result.device = {DeviceType::CPU, 0};
    result.dtype = dtype;
    result.layout = TensorLayout::Unknown;
    result.read_only = false;
    result.shape =
        columns == 1 ? std::vector<std::int64_t>{count} : std::vector<std::int64_t>{count, columns};
    result.strides_bytes =
        columns == 1 ? std::vector<std::int64_t>{4} : std::vector<std::int64_t>{columns * 4, 4};
    return result;
  };
  OrientedDecodeTensors result{make(TensorDType::Float32, 5), make(TensorDType::Float32, 1),
                               make(TensorDType::Int32, 1)};
  if (header.count) {
    auto geometry = result.geometry.storage->map(MapMode::Write);
    auto scores = result.scores.storage->map(MapMode::Write);
    auto classes = result.class_ids.storage->map(MapMode::Write);
    for (std::size_t i = 0; i < header.count; ++i) {
      const auto* row = bytes.data() + 32 + i * 32;
      std::memcpy(static_cast<std::byte*>(geometry.data) + i * 20, row, 20);
      std::memcpy(static_cast<std::byte*>(scores.data) + i * 4, row + 20, 4);
      std::memcpy(static_cast<std::byte*>(classes.data) + i * 4, row + 24, 4);
    }
  }
  return result;
}

OrientedDecodeTensorList decode_obb(const TensorList& tensors) {
  OrientedDecodeTensorList result;
  result.reserve(tensors.size());
  for (const auto& tensor : tensors)
    result.push_back(decode_obb_tensor(tensor));
  return result;
}

simaai::neat::Tensor boxes_to_tensor(const std::vector<Box>& boxes) {
  const int64_t n = static_cast<int64_t>(boxes.size());
  const std::size_t bytes =
      static_cast<std::size_t>(n) * static_cast<std::size_t>(kDecodedBoxColumns) * sizeof(float);

  auto storage = simaai::neat::make_cpu_owned_storage(bytes);
  if (bytes > 0) {
    simaai::neat::Mapping dst = storage->map(simaai::neat::MapMode::Write);
    auto* out = static_cast<float*>(dst.data);
    for (int64_t i = 0; i < n; ++i) {
      const Box& b = boxes[static_cast<std::size_t>(i)];
      float* row = out + i * kDecodedBoxColumns;
      row[0] = b.x1;
      row[1] = b.y1;
      row[2] = b.x2;
      row[3] = b.y2;
      row[4] = b.score;
      row[5] = static_cast<float>(b.class_id);
    }
  }

  simaai::neat::Tensor t;
  t.storage = std::move(storage);
  t.device = {simaai::neat::DeviceType::CPU, 0};
  t.read_only = false;
  t.byte_offset = 0;
  t.dtype = simaai::neat::TensorDType::Float32;
  t.layout = simaai::neat::TensorLayout::Unknown;
  t.shape = {n, kDecodedBoxColumns};
  t.strides_bytes = {kDecodedBoxColumns * static_cast<int64_t>(sizeof(float)),
                     static_cast<int64_t>(sizeof(float))};
  return t;
}

simaai::neat::TensorList decode_bbox(const simaai::neat::TensorList& bbox_tensors, int img_w,
                                     int img_h, int top_k, bool strict) {
  simaai::neat::TensorList out;
  out.reserve(bbox_tensors.size());
  for (std::size_t i = 0; i < bbox_tensors.size(); ++i) {
    const simaai::neat::Tensor& in = bbox_tensors[i];
    if (!read_feature_format(in).empty()) {
      throw std::runtime_error("decode_bbox: input tensor " + std::to_string(i) +
                               " is a SuperPoint feature payload; use decode_superpoint");
    }
    const std::string fmt = read_detection_format(in);
    // Prefer the type-honest detection tag. The producer (EV74 box-decode
    // plugin) does not yet stamp it, so fall back to recognizing the canonical
    // BBOX wire shape (rank-1 UInt8) — the same criteria the runtime already
    // uses internally in try_decode_bbox_payload_tensor_sample. A tensor tagged
    // as some *other* detection format is rejected outright.
    const bool looks_like_bbox_wire =
        in.shape.size() == 1U && in.dtype == simaai::neat::TensorDType::UInt8;
    if (!fmt.empty()) {
      if (!detection_format_is_bbox_family(fmt)) {
        throw std::runtime_error("decode_bbox: input tensor " + std::to_string(i) +
                                 " has detection format '" + fmt +
                                 "', expected a BBOX-family format");
      }
    } else if (!looks_like_bbox_wire) {
      throw std::runtime_error(
          "decode_bbox: input tensor " + std::to_string(i) +
          " is not a BBOX tensor (no detection tag and not a rank-1 UInt8 buffer)");
    }
    BoxDecodeResult decoded = decode_bbox_tensor_impl(in, img_w, img_h, /*expected_topk=*/0, strict,
                                                      /*row_cap=*/top_k);
    out.push_back(boxes_to_tensor(decoded.boxes));
  }
  return out;
}

PoseDecodeTensors decode_pose_tensor(const simaai::neat::Tensor& tensor, int img_w, int img_h,
                                     int top_k, bool strict) {
  validate_extended_detection_format(tensor, "pose", detection_format_is_pose);
  std::vector<uint8_t> bytes = copy_detection_payload(tensor, "pose");
  if (is_masks_v1_payload(bytes))
    throw std::runtime_error("masks V1 payload carries no keypoints; use decode_segmentation");
  if (is_masks_pose_v1_payload(bytes))
    throw std::runtime_error("masks-pose V1 payload requires decode_segmentation_pose");
  const std::size_t capacity = infer_extended_capacity(bytes, sizeof(RawPoseOut), "pose", strict);
  const int parse_topk =
      top_k > 0 ? static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(top_k), capacity))
                : static_cast<int>(std::min<std::size_t>(
                      capacity, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  ParsedBoxRecords parsed = parse_bbox_records(bytes, img_w, img_h, parse_topk, strict);
  PoseDecodeTensors out;
  out.boxes = boxes_to_tensor(parsed.boxes);
  out.keypoints = keypoints_to_tensor(bytes, parsed.record_indices,
                                      sizeof(uint32_t) + capacity * sizeof(RawBox));
  return out;
}

PoseDecodeTensorList decode_pose(const simaai::neat::TensorList& pose_tensors, int img_w, int img_h,
                                 int top_k, bool strict) {
  PoseDecodeTensorList out;
  out.reserve(pose_tensors.size());
  for (std::size_t i = 0; i < pose_tensors.size(); ++i) {
    try {
      out.push_back(decode_pose_tensor(pose_tensors[i], img_w, img_h, top_k, strict));
    } catch (const std::runtime_error& e) {
      throw std::runtime_error("decode_pose: input tensor " + std::to_string(i) + ": " + e.what());
    }
  }
  return out;
}

SegmentationDecodeTensors decode_segmentation_tensor(const simaai::neat::Tensor& tensor, int img_w,
                                                     int img_h, int top_k, bool strict) {
  validate_extended_detection_format(tensor, "segmentation", detection_format_is_segmentation);
  std::vector<uint8_t> bytes = copy_detection_payload(tensor, "segmentation");
  if (is_masks_v1_payload(bytes)) {
    const auto header = masks_v1_header(bytes);
    ParsedBoxRecords parsed = parse_masks_v1_records(bytes, img_w, img_h, top_k, strict);
    SegmentationDecodeTensors out;
    out.boxes = boxes_to_tensor(parsed.boxes);
    out.masks = masks_to_tensor(bytes, parsed.record_indices, header.masks_offset,
                                header.mask_height, header.mask_width);
    return out;
  }
  if (is_masks_pose_v1_payload(bytes))
    throw std::runtime_error("masks-pose V1 payload requires decode_segmentation_pose");
  const std::size_t mask_bytes =
      static_cast<std::size_t>(kDecodedMaskWidth) * static_cast<std::size_t>(kDecodedMaskHeight);
  const std::size_t capacity = infer_extended_capacity(bytes, mask_bytes, "segmentation", strict);
  const int parse_topk =
      top_k > 0 ? static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(top_k), capacity))
                : static_cast<int>(std::min<std::size_t>(
                      capacity, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  ParsedBoxRecords parsed = parse_bbox_records(bytes, img_w, img_h, parse_topk, strict);
  SegmentationDecodeTensors out;
  out.boxes = boxes_to_tensor(parsed.boxes);
  out.masks = masks_to_tensor(bytes, parsed.record_indices, capacity);
  return out;
}

SegmentationDecodeTensorList
decode_segmentation(const simaai::neat::TensorList& segmentation_tensors, int img_w, int img_h,
                    int top_k, bool strict) {
  SegmentationDecodeTensorList out;
  out.reserve(segmentation_tensors.size());
  for (std::size_t i = 0; i < segmentation_tensors.size(); ++i) {
    try {
      out.push_back(
          decode_segmentation_tensor(segmentation_tensors[i], img_w, img_h, top_k, strict));
    } catch (const std::runtime_error& e) {
      throw std::runtime_error("decode_segmentation: input tensor " + std::to_string(i) + ": " +
                               e.what());
    }
  }
  return out;
}

void tag_detection_format(simaai::neat::Tensor& tensor, std::string format) {
  if (!tensor.semantic.detection.has_value()) {
    tensor.semantic.detection = simaai::neat::DetectionSpec{};
  }
  tensor.semantic.detection->format = std::move(format);
}

std::string read_detection_format(const simaai::neat::Tensor& tensor) {
  if (tensor.semantic.detection.has_value() && !tensor.semantic.detection->format.empty()) {
    return tensor.semantic.detection->format;
  }
  // Back-compat: legacy producers tagged the BBOX wire format on TessSpec::format.
  // TessSpec semantically describes MLA tile geometry, not detection payloads — so this
  // fallback exists only to bridge the producer migration and will be removed once every
  // BBOX-emitting site calls `tag_detection_format` instead.
  if (tensor.semantic.tess.has_value()) {
    return tensor.semantic.tess->format;
  }
  return {};
}

namespace {

std::string sample_payload_format(const simaai::neat::Sample& sample) {
  if (!sample.payload_tag.empty())
    return sample.payload_tag;
  if (!sample.format.empty())
    return sample.format;
  return {};
}

} // namespace

SegmentationPoseDecodeTensors decode_segmentation_pose_tensor(const simaai::neat::Tensor& tensor,
                                                              int img_w, int img_h, int top_k,
                                                              bool strict) {
  validate_extended_detection_format(tensor, "segmentation-pose",
                                     detection_format_is_segmentation_pose);
  std::vector<uint8_t> bytes = copy_detection_payload(tensor, "segmentation-pose");
  if (is_masks_v1_payload(bytes))
    throw std::runtime_error("masks V1 payload carries no keypoints; use decode_segmentation");
  if (is_masks_pose_v1_payload(bytes)) {
    const auto header = masks_pose_v1_header(bytes);
    const ParsedBoxRecords parsed = parse_masks_pose_v1_records(
        bytes, img_w, img_h, /*expected_topk=*/0, strict, /*row_cap=*/top_k);
    SegmentationPoseDecodeTensors out;
    out.boxes = boxes_to_tensor(parsed.boxes);
    out.masks = masks_to_tensor(bytes, parsed.record_indices, header.masks_offset,
                                header.mask_height, header.mask_width);
    out.keypoints = keypoints_to_tensor(bytes, parsed.record_indices, header.poses_offset);
    return out;
  }
  const std::size_t mask_bytes =
      static_cast<std::size_t>(kDecodedMaskWidth) * static_cast<std::size_t>(kDecodedMaskHeight);
  // Every region — boxes, masks, poses — is strided by the same slot count, so one
  // division still recovers it: body == capacity * (sizeof(RawBox) + mask + pose).
  // A decoder that strided the box array differently from its extension regions
  // could not be parsed this way.
  const std::size_t capacity =
      infer_extended_capacity(bytes, mask_bytes + sizeof(RawPoseOut), "segmentation-pose", strict);
  const int parse_topk =
      top_k > 0 ? static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(top_k), capacity))
                : static_cast<int>(std::min<std::size_t>(
                      capacity, static_cast<std::size_t>(std::numeric_limits<int>::max())));
  ParsedBoxRecords parsed = parse_bbox_records(bytes, img_w, img_h, parse_topk, strict);
  SegmentationPoseDecodeTensors out;
  out.boxes = boxes_to_tensor(parsed.boxes);
  out.masks = masks_to_tensor(bytes, parsed.record_indices, capacity);
  out.keypoints = keypoints_to_tensor(bytes, parsed.record_indices,
                                      sizeof(uint32_t) + capacity * (sizeof(RawBox) + mask_bytes));
  return out;
}

SegmentationPoseDecodeTensorList decode_segmentation_pose(const simaai::neat::TensorList& tensors,
                                                          int img_w, int img_h, int top_k,
                                                          bool strict) {
  SegmentationPoseDecodeTensorList out;
  out.reserve(tensors.size());
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    try {
      out.push_back(decode_segmentation_pose_tensor(tensors[i], img_w, img_h, top_k, strict));
    } catch (const std::runtime_error& e) {
      throw std::runtime_error("decode_segmentation_pose: input tensor " + std::to_string(i) +
                               ": " + e.what());
    }
  }
  return out;
}

void tag_detection_format_in_sample(simaai::neat::Sample& sample) {
  // A BoxDecode route publishes its decoded tensor first. With
  // BoxDecodeType::EdgeTamTrack the model's raw tensors follow it and keep no
  // detection tag.
  const bool decoded_first = sample.kind == simaai::neat::SampleKind::TensorSet &&
                             sample.tensors.size() > 1U &&
                             sample.tensors.front().dtype == simaai::neat::TensorDType::UInt8 &&
                             sample.tensors.front().shape.size() == 1U;
  if (sample.kind == simaai::neat::SampleKind::TensorSet &&
      (sample.tensors.size() == 1U || decoded_first)) {
    simaai::neat::Tensor& tensor = sample.tensors.front();
    std::string fmt = sample_payload_format(sample);
    if (fmt.empty()) {
      fmt = read_detection_format(tensor); // may pick up legacy tess-tagged BBOX
    }
    // Checked first: the combined token must not be swallowed by a future
    // substring-matching pose or segmentation predicate.
    if (fmt == kDetectionFormatBboxObbV1) {
      tag_detection_format(tensor, kDetectionFormatBboxObbV1);
    } else if (detection_format_is_segmentation_pose(fmt)) {
      tag_detection_format(tensor, kDetectionFormatBboxSegmentationPose);
    } else if (detection_format_is_bbox(fmt)) {
      tag_detection_format(tensor, kDetectionFormatBbox);
    } else if (detection_format_is_pose(fmt)) {
      tag_detection_format(tensor, kDetectionFormatBboxPose);
    } else if (detection_format_is_segmentation(fmt)) {
      tag_detection_format(tensor, kDetectionFormatBboxSegmentation);
    }
  } else if (sample.kind == simaai::neat::SampleKind::Bundle) {
    for (auto& field : sample.fields) {
      tag_detection_format_in_sample(field);
    }
  }
}

} // namespace simaai::neat
