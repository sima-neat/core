#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/DetectionTypes.h"
#include "pipeline/Graph.h"
#include "pipeline/TensorCore.h"
#include "test_main.h"
#include "test_utils.h"

#include <gst/gst.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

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
  RawPosePoint points[static_cast<std::size_t>(simaai::neat::kDecodedPoseKeypoints)];
};

static_assert(sizeof(RawBox) == 24);
static_assert(sizeof(RawPoseOut) == 204);

simaai::neat::Tensor make_wire_tensor(const std::vector<uint8_t>& payload,
                                      const std::string& format) {
  using namespace simaai::neat;
  auto storage = make_cpu_owned_storage(payload.size());
  auto map = storage->map(MapMode::Write);
  if (map.data && map.size_bytes >= payload.size()) {
    std::memcpy(map.data, payload.data(), payload.size());
  }

  Tensor tensor;
  tensor.storage = storage;
  tensor.dtype = TensorDType::UInt8;
  tensor.layout = TensorLayout::Unknown;
  tensor.shape = {static_cast<int64_t>(payload.size())};
  tensor.device = {DeviceType::CPU, 0};
  tensor.read_only = true;
  tag_detection_format(tensor, format);
  return tensor;
}

std::vector<uint8_t> make_pose_payload(uint32_t count, std::size_t capacity) {
  std::vector<uint8_t> out(sizeof(uint32_t) + capacity * sizeof(RawBox) +
                           capacity * sizeof(RawPoseOut));
  std::memcpy(out.data(), &count, sizeof(count));

  std::vector<RawBox> boxes(capacity);
  boxes[0] = RawBox{.x = 10, .y = 20, .w = 30, .h = 40, .score = 0.75f, .cls = 3};
  if (capacity > 1) {
    boxes[1] = RawBox{.x = 1, .y = 2, .w = 3, .h = 4, .score = 0.5f, .cls = 4};
  }
  std::memcpy(out.data() + sizeof(uint32_t), boxes.data(), capacity * sizeof(RawBox));

  const std::size_t pose_base = sizeof(uint32_t) + capacity * sizeof(RawBox);
  for (std::size_t box = 0; box < capacity; ++box) {
    RawPoseOut pose{};
    for (std::size_t point = 0;
         point < static_cast<std::size_t>(simaai::neat::kDecodedPoseKeypoints); ++point) {
      pose.points[point].x = static_cast<uint32_t>(1000 + box * 100 + point);
      pose.points[point].y = static_cast<uint32_t>(2000 + box * 100 + point);
      pose.points[point].visible = 0.01f * static_cast<float>(point + 1);
    }
    std::memcpy(out.data() + pose_base + box * sizeof(RawPoseOut), &pose, sizeof(pose));
  }
  return out;
}

std::vector<uint8_t> make_segmentation_payload(uint32_t count, std::size_t capacity) {
  const std::size_t mask_bytes = static_cast<std::size_t>(simaai::neat::kDecodedMaskWidth) *
                                 static_cast<std::size_t>(simaai::neat::kDecodedMaskHeight);
  std::vector<uint8_t> out(sizeof(uint32_t) + capacity * sizeof(RawBox) + capacity * mask_bytes);
  std::memcpy(out.data(), &count, sizeof(count));

  std::vector<RawBox> boxes(capacity);
  boxes[0] = RawBox{.x = 5, .y = 6, .w = 7, .h = 8, .score = 0.25f, .cls = 9};
  if (capacity > 1) {
    boxes[1] = RawBox{.x = 15, .y = 16, .w = 17, .h = 18, .score = 0.5f, .cls = 10};
  }
  std::memcpy(out.data() + sizeof(uint32_t), boxes.data(), capacity * sizeof(RawBox));

  const std::size_t mask_base = sizeof(uint32_t) + capacity * sizeof(RawBox);
  for (std::size_t box = 0; box < capacity; ++box) {
    uint8_t* mask = out.data() + mask_base + box * mask_bytes;
    for (std::size_t i = 0; i < mask_bytes; ++i) {
      mask[i] = static_cast<uint8_t>((box + i) & 0xffU);
    }
  }
  return out;
}

// SegmentationMasksHeaderV1 payload: header, `capacity` records, 16-byte alignment,
// then `capacity` H x W masks. Slot i's mask is filled with (i + 1) * 3.
std::vector<uint8_t> make_masks_v1_payload(uint32_t count, uint32_t capacity, uint32_t height,
                                           uint32_t width) {
  simaai::neat::SegmentationMasksHeaderV1 header;
  header.count = count;
  header.capacity = capacity;
  header.mask_height = height;
  header.mask_width = width;
  header.mask_stride = height * width;
  header.masks_offset = (48U + capacity * 24U + 15U) / 16U * 16U;
  header.total_bytes = header.masks_offset + capacity * header.mask_stride;
  std::vector<uint8_t> out(header.total_bytes, 0);
  std::memcpy(out.data(), &header, sizeof(header));
  for (uint32_t slot = 0; slot < capacity; ++slot) {
    // Slot 0 is an empty mask: an all-zero box that keeps its score and index.
    const RawBox box = slot == 0 ? RawBox{.score = 0.875f, .cls = 3}
                                 : RawBox{.x = int32_t(10 * slot),
                                          .y = int32_t(20 * slot),
                                          .w = 5,
                                          .h = 6,
                                          .score = 0.5f,
                                          .cls = int32_t(slot)};
    std::memcpy(out.data() + 48 + slot * 24, &box, sizeof(box));
    std::memset(out.data() + header.masks_offset + slot * header.mask_stride,
                static_cast<int>((slot + 1) * 3), header.mask_stride);
  }
  return out;
}

// Combined seg+pose is box-leading with three regions, each strided by the same slot
// count: [count][boxes][masks][poses]. Every slot is filled with a value that identifies
// it, so a region read at the wrong base or stride produces a recognisably wrong number
// rather than plausible data.
std::vector<uint8_t> make_segmentation_pose_payload(uint32_t count, std::size_t capacity) {
  const std::size_t mask_bytes = static_cast<std::size_t>(simaai::neat::kDecodedMaskWidth) *
                                 static_cast<std::size_t>(simaai::neat::kDecodedMaskHeight);
  std::vector<uint8_t> out(sizeof(uint32_t) +
                           capacity * (sizeof(RawBox) + mask_bytes + sizeof(RawPoseOut)));
  std::memcpy(out.data(), &count, sizeof(count));

  std::vector<RawBox> boxes(capacity);
  for (std::size_t slot = 0; slot < capacity; ++slot) {
    boxes[slot] = RawBox{.x = static_cast<int32_t>(100 + slot),
                         .y = static_cast<int32_t>(200 + slot),
                         .w = 30,
                         .h = 40,
                         .score = 0.5f,
                         .cls = static_cast<int32_t>(7 + slot)};
  }
  std::memcpy(out.data() + sizeof(uint32_t), boxes.data(), capacity * sizeof(RawBox));

  // Slot i's mask is filled with (i + 1). Reading the pose region by mistake would land on
  // keypoint bytes instead, which are never 1 or 2.
  const std::size_t mask_base = sizeof(uint32_t) + capacity * sizeof(RawBox);
  for (std::size_t slot = 0; slot < capacity; ++slot) {
    std::memset(out.data() + mask_base + slot * mask_bytes, static_cast<int>(slot + 1), mask_bytes);
  }

  // Poses start after the whole mask region, not immediately after the boxes as in a
  // pose-only payload. That extra capacity * mask_bytes offset is the part unique to this
  // format, so the keypoint values below are what catches it being dropped.
  const std::size_t pose_base = mask_base + capacity * mask_bytes;
  for (std::size_t slot = 0; slot < capacity; ++slot) {
    RawPoseOut pose{};
    for (std::size_t point = 0;
         point < static_cast<std::size_t>(simaai::neat::kDecodedPoseKeypoints); ++point) {
      pose.points[point].x = static_cast<uint32_t>(1000 * (slot + 1) + point);
      pose.points[point].y = static_cast<uint32_t>(2000 * (slot + 1) + point);
      pose.points[point].visible = 0.01f * static_cast<float>(point + 1);
    }
    std::memcpy(out.data() + pose_base + slot * sizeof(RawPoseOut), &pose, sizeof(pose));
  }
  return out;
}

// SegmentationPoseHeaderV1 payload: header, boxes, poses, then masks. Offsets are computed
// here, independently of the decoder; slots carry the same values as the headerless payload.
std::vector<uint8_t> make_masks_pose_v1_payload(uint32_t count, uint32_t capacity, uint32_t height,
                                                uint32_t width) {
  simaai::neat::SegmentationPoseHeaderV1 header;
  header.count = count;
  header.capacity = capacity;
  header.mask_height = height;
  header.mask_width = width;
  header.mask_stride = height * width;
  header.poses_offset = (64U + capacity * 24U + 15U) / 16U * 16U;
  header.masks_offset = (header.poses_offset + capacity * 204U + 15U) / 16U * 16U;
  header.total_bytes = header.masks_offset + capacity * header.mask_stride;
  std::vector<uint8_t> out(header.total_bytes, 0);
  std::memcpy(out.data(), &header, sizeof(header));
  for (uint32_t slot = 0; slot < capacity; ++slot) {
    const RawBox box{.x = static_cast<int32_t>(100 + slot),
                     .y = static_cast<int32_t>(200 + slot),
                     .w = 30,
                     .h = 40,
                     .score = 0.5f,
                     .cls = static_cast<int32_t>(7 + slot)};
    std::memcpy(out.data() + 64 + slot * 24, &box, sizeof(box));
    RawPoseOut pose{};
    for (uint32_t point = 0; point < 17; ++point)
      pose.points[point] = {1000 * (slot + 1) + point, 2000 * (slot + 1) + point,
                            0.01f * static_cast<float>(point + 1)};
    std::memcpy(out.data() + header.poses_offset + slot * 204, &pose, sizeof(pose));
    std::memset(out.data() + header.masks_offset + slot * header.mask_stride,
                static_cast<int>(slot + 1), header.mask_stride);
  }
  return out;
}

std::vector<float> tensor_float_values(const simaai::neat::Tensor& tensor) {
  std::vector<uint8_t> bytes = tensor.copy_payload_bytes();
  std::vector<float> values(bytes.size() / sizeof(float));
  if (!values.empty()) {
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  }
  return values;
}

// The first `n` float values of a decoded tensor (fewer if the tensor is shorter).
std::vector<float> leading_values(const simaai::neat::Tensor& tensor, std::size_t n) {
  const std::vector<float> values = tensor_float_values(tensor);
  const std::size_t count = std::min(n, values.size());
  return std::vector<float>(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count));
}

void check_boxdecode_tensor_roundtrip(const simaai::neat::Tensor& tensor) {
  using namespace simaai::neat;
  const std::string format = read_detection_format(tensor);
  const TensorList inputs{tensor};

  InputOptions input;
  input.memory_policy = InputMemoryPolicy::SystemMemory;
  Graph graph;
  graph.add(nodes::Input(input));
  graph.add(nodes::Output(OutputOptions::Latest()));
  Run run = graph.build(inputs);
  require(run.push(inputs), format + " tensor push failed");
  const auto pulled = run.pull(1000);
  require(pulled.has_value(), format + " tensor pull timed out");

  const std::shared_ptr<GstCaps> caps(gst_caps_from_string(pulled->caps_string.c_str()),
                                      gst_caps_unref);
  const auto* structure = caps ? gst_caps_get_structure(caps.get(), 0) : nullptr;
  const char* actual = structure ? gst_structure_get_string(structure, "format") : nullptr;
  require(actual && format == actual, format + " tensor changed caps to " + pulled->caps_string);
  const auto tensors = tensors_from_sample(*pulled);
  require(tensors.size() == 1, format + " tensor round trip changed tensor count");
  require(read_detection_format(tensors.front()) == format, format + " tensor lost detection tag");
  require(tensors.front().copy_payload_bytes() == tensor.copy_payload_bytes(),
          format + " tensor changed payload bytes");
}

bool throws_with(const std::function<void()>& fn, const std::string& needle) {
  try {
    fn();
  } catch (const std::exception& e) {
    return std::string(e.what()).find(needle) != std::string::npos;
  }
  return false;
}

} // namespace

RUN_TEST(
    "unit_detection_types_boxdecode_payloads_test", ([] {
      using namespace simaai::neat;

      {
        // Independent byte golden: signed extents and raw angle must survive unchanged.
        const std::array<std::uint32_t, 8> header{0x3156424f, 0x00200001, 96, 1, 2, 32, 32, 0};
        const std::array<float, 6> values{-4.f, 12.f, -32.f, 48.f, .4f, .5f};
        std::vector<std::uint8_t> bytes(96, 0);
        std::memcpy(bytes.data(), header.data(), 32);
        std::memcpy(bytes.data() + 32, values.data(), 24);
        const std::int32_t cls = 9;
        std::memcpy(bytes.data() + 56, &cls, 4);
        const auto tensor = make_wire_tensor(bytes, kDetectionFormatBboxObbV1);
        const auto decoded = decode_obb({tensor});
        require(decoded.size() == 1 && decoded[0].geometry.shape == std::vector<int64_t>{1, 5} &&
                    decoded[0].class_ids.dtype == TensorDType::Int32,
                "OBB typed shape/dtype contract");
        const auto geometry = tensor_float_values(decoded[0].geometry);
        require(geometry == std::vector<float>({-4.f, 12.f, -32.f, 48.f, .4f}),
                "OBB parser performed forbidden geometry mapping");
        const auto fails = [](const Tensor& value) {
          try {
            (void)decode_obb_tensor(value);
          } catch (const std::exception&) {
            return true;
          }
          return false;
        };
        require(fails(make_wire_tensor(bytes, kDetectionFormatBbox)), "OBB accepted BBOX tag");
        for (std::size_t offset : {0U, 4U, 6U, 8U, 12U, 16U, 20U, 24U, 28U, 60U, 64U}) {
          auto corrupt = bytes;
          corrupt[offset] ^= 0xff;
          require(fails(make_wire_tensor(corrupt, kDetectionFormatBboxObbV1)),
                  "OBB corrupt header/reserved/tail accepted");
        }
        for (std::int64_t length : {0, -1, 95, 97}) {
          auto invalid_view = tensor;
          invalid_view.shape = {length};
          require(fails(invalid_view), "OBB decoded backing bytes beyond its declared extent");
        }
        auto trailing = bytes;
        trailing.push_back(0);
        require(fails(make_wire_tensor(trailing, kDetectionFormatBboxObbV1)),
                "OBB appended logical bytes accepted");
        bool raw_rejected = false;
        try {
          (void)parse_bbox_bytes(bytes, 64, 64, 4, false);
        } catch (const std::exception&) {
          raw_rejected = true;
        }
        require(raw_rejected, "legacy permissive parser accepted OBB magic");
        bytes.resize(95);
        require(fails(make_wire_tensor(bytes, kDetectionFormatBboxObbV1)),
                "OBB truncation accepted");
        bool rejected = false;
        try {
          (void)decode_bbox({tensor});
        } catch (const std::exception&) {
          rejected = true;
        }
        require(rejected, "legacy BBOX parser accepted oriented carrier");
      }

      require(detection_format_is_bbox(kDetectionFormatBbox), "BBOX predicate failed");
      require(detection_format_is_pose(kDetectionFormatBboxPose), "pose predicate failed");
      require(detection_format_is_segmentation(kDetectionFormatBboxSegmentation),
              "segmentation predicate failed");
      require(detection_format_is_bbox_family(kDetectionFormatBboxPose),
              "pose should be BBOX-family");

      // Coordinate + extent is a public wire boundary, not a signed-int32
      // arithmetic contract. Positive overflow must remain a valid wide box;
      // negative overflow keeps strict decoding's existing degenerate-box policy.
      const std::array<RawBox, 2> extreme_boxes{{{.x = std::numeric_limits<int32_t>::max(),
                                                  .y = std::numeric_limits<int32_t>::max(),
                                                  .w = std::numeric_limits<int32_t>::max(),
                                                  .h = std::numeric_limits<int32_t>::max(),
                                                  .score = .75f,
                                                  .cls = 1},
                                                 {.x = std::numeric_limits<int32_t>::min(),
                                                  .y = std::numeric_limits<int32_t>::min(),
                                                  .w = std::numeric_limits<int32_t>::min(),
                                                  .h = std::numeric_limits<int32_t>::min(),
                                                  .score = .5f,
                                                  .cls = 2}}};
      std::vector<uint8_t> extreme_bytes(sizeof(uint32_t) + sizeof(extreme_boxes));
      const uint32_t extreme_count = extreme_boxes.size();
      std::memcpy(extreme_bytes.data(), &extreme_count, sizeof(extreme_count));
      std::memcpy(extreme_bytes.data() + sizeof(extreme_count), extreme_boxes.data(),
                  sizeof(extreme_boxes));
      for (bool strict : {false, true}) {
        const auto boxes = parse_bbox_bytes(extreme_bytes, 0, 0, 0, strict);
        require(boxes.size() == (strict ? 2U : 1U),
                "wide coordinate arithmetic changed degenerate-box policy");
        require(boxes[0].x2 == 4294967296.0f && boxes[0].y2 == 4294967296.0f,
                "positive coordinate sum overflowed int32");
        if (strict)
          require(boxes[1].x2 == -4294967296.0f && boxes[1].y2 == -4294967296.0f,
                  "negative coordinate sum overflowed int32");
      }

      const Tensor pose_tensor =
          make_wire_tensor(make_pose_payload(2, 2), kDetectionFormatBboxPose);
      const PoseDecodeTensorList pose = decode_pose(TensorList{pose_tensor});
      require(pose.size() == 1, "decode_pose should be positional 1:1");
      require(pose[0].boxes.dtype == TensorDType::Float32, "pose boxes dtype mismatch");
      require(pose[0].boxes.shape == std::vector<int64_t>({2, kDecodedBoxColumns}),
              "pose boxes shape mismatch");
      require(pose[0].keypoints.dtype == TensorDType::Float32, "pose keypoints dtype mismatch");
      require(pose[0].keypoints.shape ==
                  std::vector<int64_t>({2, kDecodedPoseKeypoints, kDecodedPoseColumns}),
              "pose keypoints shape mismatch");
      const std::vector<float> pose_boxes = tensor_float_values(pose[0].boxes);
      require(pose_boxes[0] == 10.0f && pose_boxes[2] == 40.0f && pose_boxes[5] == 3.0f,
              "pose boxes values mismatch");
      const std::vector<float> keypoints = tensor_float_values(pose[0].keypoints);
      require(keypoints[0] == 1000.0f && keypoints[1] == 2000.0f, "first pose keypoint mismatch");
      require(keypoints[static_cast<std::size_t>(kDecodedPoseColumns) *
                        static_cast<std::size_t>(kDecodedPoseKeypoints)] == 1100.0f,
              "second detection pose keypoint mismatch");

      const TensorList pose_as_bbox = decode_bbox(TensorList{pose_tensor});
      require(pose_as_bbox.size() == 1 && pose_as_bbox[0].shape[1] == kDecodedBoxColumns,
              "decode_bbox should keep working on pose payloads");

      // strict must not reject a valid payload just because top_k caps its rows.
      {
        const Tensor strict_pose =
            make_wire_tensor(make_pose_payload(2, 3), kDetectionFormatBboxPose);
        const auto full = decode_pose(TensorList{strict_pose}, 0, 0, 0, true).front();
        const auto capped = decode_pose(TensorList{strict_pose}, 0, 0, 1, true).front();
        require(capped.boxes.shape == std::vector<int64_t>({1, kDecodedBoxColumns}) &&
                    capped.keypoints.shape ==
                        std::vector<int64_t>({1, kDecodedPoseKeypoints, kDecodedPoseColumns}),
                "strict pose top_k should cap boxes and keypoints");
        require(tensor_float_values(capped.boxes) == leading_values(full.boxes, 6) &&
                    tensor_float_values(capped.keypoints) == leading_values(full.keypoints, 51),
                "strict pose top_k should keep the leading rows");
        require(decode_bbox(TensorList{strict_pose}, 0, 0, 1, true).front().shape ==
                    std::vector<int64_t>({1, kDecodedBoxColumns}),
                "strict decode_bbox top_k should cap pose payload boxes");
      }

      const Tensor pose_tensor_with_bbox_tag =
          make_wire_tensor(make_pose_payload(1, 1), kDetectionFormatBbox);
      require(decode_pose(TensorList{pose_tensor_with_bbox_tag}).front().keypoints.shape[0] == 1,
              "decode_pose should accept current BBOX-caps pose payloads");

      const Tensor seg_tensor =
          make_wire_tensor(make_segmentation_payload(2, 2), kDetectionFormatBboxSegmentation);
      const SegmentationDecodeTensorList seg =
          decode_segmentation(TensorList{seg_tensor}, 0, 0, 1, false);
      require(seg.size() == 1, "decode_segmentation should be positional 1:1");
      require(seg[0].boxes.shape == std::vector<int64_t>({1, kDecodedBoxColumns}),
              "segmentation top_k should cap boxes");
      require(seg[0].masks.dtype == TensorDType::UInt8, "segmentation masks dtype mismatch");
      require(seg[0].masks.shape ==
                  std::vector<int64_t>({1, kDecodedMaskHeight, kDecodedMaskWidth}),
              "segmentation masks shape mismatch");
      const std::vector<uint8_t> mask_bytes = seg[0].masks.copy_payload_bytes();
      require(mask_bytes.size() == static_cast<std::size_t>(kDecodedMaskWidth) *
                                       static_cast<std::size_t>(kDecodedMaskHeight),
              "segmentation mask payload size mismatch");
      require(mask_bytes[0] == 0 && mask_bytes[255] == 255, "segmentation mask values mismatch");

      {
        const Tensor strict_seg =
            make_wire_tensor(make_segmentation_payload(2, 3), kDetectionFormatBboxSegmentation);
        const auto full = decode_segmentation(TensorList{strict_seg}, 0, 0, 0, true).front();
        const auto capped = decode_segmentation(TensorList{strict_seg}, 0, 0, 1, true).front();
        require(capped.boxes.shape == std::vector<int64_t>({1, kDecodedBoxColumns}) &&
                    capped.masks.shape ==
                        std::vector<int64_t>({1, kDecodedMaskHeight, kDecodedMaskWidth}),
                "strict segmentation top_k should cap boxes and masks");
        const std::vector<uint8_t> full_masks = full.masks.copy_payload_bytes();
        require(tensor_float_values(capped.boxes) == leading_values(full.boxes, 6) &&
                    capped.masks.copy_payload_bytes() ==
                        std::vector<uint8_t>(full_masks.begin(), full_masks.begin() + 25600),
                "strict segmentation top_k should keep the leading rows");
        require(decode_bbox(TensorList{strict_seg}, 0, 0, 1, true).front().shape ==
                    std::vector<int64_t>({1, kDecodedBoxColumns}),
                "strict decode_bbox top_k should cap segmentation payload boxes");
      }

      require(throws_with([&]() { (void)decode_pose(TensorList{seg_tensor}); }, "format mismatch"),
              "decode_pose should reject segmentation-tagged tensors");

      Tensor malformed_pose =
          make_wire_tensor(std::vector<uint8_t>{0, 0, 0, 0, 1}, kDetectionFormatBboxPose);
      require(throws_with([&]() { (void)decode_pose(TensorList{malformed_pose}); }, "payload size"),
              "decode_pose should reject malformed pose payload sizes");

      // ---- combined segmentation + pose ----

      require(detection_format_is_segmentation_pose(kDetectionFormatBboxSegmentationPose),
              "segmentation-pose predicate failed");
      require(detection_format_is_bbox_family(kDetectionFormatBboxSegmentationPose),
              "segmentation-pose should be BBOX-family");
      // The aliases are part of the accepted wire contract, not incidental.
      require(detection_format_is_segmentation_pose("SEG_POSE") &&
                  detection_format_is_segmentation_pose("BBOX_SEG_POSE"),
              "segmentation-pose aliases should be accepted");
      // A combined payload is neither of the single-extension formats; treating it as one
      // would parse the wrong region as the extension.
      require(!detection_format_is_pose(kDetectionFormatBboxSegmentationPose) &&
                  !detection_format_is_segmentation(kDetectionFormatBboxSegmentationPose),
              "segmentation-pose must not satisfy the single-extension predicates");

      const Tensor seg_pose_tensor = make_wire_tensor(make_segmentation_pose_payload(2, 2),
                                                      kDetectionFormatBboxSegmentationPose);
      for (const auto* tensor :
           {&pose_tensor_with_bbox_tag, &pose_tensor, &seg_tensor, &seg_pose_tensor}) {
        check_boxdecode_tensor_roundtrip(*tensor);
      }

      const SegmentationPoseDecodeTensorList seg_pose =
          decode_segmentation_pose(TensorList{seg_pose_tensor});
      require(seg_pose.size() == 1, "decode_segmentation_pose should be positional 1:1");
      require(seg_pose[0].boxes.dtype == TensorDType::Float32 &&
                  seg_pose[0].boxes.shape == std::vector<int64_t>({2, kDecodedBoxColumns}),
              "segmentation-pose boxes shape/dtype mismatch");
      require(seg_pose[0].masks.dtype == TensorDType::UInt8 &&
                  seg_pose[0].masks.shape ==
                      std::vector<int64_t>({2, kDecodedMaskHeight, kDecodedMaskWidth}),
              "segmentation-pose masks shape/dtype mismatch");
      require(seg_pose[0].keypoints.dtype == TensorDType::Float32 &&
                  seg_pose[0].keypoints.shape ==
                      std::vector<int64_t>({2, kDecodedPoseKeypoints, kDecodedPoseColumns}),
              "segmentation-pose keypoints shape/dtype mismatch");

      const std::vector<float> sp_boxes = tensor_float_values(seg_pose[0].boxes);
      require(sp_boxes[0] == 100.0f && sp_boxes[5] == 7.0f,
              "segmentation-pose first box values mismatch");
      require(sp_boxes[static_cast<std::size_t>(kDecodedBoxColumns)] == 101.0f,
              "segmentation-pose second box values mismatch");

      // Slot 0 and slot 1 are checked separately: a wrong mask base breaks both, a wrong
      // mask stride breaks only the second.
      const std::vector<uint8_t> sp_masks = seg_pose[0].masks.copy_payload_bytes();
      const std::size_t sp_mask_bytes = static_cast<std::size_t>(kDecodedMaskWidth) *
                                        static_cast<std::size_t>(kDecodedMaskHeight);
      require(sp_masks.size() == 2U * sp_mask_bytes,
              "segmentation-pose mask payload size mismatch");
      require(sp_masks[0] == 1 && sp_masks[sp_mask_bytes - 1] == 1,
              "segmentation-pose slot 0 mask should be filled with 1");
      require(sp_masks[sp_mask_bytes] == 2 && sp_masks[2U * sp_mask_bytes - 1] == 2,
              "segmentation-pose slot 1 mask should be filled with 2");

      // The keypoint region starts after the entire mask region. If that offset were the
      // pose-only one, slot 0 would decode mask fill bytes instead of 1000.
      const std::vector<float> sp_keypoints = tensor_float_values(seg_pose[0].keypoints);
      require(sp_keypoints[0] == 1000.0f && sp_keypoints[1] == 2000.0f,
              "segmentation-pose slot 0 keypoint mismatch: pose region offset is wrong");
      const std::size_t sp_pose_stride = static_cast<std::size_t>(kDecodedPoseKeypoints) *
                                         static_cast<std::size_t>(kDecodedPoseColumns);
      require(sp_keypoints[sp_pose_stride] == 2000.0f &&
                  sp_keypoints[sp_pose_stride + 1] == 4000.0f,
              "segmentation-pose slot 1 keypoint mismatch: pose region stride is wrong");

      // top_k caps every region together; the regions must stay slot-aligned with each other.
      const SegmentationPoseDecodeTensorList seg_pose_topk =
          decode_segmentation_pose(TensorList{seg_pose_tensor}, 0, 0, 1, false);
      require(seg_pose_topk[0].boxes.shape == std::vector<int64_t>({1, kDecodedBoxColumns}),
              "segmentation-pose top_k should cap boxes");
      require(seg_pose_topk[0].masks.shape ==
                  std::vector<int64_t>({1, kDecodedMaskHeight, kDecodedMaskWidth}),
              "segmentation-pose top_k should cap masks");
      require(seg_pose_topk[0].keypoints.shape ==
                  std::vector<int64_t>({1, kDecodedPoseKeypoints, kDecodedPoseColumns}),
              "segmentation-pose top_k should cap keypoints");
      require(seg_pose_topk[0].masks.copy_payload_bytes()[0] == 1,
              "segmentation-pose top_k should keep slot 0's mask");

      // Box-leading is the reason the existing bbox helpers stay valid on this payload.
      const TensorList seg_pose_as_bbox = decode_bbox(TensorList{seg_pose_tensor});
      require(seg_pose_as_bbox.size() == 1 && seg_pose_as_bbox[0].shape[1] == kDecodedBoxColumns,
              "decode_bbox should keep working on segmentation-pose payloads");

      require(throws_with([&]() { (void)decode_segmentation_pose(TensorList{seg_tensor}); },
                          "format mismatch"),
              "decode_segmentation_pose should reject segmentation-tagged tensors");
      require(
          throws_with([&]() { (void)decode_pose(TensorList{seg_pose_tensor}); }, "format mismatch"),
          "decode_pose should reject segmentation-pose-tagged tensors");

      // One byte short of a whole slot: the combined stride is boxes + masks + poses, so a
      // payload that would divide evenly for a pose-only or seg-only layout must still fail.
      std::vector<uint8_t> short_seg_pose = make_segmentation_pose_payload(1, 1);
      short_seg_pose.pop_back();
      Tensor malformed_seg_pose =
          make_wire_tensor(short_seg_pose, kDetectionFormatBboxSegmentationPose);
      require(throws_with([&]() { (void)decode_segmentation_pose(TensorList{malformed_seg_pose}); },
                          "payload size"),
              "decode_segmentation_pose should reject malformed payload sizes");

      // A BBOX-tagged combined payload is accepted, matching the pose case above.
      const Tensor seg_pose_with_bbox_tag =
          make_wire_tensor(make_segmentation_pose_payload(1, 1), kDetectionFormatBbox);
      require(
          decode_segmentation_pose(TensorList{seg_pose_with_bbox_tag}).front().keypoints.shape[0] ==
              1,
          "decode_segmentation_pose should accept current BBOX-caps combined payloads");

      // Empty output: a full-capacity buffer with a zero count yields zero rows in all
      // three regions, not one row of slot-0 garbage.
      const Tensor empty_seg_pose = make_wire_tensor(make_segmentation_pose_payload(0, 8),
                                                     kDetectionFormatBboxSegmentationPose);
      const auto empty_decoded = decode_segmentation_pose(TensorList{empty_seg_pose}).front();
      require(empty_decoded.boxes.shape == std::vector<int64_t>({0, kDecodedBoxColumns}),
              "an empty segmentation-pose payload must decode to zero boxes");
      require(empty_decoded.masks.shape ==
                  std::vector<int64_t>({0, kDecodedMaskHeight, kDecodedMaskWidth}),
              "an empty segmentation-pose payload must decode to zero masks");
      require(empty_decoded.keypoints.shape ==
                  std::vector<int64_t>({0, kDecodedPoseKeypoints, kDecodedPoseColumns}),
              "an empty segmentation-pose payload must decode to zero keypoints");
      // Pre-existing and cross-cutting, not specific to this family: Tensor::copy_payload_bytes
      // has no zero-byte path, so reading an empty result throws "mapping failed" rather than
      // returning an empty vector. Pinned here so a future fix is a deliberate change; a
      // consumer must currently check shape[0] before copying.
      require(
          throws_with([&]() { (void)empty_decoded.masks.copy_payload_bytes(); }, "mapping failed"),
          "empty-result copy_payload_bytes behaviour changed");

      // Partially filled: capacity sets the region strides, the count sets the row count.
      // Reading slot 3's mask proves the stride still came from capacity, not the count.
      const Tensor partial_seg_pose = make_wire_tensor(make_segmentation_pose_payload(4, 8),
                                                       kDetectionFormatBboxSegmentationPose);
      const auto partial = decode_segmentation_pose(TensorList{partial_seg_pose}).front();
      require(partial.boxes.shape[0] == 4 && partial.masks.shape[0] == 4 &&
                  partial.keypoints.shape[0] == 4,
              "a partially filled payload must decode exactly count rows");
      const std::vector<uint8_t> partial_masks = partial.masks.copy_payload_bytes();
      require(partial_masks[3U * sp_mask_bytes] == 4,
              "slot 3's mask must be reached with a capacity-derived stride");
      const std::vector<float> partial_kpts = tensor_float_values(partial.keypoints);
      require(partial_kpts[3U * static_cast<std::size_t>(kDecodedPoseKeypoints) *
                           static_cast<std::size_t>(kDecodedPoseColumns)] == 4000.0f,
              "slot 3's keypoints must be reached past the full mask region");

      // Capacity limit. The generic bbox bound (body / sizeof(RawBox)) is far too loose for
      // this format - it would admit 2152 rows in a 2-slot payload - so the guard that
      // matters is the capacity derived from the combined stride. Non-strict clamps to it,
      // strict rejects; either way the decoder never reads past the pose region.
      std::vector<uint8_t> overrun = make_segmentation_pose_payload(2, 2);
      const uint32_t impossible = 9;
      std::memcpy(overrun.data(), &impossible, sizeof(impossible));
      const Tensor overrun_tensor = make_wire_tensor(overrun, kDetectionFormatBboxSegmentationPose);
      const auto clamped = decode_segmentation_pose(TensorList{overrun_tensor}).front();
      require(clamped.boxes.shape[0] == 2 && clamped.masks.shape[0] == 2 &&
                  clamped.keypoints.shape[0] == 2,
              "a count header beyond capacity must clamp to capacity, not read past it");
      require(throws_with(
                  [&]() {
                    (void)decode_segmentation_pose(TensorList{overrun_tensor}, 0, 0, 0,
                                                   /*strict=*/true);
                  },
                  "exceeds"),
              "strict mode must reject a count header beyond capacity");
      // The row cap applies after the capacity check, so it cannot hide an overrun.
      require(throws_with(
                  [&]() {
                    (void)decode_segmentation_pose(TensorList{overrun_tensor}, 0, 0, 1,
                                                   /*strict=*/true);
                  },
                  "exceeds"),
              "strict top_k must still reject a count header beyond capacity");
      require(throws_with([&]() { (void)decode_bbox(TensorList{overrun_tensor}, 0, 0, 1, true); },
                          "exceeds"),
              "strict decode_bbox top_k must still reject a count header beyond capacity");

      // top_k caps the rows returned without changing the region strides.
      const Tensor capped_tensor = make_wire_tensor(make_segmentation_pose_payload(4, 8),
                                                    kDetectionFormatBboxSegmentationPose);
      const auto capped =
          decode_segmentation_pose(TensorList{capped_tensor}, 0, 0, /*top_k=*/2, /*strict=*/false)
              .front();
      require(capped.boxes.shape[0] == 2 && capped.masks.shape[0] == 2 &&
                  capped.keypoints.shape[0] == 2,
              "top_k must cap the decoded row count");
      require(capped.masks.copy_payload_bytes()[sp_mask_bytes] == 2,
              "a top_k-capped decode must keep the capacity-derived mask stride");

      // strict + top_k caps the rows of every region, still strided by capacity.
      {
        const auto full =
            decode_segmentation_pose(TensorList{capped_tensor}, 0, 0, 0, true).front();
        const auto strict_capped =
            decode_segmentation_pose(TensorList{capped_tensor}, 0, 0, /*top_k=*/2, /*strict=*/true)
                .front();
        require(strict_capped.boxes.shape[0] == 2 && strict_capped.masks.shape[0] == 2 &&
                    strict_capped.keypoints.shape[0] == 2,
                "strict top_k must cap the decoded row count");
        require(tensor_float_values(strict_capped.boxes) == leading_values(full.boxes, 12) &&
                    tensor_float_values(strict_capped.keypoints) ==
                        leading_values(full.keypoints, 2 * sp_pose_stride),
                "strict top_k should keep the leading boxes and keypoints");
        const std::vector<uint8_t> strict_masks = strict_capped.masks.copy_payload_bytes();
        require(strict_masks.size() == 2U * sp_mask_bytes && strict_masks[0] == 1 &&
                    strict_masks[sp_mask_bytes] == 2,
                "a strict top_k-capped decode must keep the capacity-derived mask stride");
        require(decode_bbox(TensorList{capped_tensor}, 0, 0, 2, true).front().shape ==
                    std::vector<int64_t>({2, kDecodedBoxColumns}),
                "strict decode_bbox top_k should cap segmentation-pose payload boxes");
      }

      // ---- versioned masks payload (Segment Anything) ----

      // Regression: the headerless 160x160 payload keeps its exact decoded bytes.
      {
        const auto legacy = decode_segmentation_tensor(
            make_wire_tensor(make_segmentation_payload(2, 2), kDetectionFormatBbox));
        const std::vector<float> legacy_boxes = tensor_float_values(legacy.boxes);
        const std::vector<uint8_t> legacy_masks = legacy.masks.copy_payload_bytes();
        require(legacy.masks.shape == std::vector<int64_t>({2, 160, 160}) &&
                    legacy_boxes ==
                        std::vector<float>({5, 6, 12, 14, .25f, 9, 15, 16, 32, 34, .5f, 10}) &&
                    legacy_masks.size() == 2U * 25600U && legacy_masks[1] == 1 &&
                    legacy_masks[25600] == 1 && legacy_masks[25600 + 255] == 0,
                "headerless 160x160 segmentation decoding changed");
      }
      for (const std::string& tag :
           {std::string(kDetectionFormatBbox), std::string(kDetectionFormatBboxSegmentation)}) {
        const Tensor v1 = make_wire_tensor(make_masks_v1_payload(2, 3, 720, 1280), tag);
        const auto decoded = decode_segmentation(TensorList{v1}).front();
        require(decoded.boxes.shape == std::vector<int64_t>({2, kDecodedBoxColumns}) &&
                    decoded.masks.shape == std::vector<int64_t>({2, 720, 1280}) &&
                    decoded.masks.strides_bytes == std::vector<int64_t>({720 * 1280, 1280, 1}),
                "V1 masks must decode at their declared extent");
        const std::vector<float> v1_boxes = tensor_float_values(decoded.boxes);
        require(v1_boxes == std::vector<float>({0, 0, 0, 0, .875f, 3, 10, 20, 15, 26, .5f, 1}),
                "V1 records (including an empty-mask record) mismatch");
        const std::vector<uint8_t> v1_masks = decoded.masks.copy_payload_bytes();
        require(v1_masks.front() == 3 && v1_masks[720 * 1280 - 1] == 3 &&
                    v1_masks[720 * 1280] == 6 && v1_masks.back() == 6,
                "V1 mask base or stride is wrong");
        const auto as_boxes = decode_bbox(TensorList{v1}).front();
        require(as_boxes.shape == std::vector<int64_t>({2, kDecodedBoxColumns}),
                "decode_bbox must read V1 records, not the magic as a count");
        const auto strict_capped = decode_segmentation(TensorList{v1}, 0, 0, 1, true).front();
        require(decode_segmentation(TensorList{v1}, 0, 0, 1).front().masks.shape ==
                        std::vector<int64_t>({1, 720, 1280}) &&
                    strict_capped.masks.shape == std::vector<int64_t>({1, 720, 1280}),
                "V1 top_k must cap both non-strict and strict decoding");
        require(tensor_float_values(strict_capped.boxes) ==
                    std::vector<float>({0, 0, 0, 0, .875f, 3}),
                "strict V1 top_k should keep the leading record, including an empty mask");
        const std::vector<uint8_t> strict_mask = strict_capped.masks.copy_payload_bytes();
        require(strict_mask.front() == 3 && strict_mask.back() == 3,
                "strict V1 top_k should keep the leading mask");
        require(decode_bbox(TensorList{v1}, 0, 0, 1, true).front().shape ==
                    std::vector<int64_t>({1, kDecodedBoxColumns}),
                "strict decode_bbox top_k should cap V1 records");
        require(throws_with([&]() { (void)decode_pose(TensorList{v1}); }, "no keypoints") ||
                    throws_with([&]() { (void)decode_pose(TensorList{v1}); }, "format"),
                "pose decoding of a masks payload must fail");
      }
      for (int fault = 0; fault < 5; ++fault) {
        auto bad = make_masks_v1_payload(1, 1, 4, 4);
        simaai::neat::SegmentationMasksHeaderV1 header;
        std::memcpy(&header, bad.data(), sizeof(header));
        if (fault == 0)
          bad.pop_back();
        else if (fault == 1)
          header.version = 2;
        else if (fault == 2)
          header.count = 2;
        else if (fault == 3)
          header.masks_offset = 72;
        else
          header.mask_stride = 15;
        if (fault != 0)
          std::memcpy(bad.data(), &header, sizeof(header));
        bool rejected = false;
        try {
          (void)decode_segmentation_tensor(make_wire_tensor(bad, kDetectionFormatBbox));
        } catch (const std::invalid_argument&) {
          rejected = true;
        }
        require(rejected, "malformed V1 masks payload was accepted");
      }

      // ---- versioned masks + keypoints payload (seg+pose masks that are not 160x160) ----

      // The same detections must decode alike from the headerless and versioned layouts.
      const auto headerless = decode_segmentation_pose_tensor(make_wire_tensor(
          make_segmentation_pose_payload(2, 3), kDetectionFormatBboxSegmentationPose));
      for (const std::string& tag :
           {std::string(kDetectionFormatBbox), std::string(kDetectionFormatBboxSegmentationPose)}) {
        const Tensor v1 = make_wire_tensor(make_masks_pose_v1_payload(2, 3, 144, 192), tag);
        for (const bool strict : {false, true}) {
          const auto decoded = decode_segmentation_pose(TensorList{v1}, 0, 0, 0, strict).front();
          require(decoded.masks.shape == std::vector<int64_t>({2, 144, 192}) &&
                      decoded.masks.strides_bytes == std::vector<int64_t>({144 * 192, 192, 1}) &&
                      decoded.keypoints.shape == std::vector<int64_t>({2, 17, 3}),
                  "MSP1 must decode masks at their declared extent");
          require(tensor_float_values(decoded.boxes) == tensor_float_values(headerless.boxes) &&
                      tensor_float_values(decoded.keypoints) ==
                          tensor_float_values(headerless.keypoints),
                  "MSP1 boxes or keypoints differ from the headerless payload");
          const std::vector<uint8_t> v1_masks = decoded.masks.copy_payload_bytes();
          require(v1_masks.size() == 2U * 144U * 192U && v1_masks[0] == 1 &&
                      v1_masks[144 * 192 - 1] == 1 && v1_masks[144 * 192] == 2 &&
                      v1_masks.back() == 2,
                  "MSP1 mask base or stride is wrong");
          const auto capped = decode_segmentation_pose(TensorList{v1}, 0, 0, 1, strict).front();
          require(capped.boxes.shape[0] == 1 && capped.masks.shape[0] == 1 &&
                      capped.keypoints.shape[0] == 1,
                  "top_k must cap every MSP1 region");
          require(tensor_float_values(decode_bbox(TensorList{v1}, 0, 0, 0, strict).front()) ==
                      tensor_float_values(headerless.boxes),
                  "decode_bbox must read MSP1 records");
          require(decode_bbox(TensorList{v1}, 0, 0, 1, strict).front().shape[0] == 1,
                  "decode_bbox top_k must cap MSP1 records");
        }
        require(decode_bbox_tensor(v1, 0, 0, 1, false).boxes.size() == 1U &&
                    throws_with([&]() { (void)decode_bbox_tensor(v1, 0, 0, 1, true); }, "exceeds"),
                "expected_topk must clamp or reject MSP1 counts");
        const auto clamped = tensor_float_values(decode_bbox(TensorList{v1}, 110, 210).front());
        require(clamped[2] == 110.0f && clamped[3] == 210.0f, "MSP1 boxes must clamp to the image");
        require(
            throws_with([&]() { (void)decode_pose(TensorList{v1}); }, "decode_segmentation_pose") &&
                throws_with([&]() { (void)decode_segmentation(TensorList{v1}); },
                            "decode_segmentation_pose"),
            "single-purpose decoders must point MSP1 callers to decode_segmentation_pose");
      }
      {
        const auto empty = decode_segmentation_pose_tensor(make_wire_tensor(
            make_masks_pose_v1_payload(0, 3, 144, 192), kDetectionFormatBboxSegmentationPose));
        require(empty.boxes.shape == std::vector<int64_t>({0, kDecodedBoxColumns}) &&
                    empty.masks.shape == std::vector<int64_t>({0, 144, 192}) &&
                    empty.keypoints.shape == std::vector<int64_t>({0, 17, 3}),
                "an empty MSP1 payload must keep its declared mask extent");
      }
      {
        // A dropped degenerate box must drop its mask and keypoints too.
        auto bytes = make_masks_pose_v1_payload(2, 3, 144, 192);
        const int32_t zero_width = 0;
        std::memcpy(bytes.data() + 64 + 8, &zero_width, sizeof(zero_width));
        const Tensor tensor = make_wire_tensor(bytes, kDetectionFormatBboxSegmentationPose);
        const auto kept = decode_segmentation_pose_tensor(tensor);
        require(kept.boxes.shape[0] == 1 && tensor_float_values(kept.keypoints)[0] == 2000.0f &&
                    kept.masks.copy_payload_bytes()[0] == 2,
                "MSP1 regions lost row association after a degenerate box");
        require(decode_segmentation_pose_tensor(tensor, 0, 0, 0, true).boxes.shape[0] == 2,
                "strict MSP1 decoding must keep every record");
      }
      {
        using Header = SegmentationPoseHeaderV1;
        const std::vector<std::function<void(Header&)>> faults{
            [](Header& h) { h.version = 2; },
            [](Header& h) { h.header_bytes = 60; },
            [](Header& h) { h.total_bytes -= 1; },
            [](Header& h) { h.count = h.capacity + 1; },
            [](Header& h) { h.capacity = 0; },
            [](Header& h) { h.capacity = 65537; },
            [](Header& h) { h.mask_height = 0; },
            [](Header& h) { h.mask_width = 0; },
            [](Header& h) { h.mask_height = h.mask_width = UINT32_MAX; },
            [](Header& h) { h.pose_keypoints = 13; },
            [](Header& h) { h.records_offset = 48; },
            [](Header& h) { h.record_stride = 32; },
            [](Header& h) { h.poses_offset -= 8; },
            [](Header& h) { h.pose_stride = 156; },
            [](Header& h) { h.masks_offset += 16; },
            [](Header& h) { h.mask_stride -= 1; },
            [](Header& h) { h.flags = 1; },
            [](Header& h) { h.reserved = 1; }};
        const auto rejected = [](const std::vector<uint8_t>& bytes) {
          const Tensor tensor = make_wire_tensor(bytes, kDetectionFormatBboxSegmentationPose);
          int rejections = 0;
          try {
            (void)decode_segmentation_pose_tensor(tensor);
          } catch (const std::invalid_argument&) {
            ++rejections;
          }
          try {
            (void)decode_bbox(TensorList{tensor});
          } catch (const std::invalid_argument&) {
            ++rejections;
          }
          return rejections == 2;
        };
        const auto valid = make_masks_pose_v1_payload(1, 3, 4, 6);
        for (std::size_t fault = 0; fault < faults.size(); ++fault) {
          auto bad = valid;
          Header header;
          std::memcpy(&header, bad.data(), sizeof(header));
          faults[fault](header);
          std::memcpy(bad.data(), &header, sizeof(header));
          require(rejected(bad), "malformed MSP1 header " + std::to_string(fault) + " accepted");
        }
        auto resized = valid;
        resized.pop_back();
        require(rejected(resized), "truncated MSP1 masks accepted");
        resized = valid;
        resized.push_back(0);
        require(rejected(resized), "oversized MSP1 payload accepted");
        resized.assign(valid.begin(), valid.begin() + 32);
        require(rejected(resized), "truncated MSP1 header accepted");
      }
      {
        // BoxDecodeType::EdgeTamTrack: the BoxDecode tensor comes first
        // in a BBOX set and alone takes the detection tag; raw tensors keep none.
        auto wire = make_wire_tensor(make_masks_v1_payload(1, 1, 4, 6), "");
        wire.semantic.detection.reset();
        Tensor raw;
        raw.storage = make_cpu_owned_storage(4 * 256 * 256 * 4);
        raw.dtype = TensorDType::Float32;
        raw.shape = {1, 256, 256, 4};
        raw.device = {DeviceType::CPU, 0};
        Sample sample = sample_from_tensors(TensorList{wire, raw});
        sample.payload_tag = kDetectionFormatBbox;
        tag_detection_format_in_sample(sample);
        require(read_detection_format(sample.tensors[0]) == kDetectionFormatBbox &&
                    read_detection_format(sample.tensors[1]).empty(),
                "only the decoded tensor of a BBOX set may carry the detection tag");
        Sample raw_first = sample_from_tensors(TensorList{raw, wire});
        raw_first.payload_tag = kDetectionFormatBbox;
        tag_detection_format_in_sample(raw_first);
        require(read_detection_format(raw_first.tensors[0]).empty() &&
                    read_detection_format(raw_first.tensors[1]).empty(),
                "a set without a decoded first tensor stays untagged");
      }
    }));
