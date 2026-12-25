/**
 * @file
 * @ingroup pipeline
 * @brief Detection result types and helpers for decoding model outputs.
 *
 * Defines the structured output types produced after the BoxDecode postprocess
 * stage runs. `Box` is a single detection (axis-aligned bbox + class + score);
 * `BoxDecodeResult` bundles the parsed list with the raw byte payload it came
 * from. The free functions parse byte-encoded BBOX tensors back into typed
 * `Box` records for application code.
 *
 * @see BoxDecodeType for the decode-family selection.
 * @see StageRun.h for the BoxDecode stage entry point.
 */
#pragma once

#include "pipeline/TensorCore.h"
#include "pipeline/Tensor.h"

#include <cstdint>
#include <cstddef>
#include <bit>
#include <string>
#include <vector>

namespace simaai::neat {

/**
 * @brief One axis-aligned detection produced by BoxDecode.
 *
 * Coordinates are in the decoded image's pixel space (integer pixel units stored
 * as `float`). `class_id == -1` is the unset sentinel; valid detections always
 * carry a non-negative class id.
 *
 * @ingroup pipeline
 * @see BoxDecodeResult
 */
struct Box {
  float x1 = 0.0f;    ///< Top-left corner X, in pixels.
  float y1 = 0.0f;    ///< Top-left corner Y, in pixels.
  float x2 = 0.0f;    ///< Bottom-right corner X, in pixels.
  float y2 = 0.0f;    ///< Bottom-right corner Y, in pixels.
  float score = 0.0f; ///< Class confidence in [0, 1].
  int class_id = -1;  ///< Predicted class index; -1 means unset.
};

/**
 * @brief Parsed BoxDecode output paired with its raw byte buffer.
 *
 * `boxes` holds the typed detections; `raw` retains the underlying BBOX-format
 * byte payload so callers can re-parse, log, or forward the encoded form.
 *
 * @ingroup pipeline
 */
struct BoxDecodeResult {
  std::vector<Box> boxes;   ///< Parsed detections.
  std::vector<uint8_t> raw; ///< Source bytes the boxes were parsed from.
};

/// List form used by public stage APIs; even single-image decode results travel as a list.
using BoxDecodeResultList = std::vector<BoxDecodeResult>;

/// Plain boxes and R-CNN proposals both use "BBOX". Match the specialized tags below
/// for outputs carrying keypoints, instance masks or oriented boxes.
inline constexpr char kDetectionFormatBbox[] = "BBOX";
/// Canonical detection-format token for BoxDecode pose payloads.
inline constexpr char kDetectionFormatBboxPose[] = "BBOX_POSE";
/// Canonical detection-format token for BoxDecode instance-segmentation payloads.
inline constexpr char kDetectionFormatBboxSegmentation[] = "BBOX_SEGMENTATION";
/// Canonical detection-format token for BoxDecode payloads carrying masks AND keypoints.
inline constexpr char kDetectionFormatBboxSegmentationPose[] = "BBOX_SEGMENTATION_POSE";

/// Versioned, little-endian oriented-box carrier; not an axis-aligned BBOX payload.
inline constexpr char kDetectionFormatBboxObbV1[] = "BBOX_OBB_V1";
struct OrientedBoxesHeaderV1 {
  std::uint32_t magic = 0x3156424f;
  std::uint16_t version = 1;
  std::uint16_t header_bytes = 32;
  std::uint32_t total_bytes = 32;
  std::uint32_t count = 0;
  std::uint32_t capacity = 0;
  std::uint32_t records_offset = 32;
  std::uint32_t record_stride = 32;
  std::uint32_t flags = 0;
};
struct OrientedBoxRecordV1 {
  float center_x = 0, center_y = 0, width = 0, height = 0;
  float angle_radians = 0, score = 0;
  std::int32_t class_id = 0;
  std::uint32_t reserved = 0;
};
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(OrientedBoxesHeaderV1) == 32);
static_assert(offsetof(OrientedBoxesHeaderV1, magic) == 0);
static_assert(offsetof(OrientedBoxesHeaderV1, version) == 4);
static_assert(offsetof(OrientedBoxesHeaderV1, header_bytes) == 6);
static_assert(offsetof(OrientedBoxesHeaderV1, total_bytes) == 8);
static_assert(offsetof(OrientedBoxesHeaderV1, count) == 12);
static_assert(offsetof(OrientedBoxesHeaderV1, capacity) == 16);
static_assert(offsetof(OrientedBoxesHeaderV1, records_offset) == 20);
static_assert(offsetof(OrientedBoxesHeaderV1, record_stride) == 24);
static_assert(offsetof(OrientedBoxesHeaderV1, flags) == 28);
static_assert(sizeof(OrientedBoxRecordV1) == 32);
static_assert(offsetof(OrientedBoxRecordV1, center_x) == 0);
static_assert(offsetof(OrientedBoxRecordV1, center_y) == 4);
static_assert(offsetof(OrientedBoxRecordV1, width) == 8);
static_assert(offsetof(OrientedBoxRecordV1, height) == 12);
static_assert(offsetof(OrientedBoxRecordV1, angle_radians) == 16);
static_assert(offsetof(OrientedBoxRecordV1, score) == 20);
static_assert(offsetof(OrientedBoxRecordV1, class_id) == 24);
static_assert(offsetof(OrientedBoxRecordV1, reserved) == 28);

/**
 * @brief Versioned, little-endian header for masks that are not headerless 160×160.
 *
 * Segment Anything decoding (`BoxDecodeType::MobileSam`, `EdgeTamSeg`, `EdgeTamTrack`,
 * `EfficientSam` and an EfficientSAM3 prompt decoder with one record; an EfficientSAM3 concept
 * image model with up to `top_k`) publishes its masks at the original image size. YOLO
 * segmentation uses the same layout, with soft 0–255 values, when the model's mask prototypes are
 * not 160×160. The payload keeps the segmentation tag; `decode_segmentation` and `decode_bbox`
 * recognize it by `magic`. Layout: this header, then `capacity` BBOX records of
 * `record_stride` bytes (int32 x, y, width, height; float32 score; int32 class_id) at
 * `records_offset`, then `capacity` UInt8 masks of `mask_stride` bytes
 * (`mask_height × mask_width`; Segment Anything writes 0 or 255) at `masks_offset`. `count` records
 * are valid; the headerless format (uint32 count, records, 160×160 masks) is unchanged.
 */
struct SegmentationMasksHeaderV1 {
  std::uint32_t magic = 0x3153414d; ///< "MAS1" little-endian.
  std::uint16_t version = 1;
  std::uint16_t header_bytes = 48;
  std::uint32_t total_bytes = 48;
  std::uint32_t count = 0;
  std::uint32_t capacity = 0;
  std::uint32_t mask_height = 0;
  std::uint32_t mask_width = 0;
  std::uint32_t records_offset = 48;
  std::uint32_t record_stride = 24;
  std::uint32_t masks_offset = 0; ///< Records end rounded up to 16 bytes.
  std::uint32_t mask_stride = 0;  ///< mask_height * mask_width.
  std::uint32_t flags = 0;
};
static_assert(sizeof(SegmentationMasksHeaderV1) == 48);
static_assert(offsetof(SegmentationMasksHeaderV1, magic) == 0);
static_assert(offsetof(SegmentationMasksHeaderV1, version) == 4);
static_assert(offsetof(SegmentationMasksHeaderV1, header_bytes) == 6);
static_assert(offsetof(SegmentationMasksHeaderV1, total_bytes) == 8);
static_assert(offsetof(SegmentationMasksHeaderV1, count) == 12);
static_assert(offsetof(SegmentationMasksHeaderV1, capacity) == 16);
static_assert(offsetof(SegmentationMasksHeaderV1, mask_height) == 20);
static_assert(offsetof(SegmentationMasksHeaderV1, mask_width) == 24);
static_assert(offsetof(SegmentationMasksHeaderV1, records_offset) == 28);
static_assert(offsetof(SegmentationMasksHeaderV1, record_stride) == 32);
static_assert(offsetof(SegmentationMasksHeaderV1, masks_offset) == 36);
static_assert(offsetof(SegmentationMasksHeaderV1, mask_stride) == 40);
static_assert(offsetof(SegmentationMasksHeaderV1, flags) == 44);

/**
 * @brief Versioned, little-endian header for masks and keypoints with a non-160×160 mask size.
 *
 * YOLOX segmentation+pose decoding publishes this layout when the model's mask prototypes are not
 * 160×160. The payload keeps the segmentation+pose tag; `decode_segmentation_pose` and
 * `decode_bbox` recognize it by `magic`. Layout: this header, then `capacity` BBOX records at
 * `records_offset` (as in `SegmentationMasksHeaderV1`), then `capacity` pose rows of
 * `pose_stride` bytes (17 × uint32 x, uint32 y, float32 visibility) at `poses_offset`, then
 * `capacity` UInt8 masks of `mask_stride` bytes at `masks_offset`. `count` records are valid.
 * The 160×160 payload stays headerless (uint32 count, records, masks, poses).
 */
struct SegmentationPoseHeaderV1 {
  std::uint32_t magic = 0x3150534d; ///< "MSP1" little-endian.
  std::uint16_t version = 1;
  std::uint16_t header_bytes = 64;
  std::uint32_t total_bytes = 64;
  std::uint32_t count = 0;
  std::uint32_t capacity = 0;
  std::uint32_t mask_height = 0;
  std::uint32_t mask_width = 0;
  std::uint32_t pose_keypoints = 17;
  std::uint32_t records_offset = 64;
  std::uint32_t record_stride = 24;
  std::uint32_t poses_offset = 0; ///< Records end rounded up to 16 bytes.
  std::uint32_t pose_stride = 204;
  std::uint32_t masks_offset = 0; ///< Poses end rounded up to 16 bytes.
  std::uint32_t mask_stride = 0;  ///< mask_height * mask_width.
  std::uint32_t flags = 0;
  std::uint32_t reserved = 0; ///< Must be zero.
};
static_assert(sizeof(SegmentationPoseHeaderV1) == 64);
static_assert(offsetof(SegmentationPoseHeaderV1, magic) == 0);
static_assert(offsetof(SegmentationPoseHeaderV1, version) == 4);
static_assert(offsetof(SegmentationPoseHeaderV1, header_bytes) == 6);
static_assert(offsetof(SegmentationPoseHeaderV1, total_bytes) == 8);
static_assert(offsetof(SegmentationPoseHeaderV1, count) == 12);
static_assert(offsetof(SegmentationPoseHeaderV1, capacity) == 16);
static_assert(offsetof(SegmentationPoseHeaderV1, mask_height) == 20);
static_assert(offsetof(SegmentationPoseHeaderV1, mask_width) == 24);
static_assert(offsetof(SegmentationPoseHeaderV1, pose_keypoints) == 28);
static_assert(offsetof(SegmentationPoseHeaderV1, records_offset) == 32);
static_assert(offsetof(SegmentationPoseHeaderV1, record_stride) == 36);
static_assert(offsetof(SegmentationPoseHeaderV1, poses_offset) == 40);
static_assert(offsetof(SegmentationPoseHeaderV1, pose_stride) == 44);
static_assert(offsetof(SegmentationPoseHeaderV1, masks_offset) == 48);
static_assert(offsetof(SegmentationPoseHeaderV1, mask_stride) == 52);
static_assert(offsetof(SegmentationPoseHeaderV1, flags) == 56);
static_assert(offsetof(SegmentationPoseHeaderV1, reserved) == 60);

/// Owned dense CPU results. Geometry is FP32[N,5] cx,cy,w,h,angle (raw radians),
/// scores FP32[N], class_ids INT32[N]. Parsing never clamps, rounds or remaps geometry.
struct OrientedDecodeTensors {
  Tensor geometry;
  Tensor scores;
  Tensor class_ids;
};
using OrientedDecodeTensorList = std::vector<OrientedDecodeTensors>;
/// Strict parsing of a tensor explicitly tagged BBOX_OBB_V1; malformed payloads throw.
OrientedDecodeTensors decode_obb_tensor(const Tensor& tensor);
/// Positional one-to-one list parsing; no axis-aligned BBOX fallback.
OrientedDecodeTensorList decode_obb(const TensorList& tensors);
/// Number of keypoints emitted by the BoxDecode pose wire format.
inline constexpr int64_t kDecodedPoseKeypoints = 17;
/// Number of values per keypoint: x, y, visibility.
inline constexpr int64_t kDecodedPoseColumns = 3;
/// Mask width of the headerless payload. Versioned payloads carry their own `mask_width`.
inline constexpr int64_t kDecodedMaskWidth = 160;
/// Mask height of the headerless payload. Versioned payloads carry their own `mask_height`.
inline constexpr int64_t kDecodedMaskHeight = 160;

/**
 * @brief Decoded pose tensors for one BoxDecode output tensor.
 *
 * `boxes` is a dense CPU float32 tensor of shape `[N, 6]` with the same columns
 * as `decode_bbox`. `keypoints` is a dense CPU float32 tensor of shape
 * `[N, 17, 3]` with per-keypoint columns `(x, y, visibility)`.
 */
struct PoseDecodeTensors {
  simaai::neat::Tensor boxes;
  simaai::neat::Tensor keypoints;
};

/**
 * @brief Decoded instance-segmentation tensors for one BoxDecode output tensor.
 *
 * `boxes` is a dense CPU float32 tensor of shape `[N, 6]` with the same columns
 * as `decode_bbox`. With preprocess metadata, box coordinates are in source-image pixels.
 * `masks` is dense CPU uint8, with one mask plane per box row. YOLO uses `[N, H, W]`
 * at the model's mask prototype size, such as `[N, 160, 160]` or `[N, 144, 192]`, with soft
 * values (0–255) on the model canvas, including letterbox padding. To place a mask on
 * the source image, use `semantic.preprocess` of the corresponding packed tensor passed to
 * `decode_segmentation` when present: map cell centers to the model canvas (see the size
 * rules of `PreprocessRuntimeMeta`), then apply that frame's model-to-original affine. Segment
 * Anything uses `SegmentationMasksHeaderV1` and source-size `[N, H, W]` binary values (0 or
 * 255).
 */
struct SegmentationDecodeTensors {
  simaai::neat::Tensor boxes;
  simaai::neat::Tensor masks;
};

/**
 * @brief Decoded tensors for a BoxDecode output carrying masks and keypoints together.
 *
 * `boxes` and `masks` match `SegmentationDecodeTensors`; `keypoints` matches
 * `PoseDecodeTensors`. All three are parallel: row `i` of each describes the same
 * detection.
 *
 * The headerless 160×160 wire layout is boxes, then masks, then poses, every region strided by
 * the same slot count. Other mask sizes use `SegmentationPoseHeaderV1`.
 *
 * Keypoint rows are copied through verbatim: this decoder does not zero, mask, or
 * otherwise interpret them. Zeroing is the backend's, driven by the `pose_classes`
 * gate. Set `Model::Options::yolox_seg_pose.pose_classes` (or
 * `BoxDecodeOptions::yolox_seg_pose.pose_classes`) on a model whose classes are mixed, and a
 * detection whose class carries no keypoints arrives all-zero, visibility included, so a consumer
 * can gate on visibility rather than needing the decoder's class list. Leaving it empty treats
 * every class as pose-bearing, which is what a model with a single pose class wants.
 */
struct SegmentationPoseDecodeTensors {
  simaai::neat::Tensor boxes;
  simaai::neat::Tensor masks;
  simaai::neat::Tensor keypoints;
};

using PoseDecodeTensorList = std::vector<PoseDecodeTensors>;
using SegmentationDecodeTensorList = std::vector<SegmentationDecodeTensors>;
using SegmentationPoseDecodeTensorList = std::vector<SegmentationPoseDecodeTensors>;

/// True iff @p format names the plain BBOX detection wire format.
bool detection_format_is_bbox(const std::string& format);

/// True iff @p format names a BoxDecode pose wire format.
bool detection_format_is_pose(const std::string& format);

/// True iff @p format names a BoxDecode segmentation wire format.
bool detection_format_is_segmentation(const std::string& format);

/// True iff @p format names a combined segmentation and pose wire format.
bool detection_format_is_segmentation_pose(const std::string& format);

/// True iff @p format names a wire format with leading axis-aligned BBOX records.
bool detection_format_is_bbox_family(const std::string& format);

/**
 * @brief Decode a combined segmentation + pose BoxDecode payload.
 *
 * Same contract as `decode_segmentation_tensor` and `decode_pose_tensor`, for a
 * payload that carries both extension regions, headerless or with `SegmentationPoseHeaderV1`.
 */
SegmentationPoseDecodeTensors decode_segmentation_pose_tensor(const simaai::neat::Tensor& tensor,
                                                              int img_w = 0, int img_h = 0,
                                                              int top_k = 0, bool strict = false);

SegmentationPoseDecodeTensorList decode_segmentation_pose(const simaai::neat::TensorList& tensors,
                                                          int img_w = 0, int img_h = 0,
                                                          int top_k = 0, bool strict = false);

/**
 * @brief Parse a packed BBOX byte payload into typed `Box` records.
 *
 * @param bytes Raw bytes (the BBOX caps payload).
 * @param img_w Original image width used to clamp/scale coordinates.
 * @param img_h Original image height used to clamp/scale coordinates.
 * @param expected_topk Number of detections expected (advisory; see @p strict).
 * @param strict If true, mismatches against @p expected_topk throw; if false, parse best-effort.
 * @return Parsed detections (size may be less than @p expected_topk).
 */
std::vector<Box> parse_bbox_bytes(const std::vector<uint8_t>& bytes, int img_w, int img_h,
                                  int expected_topk, bool strict);

/**
 * @brief Decode a BBOX-format Tensor into a `BoxDecodeResult`.
 *
 * Convenience wrapper that maps the tensor, parses bytes via `parse_bbox_bytes`,
 * and retains the raw byte view alongside the typed boxes.
 *
 * @param tensor Tensor whose payload is a BBOX byte stream.
 * @param img_w  Original image width used to clamp/scale coordinates.
 * @param img_h  Original image height used to clamp/scale coordinates.
 * @param expected_topk Number of detections expected (advisory; see @p strict).
 * @param strict If true, mismatches against @p expected_topk throw.
 * @return Parsed detections plus retained raw bytes.
 */
BoxDecodeResult decode_bbox_tensor(const simaai::neat::Tensor& tensor, int img_w, int img_h,
                                   int expected_topk, bool strict);

/// Number of columns in a decoded-boxes tensor: x1, y1, x2, y2, score, class_id.
inline constexpr int64_t kDecodedBoxColumns = 6;

/**
 * @brief Build a decoded-boxes Tensor from parsed `Box` records.
 *
 * Produces a dense CPU `float32` tensor of shape `[boxes.size(), 6]`. Columns are
 * `x1, y1, x2, y2, score, class_id` (class_id stored as float; exact for the integer range).
 */
simaai::neat::Tensor boxes_to_tensor(const std::vector<Box>& boxes);

/**
 * @brief Decode a list of BBOX-format tensors into a list of decoded-boxes tensors.
 *
 * Positional, 1:1 — output `[i]` is the decode of input `[i]`. Each output is a dense CPU
 * `float32` tensor of shape `[num_detections, 6]` (columns `x1, y1, x2, y2, score, class_id`).
 *
 * Use `detection_format_is_bbox_family()` to select tagged inputs: plain detections,
 * pose, instance segmentation, and combined segmentation/pose all carry axis-aligned
 * boxes. Legacy untagged rank-one UInt8 inputs are also accepted. Use `decode_obb()`
 * for oriented boxes.
 *
 * @param bbox_tensors The BBOX-format tensors (e.g. a model's run output).
 * @param img_w Optional source width to clamp coordinates to (0 = no clamp).
 * @param img_h Optional source height to clamp coordinates to (0 = no clamp).
 * @param top_k Optional cap on detections per tensor (0 = no cap).
 * @param strict When true, malformed buffers throw instead of best-effort parsing.
 * @return A `TensorList` of the same length as @p bbox_tensors.
 */
simaai::neat::TensorList decode_bbox(const simaai::neat::TensorList& bbox_tensors, int img_w = 0,
                                     int img_h = 0, int top_k = 0, bool strict = false);

/**
 * @brief Decode one BoxDecode pose payload into boxes and keypoints tensors.
 *
 * The source wire layout is the existing BoxDecode pose payload:
 * `uint32 count + top_k × BBOX + top_k × PoseOut`. The returned boxes tensor has
 * shape `[N, 6]`; the returned keypoints tensor has shape `[N, 17, 3]`.
 */
PoseDecodeTensors decode_pose_tensor(const simaai::neat::Tensor& tensor, int img_w = 0,
                                     int img_h = 0, int top_k = 0, bool strict = false);

/**
 * @brief Decode a list of BoxDecode pose tensors, positional 1:1.
 */
PoseDecodeTensorList decode_pose(const simaai::neat::TensorList& pose_tensors, int img_w = 0,
                                 int img_h = 0, int top_k = 0, bool strict = false);

/**
 * @brief Decode one BoxDecode segmentation payload into boxes and masks tensors.
 *
 * The 160×160 YOLO payload is `uint32 count + top_k × BBOX + top_k × 160 × 160
 * uint8 masks`. See `SegmentationDecodeTensors` for box and mask coordinates. The
 * `img_w` and `img_h` bounds clamp boxes; they do not resample masks.
 *
 * A payload that starts with the `SegmentationMasksHeaderV1` magic (Segment Anything,
 * or YOLO masks of another size) is validated against that header instead. Its records are returned
 * even when the box is empty, so the score and mask index stay available.
 */
SegmentationDecodeTensors decode_segmentation_tensor(const simaai::neat::Tensor& tensor,
                                                     int img_w = 0, int img_h = 0, int top_k = 0,
                                                     bool strict = false);

/**
 * @brief Decode a list of BoxDecode segmentation tensors, positional 1:1.
 */
SegmentationDecodeTensorList
decode_segmentation(const simaai::neat::TensorList& segmentation_tensors, int img_w = 0,
                    int img_h = 0, int top_k = 0, bool strict = false);

/**
 * @brief Tag a tensor as carrying a detection-decoder wire format.
 *
 * Sets `tensor.semantic.detection = DetectionSpec{.format = format}` so downstream
 * consumers (and `decode_bbox_tensor`, `pyneat.decode_bbox`) can recognize the payload
 * via the type-honest `DetectionSpec` slot instead of overloading `TessSpec::format`.
 *
 * @param tensor Tensor to mutate.
 * @param format Wire-format token (e.g., `"BBOX"`).
 */
void tag_detection_format(simaai::neat::Tensor& tensor, std::string format);

/**
 * @brief Read the detection-format token from a tensor, if present.
 *
 * Checks `tensor.semantic.detection->format` first. Falls back to the legacy
 * `tensor.semantic.tess->format` location for back-compat with un-migrated producers;
 * the fallback is scheduled for removal once all producers tag via `tag_detection_format`.
 *
 * @return The format token, or empty string if neither slot carries one.
 */
std::string read_detection_format(const simaai::neat::Tensor& tensor);

} // namespace simaai::neat

// Forward decl from Sample.h to avoid an extra include in this header.
namespace simaai::neat {
struct Sample;

/**
 * @brief Walk a Sample tree and tag every recognized BBOX-payload Tensor with
 *        `semantic.detection.format = "BBOX"`.
 *
 * Called as a runtime finalizer at every chokepoint where detection-stage outputs
 * exit the framework into user code (e.g., `Run::pull_tensors_strict`,
 * `Postprocess`). Normalises the type metadata so consumers can rely on the
 * type-honest `DetectionSpec` slot instead of inspecting `payload_tag`,
 * `Sample::format`, or the legacy `TessSpec::format` overload.
 */
void tag_detection_format_in_sample(simaai::neat::Sample& sample);

} // namespace simaai::neat
