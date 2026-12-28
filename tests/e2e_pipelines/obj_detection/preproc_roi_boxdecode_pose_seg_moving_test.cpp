#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
/**
 * @example preproc_roi_boxdecode_pose_seg_moving_test.cpp
 * Stage Preproc selects the same patch at two offsets. Feed the resulting samples A, B, A
 * through one seeded Infer -> SimaBoxDecode run. Boxes and confident, unclamped keypoints
 * follow the patch; masks stay on the model grid. A is also checked against the patch decoded
 * alone as a whole frame, shifted by its offset.
 */
#include "model/Model.h"
#include "nodes/groups/ModelGroups.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "pipeline/DetectionTypes.h"
#include "pipeline/Graph.h"
#include "pipeline/StageRun.h"

#include "e2e_pipelines/e2e_utils.h"
#include "e2e_pipelines/obj_detection/yolov8_test_utils.h"
#include "test_utils.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

#ifdef SIMA_ROI_TEST_POSE
constexpr bool kPose = true;
constexpr const char* kTarEnv = "SIMA_YOLO26N_POSE_TAR";
#else
constexpr bool kPose = false;
constexpr const char* kTarEnv = "SIMA_SEG_TAR";
#endif
constexpr int kTopK = 100;
constexpr int kTimeoutMs = 30000;
constexpr float kMinScore = 0.5f;
// Coordinate rounding of two ROI placements and the decoder.
constexpr float kTolerancePx = 3.0f;
// The largest frame the seeded run's dynamic image capacity admits.
constexpr int kMaxFrameWidth = 1920, kMaxFrameHeight = 1080;

std::vector<float> floats(const simaai::neat::Tensor& tensor) {
  const auto bytes = tensor.copy_payload_bytes();
  require(tensor.dtype == simaai::neat::TensorDType::Float32 && bytes.size() % sizeof(float) == 0,
          "expected FP32 payload");
  std::vector<float> values(bytes.size() / sizeof(float));
  std::memcpy(values.data(), bytes.data(), values.size() * sizeof(float));
  return values;
}

struct Decoded {
  std::vector<float> boxes;        // [N, 6]: x1, y1, x2, y2, score, class
  std::vector<float> keypoints;    // [N, 17, 3] (pose)
  std::vector<std::uint8_t> masks; // [N, 160, 160] (segmentation)
  std::size_t count = 0;
};

Decoded decode(simaai::neat::Run& run, const simaai::neat::Sample& wire, const cv::Size& canvas,
               const std::string& label) {
  const simaai::neat::Sample out = run.run(simaai::neat::Sample{wire}, kTimeoutMs);
  require(out.size() == 1U, label + ": expected one output sample");
  const simaai::neat::Sample& sample = out.front();
  const simaai::neat::Tensor* tensor = nullptr;
  if (simaai::neat::sample_has_tensor_list(sample) && sample.tensors.size() == 1U)
    tensor = &sample.tensors.front();
  else if (sample.tensor.has_value())
    tensor = &sample.tensor.value();
  require(tensor != nullptr, label + ": expected one tensor");
  Decoded result;
  const auto read_boxes = [&](const simaai::neat::Tensor& boxes) {
    require(boxes.shape.size() == 2 && boxes.shape[0] > 0 && boxes.shape[0] <= kTopK &&
                boxes.shape[1] == 6,
            label + ": expected [N,6] boxes");
    result.boxes = floats(boxes);
    require(result.boxes.size() == std::size_t(boxes.shape[0]) * 6, label + ": bad box extent");
    return boxes.shape[0];
  };
  if (kPose) {
    const auto pose =
        simaai::neat::decode_pose_tensor(*tensor, canvas.width, canvas.height, kTopK, true);
    const auto n = read_boxes(pose.boxes);
    require(pose.keypoints.shape == std::vector<std::int64_t>{n, 17, 3},
            label + ": expected [N,17,3] keypoints");
    result.keypoints = floats(pose.keypoints);
    require(result.keypoints.size() == std::size_t(n) * 51, label + ": bad keypoint extent");
  } else {
    const auto seg =
        simaai::neat::decode_segmentation_tensor(*tensor, canvas.width, canvas.height, kTopK, true);
    const auto n = read_boxes(seg.boxes);
    require(seg.masks.shape == std::vector<std::int64_t>{n, 160, 160} &&
                seg.masks.dtype == simaai::neat::TensorDType::UInt8,
            label + ": expected [N,160,160] masks");
    result.masks = seg.masks.copy_payload_bytes();
    require(result.masks.size() == std::size_t(n) * 160 * 160, label + ": bad mask extent");
  }
  // Keep the confident detections; they come first, ordered by score.
  std::size_t n = 0;
  while ((n + 1) * 6 <= result.boxes.size() && result.boxes[n * 6 + 4] >= kMinScore)
    ++n;
  result.count = n;
  return result;
}

bool near(float a, float b, float shift) {
  return std::abs(a + shift - b) <= kTolerancePx;
}

bool clamped(const float* k, const cv::Size& frame) {
  return k[0] <= 0.5f || k[1] <= 0.5f || k[0] >= frame.width - 1.5f || k[1] >= frame.height - 1.5f;
}

void require_shifted(const Decoded& from, const Decoded& to, float dx, float dy,
                     const cv::Size& from_frame, const cv::Size& to_frame,
                     const std::string& label) {
  std::size_t compared = 0;
  require(from.count == to.count, label + ": detection count changed with the ROI");
  for (std::size_t i = 0; i < from.count; ++i) {
    const float* a = &from.boxes[i * 6];
    const float* b = &to.boxes[i * 6];
    require(near(a[0], b[0], dx) && near(a[1], b[1], dy) && near(a[2], b[2], dx) &&
                near(a[3], b[3], dy) && a[5] == b[5],
            label + ": box " + std::to_string(i) + " did not move by the ROI offset");
    if (kPose) {
      for (std::size_t k = 0; k < 17; ++k) {
        const float* p = &from.keypoints[(i * 17 + k) * 3];
        const float* q = &to.keypoints[(i * 17 + k) * 3];
        if (!(p[2] >= kMinScore && q[2] >= kMinScore) || clamped(p, from_frame) ||
            clamped(q, to_frame))
          continue;
        require(near(p[0], q[0], dx) && near(p[1], q[1], dy),
                label + ": keypoint " + std::to_string(k) + " did not move by the ROI offset");
        ++compared;
      }
    } else {
      // The mask is in model space and the model saw the same pixels.
      constexpr std::size_t kMask = 160 * 160;
      const auto* mask = &from.masks[i * kMask];
      require(std::any_of(mask, mask + kMask, [](auto v) { return v != 0; }),
              label + ": empty mask");
      require(std::memcmp(mask, &to.masks[i * kMask], kMask) == 0,
              label + ": mask " + std::to_string(i) + " changed with the ROI");
    }
  }
  if (kPose)
    require(compared >= 5, label + ": fewer than 5 confident, unclamped keypoints");
  std::cout << label << ": shift=(" << dx << "," << dy << ") detections=" << from.count
            << (kPose ? " keypoints=" : " identical masks=") << (kPose ? compared : from.count)
            << "\n";
}

} // namespace

int main(int argc, char** argv) {
  try {
    fs::path root = argc > 1 && argv[1][0] != '-' ? fs::path(argv[1]) : fs::current_path();
    std::error_code ec;
    fs::create_directories(root / "tmp", ec);
    fs::current_path(root, ec);

    const char* tar = std::getenv(kTarEnv);
    if (!tar || !*tar || !fs::exists(tar))
      throw std::runtime_error(std::string("Set ") + kTarEnv + " to the model archive");
    const cv::Mat patch = sima_yolov8_test::load_people_image_or_skip(root);

    simaai::neat::Model::Options opt;
    opt.preprocess.kind = simaai::neat::InputKind::Image;
    opt.preprocess.enable = simaai::neat::AutoFlag::On;
    opt.preprocess.normalize.enable = simaai::neat::AutoFlag::On;
    opt.preprocess.color_convert.input_format = simaai::neat::PreprocessColorFormat::BGR;
    opt.decode_type =
        kPose ? simaai::neat::BoxDecodeType::YoloV26Pose : simaai::neat::BoxDecodeType::YoloV26Seg;
    opt.score_threshold = kMinScore;
    opt.nms_iou_threshold = 0.5f;
    opt.top_k = kTopK;
    opt.upstream_name = "decoder";
    const simaai::neat::Model model(tar, opt);

    // The same patch at two offsets of one canvas, both away from every frame edge so keypoints
    // the model places just outside the patch are not clamped in one frame only.
    // With the default 1280x720 people image this leaves an 80 px margin on every side.
    constexpr int kShiftX = 400, kShiftY = 200;
    const int margin = std::min((kMaxFrameWidth - kShiftX - patch.cols) / 2,
                                (kMaxFrameHeight - kShiftY - patch.rows) / 2);
    require(margin >= 64, "the canvas leaves no margin within the default dynamic image capacity");
    const cv::Size canvas(kShiftX + patch.cols + 2 * margin, kShiftY + patch.rows + 2 * margin);
    cv::Mat frame(canvas, patch.type(), cv::Scalar(114, 114, 114));
    patch.copyTo(frame(cv::Rect(margin, margin, patch.cols, patch.rows)));
    cv::Mat moved_frame(canvas, patch.type(), cv::Scalar(114, 114, 114));
    patch.copyTo(moved_frame(cv::Rect(margin + kShiftX, margin + kShiftY, patch.cols, patch.rows)));
    const simaai::neat::PreprocessRoi first{0, margin, margin, patch.cols, patch.rows};
    const simaai::neat::PreprocessRoi second{0, margin + kShiftX, margin + kShiftY, patch.cols,
                                             patch.rows};

    const auto wire = [&](const cv::Mat& image, const simaai::neat::PreprocessRoi& roi) {
      const simaai::neat::TensorList pre = simaai::neat::stages::Preproc(
          std::vector<cv::Mat>{image}, model, std::vector<simaai::neat::PreprocessRoi>{roi});
      require(pre.size() == 1U, "Preproc must return one tensor");
      return simaai::neat::sample_from_tensors(pre);
    };
    simaai::neat::Graph graph;
    graph.add(simaai::neat::nodes::Input());
    graph.add(simaai::neat::nodes::groups::Infer(model));
    graph.add(simaai::neat::nodes::SimaBoxDecode(model, opt.decode_type, kMinScore, 0.5f, kTopK));
    graph.add(simaai::neat::nodes::Output());
    const auto a = wire(frame, first);
    auto run = graph.build_seeded_internal(simaai::neat::Sample{a}, simaai::neat::RunMode::Sync);

    const auto at_first = decode(run, a, canvas, "first ROI");
    require(at_first.count > 0, "the first ROI produced no detections");
    // An error common to every ROI frame would survive the A/B comparisons below.
    const simaai::neat::TensorList alone =
        simaai::neat::stages::Preproc(std::vector<cv::Mat>{patch}, model);
    require(alone.size() == 1U, "Preproc must return one tensor");
    const auto whole = decode(run, simaai::neat::sample_from_tensors(alone), patch.size(),
                              "patch as a whole frame");
    require_shifted(whole, at_first, margin, margin, patch.size(), canvas, "patch -> A");
    const auto at_second = decode(run, wire(moved_frame, second), canvas, "second ROI");
    require_shifted(at_first, at_second, kShiftX, kShiftY, canvas, canvas, "A -> B");
    const auto again = decode(run, a, canvas, "first ROI again");
    require_shifted(at_second, again, -kShiftX, -kShiftY, canvas, canvas, "B -> A");
    run.close_input();
    run.close();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
