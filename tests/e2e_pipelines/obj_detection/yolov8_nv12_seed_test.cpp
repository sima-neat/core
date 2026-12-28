/**
 * An image-input YOLOv8 Model built with a stacked NV12 seed from OpenCV detects on a pushed NV12
 * frame what it detects on the same frame in BGR. The seed is synthetic, so the boxes can only
 * come from the pushed frame.
 */
#include "model/Model.h"
#include "pipeline/DetectionTypes.h"
#include "pipeline/TensorOpenCV.h"

#include "e2e_pipelines/obj_detection/yolov8_test_utils.h"
#include "test_utils.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;
using namespace simaai::neat;

namespace {

// 4:2:0 frames need an even height; people.jpg is 640x427.
constexpr int kWidth = 640;
constexpr int kHeight = 426;
// Same bounds as python/tests/test_model_yuv_image_input.py, measured on a DevKit.
constexpr float kBoxTolerancePx = 3.0f;
constexpr float kScoreTolerance = 0.05f;

Model make_model(const std::string& tar_gz) {
  Model::Options opt;
  opt.preprocess.kind = InputKind::Image;
  opt.preprocess.preset = NormalizePreset::COCO_YOLO;
  opt.preprocess.input_max_width = kWidth;
  opt.preprocess.input_max_height = kHeight;
  opt.decode_type = BoxDecodeType::YoloV8;
  opt.score_threshold = 0.5f;
  opt.nms_iou_threshold = 0.45f;
  opt.top_k = 100;
  return Model(tar_gz, opt);
}

// H rows of Y, then H/2 rows of interleaved UV, as cameras and OpenCV pipelines hand NV12 over.
cv::Mat stacked_nv12(const cv::Mat& bgr) {
  cv::Mat i420;
  cv::cvtColor(bgr, i420, cv::COLOR_BGR2YUV_I420);
  cv::Mat nv12 = i420.clone();
  const std::size_t luma = std::size_t(bgr.rows) * bgr.cols;
  const std::size_t chroma = luma / 4;
  const uint8_t* u = i420.data + luma;
  const uint8_t* v = u + chroma;
  uint8_t* uv = nv12.data + luma;
  for (std::size_t i = 0; i < chroma; ++i) {
    uv[2 * i] = u[i];
    uv[2 * i + 1] = v[i];
  }
  return nv12;
}

// Rows of x1, y1, x2, y2, score, class_id.
std::vector<std::vector<float>> rows_of(const TensorList& outputs) {
  const TensorList decoded = decode_bbox(outputs);
  require(decoded.size() == 1, "expected one decoded detection tensor");
  const auto bytes = decoded.front().copy_dense_bytes_tight();
  const auto* values = reinterpret_cast<const float*>(bytes.data());
  std::vector<std::vector<float>> rows;
  for (std::size_t at = 0; at + 6 <= bytes.size() / sizeof(float); at += 6)
    rows.emplace_back(values + at, values + at + 6);
  return rows;
}

void require_same_detections(const std::vector<std::vector<float>>& expected,
                             const std::vector<std::vector<float>>& got) {
  require(!expected.empty(), "the BGR run must detect the people in the image");
  require(got.size() == expected.size(), "NV12 found " + std::to_string(got.size()) +
                                             " detections, BGR " + std::to_string(expected.size()));
  // Pair by geometry, since close scores can swap places.
  std::vector<bool> used(got.size(), false);
  for (const auto& box : expected) {
    std::size_t best = got.size();
    float best_distance = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
      float distance = 0.0f;
      for (int c = 0; c < 4; ++c)
        distance = std::max(distance, std::fabs(got[i][c] - box[c]));
      if (!used[i] && (best == got.size() || distance < best_distance)) {
        best = i;
        best_distance = distance;
      }
    }
    require(best < got.size() && best_distance <= kBoxTolerancePx,
            "an NV12 box is more than 3 px from its BGR box");
    used[best] = true;
    require(got[best][5] == box[5], "an NV12 detection changed class");
    require(std::fabs(got[best][4] - box[4]) <= kScoreTolerance,
            "an NV12 score differs from BGR by more than 0.05");
  }
}

} // namespace

int main(int argc, char** argv) {
  try {
    const fs::path root = (argc > 1) ? fs::path(argv[1]) : fs::current_path();
    std::error_code ec;
    fs::current_path(root, ec);
    const std::string tar_gz = sima_yolov8_test::resolve_yolov8s_tar_or_skip(root);
    cv::Mat bgr;
    cv::resize(sima_yolov8_test::load_people_image_or_skip(root), bgr, cv::Size(kWidth, kHeight), 0,
               0, cv::INTER_AREA);

    Model model = make_model(tar_gz);
    const auto expected = rows_of(model.run(
        TensorList{Tensor::from_cv_mat(bgr, ImageSpec::PixelFormat::BGR, TensorMemory::DSP)},
        30000));

    const cv::Mat frame = stacked_nv12(bgr);
    cv::Mat seed(frame.size(), CV_8UC1);
    for (int row = 0; row < seed.rows; ++row) {
      for (int col = 0; col < seed.cols; ++col)
        seed.at<uint8_t>(row, col) = static_cast<uint8_t>((row * 7 + col) % 251);
    }
    auto runner = make_model(tar_gz).build(
        TensorList{Tensor::from_cv_mat(seed, ImageSpec::PixelFormat::NV12)});
    require(runner.push(TensorList{Tensor::from_cv_mat(frame, ImageSpec::PixelFormat::NV12)}),
            "push of the NV12 frame must be accepted");
    const Sample output = runner.pull(30000);
    require(!output.empty(), "no output for the pushed NV12 frame");
    require_same_detections(expected, rows_of(output.tensors));
    runner.close();
    std::cout << "[OK] yolov8_nv12_seed_test: " << expected.size()
              << " detections match the BGR run\n";
    return 0;
  } catch (const SkipTest& e) {
    std::cout << "[SKIP] " << e.what() << "\n";
    return skip_long_test(e.what());
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
