#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
/**
 * @example preproc_roi_nv12_test.cpp
 * NV12 ROI-list Preproc against a CPU reference crop.
 *
 * A camera-sized BGR canvas is encoded to NV12 (full-range BT.601). One stage call crops
 * several ROIs of the NV12 frame on the device, including odd origins and ROIs past the
 * frame edges. Each output must match the model's ordinary Preproc of the same crop cut
 * on the CPU from the decoded frame (out-of-frame pixels set to the pad value), within the
 * small difference between resizing YUV before or after color conversion. Each output's
 * geometry and affine must equal those of the same ROI over the decoded BGR frame, and a
 * crop two pixels away must not match.
 */
#include "model/Model.h"
#include "pipeline/StageRun.h"

#include "e2e_pipelines/obj_detection/yolov8_test_utils.h"
#include "test_utils.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr int kWidth = 1280, kHeight = 720, kPad = 114;

std::uint8_t clamp_u8(double v) {
  return static_cast<std::uint8_t>(std::clamp(std::lround(v), 0L, 255L));
}

// Full-range BT.601: luma per pixel, chroma from the mean of each 2x2 block.
cv::Mat encode_nv12(const cv::Mat& bgr) {
  cv::Mat nv12(kHeight * 3 / 2, kWidth, CV_8UC1);
  for (int y = 0; y < kHeight; ++y)
    for (int x = 0; x < kWidth; ++x) {
      const auto& p = bgr.at<cv::Vec3b>(y, x);
      nv12.at<std::uint8_t>(y, x) = clamp_u8(0.299 * p[2] + 0.587 * p[1] + 0.114 * p[0]);
    }
  for (int y = 0; y < kHeight / 2; ++y)
    for (int x = 0; x < kWidth / 2; ++x) {
      double r = 0, g = 0, b = 0;
      for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) {
          const auto& p = bgr.at<cv::Vec3b>(2 * y + dy, 2 * x + dx);
          b += p[0] / 4.0;
          g += p[1] / 4.0;
          r += p[2] / 4.0;
        }
      auto* uv = nv12.ptr<std::uint8_t>(kHeight + y) + 2 * x;
      uv[0] = clamp_u8(-0.168736 * r - 0.331264 * g + 0.5 * b + 128);
      uv[1] = clamp_u8(0.5 * r - 0.418688 * g - 0.081312 * b + 128);
    }
  return nv12;
}

// Full-range BT.601 decode; each pixel uses the chroma cell that contains it.
cv::Mat decode_nv12(const cv::Mat& nv12) {
  cv::Mat bgr(kHeight, kWidth, CV_8UC3);
  for (int y = 0; y < kHeight; ++y)
    for (int x = 0; x < kWidth; ++x) {
      const double luma = nv12.at<std::uint8_t>(y, x);
      const auto* uv = nv12.ptr<std::uint8_t>(kHeight + y / 2) + 2 * (x / 2);
      const double u = uv[0] - 128.0, v = uv[1] - 128.0;
      bgr.at<cv::Vec3b>(y, x) =
          cv::Vec3b(clamp_u8(luma + 1.772 * u), clamp_u8(luma - 0.344136 * u - 0.714136 * v),
                    clamp_u8(luma + 1.402 * v));
    }
  return bgr;
}

// The ROI cut on the CPU; pixels outside the frame take the pad value.
cv::Mat cpu_crop(const cv::Mat& bgr, const simaai::neat::PreprocessRoi& roi) {
  cv::Mat crop(roi.height, roi.width, CV_8UC3, cv::Scalar(kPad, kPad, kPad));
  const cv::Rect inside =
      cv::Rect(roi.x, roi.y, roi.width, roi.height) & cv::Rect(0, 0, kWidth, kHeight);
  if (inside.area() > 0)
    bgr(inside).copyTo(
        crop(cv::Rect(inside.x - roi.x, inside.y - roi.y, inside.width, inside.height)));
  return crop;
}

std::vector<double> values(const simaai::neat::Tensor& tensor) {
  const std::vector<std::uint8_t> bytes = tensor.copy_payload_bytes();
  std::vector<double> out;
  if (tensor.dtype == simaai::neat::TensorDType::BFloat16) {
    out.reserve(bytes.size() / 2);
    for (std::size_t i = 0; i + 1 < bytes.size(); i += 2) {
      const std::uint32_t bits =
          (std::uint32_t(bytes[i + 1]) << 24) | (std::uint32_t(bytes[i]) << 16);
      float f;
      std::memcpy(&f, &bits, sizeof(f));
      out.push_back(f);
    }
  } else if (tensor.dtype == simaai::neat::TensorDType::Int8) {
    for (const auto b : bytes)
      out.push_back(static_cast<std::int8_t>(b));
  } else {
    require(tensor.dtype == simaai::neat::TensorDType::UInt8, "unexpected Preproc output dtype");
    for (const auto b : bytes)
      out.push_back(b);
  }
  return out;
}

struct Difference {
  double mean = 0, p999 = 0;
};

Difference difference(const simaai::neat::Tensor& a, const simaai::neat::Tensor& b,
                      const std::string& label) {
  require(a.dtype == b.dtype && a.shape == b.shape, label + ": dtype/shape differ");
  const auto x = values(a), y = values(b);
  require(x.size() == y.size() && !x.empty(), label + ": payload sizes differ");
  std::vector<double> d(x.size());
  double sum = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    d[i] = std::abs(x[i] - y[i]);
    sum += d[i];
  }
  std::sort(d.begin(), d.end());
  return {sum / double(d.size()), d[d.size() * 999 / 1000]};
}

// One output step of the model's input encoding: one INT8 code, or one 8-bit pixel level
// of the normalized BF16 range.
double unit(const simaai::neat::Tensor& tensor) {
  if (tensor.dtype != simaai::neat::TensorDType::BFloat16)
    return 1.0;
  const auto v = values(tensor);
  const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
  return std::max(1e-6, (*hi - *lo) / 255.0);
}

} // namespace

int main(int argc, char** argv) {
  try {
    fs::path root = argc > 1 && argv[1][0] != '-' ? fs::path(argv[1]) : fs::current_path();
    std::error_code ec;
    fs::create_directories(root / "tmp", ec);
    fs::current_path(root, ec);

    const std::string tar_gz = sima_yolov8_test::resolve_yolov8s_tar_or_skip(root);
    const cv::Mat people = sima_yolov8_test::load_people_image_or_skip(root);
    cv::Mat canvas;
    cv::resize(people, canvas, cv::Size(kWidth, kHeight), 0, 0, cv::INTER_AREA);
    const cv::Mat nv12 = encode_nv12(canvas);
    const cv::Mat decoded = decode_nv12(nv12);

    const auto model_for = [&](simaai::neat::PreprocessColorFormat format) {
      simaai::neat::Model::Options opt;
      opt.preprocess.kind = simaai::neat::InputKind::Image;
      opt.preprocess.enable = simaai::neat::AutoFlag::On;
      opt.preprocess.normalize.enable = simaai::neat::AutoFlag::On;
      // The model's own 640x640 letterbox, run by Core's resize so that the pad value reaches it
      // (left on Auto, the resize resolves Off and the package's letterbox pads with 0).
      opt.preprocess.resize.enable = simaai::neat::AutoFlag::On;
      opt.preprocess.resize.width = 640;
      opt.preprocess.resize.height = 640;
      opt.preprocess.resize.pad_value = kPad;
      opt.preprocess.color_convert.input_format = format;
      return simaai::neat::Model(tar_gz, opt);
    };
    const simaai::neat::Model nv12_model = model_for(simaai::neat::PreprocessColorFormat::NV12);
    const simaai::neat::Model bgr_model = model_for(simaai::neat::PreprocessColorFormat::BGR);

    // Inside at odd and even origins, and past the top-left and bottom-right edges.
    const std::vector<simaai::neat::PreprocessRoi> rois = {
        {0, 401, 201, 300, 200},
        {0, -51, -33, 320, 240},
        {0, 1101, 601, 301, 199},
        {0, 640, 360, 256, 256},
    };
    const simaai::neat::TensorList out =
        simaai::neat::stages::Preproc(std::vector<cv::Mat>{nv12}, nv12_model, rois);
    require(out.size() == rois.size(), "NV12 ROI list must return one output per ROI");
    const simaai::neat::TensorList bgr_list =
        simaai::neat::stages::Preproc(std::vector<cv::Mat>{decoded}, bgr_model, rois);
    require(bgr_list.size() == rois.size(), "BGR ROI list must return one output per ROI");

    for (std::size_t i = 0; i < rois.size(); ++i) {
      const std::string label = "ROI " + std::to_string(i);
      const auto& meta = out[i].semantic.preprocess;
      const auto& bgr_meta = bgr_list[i].semantic.preprocess;
      require(meta && bgr_meta && meta->rois.size() == 1U, label + ": missing ROI metadata");
      const auto& roi = meta->rois.front();
      require(roi.x == rois[i].x && roi.y == rois[i].y && roi.width == rois[i].width &&
                  roi.height == rois[i].height,
              label + ": output carries a different ROI");
      require(meta->roi_affines.size() == 1U && bgr_meta->roi_affines.size() == 1U,
              label + ": missing ROI affine");
      const auto& a = meta->roi_affines.front();
      const auto& b = bgr_meta->roi_affines.front();
      require(a.m00 == b.m00 && a.m01 == b.m01 && a.m02 == b.m02 && a.m10 == b.m10 &&
                  a.m11 == b.m11 && a.m12 == b.m12 &&
                  meta->scaled_width == bgr_meta->scaled_width &&
                  meta->scaled_height == bgr_meta->scaled_height &&
                  meta->pad_left == bgr_meta->pad_left && meta->pad_top == bgr_meta->pad_top,
              label + ": NV12 geometry/affine differs from the same ROI over BGR");

      const simaai::neat::TensorList reference = simaai::neat::stages::Preproc(
          std::vector<cv::Mat>{cpu_crop(decoded, rois[i])}, bgr_model);
      require(reference.size() == 1U, label + ": reference Preproc output count");
      const double step = unit(reference.front());
      const auto d = difference(out[i], reference.front(), label);
      std::cout << label << " mean=" << d.mean / step << " p99.9=" << d.p999 / step
                << " (output steps)\n";
      require(d.mean <= 0.75 * step && d.p999 <= 6 * step,
              label + ": NV12 crop differs from the CPU reference crop");

      // A crop two pixels away must be distinguishable: the comparison sees content.
      auto moved = rois[i];
      moved.x += 2;
      moved.y += 2;
      const simaai::neat::TensorList shifted =
          simaai::neat::stages::Preproc(std::vector<cv::Mat>{cpu_crop(decoded, moved)}, bgr_model);
      const auto far = difference(out[i], shifted.front(), label + " shifted");
      require(far.mean > 2 * d.mean && far.mean > 0.75 * step,
              label + ": comparison cannot tell a two-pixel shift apart");
    }
    std::cout << "[OK] preproc_roi_nv12_test rois=" << rois.size() << "\n";
    return 0;
  } catch (const SkipTest& e) {
    return skip_long_test(e.what());
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
