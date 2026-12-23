#pragma once

// Images with objects in them, for tests that compare what a detection model finds.

#include "asset_utils.h"
#include "test_utils.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <fstream>
#include <string>
#include <vector>

namespace sima_test {

// The raw 1280x720 BGR files img0.bgr, img1.bgr, ... of `dir`, at most `limit`. Without a
// directory: one frame of the repository's people.jpg, scaled to the width and cut to the height.
inline std::vector<cv::Mat> real_frames(const std::string& dir, int limit) {
  constexpr int kWidth = 1280;
  constexpr int kHeight = 720;
  std::vector<cv::Mat> out;
  if (dir.empty()) {
    const std::string path = test_shared_asset_path("tests/images/people.jpg").string();
    const cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
    require(!image.empty(), "cannot read " + path);
    cv::Mat wide;
    cv::resize(image, wide, cv::Size(kWidth, image.rows * kWidth / image.cols));
    require(wide.rows >= kHeight, path + " is too wide for a 1280x720 frame");
    out.push_back(wide(cv::Rect(0, (wide.rows - kHeight) / 2, kWidth, kHeight)).clone());
    return out;
  }
  for (int n = 0; n < limit; ++n) {
    std::ifstream file(dir + "/img" + std::to_string(n) + ".bgr", std::ios::binary);
    if (!file) {
      break;
    }
    cv::Mat mat(kHeight, kWidth, CV_8UC3);
    const auto bytes = static_cast<std::streamsize>(mat.total() * mat.elemSize());
    file.read(reinterpret_cast<char*>(mat.data), bytes);
    require(file.gcount() == bytes, "a frame file holds one 1280x720 BGR image");
    out.push_back(mat);
  }
  return out;
}

} // namespace sima_test
