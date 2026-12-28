#include "model/Model.h"
#include "model_archive_fixture_utils.h"
#include "pipeline/StageRun.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace simaai::neat;

constexpr int kCanvas = 640;

Model::Options letterbox_options() {
  Model::Options options;
  options.preprocess.resize.enable = AutoFlag::On;
  options.preprocess.resize.width = kCanvas;
  options.preprocess.resize.height = kCanvas;
  options.preprocess.resize.mode = ResizeMode::Letterbox;
  options.preprocess.resize.pad_value = 114;
  return options;
}

// Runs only the Model's preprocess stage (no MLA) and returns the signed INT8 output bytes.
std::vector<std::int8_t> run_preprocess(const std::string& tar_path, const Model::Options& options,
                                        const cv::Mat& frame) {
  const Model model(tar_path, options);
  const auto outputs = stages::Preproc(std::vector<cv::Mat>{frame}, model);
  require(outputs.size() == 1U, "preprocess must return one tensor");
  const auto bytes = outputs.front().copy_payload_bytes();
  require(bytes.size() == static_cast<std::size_t>(kCanvas) * kCanvas * 3U,
          "unexpected preprocess output size " + std::to_string(bytes.size()));
  return {bytes.begin(), bytes.end()};
}

} // namespace

// With normalization Off the stage still quantizes raw pixels with the pack's quantizer: pixel
// 200 with multiplier 0.5 and zero point 0 becomes INT8 100. With normalization On on the
// 255.07/-128 pack the letterbox pad 114 becomes INT8 -14. Auto resolves On for images, so it
// produces the same bytes as On on both packs.
RUN_TEST("model_preproc_normalize_off_quantize_regression_test", ([] {
           const auto half = sima_test::make_strict_model_archive_fixture_with_quantizer(
               "model_preproc_off_quantize_e2e_half", 0.5, 0);
           const auto strict = sima_test::make_strict_model_archive_fixture(
               "model_preproc_off_quantize_e2e_strict", {}, true, "yolo_v9c_seg",
               /*include_topology_artifacts=*/true);
           const cv::Mat uniform(kCanvas, kCanvas, CV_8UC3, cv::Scalar::all(200));
           // A 640x320 frame leaves 160 padded rows above and below the content.
           const cv::Mat wide(kCanvas / 2, kCanvas, CV_8UC3, cv::Scalar::all(200));

           auto off = letterbox_options();
           off.preprocess.normalize.enable = AutoFlag::Off;
           auto on = letterbox_options();
           on.preprocess.normalize.enable = AutoFlag::On;

           const auto off_bytes = run_preprocess(half.tar_path, off, uniform);
           require(std::all_of(off_bytes.begin(), off_bytes.end(),
                               [](std::int8_t value) { return value == 100; }),
                   "normalize Off: expected every INT8 byte to be 100");

           const auto strict_on = run_preprocess(strict.tar_path, on, wide);
           const auto first_row_end = strict_on.begin() + static_cast<std::ptrdiff_t>(kCanvas) * 3;
           require(std::all_of(strict_on.begin(), first_row_end,
                               [](std::int8_t value) { return value == -14; }),
                   "normalize On: expected the first padded row to be INT8 -14");

           for (const auto& [tar_path, frame, label] :
                {std::tuple{half.tar_path, uniform, "0.5/0"},
                 std::tuple{strict.tar_path, wide, "strict 255.07/-128"}}) {
             const auto on_bytes = run_preprocess(tar_path, on, frame);
             require(run_preprocess(tar_path, letterbox_options(), frame) == on_bytes,
                     std::string(label) + ": normalize Auto must produce the bytes of On");
             require(on_bytes != run_preprocess(tar_path, off, frame),
                     std::string(label) + ": normalize On must differ from Off");
           }
         }));
