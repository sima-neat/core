// RankFilter hardware suite: the public Graph/Node/Run API on the EV74, compared byte for byte
// with the independent oracle. Covers every implemented mode and window, full-HD and 720p
// frames, images smaller than the window, odd widths, batches, frame sequences on one Run, and
// admission failures.
#include "../support/bevfusion_kernel_test_utils.h"
#include "../support/rank_filter_reference.h"

#include <random>

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace rf = rank_filter_test::reference;

namespace {
struct Image {
  std::vector<std::int64_t> shape; ///< [H,W,1] or [N...,H,W,1]
  std::vector<std::uint8_t> pixels;
};

// Deterministic pixels: raw mt19937 output only (distributions are not portable).
// `levels` folds values into few distinct pixel values, forcing ties in every window.
Image make_image(std::vector<std::int64_t> shape, std::uint32_t seed, std::uint32_t levels = 0) {
  std::size_t count = 1;
  for (const auto extent : shape)
    count *= static_cast<std::size_t>(extent);
  Image image{std::move(shape), std::vector<std::uint8_t>(count)};
  std::mt19937 rng(seed);
  for (auto& pixel : image.pixels) {
    std::uint32_t r = rng();
    if (levels)
      r = (r % levels) * (255U / (levels - 1));
    pixel = static_cast<std::uint8_t>(r);
  }
  return image;
}

rf::Mode oracle_mode(neat::RankFilterMode mode) {
  switch (mode) {
  case neat::RankFilterMode::Min:
    return rf::Mode::Min;
  case neat::RankFilterMode::Max:
    return rf::Mode::Max;
  default:
    return rf::Mode::Median;
  }
}

std::vector<std::uint8_t> expected(const Image& image, const neat::RankFilterOptions& o) {
  const auto rank = image.shape.size();
  std::size_t images = 1;
  for (std::size_t i = 0; i + 3 < rank; ++i)
    images *= static_cast<std::size_t>(image.shape[i]);
  return rf::rank_filter(image.pixels, images, static_cast<std::size_t>(image.shape[rank - 3]),
                         static_cast<std::size_t>(image.shape[rank - 2]), oracle_mode(o.mode),
                         o.window);
}

std::string describe(const neat::RankFilterOptions& o) {
  const char* mode = o.mode == neat::RankFilterMode::Min   ? "min"
                     : o.mode == neat::RankFilterMode::Max ? "max"
                                                           : "median";
  return std::string(mode) + std::to_string(o.window);
}

void check(const neat::TensorList& output, const Image& image, const neat::RankFilterOptions& o,
           const std::string& what) {
  bt::require(output.size() == 1, what + ": one filtered image");
  bt::expect_bytes(bt::values<std::uint8_t>(output[0], neat::TensorDType::UInt8, image.shape, what),
                   expected(image, o), what + " filtered image");
}

void run(const Image& image, const neat::RankFilterOptions& o, const std::string& what) {
  const auto outputs =
      bt::execute(neat::nodes::RankFilter(o), {{bt::tensor(image.pixels, image.shape, "image")}});
  bt::require(outputs.size() == 1, what + ": one output per push");
  check(outputs.front(), image, o, what);
}

using M = neat::RankFilterMode;

void min_max_windows() {
  const auto image = make_image({37, 53, 1}, 1);
  for (const auto mode : {M::Min, M::Max})
    for (const int window : {3, 5, 7})
      run(image, {.mode = mode, .window = window}, describe({mode, window}) + " 37x53");
}
void median_windows() {
  const auto noisy = make_image({41, 67, 1}, 2);
  const auto ties = make_image({41, 67, 1}, 3, 3);
  for (const int window : {3, 5}) {
    run(noisy, {.mode = M::Median, .window = window}, describe({M::Median, window}) + " 41x67");
    run(ties, {.mode = M::Median, .window = window},
        describe({M::Median, window}) + " 41x67 three levels");
  }
}
void full_hd_and_720p() {
  run(make_image({1080, 1920, 1}, 4), {.mode = M::Median, .window = 5}, "median5 1080p");
  run(make_image({720, 1280, 1}, 5), {.mode = M::Min, .window = 3}, "min3 720p");
  run(make_image({720, 1280, 1}, 6), {.mode = M::Max, .window = 7}, "max7 720p");
}
void images_smaller_than_window() {
  run(make_image({2, 3, 1}, 7), {.mode = M::Max, .window = 7}, "max7 2x3");
  run(make_image({4, 1, 1}, 9), {.mode = M::Min, .window = 5}, "min5 4x1");
}
void batch() {
  run(make_image({2, 24, 40, 1}, 10), {.mode = M::Median, .window = 3}, "median3 batch 2");
  run(make_image({2, 3, 9, 17, 1}, 11), {.mode = M::Max, .window = 5}, "max5 batch 2x3");
}
void frame_sequence() {
  const neat::RankFilterOptions o{.mode = M::Median, .window = 5};
  std::vector<Image> frames;
  std::vector<neat::TensorList> tensors;
  for (std::uint32_t f = 0; f < 3; ++f) {
    frames.push_back(make_image({90, 160, 1}, 20 + f));
    tensors.push_back({bt::tensor(frames.back().pixels, frames.back().shape, "image")});
  }
  const auto outputs = bt::execute(neat::nodes::RankFilter(o), tensors);
  bt::require(outputs.size() == frames.size(), "frame sequence: one output per push");
  for (std::size_t f = 0; f < frames.size(); ++f)
    check(outputs[f], frames[f], o, "frame " + std::to_string(f));
}
void admission_failures() {
  const auto frame = make_image({16, 16}, 30);
  bt::expect_rejected(neat::nodes::RankFilter(), {bt::tensor(frame.pixels, frame.shape, "image")},
                      "add a trailing channel axis", "[H,W] frame");
  bt::expect_rejected(neat::nodes::RankFilter(),
                      {bt::tensor(std::vector<std::int8_t>(16 * 16), {16, 16, 1}, "image")},
                      "image must be UINT8", "INT8 pixels");
  const auto image = make_image({16, 16, 1}, 31);
  bt::expect_rejected(neat::nodes::RankFilter({.mode = M::Median, .window = 7}),
                      {bt::tensor(image.pixels, image.shape, "image")}, "rank_filter admission",
                      "7x7 median");
  bt::expect_invalid_options([] { neat::nodes::RankFilter({.window = 4}); }, "RankFilter: window",
                             "even window");
}
} // namespace

int main(int argc, char** argv) {
  (void)argv;
  return bt::main_test(argc, [] {
    bt::Suite suite("rank_filter", {"min_max_windows", "median_windows", "full_hd_and_720p",
                                    "images_smaller_than_window", "batch", "frame_sequence",
                                    "admission_failures"});
    suite.run("min_max_windows", min_max_windows);
    suite.run("median_windows", median_windows);
    suite.run("full_hd_and_720p", full_hd_and_720p);
    suite.run("images_smaller_than_window", images_smaller_than_window);
    suite.run("batch", batch);
    suite.run("frame_sequence", frame_sequence);
    suite.run("admission_failures", admission_failures);
    suite.finish();
  });
}
