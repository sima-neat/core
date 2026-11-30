// Lut hardware suite: the public Graph/Node/Run API on the EV74, compared byte for byte with
// out[i] = table[in[i]] (cv::LUT with one table). Covers tone-curve and random tables, every
// rank from 1 to 6, gray and three-channel images, full-HD and 720p frames, a new table with
// every frame of one Run, and admission failures.
#include "../support/image_kernel_test_utils.h"

#include <cmath>

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace ik = image_kernel_test;

namespace {
using ik::Image;
using ik::make_image;
using Table = std::vector<std::uint8_t>;

Table table(std::uint8_t (*f)(int)) {
  Table result(256);
  for (int v = 0; v < 256; ++v)
    result[static_cast<std::size_t>(v)] = f(v);
  return result;
}

neat::Tensor table_tensor(const Table& values) {
  return bt::tensor(values, {256}, "table");
}

std::vector<std::uint8_t> expected(const Image& image, const Table& values) {
  std::vector<std::uint8_t> result(image.values.size());
  for (std::size_t i = 0; i < result.size(); ++i)
    result[i] = values[image.values[i]];
  return result;
}

void check(const neat::TensorList& output, const Image& image, const Table& values,
           const std::string& what) {
  bt::require(output.size() == 1, what + ": one mapped tensor");
  bt::expect_bytes(bt::values<std::uint8_t>(output[0], neat::TensorDType::UInt8, image.shape, what),
                   expected(image, values), what + " mapped tensor");
}

void run(const Image& image, const Table& values, const std::string& what) {
  const auto outputs =
      bt::execute(neat::nodes::Lut(), {{image.tensor("image"), table_tensor(values)}});
  bt::require(outputs.size() == 1, what + ": one output per push");
  check(outputs.front(), image, values, what);
}

const Table kIdentity = table([](int v) { return static_cast<std::uint8_t>(v); });
const Table kInvert = table([](int v) { return static_cast<std::uint8_t>(255 - v); });
const Table kThreshold = table([](int v) { return static_cast<std::uint8_t>(v > 127 ? 255 : 0); });
const Table kGamma = table([](int v) {
  return static_cast<std::uint8_t>(std::lround(255.0 * std::pow(v / 255.0, 1.0 / 2.2)));
});

void tables() {
  const auto image = make_image({37, 53, 1}, 1);
  run(image, kIdentity, "identity");
  run(image, kInvert, "inversion");
  run(image, kThreshold, "threshold");
  run(image, kGamma, "gamma 2.2");
  run(image, make_image({256}, 2).values, "random table");
}
void ranks_and_channels() {
  const auto values = make_image({256}, 3).values;
  run(make_image({1000}, 4), values, "rank 1");
  run(make_image({17, 33}, 5), values, "rank 2");
  run(make_image({31, 47, 3}, 6), values, "RGB");
  run(make_image({2, 3, 9, 17, 3}, 7), values, "rank 5 batch");
  run(make_image({2, 1, 3, 5, 7, 3}, 8), values, "rank 6");
}
void full_hd_and_720p() {
  run(make_image({1080, 1920, 1}, 9), kGamma, "1080p gray");
  run(make_image({720, 1280, 3}, 10), make_image({256}, 11).values, "720p RGB");
}
void table_per_frame() {
  std::vector<Image> frames;
  std::vector<Table> values;
  std::vector<neat::TensorList> inputs;
  for (std::uint32_t f = 0; f < 4; ++f) {
    frames.push_back(make_image({90, 160, 1}, 20 + f));
    values.push_back(make_image({256}, 40 + f).values);
    inputs.push_back({frames.back().tensor("image"), table_tensor(values.back())});
  }
  const auto outputs = bt::execute(neat::nodes::Lut(), inputs);
  bt::require(outputs.size() == frames.size(), "table per frame: one output per push");
  for (std::size_t f = 0; f < frames.size(); ++f)
    check(outputs[f], frames[f], values[f], "frame " + std::to_string(f) + " with its own table");
}
void admission_failures() {
  const auto image = make_image({16, 16, 1}, 50);
  bt::expect_rejected(neat::nodes::Lut(), {image.tensor("image")}, "expects 2 input tensors",
                      "missing table");
  bt::expect_rejected(neat::nodes::Lut(),
                      {image.tensor("image"), bt::tensor(Table(255), {255}, "table")},
                      "table must be [256]", "255-entry table");
  bt::expect_rejected(
      neat::nodes::Lut(),
      {image.tensor("image"), bt::tensor(std::vector<std::int8_t>(256), {256}, "table")},
      "table must be UINT8", "INT8 table");
  bt::expect_rejected(
      neat::nodes::Lut(),
      {bt::tensor(std::vector<std::int8_t>(256), {16, 16, 1}, "image"), table_tensor(kIdentity)},
      "image must be UINT8", "INT8 image");
}
} // namespace

int main(int argc, char** argv) {
  (void)argv;
  return bt::main_test(argc, [] {
    bt::Suite suite("lut", {"tables", "ranks_and_channels", "full_hd_and_720p", "table_per_frame",
                            "admission_failures"});
    suite.run("tables", tables);
    suite.run("ranks_and_channels", ranks_and_channels);
    suite.run("full_hd_and_720p", full_hd_and_720p);
    suite.run("table_per_frame", table_per_frame);
    suite.run("admission_failures", admission_failures);
    suite.finish();
  });
}
