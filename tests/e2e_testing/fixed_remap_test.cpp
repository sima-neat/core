// FixedRemap hardware suite: the public Graph/Node/Run API on the EV74, compared byte for byte
// with the independent oracle. Covers both samplings and borders on gray and RGB images, random
// maps reaching outside the image with the high bits of map2 set, affine warps of full-HD and
// 720p frames, one map for a batch and one map per image, frame sequences on one Run, and
// admission failures.
#include "../support/fixed_remap_reference.h"
#include "../support/image_kernel_test_utils.h"

#include <array>
#include <cmath>

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace fr = fixed_remap_test::reference;
namespace ik = image_kernel_test;

namespace {
using ik::Image;
using ik::make_image;
using I = neat::FixedRemapInterpolation;
using B = neat::FixedRemapBorder;

struct Maps {
  ik::Pixels<std::int16_t> map1;  ///< [..., Ho, Wo, 2]: source X, Y
  ik::Pixels<std::uint16_t> map2; ///< [..., Ho, Wo, 1]: fraction index
};

// Map shape [outer..., Ho, Wo, 2] -> its map2 shape.
std::vector<std::int64_t> fraction_shape(std::vector<std::int64_t> shape) {
  shape.back() = 1;
  return shape;
}

// Coordinates spread over [-margin, extent + margin) and every 16-bit fraction pattern.
Maps random_maps(std::vector<std::int64_t> shape, std::int64_t height, std::int64_t width,
                 int margin, std::uint32_t seed) {
  Maps maps{ik::make_pixels<std::int16_t>(shape, seed),
            ik::make_pixels<std::uint16_t>(fraction_shape(shape), seed + 1)};
  for (std::size_t i = 0; i < maps.map1.values.size(); ++i) {
    const auto extent = (i % 2 ? height : width) + 2 * margin;
    const auto raw = static_cast<std::uint16_t>(maps.map1.values[i]);
    maps.map1.values[i] = static_cast<std::int16_t>(raw % extent - margin);
  }
  return maps;
}

// The fixed-point map of an affine warp, as cv::convertMaps rounds a float map: source position
// in 1/32 pixels s = round(32 * (m * [x, y, 1])), X = s >> 5 and the fraction s & 31.
Maps affine_maps(std::int64_t height, std::int64_t width, const std::array<double, 6>& m) {
  Maps maps{{{height, width, 2}, {}}, {{height, width, 1}, {}}};
  maps.map1.values.resize(static_cast<std::size_t>(height * width * 2));
  maps.map2.values.resize(static_cast<std::size_t>(height * width));
  for (std::int64_t y = 0; y < height; ++y)
    for (std::int64_t x = 0; x < width; ++x) {
      const auto sx = static_cast<std::int32_t>(std::lround(
          32.0 * (m[0] * static_cast<double>(x) + m[1] * static_cast<double>(y) + m[2])));
      const auto sy = static_cast<std::int32_t>(std::lround(
          32.0 * (m[3] * static_cast<double>(x) + m[4] * static_cast<double>(y) + m[5])));
      const auto p = static_cast<std::size_t>(y * width + x);
      maps.map1.values[2 * p] = static_cast<std::int16_t>(sx >> 5);
      maps.map1.values[2 * p + 1] = static_cast<std::int16_t>(sy >> 5);
      maps.map2.values[p] = static_cast<std::uint16_t>((sy & 31) * 32 + (sx & 31));
    }
  return maps;
}

fr::Geometry geometry(const Image& image, const Maps& maps) {
  const auto& s = image.shape;
  const auto& m = maps.map1.shape;
  const auto rank = s.size();
  return {ik::image_count(s),
          static_cast<std::size_t>(s[rank - 3]),
          static_cast<std::size_t>(s[rank - 2]),
          static_cast<std::size_t>(s[rank - 1]),
          static_cast<std::size_t>(m[m.size() - 3]),
          static_cast<std::size_t>(m[m.size() - 2]),
          m.size() == rank && rank > 3};
}

std::vector<std::int64_t> output_shape(const Image& image, const Maps& maps) {
  auto shape = image.shape;
  const auto& m = maps.map1.shape;
  shape[shape.size() - 3] = m[m.size() - 3];
  shape[shape.size() - 2] = m[m.size() - 2];
  return shape;
}

neat::TensorList tensors(const Image& image, const Maps& maps) {
  return {image.tensor("image"), maps.map1.tensor("map1"), maps.map2.tensor("map2")};
}

std::string describe(const neat::FixedRemapOptions& o) {
  return std::string(o.interpolation == I::Bilinear ? "bilinear " : "nearest ") +
         (o.border == B::Constant ? "constant" : "replicate");
}

void check(const neat::TensorList& output, const Image& image, const Maps& maps,
           const neat::FixedRemapOptions& o, const std::string& what) {
  bt::require(output.size() == 1, what + ": one remapped image");
  const auto oracle_interpolation =
      o.interpolation == I::Bilinear ? fr::Interpolation::Bilinear : fr::Interpolation::Nearest;
  const auto oracle_border = o.border == B::Constant ? fr::Border::Constant : fr::Border::Replicate;
  bt::expect_bytes(bt::values<std::uint8_t>(output[0], neat::TensorDType::UInt8,
                                            output_shape(image, maps), what),
                   fr::fixed_remap(image.values, maps.map1.values, maps.map2.values,
                                   geometry(image, maps), oracle_interpolation, oracle_border,
                                   o.border_value),
                   what + " remapped image");
}

void run(const Image& image, const Maps& maps, const neat::FixedRemapOptions& o,
         const std::string& what) {
  const auto outputs = bt::execute(neat::nodes::FixedRemap(o), {tensors(image, maps)});
  bt::require(outputs.size() == 1, what + ": one output per push");
  check(outputs.front(), image, maps, o, what);
}

const std::vector<neat::FixedRemapOptions> kAllModes{
    {I::Bilinear, B::Constant, {17, 128, 250}},
    {I::Bilinear, B::Replicate, {}},
    {I::Nearest, B::Constant, {250, 3, 99}},
    {I::Nearest, B::Replicate, {}},
};

void gray_random_maps() {
  const auto image = make_image({37, 53, 1}, 1);
  const auto maps = random_maps({29, 41, 2}, 37, 53, 3, 2);
  for (const auto& o : kAllModes)
    run(image, maps, o, describe(o) + " gray 37x53");
}
void rgb_random_maps() {
  const auto image = make_image({31, 47, 3}, 3);
  const auto maps = random_maps({33, 45, 2}, 31, 47, 2, 4);
  for (const auto& o : kAllModes)
    run(image, maps, o, describe(o) + " RGB 31x47");
}
void affine_full_hd_and_720p() {
  // A 7 degree rotation with a 0.9 zoom about the centre, overshooting the corners.
  const double c = 0.9 * std::cos(0.122), s = 0.9 * std::sin(0.122);
  const auto warp = [&](double w, double h) {
    return std::array<double, 6>{c, -s, w / 2 - c * w / 2 + s * h / 2,
                                 s, c,  h / 2 - s * w / 2 - c * h / 2};
  };
  run(make_image({1080, 1920, 1}, 5), affine_maps(1080, 1920, warp(1920, 1080)),
      {I::Bilinear, B::Constant, {}}, "bilinear 1080p gray rotation");
  run(make_image({720, 1280, 3}, 6), affine_maps(720, 1280, warp(1280, 720)),
      {I::Bilinear, B::Replicate, {}}, "bilinear 720p RGB rotation");
  // Downscale 1080p to 720p, the maps reading every 1.5 pixels.
  run(make_image({1080, 1920, 3}, 7), affine_maps(720, 1280, {1.5, 0, 0.25, 0, 1.5, 0.25}),
      {I::Nearest, B::Replicate, {}}, "nearest 1080p -> 720p RGB");
}
void batches() {
  const auto shared = random_maps({20, 30, 2}, 24, 40, 2, 8);
  run(make_image({3, 24, 40, 1}, 9), shared, {I::Bilinear, B::Constant, {60, 0, 0}},
      "one map for three gray images");
  const auto per_image = random_maps({2, 3, 20, 30, 2}, 24, 40, 2, 10);
  run(make_image({2, 3, 24, 40, 3}, 11), per_image, {I::Bilinear, B::Replicate, {}},
      "one map per RGB image of a 2x3 batch");
}
void frame_sequence() {
  const neat::FixedRemapOptions o{I::Bilinear, B::Constant, {5, 5, 5}};
  const auto maps = random_maps({60, 80, 2}, 90, 160, 4, 12);
  std::vector<Image> frames;
  std::vector<neat::TensorList> inputs;
  for (std::uint32_t f = 0; f < 3; ++f) {
    frames.push_back(make_image({90, 160, 1}, 20 + f));
    inputs.push_back(tensors(frames.back(), maps));
  }
  const auto outputs = bt::execute(neat::nodes::FixedRemap(o), inputs);
  bt::require(outputs.size() == frames.size(), "frame sequence: one output per push");
  for (std::size_t f = 0; f < frames.size(); ++f)
    check(outputs[f], frames[f], maps, o, "frame " + std::to_string(f));
}
void admission_failures() {
  const auto image = make_image({16, 16, 1}, 30);
  const auto maps = random_maps({8, 8, 2}, 16, 16, 0, 31);
  bt::expect_rejected(neat::nodes::FixedRemap(), {image.tensor("image"), maps.map1.tensor("map1")},
                      "expects 3 input tensors", "missing map2");
  bt::expect_rejected(neat::nodes::FixedRemap(),
                      {make_image({16, 16, 2}, 32).tensor("image"), maps.map1.tensor("map1"),
                       maps.map2.tensor("map2")},
                      "one or three channels", "two channels");
  bt::expect_rejected(neat::nodes::FixedRemap(),
                      {image.tensor("image"),
                       bt::tensor(std::vector<float>(8 * 8 * 2), {8, 8, 2}, "map1"),
                       maps.map2.tensor("map2")},
                      "map1 must be INT16", "float map");
  bt::expect_rejected(neat::nodes::FixedRemap(),
                      {image.tensor("image"), maps.map1.tensor("map1"),
                       bt::tensor(std::vector<std::uint16_t>(8 * 9), {8, 9, 1}, "map2")},
                      "fixed_remap admission", "map2 of another extent");
  const auto wide = random_maps({1, 16384, 2}, 16, 16, 0, 33);
  bt::expect_rejected(neat::nodes::FixedRemap(), tensors(image, wide), "fixed_remap admission",
                      "16384-pixel output rows");
  bt::expect_invalid_options([] { neat::nodes::FixedRemap({.border = static_cast<B>(5)}); },
                             "FixedRemap: border", "unknown border");
}
} // namespace

int main(int argc, char** argv) {
  (void)argv;
  return bt::main_test(argc, [] {
    bt::Suite suite("fixed_remap",
                    {"gray_random_maps", "rgb_random_maps", "affine_full_hd_and_720p", "batches",
                     "frame_sequence", "admission_failures"});
    suite.run("gray_random_maps", gray_random_maps);
    suite.run("rgb_random_maps", rgb_random_maps);
    suite.run("affine_full_hd_and_720p", affine_full_hd_and_720p);
    suite.run("batches", batches);
    suite.run("frame_sequence", frame_sequence);
    suite.run("admission_failures", admission_failures);
    suite.finish();
  });
}
