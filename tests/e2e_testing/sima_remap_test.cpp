// SimaRemap hardware suite: the public Graph/Node/Run API on the configured
// target, compared byte for byte with the independent oracle. Covers NV12 and
// Gray, coarse, quarter-resolution and dense grids, a 1080p stabilization mesh,
// resizing, both interpolations and borders, invalid and out-of-source
// coordinates, batches, a grid that changes on every frame of one Run,
// borrowed outputs across producer-pool rotation, and admission failures.
#include "../support/bevfusion_kernel_test_utils.h"
#include "../support/remap_reference.h"

#include <cmath>
#include <limits>
#include <random>

namespace bt = bevfusion_test;
namespace neat = bt::neat;
namespace rr = remap_test::reference;

namespace {
using Shape = std::vector<std::int64_t>;

struct Frame {
  bool nv12 = true;
  int batch = 0; ///< 0: unbatched rank-3 tensors; otherwise the leading N.
  int w = 0, h = 0, gx = 0, gy = 0;
  std::vector<std::uint8_t> y, uv; ///< Dense planes of every image.
  std::vector<float> grid;         ///< Dense [gy, gx, 2] per image.
};

int images(const Frame& f) {
  return f.batch ? f.batch : 1;
}
Shape shape(const Frame& f, std::int64_t h, std::int64_t w, std::int64_t c) {
  Shape result;
  if (f.batch)
    result.push_back(f.batch);
  result.insert(result.end(), {h, w, c});
  return result;
}

// A rotation by `degrees` and zoom by `scale` about the image centres, shifted by
// (dx, dy) source pixels: grid point (i, j) holds the source of its destination position.
void fill_grid(Frame& f, int image, int wo, int ho, double degrees, double scale, double dx,
               double dy) {
  const double radians = degrees * 3.14159265358979323846 / 180.0;
  const double c = std::cos(radians) / scale, s = std::sin(radians) / scale;
  auto* g = f.grid.data() + static_cast<std::size_t>(image) * f.gx * f.gy * 2;
  for (int j = 0; j < f.gy; ++j)
    for (int i = 0; i < f.gx; ++i) {
      const double px = (i + 0.5) * wo / f.gx - 0.5 - (wo - 1) / 2.0;
      const double py = (j + 0.5) * ho / f.gy - 0.5 - (ho - 1) / 2.0;
      g[(j * f.gx + i) * 2] = static_cast<float>(c * px - s * py + (f.w - 1) / 2.0 + dx);
      g[(j * f.gx + i) * 2 + 1] = static_cast<float>(s * px + c * py + (f.h - 1) / 2.0 + dy);
    }
}

// Deterministic planes: raw mt19937 output only (distributions are not portable).
Frame make_frame(bool nv12, int batch, int w, int h, int gx, int gy, std::uint32_t seed) {
  Frame f{nv12, batch, w, h, gx, gy, {}, {}, {}};
  const auto n = static_cast<std::size_t>(images(f));
  std::mt19937 rng(seed);
  f.y.resize(n * w * h);
  for (auto& v : f.y)
    v = static_cast<std::uint8_t>(rng());
  if (nv12) {
    f.uv.resize(n * w * h / 2);
    for (auto& v : f.uv)
      v = static_cast<std::uint8_t>(rng());
  }
  f.grid.resize(n * gx * gy * 2);
  return f;
}

neat::TensorList tensors(const Frame& f) {
  const auto* first = f.nv12 ? "y" : "image";
  neat::TensorList result{bt::tensor(f.y, shape(f, f.h, f.w, 1), first)};
  if (f.nv12)
    result.push_back(bt::tensor(f.uv, shape(f, f.h / 2, f.w / 2, 2), "uv"));
  result.push_back(bt::tensor(f.grid, shape(f, f.gy, f.gx, 2), "grid"));
  return result;
}

neat::SimaRemapOptions options(neat::SimaRemapOptions o = {}) {
  o.target = bt::suite_target();
  return o;
}

void check(const neat::TensorList& output, const Frame& f, const neat::SimaRemapOptions& o,
           const std::string& what) {
  const int wo = o.output_width ? o.output_width : f.w;
  const int ho = o.output_height ? o.output_height : f.h;
  bt::require(output.size() == (f.nv12 ? 2U : 1U), what + ": output arity");
  rr::Options ro;
  ro.nearest = o.interpolation == neat::SimaRemapInterpolation::Nearest;
  ro.replicate = o.border == neat::SimaRemapBorder::Replicate;
  std::copy(o.fill.begin(), o.fill.end(), ro.fill);
  std::vector<std::uint8_t> y, uv;
  for (int n = 0; n < images(f); ++n) {
    const rr::Grid grid{f.grid.data() + static_cast<std::size_t>(n) * f.gx * f.gy * 2, f.gx, f.gy};
    const rr::Plane luma{f.y.data() + static_cast<std::size_t>(n) * f.w * f.h, f.w, f.h, 1};
    const auto warped = rr::warp_plane(luma, grid, wo, ho, wo, ho, false, ro);
    y.insert(y.end(), warped.begin(), warped.end());
    if (f.nv12) {
      const rr::Plane chroma{f.uv.data() + static_cast<std::size_t>(n) * f.w * f.h / 2, f.w / 2,
                             f.h / 2, 2};
      const auto warped_uv = rr::warp_plane(chroma, grid, wo / 2, ho / 2, wo, ho, true, ro);
      uv.insert(uv.end(), warped_uv.begin(), warped_uv.end());
    }
  }
  bt::expect_bytes(
      bt::values<std::uint8_t>(output[0], neat::TensorDType::UInt8, shape(f, ho, wo, 1), what), y,
      what + (f.nv12 ? " Y" : " Gray"));
  if (f.nv12)
    bt::expect_bytes(bt::values<std::uint8_t>(output[1], neat::TensorDType::UInt8,
                                              shape(f, ho / 2, wo / 2, 2), what),
                     uv, what + " UV");
}

void run(const Frame& f, const neat::SimaRemapOptions& o, const std::string& what) {
  const auto outputs = bt::execute(neat::nodes::SimaRemap(o), {tensors(f)});
  bt::require(outputs.size() == 1, what + ": one output per push");
  check(outputs.front(), f, o, what);
}

void nv12_quarter_grid() {
  auto f = make_frame(true, 0, 320, 240, 80, 60, 1);
  fill_grid(f, 0, 320, 240, 3.0, 1.05, 2.25, -1.5);
  run(f, options({.fill = {16, 128, 128}}), "NV12 320x240, 80x60 grid");
}
void nv12_1080p_mesh() {
  auto f = make_frame(true, 0, 1920, 1080, 480, 270, 2);
  fill_grid(f, 0, 1920, 1080, -1.5, 1.02, -6.0, 4.5);
  run(f, options(), "NV12 1080p, 480x270 grid");
}
void gray_resize_nearest_replicate() {
  auto f = make_frame(false, 0, 97, 61, 16, 9, 3);
  fill_grid(f, 0, 64, 48, 20.0, 0.6, 0.0, 0.0);
  run(f,
      options({.output_width = 64,
               .output_height = 48,
               .interpolation = neat::SimaRemapInterpolation::Nearest,
               .border = neat::SimaRemapBorder::Replicate}),
      "Gray 97x61 -> 64x48, nearest, replicate");
  fill_grid(f, 0, 64, 48, -35.0, 0.5, 3.0, 0.0);
  run(f,
      options(
          {.output_width = 64, .output_height = 48, .border = neat::SimaRemapBorder::Replicate}),
      "Gray 97x61 -> 64x48, bilinear, replicate");
  run(f, options({.output_width = 64, .output_height = 48, .fill = {250, 0, 0}}),
      "Gray 97x61 -> 64x48, bilinear, constant");
}
// A dense map with invalid coordinates, a zero weight beside them, the 2^20 limit of each
// plane and coordinates far outside the source. Replicate tells an invalid coordinate (fill)
// from one outside the source (edge pixels); 2^21 - 1 is invalid in Y but valid in UV.
void dense_and_special_values() {
  auto f = make_frame(true, 0, 64, 48, 64, 48, 4);
  fill_grid(f, 0, 64, 48, 7.0, 0.8, 0.0, 0.0);
  const float specials[] = {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(),
                            1048576.0f,
                            -1048576.0f,
                            1048577.0f,
                            2097151.0f,
                            -2097152.0f,
                            -40.25f,
                            200.5f};
  std::mt19937 rng(40);
  for (int k = 0; k < 96; ++k) {
    const auto point = rng() % (f.grid.size() / 2);
    const auto component = rng() % 2;
    f.grid[point * 2 + component] = specials[k % (sizeof(specials) / sizeof(specials[0]))];
  }
  run(f, options({.fill = {1, 2, 3}}), "NV12 dense grid with special values, constant");
  run(f, options({.border = neat::SimaRemapBorder::Replicate, .fill = {1, 2, 3}}),
      "NV12 dense grid with special values, replicate");
}
void batch() {
  auto f = make_frame(true, 2, 128, 96, 32, 24, 5);
  fill_grid(f, 0, 128, 96, 4.0, 1.1, 1.0, 1.0);
  fill_grid(f, 1, 128, 96, -9.0, 0.9, -3.0, 2.0);
  run(f, options(), "NV12 batch 2 with one grid per image");
}
// The graph is built once; the grid (and the image) change on every submission.
void dynamic_grid() {
  const auto o = options();
  std::vector<Frame> frames;
  std::vector<neat::TensorList> inputs;
  for (int k = 0; k < 4; ++k) {
    frames.push_back(make_frame(true, 0, 256, 144, 64, 36, 10 + k));
    fill_grid(frames.back(), 0, 256, 144, 2.0 * k - 3.0, 1.0 + 0.03 * k, 1.5 * k, -k);
    inputs.push_back(tensors(frames.back()));
  }
  const auto outputs = bt::execute(neat::nodes::SimaRemap(o), inputs);
  bt::require(outputs.size() == frames.size(), "dynamic grid: one output per push");
  for (std::size_t k = 0; k < frames.size(); ++k)
    check(outputs[k], frames[k], o, "dynamic grid frame " + std::to_string(k));
}
void retained_outputs() {
  const auto o = options();
  std::vector<Frame> frames;
  std::vector<neat::TensorList> inputs;
  for (int k = 0; k < 6; ++k) {
    frames.push_back(make_frame(true, 0, 160, 96, 40, 24, 20 + k));
    fill_grid(frames.back(), 0, 160, 96, k - 2.5, 1.0, 0.5 * k, 0.0);
    inputs.push_back(tensors(frames.back()));
  }
  bt::execute_retained(neat::nodes::SimaRemap(o), inputs,
                       [&](const neat::TensorList& output, std::size_t frame) {
                         check(output, frames[frame], o, "retained " + std::to_string(frame));
                       });
}
void admission_failures() {
  auto f = make_frame(true, 0, 64, 48, 16, 12, 30);
  fill_grid(f, 0, 64, 48, 0.0, 1.0, 0.0, 0.0);
  bt::expect_rejected(neat::nodes::SimaRemap(options({.output_width = 63})), tensors(f),
                      "must be even", "odd NV12 output width");
  bt::expect_rejected(neat::nodes::SimaRemap(options({.output_width = 8, .output_height = 8})),
                      tensors(f), "grid extents", "grid denser than the output");
  auto planar = tensors(f);
  planar[1] = bt::tensor(f.uv, {48, 32, 1}, "uv");
  bt::expect_rejected(neat::nodes::SimaRemap(options()), planar, "uv must have 2", "planar chroma");
  bt::expect_invalid_options([] { neat::nodes::SimaRemap({.output_height = -2}); },
                             "SimaRemap: output_width", "negative output size");
}
} // namespace

int main(int argc, char** argv) {
  (void)argv;
  return bt::main_test(argc, [] {
    bt::Suite suite("SimaRemap",
                    {"nv12_quarter_grid", "nv12_1080p_mesh", "gray_resize_nearest_replicate",
                     "dense_and_special_values", "batch", "dynamic_grid", "retained_outputs",
                     "admission_failures"});
    suite.run("nv12_quarter_grid", nv12_quarter_grid);
    suite.run("nv12_1080p_mesh", nv12_1080p_mesh);
    suite.run("gray_resize_nearest_replicate", gray_resize_nearest_replicate);
    suite.run("dense_and_special_values", dense_and_special_values);
    suite.run("batch", batch);
    suite.run("dynamic_grid", dynamic_grid);
    suite.run("retained_outputs", retained_outputs);
    suite.run("admission_failures", admission_failures);
    suite.finish();
  });
}
