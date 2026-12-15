// Synthetic public Graph qualification. No camera, model, provider headers or
// production numerical helpers. The scalar oracle runs only after EV completion.
//
// The calibration is an exact identity witness: no lens distortion, no
// rectification rotation, and binary-exact intrinsics equal to the output
// model, so every output pixel maps to exactly one pixel of the right eye and
// the expected color needs no resampling model. Layouts, filters and
// resampling are qualified by the kernel's own tests; this test covers the
// public node: raw frames in, four tensors out, per-frame parameters, and the
// temporal state fed back from one frame to the next.
#include <neat.h>
#include "support/legacy_input_memory_policy.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace n = simaai::neat;
namespace {
void require(bool value, const std::string& message) {
  if (!value)
    throw std::runtime_error(message);
}
struct Geometry {
  int isp_width, isp_height, width, disp_height, out_height;
  int pad_top() const {
    return (out_height - disp_height) / 2;
  }
};
struct Frame {
  std::vector<std::uint8_t> isp;
  std::vector<std::uint16_t> disparity;
  n::MetoakAlignedRgbdParams params;
};
constexpr float kFocal = 64.0F;
Frame fixture(const Geometry& g, unsigned seed, float bf_mm) {
  Frame f{std::vector<std::uint8_t>(std::size_t(g.isp_width) * g.isp_height * 2),
          std::vector<std::uint16_t>(std::size_t(g.width) * g.disp_height),
          {}};
  for (std::size_t i = 0; i < f.isp.size(); ++i)
    f.isp[i] = std::uint8_t(i * 73 + seed * 11 + (i >> 7));
  constexpr std::array<std::uint16_t, 8> values{0, 1, 7, 32, 96, 320, 64000, 65535};
  for (std::size_t i = 0; i < f.disparity.size(); ++i)
    f.disparity[i] = values[(i + seed) % values.size()];
  auto& p = f.params;
  p.bf_mm = bf_mm;
  p.base_mm = bf_mm / kFocal;
  p.depth_cx = float(g.width / 2);
  p.depth_cy = float(g.disp_height / 2);
  // The right eye, sampled with the output model itself.
  p.isp_eye_x = g.isp_width / 2;
  p.isp_eye_width = g.isp_width / 2;
  p.color_k[0] = p.color_k[1] = kFocal;
  p.color_k[2] = p.depth_cx;
  p.color_k[3] = p.depth_cy + float(g.pad_top());
  p.temporal_enable = 1;
  return f;
}
template <class T>
n::Tensor input(const std::vector<T>& values, const std::vector<std::int64_t>& shape,
                const std::string& name, bool offset) {
  // Include a nonzero source offset; padding is not part of the logical tensor.
  auto data = values;
  if (offset)
    data.insert(data.begin(), T{});
  auto tensor = n::Tensor::from_vector(data, {std::int64_t(data.size())}, n::TensorMemory::DSP);
  tensor.shape = shape;
  tensor.strides_bytes.clear();
  tensor.byte_offset = offset ? sizeof(T) : 0;
  tensor.route.name = name;
  return tensor;
}
n::TensorList inputs(const Geometry& g, const Frame& f, const std::vector<std::uint8_t>& state,
                     bool offset) {
  std::vector<std::uint8_t> params(sizeof(f.params));
  std::memcpy(params.data(), &f.params, params.size());
  return {input(f.isp, {g.isp_height, g.isp_width, 2}, "isp_src", offset),
          input(f.disparity, {g.disp_height, g.width}, "disp_src", offset),
          // The parameter block needs four-byte alignment: no odd offset.
          input(params, {std::int64_t(params.size())}, "params_src", false),
          input(state, {std::int64_t(state.size())}, "state_src", false)};
}
template <class T>
std::vector<T> values(const n::Tensor& tensor, n::TensorDType dtype,
                      const std::vector<std::int64_t>& shape, const std::string& name) {
  require(tensor.dtype == dtype && tensor.shape == shape, name + ": dtype/shape");
  require(tensor.route.name == name, name + ": published name");
  const auto bytes = tensor.copy_dense_bytes_tight();
  std::size_t size = sizeof(T);
  for (auto extent : shape)
    size *= std::size_t(extent);
  require(bytes.size() == size, name + ": byte extent");
  std::vector<T> result(bytes.size() / sizeof(T));
  std::memcpy(result.data(), bytes.data(), bytes.size());
  return result;
}
std::uint8_t saturate(int value) {
  return std::uint8_t(std::clamp(value, 0, 255));
}
// `frames_seen` counts the frames since the temporal state was reset,
// including this one.
std::vector<std::uint8_t> validate(const Geometry& g, const Frame& f, const n::TensorList& outputs,
                                   int frames_seen) {
  require(outputs.size() == 4, "color, depth, XYZ and the temporal state must all be published");
  const std::int64_t w = g.width, ho = g.out_height;
  const std::int64_t state_bytes = std::int64_t{3} * g.disp_height * g.width;
  const auto rgb = values<std::uint8_t>(outputs[0], n::TensorDType::UInt8, {ho, w, 3}, "color_dst");
  const auto depth =
      values<std::uint16_t>(outputs[1], n::TensorDType::UInt16, {ho, w}, "depth_dst");
  const auto xyz = values<float>(outputs[2], n::TensorDType::Float32, {ho, w, 3}, "points_dst");
  auto state = values<std::uint8_t>(outputs[3], n::TensorDType::UInt8, {state_bytes}, "state_dst");

  const float scale = f.params.bf_mm * 32.0F;
  const float reciprocal_focal = 1.0F / kFocal;
  const float cx = f.params.depth_cx, cy = f.params.depth_cy + float(g.pad_top());
  const auto eye = std::size_t(f.params.isp_eye_x) * 2;
  const auto stride = std::size_t(g.isp_width) * 2;
  for (int row = 0; row < g.out_height; ++row) {
    for (int col = 0; col < g.width; ++col) {
      const auto i = std::size_t(row) * g.width + col;
      // Color: the eye's pixel itself. VYUY macropixels: V Y0 U Y1.
      const auto* macro = f.isp.data() + std::size_t(row) * stride + eye + std::size_t(col / 2) * 4;
      const int y = std::max(0, int(macro[col % 2 ? 3 : 1]) - 16);
      const int u = int(macro[2]) - 128, v = int(macro[0]) - 128;
      const int luma = y * 1220542 + (1 << 19);
      const std::array channels{saturate((luma + 1673527 * v) >> 20),
                                saturate((luma - 852492 * v - 409993 * u) >> 20),
                                saturate((luma + 2116026 * u) >> 20)};
      for (std::size_t c = 0; c < 3; ++c)
        require(rgb[3 * i + c] == channels[c], "color differs from scalar oracle");
      // Depth: the disparity rows centred in the output height.
      const int source_row = row - g.pad_top();
      const std::uint16_t disparity = source_row >= 0 && source_row < g.disp_height
                                          ? f.disparity[std::size_t(source_row) * g.width + col]
                                          : std::uint16_t{0};
      if (!disparity) {
        require(depth[i] == 0 && std::isnan(xyz[3 * i]) && std::isnan(xyz[3 * i + 1]) &&
                    std::isnan(xyz[3 * i + 2]),
                "missing disparity output");
        continue;
      }
      const auto expected_depth =
          std::uint16_t(std::min(65535.0F, scale / float(disparity)) + 0.5F);
      require(depth[i] == expected_depth, "depth differs from scalar oracle");
      // XYZ is the published depth, deprojected.
      const float z = float(expected_depth) * 0.001F;
      const std::array expected{(float(col) - cx) * reciprocal_focal * z,
                                (float(row) - cy) * reciprocal_focal * z, z};
      for (std::size_t c = 0; c < 3; ++c)
        require(std::isfinite(xyz[3 * i + c]) &&
                    std::abs(xyz[3 * i + c] - expected[c]) <= 1e-5F + 1e-5F * std::abs(expected[c]),
                "XYZ differs from scalar oracle");
    }
  }
  // Temporal state of a static scene: each valid pixel's last value is its
  // disparity and its history has one more bit per frame; empty pixels stay empty.
  const auto pixels = std::size_t(g.width) * g.disp_height;
  const auto history = std::uint8_t((1U << std::min(frames_seen, 8)) - 1U);
  for (std::size_t i = 0; i < pixels; ++i) {
    std::uint16_t last;
    std::memcpy(&last, state.data() + 2 * i, sizeof(last));
    require(last == f.disparity[i], "temporal last value differs from scalar oracle");
    require(state[2 * pixels + i] == (f.disparity[i] ? history : 0),
            "temporal history differs from scalar oracle");
  }
  return state;
}
void scenario(const Geometry& g, bool offset, int count) {
  n::InputOptions source;
  source.payload_type = n::PayloadType::Tensor;
  source.memory_policy = sima_test::legacy_input_policy::Cma;
  source.buffer_name = "isp_src";
  source.width = source.max_width = g.isp_width;
  source.height = source.max_height = g.isp_height;
  source.pool_min_buffers = source.pool_max_buffers = 4;
  source.caps_override = "application/vnd.simaai.tensor, representation=(string)tensor-set, "
                         "storage=(string)tensorbuffer";
  n::MetoakAlignedRgbdOptions aligned;
  aligned.isp_width = g.isp_width;
  aligned.isp_height = g.isp_height;
  aligned.width = g.width;
  aligned.disp_height = g.disp_height;
  aligned.out_height = g.out_height;
  aligned.num_buffers = 4;
  n::Graph graph;
  graph.add(n::nodes::Input(source));
  graph.add(n::nodes::MetoakAlignedRgbd(aligned));
  graph.add(n::nodes::Output());
  n::RunOptions options;
  options.output_memory = n::OutputMemory::Owned;
  options.queue_depth = 1;

  // A static scene; calibration changes on every third frame to show that
  // the parameter tensor is read per frame.
  std::vector<Frame> frames;
  for (int index = 0; index < count; ++index) {
    frames.push_back(fixture(g, 3, index % 3 == 2 ? 12800.0F : 6400.0F));
    frames.back().params.temporal_reset = index == 0;
  }
  std::vector<std::uint8_t> state(std::size_t(3) * g.disp_height * g.width, 0);
  auto run = graph.build(inputs(g, frames.front(), state, offset), options);
  const auto start = std::chrono::steady_clock::now();
  try {
    for (int index = 0; index < count; ++index) {
      const auto outputs = run.run(inputs(g, frames[std::size_t(index)], state, offset), 30000);
      // The next frame's state input is this frame's state output.
      state = validate(g, frames[std::size_t(index)], outputs, index + 1);
    }
  } catch (...) {
    run.close();
    throw;
  }
  run.close();
  const auto elapsed =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::cout << "METOAK_ALIGNED_CASE isp=" << g.isp_width << "x" << g.isp_height
            << " disparity=" << g.width << "x" << g.disp_height << " output=" << g.width << "x"
            << g.out_height << " offset=" << offset << " frames=" << count
            << " elapsed_ms_including_close=" << elapsed << " PASS\n";
}
} // namespace
int main() {
  std::cout << std::unitbuf;
  try {
    scenario({16, 8, 8, 8, 8}, false, 12);
    scenario({36, 14, 18, 10, 14}, true, 12); // SIMD row tail and rows added above and below.
    scenario({1280, 480, 640, 360, 480}, false, 24);
    scenario({1280, 480, 640, 360, 480}, true, 24);
    scenario({16, 8, 8, 8, 8}, true, 12); // Stop and reopen at small geometry.
    std::cout << "METOAK_ALIGNED_SUITE completed=5 frames=84 failed=0\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "METOAK_ALIGNED_FAILURE " << error.what() << '\n';
    return 1;
  }
}
