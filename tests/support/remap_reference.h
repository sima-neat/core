// Independent Remap oracle for the SimaRemap suites, written per sample from the
// normative steps of the Kernels operation contract:
//   1. grid position: g = clamp(a * (G / Wo) - 0.5, 0, G - 1), i = floor(g), t = g - i;
//   2. source coordinate: vertical then horizontal lerp(a, b, t) = t == 0 ? a : a + (b - a) * t,
//      with UV grid values first mapped to chroma pixels as (g - 0.5) * 0.5;
//   3. fixed point X = floor(c * 128 + 0.5); NaN, infinity or |c| > 2^20 is invalid (fill);
//   4. taps outside the plane read fill (Constant) or clamp (Replicate);
//   5. the exact integer bilinear blend, or the nearest tap.
// Every FP32 operation is separately rounded. Build users with -ffp-contract=off.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace remap_test::reference {

struct Plane {
  const std::uint8_t* data = nullptr; ///< Dense rows of `w * channels` bytes.
  int w = 0, h = 0, channels = 1;
};

struct Grid {
  const float* data = nullptr; ///< Dense [gy, gx, 2] absolute luma (x, y) coordinates.
  int gx = 0, gy = 0;
};

struct Options {
  bool nearest = false;
  bool replicate = false;
  std::uint8_t fill[3] = {0, 128, 128};
};

namespace detail {

inline float lerp(float a, float b, float t) {
  if (t == 0.0f)
    return a;
  const float difference = b - a;
  const float scaled = difference * t;
  return a + scaled;
}

struct Position {
  int i = 0;
  float t = 0.0f;
};

// Step 1 for one axis: destination axis position `a`, grid extent `g`, output extent `o`.
inline Position position(float a, int g, int o) {
  const float ratio = static_cast<float>(g) / static_cast<float>(o);
  const float product = a * ratio;
  float value = product - 0.5f;
  value = std::min(std::max(value, 0.0f), static_cast<float>(g - 1));
  const int i = static_cast<int>(std::floor(value));
  return {i, value - static_cast<float>(i)};
}

inline std::int64_t floor_div(std::int64_t n, std::int64_t d) {
  const auto q = n / d;
  return (n % d != 0 && (n < 0) != (d < 0)) ? q - 1 : q;
}

} // namespace detail

// Warps one plane of one image into `out_w x out_h` samples. `luma_w x luma_h` is the
// destination luma size (Wo x Ho), which places the grid points for both planes. `chroma`
// selects the UV mapping of grid values, the chroma destination positions and fill[1..2].
inline std::vector<std::uint8_t> warp_plane(const Plane& src, const Grid& grid, int out_w,
                                            int out_h, int luma_w, int luma_h, bool chroma,
                                            const Options& opt) {
  using detail::lerp;
  const int fill_base = chroma ? 1 : 0;
  std::vector<std::uint8_t> out(static_cast<std::size_t>(out_w) * out_h * src.channels);
  const auto value = [&](int j, int i, int component) {
    const float g = grid.data[(static_cast<std::size_t>(j) * grid.gx + i) * 2 + component];
    if (!chroma)
      return g;
    const float shifted = g - 0.5f;
    return shifted * 0.5f;
  };
  const auto tap = [&](int x, int y, int channel) -> int {
    if (x < 0 || y < 0 || x >= src.w || y >= src.h) {
      if (!opt.replicate)
        return opt.fill[fill_base + channel];
      x = std::min(std::max(x, 0), src.w - 1);
      y = std::min(std::max(y, 0), src.h - 1);
    }
    return src.data[(static_cast<std::size_t>(y) * src.w + x) * src.channels + channel];
  };
  for (int v = 0; v < out_h; ++v) {
    const float ay = chroma ? static_cast<float>(2 * v) + 1.0f : static_cast<float>(v) + 0.5f;
    const auto py = detail::position(ay, grid.gy, luma_h);
    for (int u = 0; u < out_w; ++u) {
      const float ax = chroma ? static_cast<float>(2 * u) + 1.0f : static_cast<float>(u) + 0.5f;
      const auto px = detail::position(ax, grid.gx, luma_w);
      float c[2];
      for (int component = 0; component < 2; ++component) {
        const auto row = [&](int k) {
          return py.i == grid.gy - 1
                     ? value(py.i, k, component)
                     : lerp(value(py.i, k, component), value(py.i + 1, k, component), py.t);
        };
        c[component] = px.i == grid.gx - 1 ? row(px.i) : lerp(row(px.i), row(px.i + 1), px.t);
      }
      auto* sample = &out[(static_cast<std::size_t>(v) * out_w + u) * src.channels];
      const auto invalid = [](float x) { return !std::isfinite(x) || std::fabs(x) > 1048576.0f; };
      if (invalid(c[0]) || invalid(c[1])) {
        for (int channel = 0; channel < src.channels; ++channel)
          sample[channel] = opt.fill[fill_base + channel];
        continue;
      }
      const auto X = static_cast<std::int32_t>(std::floor(c[0] * 128.0f + 0.5f));
      const auto Y = static_cast<std::int32_t>(std::floor(c[1] * 128.0f + 0.5f));
      for (int channel = 0; channel < src.channels; ++channel) {
        if (opt.nearest) {
          sample[channel] = static_cast<std::uint8_t>(tap((X + 64) >> 7, (Y + 64) >> 7, channel));
          continue;
        }
        const int xi = X >> 7, yi = Y >> 7, fx = X & 127, fy = Y & 127;
        const std::int64_t top = tap(xi, yi, channel) * (128 - fx) + tap(xi + 1, yi, channel) * fx;
        const std::int64_t bot =
            tap(xi, yi + 1, channel) * (128 - fx) + tap(xi + 1, yi + 1, channel) * fx;
        const auto d = detail::floor_div((bot - top) * fy * 512 + 32768, 65536);
        const auto blended = detail::floor_div(top + d + 64, 128);
        sample[channel] = static_cast<std::uint8_t>(
            std::min<std::int64_t>(std::max<std::int64_t>(blended, 0), 255));
      }
    }
  }
  return out;
}

} // namespace remap_test::reference
