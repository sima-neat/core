#pragma once

// Independent scalar oracle for the FixedRemap Node: cv::remap of UINT8 images through OpenCV's
// fixed-point maps (CV_16SC2 integer coordinates, CV_16UC1 fraction indices, INTER_BITS = 5),
// written from the operation's contract in OpenCV's own form (15-bit weight table, rounding
// shift), not from the kernels implementation.
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace fixed_remap_test::reference {

enum class Interpolation { Bilinear, Nearest };
enum class Border { Constant, Replicate };

/// OpenCV's bilinear weights (w00, w01, w10, w11) for fraction index `a`, summing to 2^15.
/// Every index but 0 is exact; index 0 rounds 32768 down to 32767 and gives the missing unit to
/// w11.
inline std::array<int, 4> bilinear_weights(unsigned a) {
  const int fx = static_cast<int>(a & 31U), fy = static_cast<int>((a >> 5) & 31U);
  if (fx == 0 && fy == 0)
    return {32767, 0, 0, 1};
  return {32 * (32 - fx) * (32 - fy), 32 * fx * (32 - fy), 32 * (32 - fx) * fy, 32 * fx * fy};
}

struct Geometry {
  std::size_t images = 1, height = 0, width = 0, channels = 1;
  std::size_t output_height = 0, output_width = 0;
  bool map_per_image = false;
};

/// `images` source images [H][W][C] back to back; map1 [Ho][Wo][2] (X, Y) and map2 [Ho][Wo],
/// one pair for every image or, with `map_per_image`, one per image. Output [images][Ho][Wo][C].
inline std::vector<std::uint8_t> fixed_remap(const std::vector<std::uint8_t>& source,
                                             const std::vector<std::int16_t>& map1,
                                             const std::vector<std::uint16_t>& map2,
                                             const Geometry& g, Interpolation interpolation,
                                             Border border, std::array<std::uint8_t, 3> value) {
  const std::size_t image_bytes = g.height * g.width * g.channels;
  const std::size_t map_pixels = g.output_height * g.output_width;
  const std::size_t maps = g.map_per_image ? g.images : 1;
  if (source.size() != g.images * image_bytes || map1.size() != 2 * maps * map_pixels ||
      map2.size() != maps * map_pixels || (g.channels != 1 && g.channels != 3))
    throw std::invalid_argument("fixed_remap reference: sizes do not match the geometry");
  const auto w = static_cast<int>(g.width), h = static_cast<int>(g.height);
  const auto clamp = [](int v, int extent) { return v < 0 ? 0 : (v >= extent ? extent - 1 : v); };
  std::vector<std::uint8_t> output(g.images * map_pixels * g.channels);
  for (std::size_t image = 0; image < g.images; ++image) {
    const auto* src = source.data() + image * image_bytes;
    const std::size_t map_base = g.map_per_image ? image * map_pixels : 0;
    auto* out = output.data() + image * map_pixels * g.channels;
    // The pixel at (x, y), or nullptr outside the image under Constant.
    const auto at = [&](int x, int y) -> const std::uint8_t* {
      if (border == Border::Replicate)
        return src + (static_cast<std::size_t>(clamp(y, h)) * g.width +
                      static_cast<std::size_t>(clamp(x, w))) *
                         g.channels;
      if (x < 0 || x >= w || y < 0 || y >= h)
        return nullptr;
      return src +
             (static_cast<std::size_t>(y) * g.width + static_cast<std::size_t>(x)) * g.channels;
    };
    for (std::size_t p = 0; p < map_pixels; ++p) {
      const int x = map1[2 * (map_base + p)], y = map1[2 * (map_base + p) + 1];
      const unsigned a = map2[map_base + p] & 1023U;
      auto* dst = out + p * g.channels;
      if (interpolation == Interpolation::Nearest) {
        const int fx = static_cast<int>(a & 31U), fy = static_cast<int>(a >> 5);
        // OpenCV stores the rounded coordinate as int16, so 32767 + 1 wraps.
        const auto nx = static_cast<std::int16_t>(x + (fx >= 16 ? 1 : 0));
        const auto ny = static_cast<std::int16_t>(y + (fy >= 16 ? 1 : 0));
        const auto* pixel = at(nx, ny);
        for (std::size_t c = 0; c < g.channels; ++c)
          dst[c] = pixel ? pixel[c] : value[c];
        continue;
      }
      if (border == Border::Constant && (x >= w || x < -1 || y >= h || y < -1)) {
        for (std::size_t c = 0; c < g.channels; ++c)
          dst[c] = value[c];
        continue;
      }
      const auto weights = bilinear_weights(a);
      const std::array<const std::uint8_t*, 4> taps{at(x, y), at(x + 1, y), at(x, y + 1),
                                                    at(x + 1, y + 1)};
      for (std::size_t c = 0; c < g.channels; ++c) {
        int sum = 1 << 14;
        for (std::size_t t = 0; t < 4; ++t)
          sum += weights[t] * (taps[t] ? taps[t][c] : value[c]);
        dst[c] = static_cast<std::uint8_t>(sum >> 15);
      }
    }
  }
  return output;
}

} // namespace fixed_remap_test::reference
