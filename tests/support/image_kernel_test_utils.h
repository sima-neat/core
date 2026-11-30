#pragma once

// Fixtures shared by the EV74 image-kernel suites (RankFilter, ColumnStrips, ColumnUnstrips,
// FixedRemap and Lut): deterministic pixel tensors and their image geometry.
#include "bevfusion_kernel_test_utils.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <string_view>
#include <utility>
#include <vector>

namespace image_kernel_test {

/// A dense tensor of `T` values and its shape, `[H,W,C]` or `[N...,H,W,C]` for an image.
template <class T> struct Pixels {
  std::vector<std::int64_t> shape;
  std::vector<T> values;

  /// The public tensor for graph ingress, named `route`.
  simaai::neat::Tensor tensor(std::string_view route) const {
    return bevfusion_test::tensor(values, shape, route);
  }
};
using Image = Pixels<std::uint8_t>;

inline std::size_t element_count(const std::vector<std::int64_t>& shape) {
  std::size_t count = 1;
  for (const auto extent : shape)
    count *= static_cast<std::size_t>(extent);
  return count;
}

/// Product of the axes before the trailing [H,W,C]: the number of independent images.
inline std::size_t image_count(const std::vector<std::int64_t>& shape) {
  std::size_t images = 1;
  for (std::size_t i = 0; i + 3 < shape.size(); ++i)
    images *= static_cast<std::size_t>(shape[i]);
  return images;
}

/// Deterministic values from raw mt19937 output (distributions are not portable), truncated
/// to `T`. `levels` folds them into few distinct UINT8 values, forcing ties.
template <class T = std::uint8_t>
Pixels<T> make_pixels(std::vector<std::int64_t> shape, std::uint32_t seed,
                      std::uint32_t levels = 0) {
  Pixels<T> pixels{std::move(shape), {}};
  pixels.values.resize(element_count(pixels.shape));
  std::mt19937 rng(seed);
  for (auto& value : pixels.values) {
    std::uint32_t r = rng();
    if (levels)
      r = (r % levels) * (255U / (levels - 1));
    value = static_cast<T>(r);
  }
  return pixels;
}

inline Image make_image(std::vector<std::int64_t> shape, std::uint32_t seed,
                        std::uint32_t levels = 0) {
  return make_pixels<std::uint8_t>(std::move(shape), seed, levels);
}

} // namespace image_kernel_test
