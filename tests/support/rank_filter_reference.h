#pragma once

// Independent scalar oracle for the RankFilter Node: the minimum, maximum or median of the
// window x window neighbourhood of each pixel, with out-of-image coordinates clamped to the
// nearest edge pixel (OpenCV BORDER_REPLICATE). Written from the operation's contract, not from
// the kernels implementation, so the device suite compares against an independent answer.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace rank_filter_test::reference {

enum class Mode { Min, Max, Median };

// `images` independent row-major images of `height` x `width` bytes, stored back to back.
inline std::vector<std::uint8_t> rank_filter(const std::vector<std::uint8_t>& input,
                                             std::size_t images, std::size_t height,
                                             std::size_t width, Mode mode, int window) {
  if (window < 1 || window % 2 == 0)
    throw std::invalid_argument("rank_filter reference: window must be odd and positive");
  if (input.size() != images * height * width)
    throw std::invalid_argument("rank_filter reference: input size does not match the shape");
  const auto radius = static_cast<std::ptrdiff_t>(window / 2);
  const auto clamp = [](std::ptrdiff_t v, std::size_t extent) {
    return static_cast<std::size_t>(
        std::clamp<std::ptrdiff_t>(v, 0, static_cast<std::ptrdiff_t>(extent) - 1));
  };
  std::vector<std::uint8_t> output(input.size());
  std::vector<std::uint8_t> neighbourhood(static_cast<std::size_t>(window * window));
  for (std::size_t image = 0; image < images; ++image) {
    const auto* in = input.data() + image * height * width;
    auto* out = output.data() + image * height * width;
    for (std::size_t y = 0; y < height; ++y)
      for (std::size_t x = 0; x < width; ++x) {
        std::size_t n = 0;
        for (std::ptrdiff_t i = -radius; i <= radius; ++i)
          for (std::ptrdiff_t j = -radius; j <= radius; ++j)
            neighbourhood[n++] = in[clamp(static_cast<std::ptrdiff_t>(y) + i, height) * width +
                                    clamp(static_cast<std::ptrdiff_t>(x) + j, width)];
        std::uint8_t value = 0;
        switch (mode) {
        case Mode::Min:
          value = *std::min_element(neighbourhood.begin(), neighbourhood.end());
          break;
        case Mode::Max:
          value = *std::max_element(neighbourhood.begin(), neighbourhood.end());
          break;
        case Mode::Median: {
          const auto middle = neighbourhood.begin() + static_cast<std::ptrdiff_t>(n / 2);
          std::nth_element(neighbourhood.begin(), middle, neighbourhood.end());
          value = *middle;
          break;
        }
        }
        out[y * width + x] = value;
      }
  }
  return output;
}

} // namespace rank_filter_test::reference
