#pragma once

// Independent scalar oracles for the ColumnStrips and ColumnUnstrips Nodes, written from the
// operations' contracts, not from the kernels implementation. ColumnStrips pads each image with
// OpenCV's BORDER_REFLECT_101, cuts it into n column strips with a halo of r columns on each side
// and converts every pixel to INT8 (Quant's equation) or BF16; ColumnUnstrips writes n strips back
// side by side, dequantized (INT8) or widened (BF16), as FP32 or saturated UINT8.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace column_strips_test::reference {

enum class Rounding { NearestEven, TowardZero, TowardPositive, TowardNegative };

struct Quantization {
  float multiplier = 1.0f;
  int zero_point = 0;
  Rounding rounding = Rounding::NearestEven;
};

// saturate_int8(round(binary32(value * multiplier)) + zero_point).
inline std::int8_t quantize(std::uint8_t value, const Quantization& q) {
  const float product = static_cast<float>(value) * q.multiplier;
  double rounded = 0.0;
  switch (q.rounding) {
  case Rounding::NearestEven:
    rounded = std::nearbyint(static_cast<double>(product));
    break;
  case Rounding::TowardZero:
    rounded = std::trunc(static_cast<double>(product));
    break;
  case Rounding::TowardPositive:
    rounded = std::ceil(static_cast<double>(product));
    break;
  case Rounding::TowardNegative:
    rounded = std::floor(static_cast<double>(product));
    break;
  }
  const double stored = rounded + q.zero_point;
  if (stored < -128.0)
    return -128;
  if (stored > 127.0)
    return 127;
  return static_cast<std::int8_t>(stored);
}

// The BF16 bits of a binary32 value that BF16 represents exactly.
inline std::uint16_t bf16_bits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  if (bits & 0xffffU)
    throw std::invalid_argument("column_strips reference: value is not exact in BF16");
  return static_cast<std::uint16_t>(bits >> 16);
}

inline float bf16_value(std::uint16_t bits) {
  const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
  float value = 0.0f;
  std::memcpy(&value, &wide, sizeof value);
  return value;
}

inline std::size_t reflect101(std::ptrdiff_t i, std::size_t extent) {
  const auto n = static_cast<std::ptrdiff_t>(extent);
  if (i < 0)
    i = -i;
  if (i >= n)
    i = 2 * (n - 1) - i;
  return static_cast<std::size_t>(i);
}

// `images` row-major UINT8 images of height x width, back to back, cut into `strips` strips with
// a halo of `halo`, each element converted by `convert`; output [images][H+2r][W/n+2r][n].
template <class T, class Convert>
std::vector<T> column_strips(const std::vector<std::uint8_t>& input, std::size_t images,
                             std::size_t height, std::size_t width, std::size_t strips,
                             std::size_t halo, Convert&& convert) {
  if (!strips || width % strips || halo >= height || halo >= width)
    throw std::invalid_argument("column_strips reference: invalid geometry");
  if (input.size() != images * height * width)
    throw std::invalid_argument("column_strips reference: input size does not match the shape");
  const std::size_t w = width / strips, rows = height + 2 * halo, columns = w + 2 * halo;
  const auto r = static_cast<std::ptrdiff_t>(halo);
  std::vector<T> output(images * rows * columns * strips);
  for (std::size_t image = 0; image < images; ++image) {
    const auto* in = input.data() + image * height * width;
    auto* out = output.data() + image * rows * columns * strips;
    for (std::size_t y = 0; y < rows; ++y)
      for (std::size_t x = 0; x < columns; ++x)
        for (std::size_t c = 0; c < strips; ++c) {
          const auto sy = reflect101(static_cast<std::ptrdiff_t>(y) - r, height);
          const auto sx = reflect101(static_cast<std::ptrdiff_t>(c * w + x) - r, width);
          out[(y * columns + x) * strips + c] = convert(in[sy * width + sx]);
        }
  }
  return output;
}

inline std::vector<std::int8_t> column_strips_int8(const std::vector<std::uint8_t>& input,
                                                   std::size_t images, std::size_t height,
                                                   std::size_t width, std::size_t strips,
                                                   std::size_t halo, const Quantization& q) {
  return column_strips<std::int8_t>(input, images, height, width, strips, halo,
                                    [&](std::uint8_t v) { return quantize(v, q); });
}

inline std::vector<std::uint16_t> column_strips_bf16(const std::vector<std::uint8_t>& input,
                                                     std::size_t images, std::size_t height,
                                                     std::size_t width, std::size_t strips,
                                                     std::size_t halo) {
  return column_strips<std::uint16_t>(
      input, images, height, width, strips, halo,
      [](std::uint8_t v) { return bf16_bits(static_cast<float>(v)); });
}

// (float(code) - float(zero_point)) * scale, each step rounded to binary32.
inline float dequantize(std::int8_t code, float scale, int zero_point) {
  const float centred = static_cast<float>(code) - static_cast<float>(zero_point);
  return centred * scale;
}

// OpenCV's saturate_cast<uchar>(float): nearest integer, ties to even, clamped; NaN to 0.
inline std::uint8_t saturate_u8(float value) {
  if (std::isnan(value))
    return 0;
  const double rounded = std::nearbyint(static_cast<double>(value));
  if (rounded <= 0.0)
    return 0;
  if (rounded >= 255.0)
    return 255;
  return static_cast<std::uint8_t>(rounded);
}

// `images` strip tensors [H][w][n] -> images [H][n*w] of `value(element)` converted by `store`.
template <class Out, class In, class Value>
std::vector<Out> column_unstrips(const std::vector<In>& input, std::size_t images,
                                 std::size_t height, std::size_t w, std::size_t strips,
                                 Value&& value) {
  if (input.size() != images * height * w * strips)
    throw std::invalid_argument("column_unstrips reference: input size does not match the shape");
  std::vector<Out> output(input.size());
  for (std::size_t image = 0; image < images; ++image) {
    const auto* in = input.data() + image * height * w * strips;
    auto* out = output.data() + image * height * w * strips;
    for (std::size_t y = 0; y < height; ++y)
      for (std::size_t x = 0; x < w; ++x)
        for (std::size_t c = 0; c < strips; ++c) {
          const float v = value(in[(y * w + x) * strips + c]);
          if constexpr (std::is_same_v<Out, float>)
            out[y * w * strips + c * w + x] = v;
          else
            out[y * w * strips + c * w + x] = saturate_u8(v);
        }
  }
  return output;
}

template <class Out>
std::vector<Out> column_unstrips_int8(const std::vector<std::int8_t>& input, std::size_t images,
                                      std::size_t height, std::size_t w, std::size_t strips,
                                      float scale, int zero_point) {
  return column_unstrips<Out>(input, images, height, w, strips, [&](std::int8_t code) {
    return dequantize(code, scale, zero_point);
  });
}

template <class Out>
std::vector<Out> column_unstrips_bf16(const std::vector<std::uint16_t>& input, std::size_t images,
                                      std::size_t height, std::size_t w, std::size_t strips) {
  return column_unstrips<Out>(input, images, height, w, strips, bf16_value);
}

} // namespace column_strips_test::reference
