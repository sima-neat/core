#pragma once

#include <cmath>
#include <cstdint>
#include <utility>

namespace simaai::neat::internal {
// A Model-level top-left letterbox resizes like Segment Anything: the limiting
// axis fills the canvas and the other axis is int(extent * canvas / limiting + 0.5)
// in double. The volatile product keeps the multiply and the add separately
// rounded (no fused multiply-add), as the SAM BoxDecode kernel's crop does.
inline std::int64_t nearest_letterbox_extent(std::int64_t extent, std::int64_t canvas,
                                             std::int64_t limiting) noexcept {
  const double scale = double(canvas) / double(limiting);
  const volatile double product = double(extent) * scale;
  return std::int64_t(product + 0.5);
}

inline std::pair<std::int64_t, std::int64_t> letterbox_scaled_size(std::int64_t source_w,
                                                                   std::int64_t source_h,
                                                                   std::int64_t w, std::int64_t h,
                                                                   bool nearest_extent) noexcept {
  const auto fit = [nearest_extent](std::int64_t extent, std::int64_t canvas,
                                    std::int64_t limiting) {
    // Legacy centered placement rounds the non-limiting axis upward in FP32.
    return nearest_extent ? nearest_letterbox_extent(extent, canvas, limiting)
                          : std::int64_t(std::ceil(float(extent * canvas) / float(limiting)));
  };
  if (w * source_h < h * source_w)
    return {w, fit(source_h, w, source_w)};
  return {fit(source_w, h, source_h), h};
}
} // namespace simaai::neat::internal
