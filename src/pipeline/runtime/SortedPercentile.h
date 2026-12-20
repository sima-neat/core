#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace simaai::neat::pipeline_internal {

template <class T> double sorted_percentile(const std::vector<T>& samples, double p) {
  if (samples.empty()) {
    return 0.0;
  }
  const double index = p * static_cast<double>(samples.size() - 1U);
  const auto lo = static_cast<std::size_t>(index);
  const auto hi = std::min(lo + 1U, samples.size() - 1U);
  const auto lower = static_cast<double>(samples[lo]);
  const auto upper = static_cast<double>(samples[hi]);
  return lower + (upper - lower) * (index - static_cast<double>(lo));
}

} // namespace simaai::neat::pipeline_internal
