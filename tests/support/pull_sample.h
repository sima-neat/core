#pragma once

// The next Sample with its metadata, through the pull that both backends carry
// (Run::pull(..., Sample&, PullError*)). Tensors alone come from Run::pull(milliseconds).

#include "pipeline/Run.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace sima_test {

inline std::optional<simaai::neat::Sample> pulled_or_throw(simaai::neat::PullStatus status,
                                                           simaai::neat::Sample&& sample,
                                                           const simaai::neat::PullError& error) {
  if (status == simaai::neat::PullStatus::Ok) {
    return std::move(sample);
  }
  if (status == simaai::neat::PullStatus::Error) {
    throw std::runtime_error("[" + error.code + "] " + error.message);
  }
  return std::nullopt; // Timeout or Closed
}

inline std::optional<simaai::neat::Sample> pull_sample(simaai::neat::Run& run, int timeout_ms) {
  simaai::neat::Sample sample;
  simaai::neat::PullError error;
  const auto status = run.pull(timeout_ms, sample, &error);
  return pulled_or_throw(status, std::move(sample), error);
}

inline std::optional<simaai::neat::Sample> pull_sample(simaai::neat::Run& run,
                                                       std::string_view output, int timeout_ms) {
  simaai::neat::Sample sample;
  simaai::neat::PullError error;
  const auto status = run.pull(output, timeout_ms, sample, &error);
  return pulled_or_throw(status, std::move(sample), error);
}

} // namespace sima_test
