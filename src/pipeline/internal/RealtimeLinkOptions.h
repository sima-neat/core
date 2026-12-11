#pragma once

#include "pipeline/GraphOptions.h"
#include "pipeline/internal/EnvUtil.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace simaai::neat::pipeline_internal {

inline constexpr int kDefaultRealtimeMaxInflightPerStream = 4;
inline constexpr int kDefaultRealtimeMaxInflightTotal = 8;

inline int resolved_realtime_max_inflight_per_stream(const GraphLinkOptions& options) noexcept {
  return options.max_inflight_per_stream > 0 ? options.max_inflight_per_stream
                                             : kDefaultRealtimeMaxInflightPerStream;
}

inline int default_realtime_max_inflight_total(int total_per_stream_capacity) noexcept {
  return std::min(std::max(0, total_per_stream_capacity), kDefaultRealtimeMaxInflightTotal);
}

// The total in-flight cap of several streams into one consumer (GStreamer's fused merge,
// neatlatestbystreammux max-inflight-total, and the Dataflow backend's merge alike): the least
// explicit max_inflight_total of the branches' links; else SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_
// GLOBAL when set; else min(the sum of the per-stream caps, 8). `options_of(branch)` gives a
// branch's GraphLinkOptions.
template <class Branches, class OptionsOf>
int resolved_realtime_max_inflight_total(const Branches& branches, OptionsOf options_of) {
  int total_capacity = 0;
  int explicit_limit = -1;
  for (const auto& branch : branches) {
    const GraphLinkOptions& options = options_of(branch);
    const int per_stream = resolved_realtime_max_inflight_per_stream(options);
    if (total_capacity > std::numeric_limits<int>::max() - per_stream) {
      total_capacity = std::numeric_limits<int>::max();
    } else {
      total_capacity += per_stream;
    }
    if (options.max_inflight_total > 0) {
      explicit_limit = explicit_limit > 0 ? std::min(explicit_limit, options.max_inflight_total)
                                          : options.max_inflight_total;
    }
  }
  if (explicit_limit > 0) {
    return explicit_limit;
  }

  int env_limit = 0;
  if (env_int("SIMA_GRAPH_REALTIME_CREDIT_MAX_INFLIGHT_GLOBAL", &env_limit)) {
    return std::max(0, env_limit);
  }
  return default_realtime_max_inflight_total(total_capacity);
}

// The total a merge of `streams` streams enforces for a resolved `total`. GStreamer's
// neatlatestbystreammux reads a max-inflight-total of 0 (the environment's 0) as no total gate:
// its loan gate admits every frame, and each stream's own cap is the only bound. A merge that
// needs a total states that as per_stream x streams (saturated).
inline std::uint32_t enforced_realtime_max_inflight_total(int total, int per_stream,
                                                          std::size_t streams) noexcept {
  if (total > 0) {
    return static_cast<std::uint32_t>(total);
  }
  const std::uint64_t all =
      static_cast<std::uint64_t>(std::max(per_stream, 1)) * static_cast<std::uint64_t>(streams);
  return static_cast<std::uint32_t>(
      std::min<std::uint64_t>(all, std::numeric_limits<std::uint32_t>::max()));
}

} // namespace simaai::neat::pipeline_internal
