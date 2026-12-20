/**
 * @file
 * @brief `VideoInputGroupOptions::source_fps` check shared by the group and its OutputSpec,
 * so both refuse the same values the same way.
 */
#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "contracts/ConfigurationError.h"
#include "nodes/groups/VideoInputGroup.h"

#include <string>

namespace simaai::neat::nodes::groups::internal {

inline void require_valid_source_fps(const VideoInputGroupOptions& opt) {
  if (opt.source_fps > 0 || opt.source_fps == -1)
    return;
  contracts::throw_invalid_option("VideoInputGroup: source_fps=" + std::to_string(opt.source_fps) +
                                  " is out of range; set the stream's frame rate as a positive "
                                  "number, or -1 to use the rate the file declares");
}

} // namespace simaai::neat::nodes::groups::internal
