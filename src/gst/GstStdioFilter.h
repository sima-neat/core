#pragma once

#include <string>

namespace simaai::neat {
namespace pipeline_internal {

// Decide whether a line written to the given standard stream (target_fd) is
// dropped by the process-wide stdout/stderr filter instead of being forwarded.
bool should_suppress_stdio_line(int target_fd, const std::string& line);

} // namespace pipeline_internal
} // namespace simaai::neat
