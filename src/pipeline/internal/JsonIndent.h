#pragma once

#include "contracts/ConfigurationError.h"

#include <string>
#include <string_view>

namespace simaai::neat::pipeline_internal {

// nlohmann::json starts with a 512-space indent buffer and doubles it at most once per
// nesting level, so a larger indent reads past the end of that buffer.
inline constexpr int kMaxJsonIndent = 1024;

inline void validate_json_indent(int indent, std::string_view option) {
  if (indent > kMaxJsonIndent) {
    contracts::throw_invalid_option(std::string(option) + " " + std::to_string(indent) +
                                    " is out of range; use at most " +
                                    std::to_string(kMaxJsonIndent));
  }
}

} // namespace simaai::neat::pipeline_internal
