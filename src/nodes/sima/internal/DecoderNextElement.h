#pragma once

#include <string_view>

namespace simaai::neat::internal {

// Scheduler's next-element property uses the legacy transport names.
inline std::string_view decoder_next_element_wire_name(std::string_view target) {
  if (target == "CPU")
    return "APU";
  if (target == "DSP")
    return "CVU";
  return target;
}

} // namespace simaai::neat::internal
