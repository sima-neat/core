#pragma once

#include "pipeline/ErrorCodes.h"
#include "pipeline/GraphReport.h"
#include "pipeline/NeatError.h"

#include <string>
#include <utility>

namespace simaai::neat::internal {

// Refuses a node option at construction with error_codes::kOptionOutOfRange.
[[noreturn]] inline void throw_option_out_of_range(std::string note) {
  GraphReport rep;
  rep.error_code = error_codes::kOptionOutOfRange;
  rep.repro_note = note;
  throw NeatError("[" + std::string(error_codes::kOptionOutOfRange) + "] " + note, std::move(rep));
}

} // namespace simaai::neat::internal
