#pragma once

#include "contracts/ConfigurationError.h"

#include <string>

namespace simaai::neat::internal {

// neatdecoder num-buffers and dec-ip-cnt range: scheduler gstneatdecoder.cpp MIN/MAX_*_BUFFER.
inline void require_decoder_pool_count(const char* field, int value) {
  if (value > 0 && (value < 2 || value > 100)) {
    contracts::throw_invalid_option(std::string(field ? field : "<unknown>") +
                                    " must be in 2..100 or <= 0 (element default)");
  }
}

} // namespace simaai::neat::internal
