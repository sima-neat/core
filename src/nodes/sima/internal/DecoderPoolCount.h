#pragma once

#include "nodes/sima/internal/OptionOutOfRange.h"

#include <string>

namespace simaai::neat::internal {

// neatdecoder num-buffers and dec-ip-cnt range: scheduler gstneatdecoder.cpp:86-89, :3106-3124.
inline void require_decoder_pool_count(const char* field, int value) {
  if (value > 0 && (value < 2 || value > 100)) {
    throw_option_out_of_range(std::string(field ? field : "<unknown>") +
                              " must be in 2..100 or <= 0 (element default), got " +
                              std::to_string(value));
  }
}

} // namespace simaai::neat::internal
