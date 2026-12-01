#pragma once

#include <cstdio>
#include <mutex>

namespace simaai::neat::internal {

// One warning per process and field, as RtspCodecMapping.h:44-60 does for payload types.
inline void warn_deprecated_decoder_tuning_once() {
  static std::once_flag warned;
  std::call_once(warned, [] {
    std::fprintf(stderr, "[WARN] decoder_tuning is deprecated and has no effect: the decoder "
                         "has no tuning presets. Leave it empty.\n");
  });
}

inline void warn_deprecated_memory_opt_once() {
  static std::once_flag warned;
  std::call_once(warned, [] {
    std::fprintf(stderr, "[WARN] memory_opt (decoder_memory_opt) is deprecated and has no effect "
                         "on the decoder. Leave it false.\n");
  });
}

} // namespace simaai::neat::internal
