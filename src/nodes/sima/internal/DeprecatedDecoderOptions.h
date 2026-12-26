#pragma once

#include <cstdio>
#include <mutex>

namespace simaai::neat::internal {

// One warning per process and field, as warn_deprecated_h264_payload_type_once does.
inline void warn_deprecated_decoder_tuning_once() {
  static std::once_flag warned;
  std::call_once(warned, [] {
    std::fprintf(stderr, "[WARN] decoder_tuning is deprecated: throughput-low-latency maps to "
                         "dpb_mode=no-reordering, other values have no effect. Set dpb_mode.\n");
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
