#pragma once

#include <cstdint>
#include <ostream>

namespace simaai::neat::genai::internal {

// RIFF/WAVE header for a mono little-endian float32 sample buffer.
inline void write_float_wav_header(std::ostream& out, uint32_t rate, uint32_t bytes) {
  auto le = [&](uint32_t value, unsigned width) {
    for (unsigned i = 0; i < width; ++i)
      out.put(static_cast<char>(value >> (8 * i)));
  };
  out.write("RIFF", 4);
  le(36 + bytes, 4);
  out.write("WAVEfmt ", 8);
  le(16, 4);
  le(3, 2); // IEEE float
  le(1, 2); // mono
  le(rate, 4);
  le(rate * 4, 4);
  le(4, 2);
  le(32, 2);
  out.write("data", 4);
  le(bytes, 4);
}

} // namespace simaai::neat::genai::internal
