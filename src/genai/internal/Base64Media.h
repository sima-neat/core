#pragma once
#include <glib.h>
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace simaai::neat::genai::internal {
inline std::string normalize_base64_media(std::string input) {
  std::erase_if(input, [](unsigned char c) { return std::isspace(c); });
  const auto pad = input.find('=');
  const auto remainder = input.size() % 4;
  if (remainder > 1 && pad == input.npos)
    input.append(4 - remainder, '=');
  if (input.empty() || input.size() % 4 != 0 ||
      input.find_first_not_of(
          "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=") != input.npos ||
      (pad != input.npos &&
       (input.size() - pad > 2 || input.find_first_not_of('=', pad) != input.npos)))
    throw std::invalid_argument("Invalid base64 media data");
  return input;
}

inline std::vector<std::uint8_t> decode_base64(std::string_view input) {
  std::vector<std::uint8_t> bytes(input.size() / 4 * 3);
  gint state = 0;
  guint save = 0;
  bytes.resize(g_base64_decode_step(input.data(), input.size(), bytes.data(), &state, &save));
  return bytes;
}
} // namespace simaai::neat::genai::internal
