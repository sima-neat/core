#include "pipeline/internal/GstErrorNormalizer.h"

#include "gst/internal/HttpDiagnostics.h"
#include "pipeline/ErrorCodes.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string_view>
#include <utility>

namespace simaai::neat::pipeline_internal {
namespace {

std::string lower_copy(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

bool contains_ci(const std::string& haystack, std::string_view needle) {
  return lower_copy(haystack).find(lower_copy(std::string(needle))) != std::string::npos;
}

std::string value_to_string(const GValue* value) {
  if (!value)
    return {};
  if (G_VALUE_HOLDS_STRING(value)) {
    const char* s = g_value_get_string(value);
    return s ? s : "";
  }
  if (G_VALUE_HOLDS_BOOLEAN(value))
    return g_value_get_boolean(value) ? "true" : "false";
  if (G_VALUE_HOLDS_INT(value))
    return std::to_string(g_value_get_int(value));
  if (G_VALUE_HOLDS_UINT(value))
    return std::to_string(g_value_get_uint(value));
  if (G_VALUE_HOLDS_INT64(value))
    return std::to_string(g_value_get_int64(value));
  if (G_VALUE_HOLDS_UINT64(value))
    return std::to_string(g_value_get_uint64(value));
  if (G_VALUE_HOLDS_LONG(value))
    return std::to_string(g_value_get_long(value));
  if (G_VALUE_HOLDS_ULONG(value))
    return std::to_string(g_value_get_ulong(value));
  if (G_VALUE_HOLDS_DOUBLE(value)) {
    std::ostringstream oss;
    oss << g_value_get_double(value);
    return oss.str();
  }
  gchar* serialized = gst_value_serialize(value);
  std::string out = serialized ? serialized : "";
  g_free(serialized);
  return out;
}

std::size_t redact_secret_value(std::string& value, std::size_t begin, bool line_value,
                                bool use_http_origin = false) {
  const auto skip_inline_space = [&]() {
    while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin])) &&
           value[begin] != '\r' && value[begin] != '\n') {
      ++begin;
    }
  };
  skip_inline_space();
  static constexpr std::string_view string_annotations[] = {
      "(string)",
      "(gchararray)",
  };
  for (const std::string_view annotation : string_annotations) {
    if (begin + annotation.size() <= value.size() &&
        lower_copy(value.substr(begin, annotation.size())) == annotation) {
      begin += annotation.size();
      skip_inline_space();
      break;
    }
  }
  if (begin >= value.size())
    return begin;

  std::size_t opening_escape_count = 0;
  while (begin + opening_escape_count < value.size() &&
         value[begin + opening_escape_count] == '\\') {
    ++opening_escape_count;
  }
  const std::size_t escaped_quote_pos = begin + opening_escape_count;
  const bool escaped_quote = opening_escape_count > 0 && escaped_quote_pos < value.size() &&
                             (value[escaped_quote_pos] == '\'' || value[escaped_quote_pos] == '"');
  const char quote = escaped_quote
                         ? value[escaped_quote_pos]
                         : ((value[begin] == '\'' || value[begin] == '"') ? value[begin] : '\0');
  const std::size_t content_begin =
      quote == '\0' ? begin : (escaped_quote ? escaped_quote_pos + 1U : begin + 1U);
  std::size_t end = std::string::npos;
  if (quote != '\0') {
    std::size_t candidate = content_begin;
    while ((candidate = value.find(quote, candidate)) != std::string::npos) {
      std::size_t backslashes = 0;
      for (std::size_t i = candidate; i > content_begin && value[i - 1] == '\\'; --i)
        ++backslashes;
      const bool closing =
          escaped_quote ? backslashes == opening_escape_count : backslashes % 2U == 0U;
      if (closing) {
        end = escaped_quote ? candidate - backslashes : candidate;
        break;
      }
      ++candidate;
    }
  } else {
    const char* delimiters = line_value ? "\r\n" : "&,; \t\r\n'\"";
    end = value.find_first_of(use_http_origin ? " \t\r\n'\"" : delimiters, content_begin);
  }
  const std::size_t length = (end == std::string::npos ? value.size() : end) - content_begin;
  const std::string replacement =
      use_http_origin ? gst::http_origin(value.substr(content_begin, length).c_str())
                      : "<redacted>";
  value.replace(content_begin, length, replacement);
  return content_begin + replacement.size();
}

bool looks_like_basic_credentials(const std::string& value, std::size_t begin) {
  const std::size_t end = value.find_first_of("&,; \t\r\n'\"", begin);
  const std::string token = value.substr(begin, end == std::string::npos ? end : end - begin);
  if (token.size() < 4 || token.size() % 4 == 1)
    return false;

  std::size_t padding = 0;
  for (std::size_t i = 0; i < token.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(token[i]);
    if (c == '=') {
      padding = token.size() - i;
      if (padding > 2)
        return false;
      for (; i < token.size(); ++i) {
        if (token[i] != '=')
          return false;
      }
      break;
    }
    if (!std::isalnum(c) && c != '+' && c != '/')
      return false;
  }

  if (padding != 0 && token.size() % 4 != 0)
    return false;
  gsize decoded_size = 0;
  guchar* decoded = g_base64_decode(token.c_str(), &decoded_size);
  const bool has_user_password_separator =
      decoded && std::find(decoded, decoded + decoded_size, static_cast<guchar>(':')) !=
                     decoded + decoded_size;
  g_free(decoded);
  return has_user_password_separator;
}

bool requires_exact_field_boundary(std::string_view marker) {
  if (!marker.empty() && marker.back() == '=')
    marker.remove_suffix(1);
  return marker == "key" || marker == "token" || marker == "signature" || marker == "sig" ||
         marker == "session" || marker == "pass";
}

bool disallowed_preceding_field_character(char c, std::string_view marker) {
  const unsigned char value = static_cast<unsigned char>(c);
  return std::isalnum(value) ||
         (requires_exact_field_boundary(marker) && (value == '_' || value == '-'));
}

bool sensitive_detail_name(std::string_view name);

std::string field_name_before_separator(const std::string& value, std::size_t separator) {
  std::size_t end = separator;
  while (end > 0 && std::isspace(static_cast<unsigned char>(value[end - 1U])) &&
         value[end - 1U] != '\r' && value[end - 1U] != '\n') {
    --end;
  }
  if (end > 0 && (value[end - 1U] == '\'' || value[end - 1U] == '"')) {
    --end;
    while (end > 0 && value[end - 1U] == '\\') {
      --end;
    }
  }
  std::size_t begin = end;
  while (begin > 0) {
    const unsigned char c = static_cast<unsigned char>(value[begin - 1U]);
    if (!std::isalnum(c) && c != '_' && c != '-') {
      break;
    }
    --begin;
  }
  return value.substr(begin, end - begin);
}

std::optional<std::size_t> find_uri_authority_start(const std::string& value,
                                                    std::size_t search_from) {
  std::size_t colon = search_from;
  while ((colon = value.find(':', colon)) != std::string::npos) {
    std::size_t scheme_begin = colon;
    while (scheme_begin > search_from) {
      const unsigned char c = static_cast<unsigned char>(value[scheme_begin - 1]);
      if (!std::isalnum(c) && c != '+' && c != '-' && c != '.')
        break;
      --scheme_begin;
    }
    if (scheme_begin == colon || !std::isalpha(static_cast<unsigned char>(value[scheme_begin]))) {
      ++colon;
      continue;
    }

    std::size_t cursor = colon + 1;
    while (cursor < value.size() && value[cursor] == '\\')
      ++cursor;
    if (cursor >= value.size() || value[cursor] != '/') {
      ++colon;
      continue;
    }
    ++cursor;
    while (cursor < value.size() && value[cursor] == '\\')
      ++cursor;
    if (cursor < value.size() && value[cursor] == '/')
      return cursor + 1;
    ++colon;
  }
  return std::nullopt;
}

std::string redact_uri_credentials(std::string value) {
  // The generated launch string is also exposed in the structured report and reproduction hint.
  for (auto pos = value.find("souphttpsrc "); pos != std::string::npos;
       pos = value.find("souphttpsrc ", pos)) {
    pos += sizeof("souphttpsrc ") - 1;
    const auto location = value.find(" location=", pos - 1);
    if (location != std::string::npos && location < value.find(" ! ", pos))
      pos = redact_secret_value(value, location + sizeof(" location=") - 1, false, true);
  }
  std::size_t search_from = 0;
  while (true) {
    const std::optional<std::size_t> authority_start = find_uri_authority_start(value, search_from);
    if (!authority_start.has_value())
      break;
    const std::size_t authority = *authority_start;
    const std::size_t slash = value.find_first_of("/?# \t\r\n", authority);
    const std::size_t at = value.find('@', authority);
    if (at != std::string::npos && (slash == std::string::npos || at < slash)) {
      value.replace(authority, at - authority, "<redacted>");
      search_from = authority + std::string("<redacted>@").size();
    } else {
      search_from = authority;
    }
  }

  // Parse ordinary key/value fields before applying the alias-oriented fallbacks below. This
  // preserves the original string positions while allowing camelCase and multiply escaped JSON
  // keys to share the structured-detail sensitivity rules.
  std::size_t separator = 0;
  while ((separator = value.find_first_of(":=", separator)) != std::string::npos) {
    const std::string field_name = field_name_before_separator(value, separator);
    if (!field_name.empty() && sensitive_detail_name(field_name)) {
      const std::string normalized_name = lower_copy(field_name);
      const bool line_value = normalized_name.find("authorization") != std::string::npos ||
                              normalized_name.find("cookie") != std::string::npos;
      separator = redact_secret_value(value, separator + 1U, line_value);
    } else {
      ++separator;
    }
  }

  static constexpr std::string_view sensitive[] = {
      "credential=", "credentials=", "passphrase=", "token=", "key=", "secret=", "password=",
      "signature=",  "session=",     "pass=",       "sig=",   "pw=",  "pwd=",
  };
  for (std::string_view marker : sensitive) {
    std::size_t pos = 0;
    while ((pos = lower_copy(value).find(marker, pos)) != std::string::npos) {
      if (pos > 0 && disallowed_preceding_field_character(value[pos - 1], marker)) {
        pos += marker.size();
        continue;
      }
      pos = redact_secret_value(value, pos + marker.size(), false);
    }
  }

  static constexpr std::string_view header_secrets[] = {
      "proxy-authorization",
      "proxy_authorization",
      "authorization",
      "proxyauthorization",
      "credentials",
      "credential",
      "access-token",
      "access_token",
      "accesstoken",
      "refresh-token",
      "refresh_token",
      "refreshtoken",
      "auth-token",
      "auth_token",
      "authtoken",
      "id-token",
      "id_token",
      "idtoken",
      "api-token",
      "api_token",
      "apitoken",
      "oauth-token",
      "oauth_token",
      "oauthtoken",
      "csrf-token",
      "csrf_token",
      "csrftoken",
      "session-token",
      "session_token",
      "sessiontoken",
      "x-amz-security-token",
      "x_amz_security_token",
      "xamzsecuritytoken",
      "x-amz-signature",
      "x_amz_signature",
      "xamzsignature",
      "x-goog-signature",
      "x_goog_signature",
      "xgoogsignature",
      "client-secret",
      "client_secret",
      "clientsecret",
      "api-secret",
      "api_secret",
      "apisecret",
      "access-key",
      "access_key",
      "accesskey",
      "secret-access-key",
      "secret_access_key",
      "secretaccesskey",
      "aws-secret-access-key",
      "aws_secret_access_key",
      "awssecretaccesskey",
      "private-key",
      "private_key",
      "privatekey",
      "api-key",
      "api_key",
      "apikey",
      "user-pw",
      "user_pw",
      "userpw",
      "set-cookie",
      "set_cookie",
      "setcookie",
      "session-cookie",
      "session_cookie",
      "sessioncookie",
      "cookie",
      "session-id",
      "session_id",
      "sessionid",
      "session",
      "basic",
      "bearer",
      "jwt",
      "pass",
      "passphrase",
      "password",
      "passwd",
      "token",
      "secret",
      "signature",
      "sig",
      "key",
      "pwd",
      "pw",
  };
  for (std::string_view marker : header_secrets) {
    std::size_t pos = 0;
    while ((pos = lower_copy(value).find(marker, pos)) != std::string::npos) {
      if (pos > 0 && disallowed_preceding_field_character(value[pos - 1], marker)) {
        pos += marker.size();
        continue;
      }
      const std::size_t marker_end = pos + marker.size();
      std::size_t separator = marker_end;
      const char key_quote =
          pos > 0 && (value[pos - 1] == '\'' || value[pos - 1] == '"') ? value[pos - 1] : '\0';
      if (key_quote != '\0' && separator < value.size()) {
        if (value[separator] == key_quote) {
          ++separator;
        } else if (value[separator] == '\\') {
          while (separator < value.size() && value[separator] == '\\') {
            ++separator;
          }
          if (separator < value.size() && value[separator] == key_quote) {
            ++separator;
          }
        }
      }
      while (separator < value.size() &&
             std::isspace(static_cast<unsigned char>(value[separator])) &&
             value[separator] != '\r' && value[separator] != '\n') {
        ++separator;
      }
      const bool has_separator =
          separator < value.size() && (value[separator] == ':' || value[separator] == '=');
      const bool standalone_scheme =
          key_quote == '\0' && separator > marker_end && !has_separator &&
          (marker == "bearer" || marker == "jwt" ||
           (marker == "basic" && looks_like_basic_credentials(value, separator)));
      if (!has_separator && !standalone_scheme) {
        pos += marker.size();
        continue;
      }
      std::size_t begin = standalone_scheme ? separator : separator + 1;
      while (begin < value.size() && std::isspace(static_cast<unsigned char>(value[begin])) &&
             value[begin] != '\r' && value[begin] != '\n') {
        ++begin;
      }
      const bool line_value = marker.find("authorization") != std::string_view::npos ||
                              marker.find("cookie") != std::string_view::npos;
      pos = redact_secret_value(value, begin, line_value);
    }
  }
  return value;
}

constexpr std::string_view kTruncatedSuffix = "...<truncated>";

std::string truncate(std::string value, std::size_t max_bytes = 4096) {
  value = redact_uri_credentials(std::move(value));
  if (value.size() <= max_bytes)
    return value;
  std::size_t boundary = max_bytes;
  while (boundary > 0 && (static_cast<unsigned char>(value[boundary]) & 0xC0U) == 0x80U) {
    --boundary;
  }
  value.resize(boundary);
  value += kTruncatedSuffix;
  return value;
}

bool sensitive_detail_name(std::string_view name) {
  std::string normalized;
  normalized.reserve(name.size() + 4U);
  for (std::size_t i = 0; i < name.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(name[i]);
    if (c == '_') {
      normalized.push_back('-');
      continue;
    }
    if (std::isupper(c) && i > 0) {
      const unsigned char previous = static_cast<unsigned char>(name[i - 1]);
      const bool starts_word_after_acronym = std::isupper(previous) && i + 1U < name.size() &&
                                             std::islower(static_cast<unsigned char>(name[i + 1U]));
      if (std::islower(previous) || std::isdigit(previous) || starts_word_after_acronym) {
        normalized.push_back('-');
      }
    }
    normalized.push_back(static_cast<char>(std::tolower(c)));
  }

  // Environment variables conventionally use upper snake case. Redact arbitrary *_TOKEN values
  // in that namespace while retaining lower-case descriptive metadata such as dtype_token and
  // observed_token.
  const bool has_letter =
      std::any_of(name.begin(), name.end(), [](unsigned char c) { return std::isalpha(c); });
  const bool upper_environment_name =
      has_letter &&
      std::none_of(name.begin(), name.end(), [](unsigned char c) { return std::islower(c); });
  if (upper_environment_name && normalized.ends_with("-token")) {
    return true;
  }

  static constexpr std::string_view exact_names[] = {
      "auth", "hdnts",  "key",  "sig", "signature", "session", "tkn",
      "jwt",  "bearer", "pass", "pw",  "pwd",       "token",
  };
  for (const std::string_view exact_name : exact_names) {
    if (normalized == exact_name) {
      return true;
    }
  }

  static constexpr std::string_view sensitive_aliases[] = {
      "session-id",
      "sessionid",
      "proxy-authorization",
      "access-token",
      "refresh-token",
      "auth-token",
      "id-token",
      "api-token",
      "oauth-token",
      "csrf-token",
      "session-token",
      "playback-token",
      "github-token",
      "openvscode-server-token",
      "x-amz-security-token",
      "x-amz-signature",
      "x-goog-signature",
      "client-secret",
      "api-secret",
      "access-key",
      "secret-access-key",
      "aws-secret-access-key",
      "private-key",
      "api-key",
      "apikey",
      "user-pw",
      "set-cookie",
      "session-cookie",
      "stream-key",
  };
  for (const std::string_view alias : sensitive_aliases) {
    std::size_t pos = 0;
    while ((pos = normalized.find(alias, pos)) != std::string::npos) {
      const bool begins_at_boundary = pos == 0 || normalized[pos - 1U] == '-';
      const std::size_t end = pos + alias.size();
      const bool ends_at_boundary = end == normalized.size() || normalized[end] == '-';
      if (begins_at_boundary && ends_at_boundary) {
        return true;
      }
      pos = end;
    }
  }

  static constexpr std::string_view sensitive_tokens[] = {
      "passphrase",  "password",      "passwd", "secret", "credential",
      "credentials", "authorization", "cookie", "pw",     "pwd",
  };
  for (std::size_t begin = 0; begin <= normalized.size();) {
    const std::size_t end = normalized.find('-', begin);
    const std::string_view token(normalized.data() + begin,
                                 (end == std::string::npos ? normalized.size() : end) - begin);
    for (const std::string_view sensitive_token : sensitive_tokens) {
      if (token == sensitive_token) {
        return true;
      }
    }
    if (end == std::string::npos)
      break;
    begin = end + 1;
  }
  return false;
}

std::string combined_raw(const RawGstError& raw) {
  std::string out = raw.message;
  if (!raw.debug.empty()) {
    if (!out.empty())
      out += " ";
    out += raw.debug;
  }
  return out;
}

std::string readable_string_property(GObject* object, const char* property_name) {
  if (!object || !property_name)
    return {};
  GParamSpec* spec = g_object_class_find_property(G_OBJECT_GET_CLASS(object), property_name);
  if (!spec || !(spec->flags & G_PARAM_READABLE) || G_PARAM_SPEC_VALUE_TYPE(spec) != G_TYPE_STRING)
    return {};

  gchar* value = nullptr;
  g_object_get(object, property_name, &value, nullptr);
  std::string out = truncate(value ? value : "");
  g_free(value);
  return out;
}

// Caps the downstream peer accepts on `element`'s "src" pad, i.e. what the source was asked for.
std::string requested_src_caps(GstElement* element) {
  GstPad* pad = gst_element_get_static_pad(element, "src");
  if (!pad)
    return {};
  GstCaps* caps = gst_pad_peer_query_caps(pad, nullptr);
  gst_object_unref(pad);
  if (!caps)
    return {};
  std::string out;
  if (!gst_caps_is_any(caps) && !gst_caps_is_empty(caps)) {
    gchar* text = gst_caps_to_string(caps);
    out = truncate(text ? text : "", 512);
    g_free(text);
  }
  gst_caps_unref(caps);
  return out;
}

// Current caps of the pad that feeds `element`'s only sink pad: what the element was offered.
GstCaps* upstream_peer_caps(GstElement* element) {
  GstPad* sink = nullptr;
  GST_OBJECT_LOCK(element);
  if (element->numsinkpads == 1)
    sink = GST_PAD(gst_object_ref(element->sinkpads->data));
  GST_OBJECT_UNLOCK(element);
  if (!sink)
    return nullptr;
  GstPad* peer = gst_pad_get_peer(sink);
  gst_object_unref(sink);
  if (!peer)
    return nullptr;
  GstCaps* caps = gst_pad_get_current_caps(peer);
  gst_object_unref(peer);
  return caps;
}

// Negotiation fields shown in a caps error, as plain scalars only: opaque buffers
// (codec_data), unknown fields that may carry keys and long strings are left out.
std::string caps_summary(const GstCaps* caps) {
  if (gst_caps_is_any(caps) || gst_caps_get_size(caps) < 1)
    return {};
  constexpr std::array<const char*, 12> kShownFields = {
      "format",  "width", "height",        "framerate",   "stream-format",      "alignment",
      "profile", "level", "chroma-format", "colorimetry", "pixel-aspect-ratio", "interlace-mode"};
  constexpr std::size_t kMaxStringValue = 64;
  constexpr std::size_t kMaxFact = 512;
  const GstStructure* s = gst_caps_get_structure(caps, 0);
  GstStructure* shown = gst_structure_new_empty(gst_structure_get_name(s));
  for (int i = 0; i < gst_structure_n_fields(s); ++i) {
    const char* field = gst_structure_nth_field_name(s, i);
    const GValue* value = gst_structure_get_value(s, field);
    const bool allowed_name =
        std::find_if(kShownFields.begin(), kShownFields.end(), [field](const char* name) {
          return g_strcmp0(field, name) == 0;
        }) != kShownFields.end();
    const bool scalar = G_VALUE_HOLDS_INT(value) || G_VALUE_HOLDS_BOOLEAN(value) ||
                        GST_VALUE_HOLDS_FRACTION(value) ||
                        (G_VALUE_HOLDS_STRING(value) && g_value_get_string(value) &&
                         std::strlen(g_value_get_string(value)) <= kMaxStringValue);
    if (allowed_name && scalar)
      gst_structure_set_value(shown, field, value);
  }
  gchar* text = gst_structure_to_string(shown);
  std::string out = truncate(text ? text : "", kMaxFact - kTruncatedSuffix.size());
  g_free(text);
  gst_structure_free(shown);
  return out;
}

// A decoder by its element class.
bool is_decoder(GstElementFactory* factory) {
  const char* klass =
      factory ? gst_element_factory_get_metadata(factory, GST_ELEMENT_METADATA_KLASS) : nullptr;
  return klass && std::string_view(klass).find("Decoder") != std::string_view::npos;
}

// A video stream that declares no rate: H.264 or H.265 with framerate 0/1 (a variable-rate
// MP4) or none, or JPEG with framerate 0/1. A JPEG without the field may be a single image.
RawGstError::MissingRate video_caps_without_rate(const GstCaps* caps) {
  using MissingRate = RawGstError::MissingRate;
  if (gst_caps_get_size(caps) != 1)
    return MissingRate::none;
  const GstStructure* s = gst_caps_get_structure(caps, 0);
  gint num = -1;
  gint den = 0;
  if (gst_structure_get_fraction(s, "framerate", &num, &den) && num == 0)
    return (gst_structure_has_name(s, "image/jpeg") || gst_structure_has_name(s, "video/x-h264") ||
            gst_structure_has_name(s, "video/x-h265"))
               ? MissingRate::zero
               : MissingRate::none;
  return (gst_structure_has_name(s, "video/x-h264") || gst_structure_has_name(s, "video/x-h265")) &&
                 !gst_structure_has_field(s, "framerate")
             ? MissingRate::absent
             : MissingRate::none;
}

// The caps a plugin reported for the input it refused, as caps or caps text, read from its
// structured details before any display truncation.
GstCaps* reported_input_caps(const GstStructure* details) {
  for (const char* name : {"input-caps", "input_caps", "upstream-caps"}) {
    const GValue* value = details ? gst_structure_get_value(details, name) : nullptr;
    if (value && GST_VALUE_HOLDS_CAPS(value) && gst_value_get_caps(value))
      return gst_caps_copy(gst_value_get_caps(value));
    if (value && G_VALUE_HOLDS_STRING(value) && g_value_get_string(value))
      return gst_caps_from_string(g_value_get_string(value));
  }
  return nullptr;
}

bool safe_production_reason(const std::string& reason) {
  if (reason.empty() || reason.size() > 240 || reason.find_first_of("\r\n=") != std::string::npos)
    return false;
  const std::string lower = lower_copy(reason);
  return lower.find("gst_") == std::string::npos && lower.find("0x") == std::string::npos &&
         lower.find(".cpp") == std::string::npos && lower.find(".c:") == std::string::npos;
}

std::optional<std::string> find_structured_detail(const RawGstError& raw,
                                                  std::initializer_list<std::string_view> keys) {
  for (std::string_view key : keys) {
    auto it = raw.details.find(std::string(key));
    if (it != raw.details.end() && !it->second.empty())
      return it->second;
  }
  return std::nullopt;
}

std::optional<std::string> find_detail(const RawGstError& raw,
                                       std::initializer_list<std::string_view> keys) {
  if (const std::optional<std::string> value = find_structured_detail(raw, keys))
    return value;

  const std::string text = combined_raw(raw);
  for (std::string_view key : keys) {
    const std::string marker = std::string(key) + "=";
    std::size_t pos = text.find(marker);
    if (pos == std::string::npos)
      continue;
    pos += marker.size();
    if (pos >= text.size())
      continue;
    char quote = '\0';
    if (text[pos] == '\'' || text[pos] == '"') {
      quote = text[pos++];
    }
    std::size_t end = pos;
    while (end < text.size()) {
      const char c = text[end];
      if ((quote != '\0' && c == quote) ||
          (quote == '\0' &&
           (std::isspace(static_cast<unsigned char>(c)) || c == '|' || c == '\'' || c == '"'))) {
        break;
      }
      ++end;
    }
    if (end > pos)
      return text.substr(pos, end - pos);
  }
  return std::nullopt;
}

std::optional<int64_t> find_integer(const RawGstError& raw,
                                    std::initializer_list<std::string_view> keys) {
  const std::optional<std::string> value = find_detail(raw, keys);
  if (!value.has_value())
    return std::nullopt;
  char* end = nullptr;
  const long long parsed = std::strtoll(value->c_str(), &end, 10);
  if (!end || end == value->c_str())
    return std::nullopt;
  return static_cast<int64_t>(parsed);
}

std::string quoted_subject(const std::string& text, std::string_view before) {
  const std::size_t marker = text.find(before);
  if (marker == std::string::npos)
    return {};
  std::size_t begin = marker + before.size();
  while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin])))
    ++begin;
  if (begin >= text.size())
    return {};
  const char quote = (text[begin] == '\'' || text[begin] == '"') ? text[begin++] : '\0';
  std::size_t end = begin;
  while (end < text.size()) {
    const char c = text[end];
    if ((quote != '\0' && c == quote) ||
        (quote == '\0' && (std::isspace(static_cast<unsigned char>(c)) || c == '\n')))
      break;
    ++end;
  }
  return text.substr(begin, end - begin);
}

NormalizedDiagnostic base(RawGstError raw, const char* code, std::string id, std::string title) {
  NormalizedDiagnostic out;
  out.error_code = code;
  out.diagnostic_id = std::move(id);
  out.title = std::move(title);
  raw.source_name = redact_gst_credentials(std::move(raw.source_name));
  out.stage = raw.source_name;
  out.raw = std::move(raw);
  return out;
}

void add_fact(NormalizedDiagnostic& diagnostic, std::string label, std::string value) {
  if (!value.empty())
    diagnostic.facts.push_back({std::move(label), std::move(value)});
}

std::string dimensions(const std::optional<int64_t>& width, const std::optional<int64_t>& height) {
  if (!width.has_value() || !height.has_value() || *width <= 0 || *height <= 0)
    return {};
  return std::to_string(*width) + "x" + std::to_string(*height);
}

// The EV74 firmware and this process disagree about the kernel packets. Runner's
// "firmware" field is not one of these: it reports a kernel that failed.
bool ev74_firmware_mismatch(const RawGstError& raw, std::string_view category) {
  if (find_structured_detail(raw, {"kernel-rule"}) == "ev74.packet_schema.operation_unavailable")
    return true;
  const auto field = find_structured_detail(raw, {"runtime-field"}).value_or("");
  if (field == "schema")
    return category == "execution_failed" || category == "unsupported_implementation";
  return category == "execution_failed" &&
         (field == "capability" || field == "transport_epoch" || field == "layout");
}

// The Runtime adapter already classified the failure. Keep its canonical
// category/rule in raw details; this is public presentation, not revalidation.
NormalizedDiagnostic kernel_runner_failure(RawGstError raw) {
  const auto category = find_structured_detail(raw, {"runtime-category"}).value_or("");
  const bool allocation_failed =
      category == "execution_failed" &&
      find_structured_detail(raw, {"runtime-phase"}) == "implementation_admission" &&
      find_structured_detail(raw, {"kernel-rule"}) == "memory.allocation_failed";
  const bool firmware_mismatch = ev74_firmware_mismatch(raw, category);
  const char* code = error_codes::kRuntimeElementFailed;
  const char* title = "The kernel stage could not complete.";
  const char* action = "Inspect the stage's Runtime diagnostic and underlying device cause.";
  if (allocation_failed) {
    code = error_codes::kMemoryAllocationFailed;
    title = "The kernel stage could not allocate its required memory.";
    action = "Check the reported allocation size and pool count; reduce retained buffers or "
             "concurrent workloads, and verify available memory in the required allocation domain.";
  } else if (firmware_mismatch) {
    code = error_codes::kKernelUnsupported;
    title = "The EV74 firmware does not match the Neat Library that this application uses.";
    action = "Stop the application, install the complete Core bundle, which contains matching "
             "firmware and packages, and start the application again.";
  } else if (category == "invalid_request") {
    code = error_codes::kKernelRequest;
    title = "The kernel request violates its operation contract.";
    action = "Correct the reported tensor specification or parameter before preparing the stage.";
  } else if (category == "unsupported_implementation" || category == "unsupported_target") {
    code = error_codes::kKernelUnsupported;
    title = "The selected implementation cannot execute this kernel request.";
    action = "Use a supported implementation and format in a matched Runtime and firmware cohort.";
  } else if (category == "invalid_binding") {
    code = error_codes::kKernelBinding;
    title = "A kernel buffer binding does not satisfy the prepared contract.";
    action = "Check the reported buffer's span, alignment, access rights and retained ownership.";
    if (find_structured_detail(raw, {"runtime-field"}) == "storage.hardware") {
      title = "Buffer memory is not accessible to the selected device.";
      action = "Copy the input with tensor.dsp(). If the input comes from another graph, set that "
               "graph's OutputOptions.placement to DSP before building it. The graph will "
               "allocate its output in DSP-accessible memory, allowing the tensor to be passed "
               "directly without an extra copy.";
    }
  } else if (category == "resource_busy") {
    title = "A resource required by the kernel stage is unavailable.";
    action = "Inspect the reported access or capacity cause; do not reuse buffers while ownership "
             "or device completion is unresolved.";
  } else if (category == "dependency_failed") {
    code = error_codes::kKernelDependency;
    title = "A dependency failed before the kernel could execute.";
    action = "Inspect the failed dependency; its dependent outputs are not valid.";
  } else if (category == "retirement_unknown") {
    code = error_codes::kAcceleratorExecutionFailed;
    title = "Device retirement could not be established.";
    action =
        "Retain affected buffers and stop new device work. Use external recovery that verifies "
        "hardware quiescence before releasing memory or starting another execution domain.";
  } else if (category == "execution_failed") {
    code = error_codes::kAcceleratorExecutionFailed;
    title = "The kernel execution failed.";
    action = "Inspect the device cause and follow the documented retirement or recovery procedure.";
    const auto field = find_structured_detail(raw, {"runtime-field"});
    if (field == "device" || field == "allocation") {
      // Runner's fields for an EV74 driver or heap that it could not use: no kernel ran.
      title = "The application cannot use the EV74.";
      action = "Check that the application can access /dev/cvu and /dev/dma_heap/linux,cma, and "
               "that contiguous (CMA) memory is free. If the Reason asks for recovery, use the "
               "platform-approved recovery procedure.";
    }
  } else if (category == "timeout") {
    code = error_codes::kOutputTimeout;
    title = "The kernel did not complete within the observation timeout.";
    action =
        "A timeout is not retirement: retain buffers until completion or verified device recovery.";
  }
  auto out = base(std::move(raw), code,
                  allocation_failed   ? "neatkernelrunner.memory_allocation_failed"
                  : firmware_mismatch ? "neatkernelrunner.firmware_mismatch"
                                      : "neatkernelrunner." + category,
                  title);
  for (const auto* key : {"runtime-category", "runtime-phase", "runtime-field", "kernel-rule",
                          "kernel-code", "operation-index"})
    add_fact(out, key, find_structured_detail(out.raw, {key}).value_or(""));
  // The category alone does not name the cause, for example no access to the EV74
  // driver or its heap. The text is bounded and credential-redacted.
  add_fact(out, "Reason", sanitize_gst_diagnostic_text(out.raw.message));
  out.actions = {action};
  return out;
}

NormalizedDiagnostic input_capacity(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kInputCapacity, "neatprocesscvu.input_envelope_exceeded",
           "The input stream is larger than this pipeline is configured to preprocess.");
  const auto actual_width = find_integer(out.raw, {"actual-width", "actual_width", "actual_w"});
  const auto actual_height = find_integer(out.raw, {"actual-height", "actual_height", "actual_h"});
  const auto actual_stride = find_integer(out.raw, {"actual-stride", "actual_stride"});
  const auto maximum_width = find_integer(out.raw, {"maximum-width", "maximum_width", "max_w"});
  auto maximum_height = find_integer(out.raw, {"maximum-height", "maximum_height", "max_h"});
  const auto maximum_stride =
      find_integer(out.raw, {"maximum-stride", "maximum_stride", "max_stride"});
  const auto resize_width = find_integer(out.raw, {"resize-width", "resize_width"});
  const auto resize_height = find_integer(out.raw, {"resize-height", "resize_height"});
  const auto required_bytes = find_integer(out.raw, {"required-bytes", "required_bytes"});
  const auto allocated_bytes = find_integer(out.raw, {"allocated-bytes", "allocated_bytes"});
  const std::string input_format =
      find_detail(out.raw, {"input-format", "input_format", "format"}).value_or("");

  const bool has_structured_maximum_height =
      out.raw.details.find("maximum-height") != out.raw.details.end() ||
      out.raw.details.find("maximum_height") != out.raw.details.end();
  const bool legacy_nv12_height =
      !has_structured_maximum_height && contains_ci(input_format, "nv12");
  if (legacy_nv12_height && maximum_width.has_value() && maximum_height.has_value() &&
      (*maximum_height * 2) % 3 == 0 && (*maximum_height * 2) / 3 == *maximum_width) {
    maximum_height = (*maximum_height * 2) / 3;
  }

  std::string actual = dimensions(actual_width, actual_height);
  if (!actual.empty() && !input_format.empty())
    actual += " " + input_format;
  if (!actual.empty() && actual_stride.has_value())
    actual += " (stride " + std::to_string(*actual_stride) + ")";
  add_fact(out, "Input stream", actual);
  add_fact(out, "Configured maximum", dimensions(maximum_width, maximum_height));
  add_fact(out, "Model resize target", dimensions(resize_width, resize_height));
  if (required_bytes.has_value())
    add_fact(out, "Required input bytes", std::to_string(*required_bytes));
  if (allocated_bytes.has_value())
    add_fact(out, "Allocated input bytes", std::to_string(*allocated_bytes));
  if (maximum_stride.has_value() && !maximum_width.has_value())
    add_fact(out, "Maximum stride", std::to_string(*maximum_stride));

  out.explanation =
      "The preprocessing input capacity and model resize target are different settings. "
      "The resize target can remain unchanged when input capacity is increased.";
  out.actions = {
      "Set `ModelOptions.preprocess.input_max_width` and `input_max_height` to cover the "
      "largest resolution the source can produce, then rebuild the pipeline.",
      "Scale the source to the configured maximum or smaller before the model stage.",
  };
  return out;
}

NormalizedDiagnostic axis_out_of_range(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kOptionOutOfRange, "neatargmax.axis_out_of_range",
           "`neatargmax` received an invalid reduction axis.");
  const auto axis = find_integer(out.raw, {"option-value", "option_value", "axis"});
  const auto rank = find_integer(out.raw, {"tensor-rank", "tensor_rank", "rank"});
  if (axis.has_value())
    add_fact(out, "Configured axis", std::to_string(*axis));
  if (rank.has_value()) {
    add_fact(out, "Input rank", std::to_string(*rank));
    if (*rank > 0 && *rank <= 8) {
      add_fact(out, "Valid axis range",
               "-" + std::to_string(*rank) + " through " + std::to_string(*rank - 1));
    }
  }
  out.actions = {"Set `axis` to a valid value for the input tensor rank."};
  return out;
}

NormalizedDiagnostic dtype_missing(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kTensorDtypeMissing, "neatargmax.tensor_dtype_missing",
           "The input tensor does not specify its data type.");
  const auto rank = find_integer(out.raw, {"tensor-rank", "tensor_rank", "rank"});
  if (rank.has_value())
    add_fact(out, "Input rank", std::to_string(*rank));
  out.actions = {
      "Provide the tensor `dtype` or `format` in the upstream tensor contract.",
      "Use a data type supported by `neatargmax`.",
  };
  return out;
}

NormalizedDiagnostic file_not_found(RawGstError raw) {
  NormalizedDiagnostic out = base(std::move(raw), error_codes::kFileNotFound,
                                  "gstreamer.file_not_found", "The input file does not exist.");
  const std::string path =
      find_detail(out.raw, {"source-identity", "source_identity", "path"}).value_or("");
  add_fact(out, "Path", path);
  out.actions = {
      "Correct the file path.",
      "Confirm that the file is present on the DevKit and readable by the application.",
  };
  return out;
}

NormalizedDiagnostic resource_not_found(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kIoOpen, "gstreamer.resource_not_found",
           "The requested resource could not be found.");
  add_fact(out, "Resource",
           find_detail(out.raw, {"source-identity", "source_identity", "location", "model-path",
                                 "model_path", "config-path", "config_path", "path"})
               .value_or(""));
  out.actions = {
      "Verify the resource address, path, and name.",
      "Confirm that the resource exists and is available to the application.",
  };
  return out;
}

NormalizedDiagnostic model_not_found(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kModelNotFound, "gstreamer.model_not_found",
           "The requested model archive does not exist.");
  add_fact(out, "Model",
           find_structured_detail(out.raw, {"model-path", "model_path"}).value_or(""));
  out.actions = {
      "Correct the model archive path.",
      "Confirm that the model archive is installed and readable by the application.",
  };
  return out;
}

bool remote_source(const RawGstError& raw) {
  if (raw.factory_name == "rtspsrc" || contains_ci(raw.factory_name, "http") ||
      contains_ci(raw.factory_name, "soup")) {
    return true;
  }
  const std::string source =
      find_detail(raw, {"source-identity", "source_identity", "location"}).value_or("");
  return contains_ci(source, "rtsp://") || contains_ci(source, "http://") ||
         contains_ci(source, "https://");
}

bool accelerator_plugin_name(const RawGstError& raw) {
  const std::string plugin = find_detail(raw, {"plugin"}).value_or(raw.factory_name);
  const std::string lower = lower_copy(plugin);
  return lower.rfind("neat", 0) == 0 || lower.rfind("sima", 0) == 0;
}

bool dispatcher_specific_context(const RawGstError& raw) {
  return find_detail(raw, {"dispatcher-err", "dispatcher_err", "dispatcher-error",
                           "dispatcher_error", "dispatcher-code", "dispatcher_code",
                           "dispatcher-target", "dispatcher_target"})
      .has_value();
}

bool device_memory_context(const RawGstError& raw) {
  if (accelerator_plugin_name(raw))
    return true;

  const std::string allocator =
      find_detail(raw, {"allocator", "memory-allocator", "memory_allocator", "memory-type",
                        "memory_type", "memory-heap", "memory_heap"})
          .value_or("");
  const std::string text = allocator + " " + combined_raw(raw);
  return contains_ci(text, "device memory") || contains_ci(text, "device-memory") ||
         contains_ci(text, "contiguous memory") || contains_ci(text, "cma") ||
         contains_ci(text, "dmabuf") || contains_ci(text, "dma-buf") ||
         contains_ci(text, "simaaimem") || contains_ci(text, "neatallocator");
}

NormalizedDiagnostic authentication_failed(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kIoOpen, "gstreamer.authentication_failed",
           "The remote source rejected the supplied credentials.");
  add_fact(out, "Source",
           find_detail(out.raw, {"source-identity", "source_identity", "location"}).value_or(""));
  if (const auto status = find_structured_detail(out.raw, {"http-status-code"}))
    add_fact(out, "HTTP status", *status);
  out.actions = {
      "Verify the username, password, token, or other credentials configured for the source.",
      "Confirm that the account is allowed to access the requested stream or resource.",
  };
  return out;
}

NormalizedDiagnostic configuration_invalid(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kIoParse, "gstreamer.configuration_invalid",
           "The reported pipeline stage configuration is invalid.");
  add_fact(out, "Configuration",
           find_detail(out.raw, {"config-path", "config_path", "path"}).value_or(""));
  const std::string reason =
      find_structured_detail(out.raw, {"neat-reason", "neat_reason", "reason"}).value_or("");
  if (safe_production_reason(reason))
    add_fact(out, "Reason", reason);
  out.actions = {
      "Correct the configuration for the reported stage.",
      "Validate the configuration syntax and values before starting the pipeline.",
  };
  return out;
}

NormalizedDiagnostic rtsp_connection_failed(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kRtspConnectionFailed, "gstreamer.rtsp_connection_failed",
           "Neat could not connect to the RTSP source.");
  add_fact(out, "Source",
           find_detail(out.raw, {"source-identity", "source_identity", "location"}).value_or(""));
  out.actions = {
      "Confirm that the RTSP server is running and verify the host, port, and mount path.",
      "Check network reachability from the DevKit.",
      "Verify credentials if the stream requires authentication.",
  };
  return out;
}

NormalizedDiagnostic camera_not_found(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kCameraNotFound, "gstreamer.camera_not_found",
           "The requested camera is not available.");
  std::string camera = quoted_subject(combined_raw(out.raw), "camera named");
  if (camera.empty())
    camera =
        find_detail(out.raw, {"source-identity", "source_identity", "camera-name"}).value_or("");
  add_fact(out, "Requested camera", camera);
  out.actions = {
      "List the cameras available on the DevKit and pass one of the reported names.",
      "Remove the explicit camera name to use the default camera.",
  };
  return out;
}

// Keeps kMediaCaps, this failure's code before it got its own diagnostic.
NormalizedDiagnostic camera_configuration_unsupported(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kMediaCaps, "gstreamer.camera_configuration_unsupported",
           "The camera cannot produce the requested resolution or format.");
  add_fact(
      out, "Camera",
      find_detail(out.raw, {"source-identity", "source_identity", "camera-name"}).value_or(""));
  add_fact(out, "Requested caps",
           find_detail(out.raw, {"requested-caps", "requested_caps"}).value_or(""));
  out.actions = {
      "Request a resolution and pixel format the camera offers. libcamerasrc reports an "
      "unsupported resolution and an unsupported format with this same error.",
      "For a camera-to-model graph, capture at a supported resolution and let model-managed CVU "
      "preprocessing resize it for inference.",
      "For other graphs, capture at a supported resolution and add a VideoScale Node followed by "
      "a CapsRaw caps filter.",
  };
  return out;
}

NormalizedDiagnostic invalid_h264(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kInvalidH264Stream, "gstreamer.invalid_h264_stream",
           "No valid H.264 frames were found in the input.");
  out.actions = {
      "Confirm that the source contains H.264 video and is not empty or truncated.",
      "Use decoder settings that match the source codec.",
  };
  return out;
}

NormalizedDiagnostic plugin_missing(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kPluginMissing, "gstreamer.plugin_missing",
           "A required GStreamer element is not installed, or a required codec plugin is missing.");
  std::string component =
      find_detail(out.raw, {"missing-plugin", "missing_plugin", "element", "codec"}).value_or("");
  if (component.empty())
    component = quoted_subject(combined_raw(out.raw), "no element");
  add_fact(out, "Missing component", component);
  out.actions = {
      "Install the package that provides the missing element or codec, or use an available "
      "alternative.",
      "Check element availability with `gst-inspect-1.0 <element>`.",
  };
  return out;
}

NormalizedDiagnostic device_memory_exhausted(RawGstError raw) {
  NormalizedDiagnostic out = base(
      std::move(raw), error_codes::kDeviceMemoryExhausted, "neatprocesscvu.device_memory_exhausted",
      "There is not enough contiguous device memory to allocate the pipeline buffers.");
  add_fact(out, "Resource", "device DMA/CMA memory");
  const auto required = find_detail(out.raw, {"required-bytes", "required_bytes"});
  const auto available = find_detail(out.raw, {"available-bytes", "available_bytes"});
  if (required.has_value())
    add_fact(out, "Required bytes", *required);
  if (available.has_value())
    add_fact(out, "Available bytes", *available);
  out.actions = {
      "Reduce the number of simultaneous high-resolution streams or reduce an input resolution.",
      "Reduce buffer or queue depth where the application permits it.",
      "Stop other pipelines using device memory.",
  };
  return out;
}

NormalizedDiagnostic memory_allocation_failed(RawGstError raw) {
  NormalizedDiagnostic out = base(std::move(raw), error_codes::kMemoryAllocationFailed,
                                  "gstreamer.memory_allocation_failed",
                                  "The pipeline could not allocate a required memory buffer.");
  add_fact(out, "Allocator", find_detail(out.raw, {"allocator"}).value_or(""));
  add_fact(out, "Reason", sanitize_gst_diagnostic_text(out.raw.message));
  out.actions = {
      "Reduce memory use by lowering the number or resolution of simultaneous streams or by "
      "reducing buffer and queue depth.",
      "Free memory used by other applications or pipelines and retry.",
  };
  return out;
}

NormalizedDiagnostic output_pool_exhausted(RawGstError raw) {
  const std::string plugin = find_detail(raw, {"plugin"}).value_or("gstreamer");
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kOutputPoolExhausted, plugin + ".output_pool_exhausted",
           "The pipeline output pool ran out of available buffers.");
  add_fact(out, "Pool size", find_detail(out.raw, {"pool-size", "pool_size"}).value_or(""));
  add_fact(out, "Buffers in use",
           find_detail(out.raw, {"pool-in-use", "pool_in_use"}).value_or(""));
  out.actions = {
      "Release zero-copy output tensors as soon as processing is complete.",
      "Use owned/copied output when results must be retained.",
      "Reduce the source rate or increase output-pool depth when supported.",
  };
  return out;
}

// Decimal digits that directly follow `marker` in `text`, or empty.
std::string number_after(const std::string& text, std::string_view marker) {
  const std::size_t at = text.find(marker);
  if (at == std::string::npos)
    return {};
  std::size_t begin = at + marker.size();
  std::size_t end = begin;
  while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end])))
    ++end;
  return text.substr(begin, end - begin);
}

// neatdecoder warns once, "num-buffers=8 is below the decoder's recommended 22 for this ..." or
// "... below the decoder minimum 9 ...", and keeps the count. Reported against `num_buffers`.
NormalizedDiagnostic decoder_output_pool_below_recommendation(RawGstError raw) {
  const std::string text = combined_raw(raw);
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kOptionOutOfRange, kDecoderOutputPoolBelowRecommendationId,
           "num_buffers is below the decoded-output buffers this stream needs, so the decoder "
           "stops before its first frame.");
  const std::string count = number_after(text, "num-buffers=");
  const std::string needed = number_after(text, "recommended ");
  std::string stream;
  if (const std::size_t at = text.find("for this "); at != std::string::npos) {
    const std::size_t begin = at + 9;
    const std::size_t end = text.find(" stream", begin);
    if (end != std::string::npos && end - begin <= 16)
      stream = text.substr(begin, end - begin);
  }
  add_fact(out, "num_buffers", count);
  add_fact(out, "Buffers the stream needs", needed);
  add_fact(out, "Stream", stream);
  if (const auto stalled = find_detail(out.raw, {"stalled-ms", "stalled_ms"}); stalled.has_value())
    add_fact(out, "No decoded frame for", *stalled + " ms");
  out.actions = {
      "Leave `num_buffers` unset (-1) on `SimaDecodeOptions` or `RtspDecodedInputOptions` so the "
      "decoder sizes its output pool from the stream's level.",
      "To cap memory, set `num_buffers` to at least " +
          (needed.empty() ? std::string("the count above") : needed) +
          ": the H.264 level's decoded picture buffer plus the pictures the decoder keeps in "
          "flight.",
  };
  return out;
}

NormalizedDiagnostic dispatcher_unavailable(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kDispatcherUnavailable, "neat.dispatcher_unavailable",
           "The accelerator runtime is not available.");
  add_fact(
      out, "Target",
      find_detail(out.raw, {"dispatcher-target", "dispatcher_target", "run_target"}).value_or(""));
  out.actions = {
      "Confirm that the application is running on a compatible DevKit.",
      "Stop other workloads that may exclusively own the accelerator and retry the pipeline.",
  };
  return out;
}

NormalizedDiagnostic accelerator_failed(RawGstError raw) {
  NormalizedDiagnostic out = base(std::move(raw), error_codes::kAcceleratorExecutionFailed,
                                  "neat.accelerator_execution_failed",
                                  "The accelerator could not execute this model stage.");
  add_fact(
      out, "Target",
      find_detail(out.raw, {"dispatcher-target", "dispatcher_target", "run_target"}).value_or(""));
  add_fact(out, "Frame", find_detail(out.raw, {"frame-id", "frame_id"}).value_or(""));
  out.actions = {
      "Stop and restart the pipeline.",
      "Reduce concurrent accelerator workloads and retry this model stage.",
  };
  return out;
}

NormalizedDiagnostic media_caps(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kMediaCaps, "gstreamer.caps_incompatible",
           "Two connected pipeline stages require incompatible media caps.");
  add_fact(out, "Upstream caps",
           find_detail(out.raw, {"input-caps", "input_caps", "upstream-caps"}).value_or(""));
  add_fact(out, "Downstream caps",
           find_detail(out.raw, {"output-caps", "output_caps", "downstream-caps"}).value_or(""));
  out.actions = {
      "Configure both stages to use compatible formats, resolutions, and frame rates.",
      "Insert the appropriate video conversion, scaling, or rate-conversion stage.",
  };
  // Only Neat's decoder is known to refuse 0/1; another decoder may refuse for another reason.
  if (out.raw.decoder_input_rate_missing == RawGstError::MissingRate::zero &&
      out.raw.factory_name == "neatdecoder") {
    out.actions.insert(out.actions.begin(),
                       "The stream declares no frame rate. Set source_fps on the input group, or "
                       "add EncodedCapsFixup with fallback_fps in front of the decoder.");
  } else if (out.raw.decoder_input_rate_missing != RawGstError::MissingRate::none) {
    out.actions.insert(out.actions.begin(),
                       "The stream declares no frame rate. If your decoder requires a frame rate, "
                       "set source_fps on the input group, or add EncodedCapsFixup with "
                       "fallback_fps in front of the decoder.");
  }
  return out;
}

NormalizedDiagnostic media_format(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kMediaFormat, "gstreamer.media_format_incompatible",
           "A pipeline stage received a media format it does not support.");
  add_fact(out, "Expected format",
           find_detail(out.raw, {"expected-format", "expected_format"}).value_or(""));
  add_fact(out, "Received format",
           find_detail(out.raw, {"received-format", "received_format", "actual-format",
                                 "actual_format", "format"})
               .value_or(""));
  out.actions = {
      "Configure the connected stages to use a supported media format.",
      "Add an explicit media-format conversion stage when the formats differ.",
  };
  return out;
}

NormalizedDiagnostic buffer_too_small(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kBufferTooSmall, "neat.buffer_too_small",
           "An input buffer is smaller than the frame or tensor contract requires.");
  add_fact(out, "Required bytes",
           find_detail(out.raw, {"required-bytes", "required_bytes", "required"}).value_or(""));
  add_fact(out, "Available bytes",
           find_detail(out.raw, {"actual-bytes", "actual_bytes", "actual"}).value_or(""));
  out.actions = {
      "Correct the upstream frame/tensor dimensions and stride metadata.",
      "Allocate a buffer large enough for the declared payload.",
  };
  return out;
}

std::string tensor_contract_summary(const RawGstError& raw, bool expected) {
  const std::string shape =
      find_detail(raw,
                  expected
                      ? std::initializer_list<std::string_view>{"expected-shape", "expected_shape"}
                      : std::initializer_list<std::string_view>{"received-shape", "received_shape",
                                                                "actual-shape", "actual_shape"})
          .value_or("");
  const std::string dtype =
      find_detail(raw,
                  expected
                      ? std::initializer_list<std::string_view>{"expected-dtype", "expected_dtype"}
                      : std::initializer_list<std::string_view>{"received-dtype", "received_dtype",
                                                                "actual-dtype", "actual_dtype"})
          .value_or("");
  const std::string layout =
      find_detail(
          raw, expected
                   ? std::initializer_list<std::string_view>{"expected-layout", "expected_layout"}
                   : std::initializer_list<std::string_view>{"received-layout", "received_layout",
                                                             "actual-layout", "actual_layout"})
          .value_or("");
  const std::string bytes =
      find_detail(raw, expected
                           ? std::initializer_list<std::string_view>{"required-bytes",
                                                                     "required_bytes", "required"}
                           : std::initializer_list<std::string_view>{"actual-bytes", "actual_bytes",
                                                                     "actual"})
          .value_or("");

  std::string summary;
  if (!shape.empty())
    summary = "shape " + shape;
  if (!layout.empty()) {
    if (!summary.empty())
      summary += ", ";
    summary += "layout " + layout;
  }
  if (!dtype.empty()) {
    if (!summary.empty())
      summary += ", ";
    summary += "type " + dtype;
  }
  if (!bytes.empty()) {
    if (!summary.empty())
      summary += " (" + bytes + " bytes)";
    else
      summary = bytes + " bytes";
  }
  return summary;
}

NormalizedDiagnostic input_contract_mismatch(RawGstError raw) {
  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kInputShape, "neatprocesscvu.input_contract_mismatch",
           "The input tensor does not match the expected input contract.");
  std::string input =
      find_detail(out.raw, {"input-name", "input_name", "graph-input"}).value_or("");
  if (input.empty())
    input = quoted_subject(combined_raw(out.raw), "Direct graph input");
  add_fact(out, "Input tensor", input);
  add_fact(out, "Expected input", tensor_contract_summary(out.raw, true));
  add_fact(out, "Received input", tensor_contract_summary(out.raw, false));
  out.actions = {
      "Provide an input tensor with the expected shape and data type shown above.",
      "For model input, configure the expected preprocessing input through `Model::Options` "
      "(C++) or `ModelOptions` (Python).",
  };
  return out;
}

} // namespace

namespace {

RawGstError parse_gst_error_or_warning_message(GstMessage* message) {
  RawGstError out;
  out.wall_time_us = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  if (!message)
    return out;
  const bool warning = GST_MESSAGE_TYPE(message) == GST_MESSAGE_WARNING;

  if (GST_MESSAGE_SRC(message) && GST_IS_OBJECT(GST_MESSAGE_SRC(message))) {
    const char* source_name = GST_OBJECT_NAME(GST_MESSAGE_SRC(message));
    out.source_name = redact_gst_credentials(source_name ? source_name : "");
    if (GST_IS_ELEMENT(GST_MESSAGE_SRC(message))) {
      GstElementFactory* factory = gst_element_get_factory(GST_ELEMENT(GST_MESSAGE_SRC(message)));
      if (factory) {
        const char* factory_name = gst_plugin_feature_get_name(GST_PLUGIN_FEATURE(factory));
        out.factory_name = factory_name ? factory_name : "";
      }
      if (out.factory_name == "filesrc" || out.factory_name == "rtspsrc" ||
          out.factory_name == "souphttpsrc") {
        const std::string location =
            readable_string_property(G_OBJECT(GST_MESSAGE_SRC(message)), "location");
        if (!location.empty())
          out.details.emplace("source-identity", location);
      } else if (out.factory_name == "multipartdemux") {
        std::string boundary =
            readable_string_property(G_OBJECT(GST_MESSAGE_SRC(message)), "boundary");
        if (!boundary.empty())
          out.details.emplace("boundary", std::move(boundary));
      } else if (out.factory_name == "libcamerasrc") {
        std::string camera =
            readable_string_property(G_OBJECT(GST_MESSAGE_SRC(message)), "camera-name");
        if (camera.empty())
          camera = readable_string_property(G_OBJECT(GST_MESSAGE_SRC(message)), "camera");
        if (!camera.empty())
          out.details.emplace("source-identity", std::move(camera));
        std::string requested = requested_src_caps(GST_ELEMENT(GST_MESSAGE_SRC(message)));
        if (!requested.empty())
          out.details.emplace("requested-caps", std::move(requested));
      }
    }
  }

  GError* error = nullptr;
  gchar* debug = nullptr;
  if (warning)
    gst_message_parse_warning(message, &error, &debug);
  else
    gst_message_parse_error(message, &error, &debug);
  if (error) {
    const char* domain = g_quark_to_string(error->domain);
    out.domain_name = domain ? domain : "";
    out.code = error->code;
    out.message = truncate(error->message ? error->message : "");
    g_error_free(error);
  }
  out.debug = truncate(debug ? debug : "");
  g_free(debug);

  const GstStructure* details = nullptr;
  const GstStructure* supported = nullptr;
  if (warning)
    gst_message_parse_warning_details(message, &details);
  else
    gst_message_parse_error_details(message, &details);
  if (details) {
    // The named Neat wire format is versioned. Unknown or unversioned payloads from that
    // namespace must not be interpreted as a contract we understand; retaining the ordinary
    // GError/debug fields lets classification fall back safely. Other structure names predate
    // the versioned contract and remain readable for backward compatibility.
    constexpr guint kSupportedNeatErrorSchemaVersion = 1U;
    guint schema_version = 0U;
    const bool versioned_neat_details =
        g_strcmp0(gst_structure_get_name(details), "simaai-neat-error") == 0;
    const bool supported_details =
        !versioned_neat_details ||
        (gst_structure_get_uint(details, "neat-schema-version", &schema_version) &&
         schema_version == kSupportedNeatErrorSchemaVersion);
    supported = supported_details ? details : nullptr;
    const int fields = supported_details ? gst_structure_n_fields(details) : 0;
    for (int i = 0; i < fields; ++i) {
      const char* name = gst_structure_nth_field_name(details, i);
      if (!name)
        continue;
      const std::string value =
          sensitive_detail_name(name)
              ? "<redacted>"
              : truncate(value_to_string(gst_structure_get_value(details, name)));
      out.details.emplace(name, value);
    }
  }

  // The refused caps, in this order: the plugin's structured details, the pad that feeds the
  // element (read while the bus is drained), caps named in the plugin's debug text.
  if (GST_MESSAGE_SRC(message) && GST_IS_ELEMENT(GST_MESSAGE_SRC(message))) {
    GstElement* element = GST_ELEMENT(GST_MESSAGE_SRC(message));
    GstCaps* caps = reported_input_caps(supported);
    if (!caps && (caps = upstream_peer_caps(element)) &&
        !find_structured_detail(out, {"input-caps", "input_caps", "upstream-caps"})) {
      std::string summary = caps_summary(caps);
      if (!summary.empty())
        out.details.insert_or_assign("upstream-caps", std::move(summary));
    }
    if (!caps) {
      if (const auto text = find_detail(out, {"input-caps", "input_caps", "upstream-caps"}))
        caps = gst_caps_from_string(text->c_str());
    }
    if (caps) {
      if (is_decoder(gst_element_get_factory(element)))
        out.decoder_input_rate_missing = video_caps_without_rate(caps);
      gst_caps_unref(caps);
    }
  }
  return out;
}

} // namespace

RawGstError parse_gst_error_message(GstMessage* message) {
  return parse_gst_error_or_warning_message(message);
}

RawGstError parse_gst_warning_message(GstMessage* message) {
  return parse_gst_error_or_warning_message(message);
}

std::string redact_gst_credentials(std::string text) {
  return redact_uri_credentials(std::move(text));
}

std::string sanitize_gst_diagnostic_text(std::string text) {
  return truncate(std::move(text), 16384);
}

NormalizedDiagnostic classify_gst_error(RawGstError raw) {
  const std::string text = combined_raw(raw);
  if (raw.factory_name == "souphttpsrc") {
    const bool invalid_url = raw.domain_name == "gst-resource-error-quark" &&
                             raw.code == GST_RESOURCE_ERROR_OPEN_READ &&
                             contains_ci(raw.message, "error parsing url");
    const bool stream_stopped = raw.domain_name == "gst-stream-error-quark" &&
                                raw.code == GST_STREAM_ERROR_FAILED &&
                                contains_ci(raw.debug, "streaming stopped, reason error");

    const auto origin = gst::http_origin(
        find_structured_detail(raw, {"source-identity", "source_identity", "location", "uri"})
            .value_or("")
            .c_str());
    const auto status_text = find_structured_detail(raw, {"http-status-code"});
    guint64 status = 0;
    const bool valid_status = status_text && g_ascii_string_to_unsigned(status_text->c_str(), 10,
                                                                        100, 599, &status, nullptr);
    // Provider text and nested header structures may contain private request/redirect data.
    raw.message.clear();
    raw.debug.clear();
    raw.details.clear();
    if (!origin.empty())
      raw.details.emplace("source-identity", origin);
    if (valid_status)
      raw.details.emplace("http-status-code", std::to_string(status));
    if (raw.domain_name == "gst-resource-error-quark") {
      if (raw.code == GST_RESOURCE_ERROR_NOT_AUTHORIZED)
        return authentication_failed(std::move(raw));
      if (valid_status && status >= 400) {
        auto out = base(std::move(raw), error_codes::kIoOpen, "http.error_response",
                        "The HTTP server returned an error response.");
        add_fact(out, "HTTP status", std::to_string(status));
        add_fact(out, "Source", origin);
        out.actions = {status >= 500 ? "Check the server and retry the request."
                                     : "Check the requested URL and the server's response."};
        return out;
      }
    }
    if (invalid_url || stream_stopped) {
      auto out = base(std::move(raw), error_codes::kIoOpen,
                      invalid_url ? "http.invalid_url" : "http.read_failed",
                      invalid_url ? "The HTTP source URL is invalid."
                                  : "The HTTP stream could not be read.");
      add_fact(out, "Source", origin);
      out.actions = {invalid_url
                         ? "Set the source URL to a complete http:// or https:// address."
                         : "Check the URL, port, and HTTP server availability from the DevKit."};
      return out;
    }
  }
  const std::string diagnostic_id =
      find_detail(raw, {"neat-diagnostic-id", "neat_diagnostic_id", "diagnostic_id"}).value_or("");
  const std::string reason =
      find_structured_detail(raw, {"neat-reason", "neat_reason", "reason"}).value_or("");
  const bool documented_dispatcher_error =
      raw.domain_name == "gst-resource-error-quark" &&
      ((raw.code == GST_RESOURCE_ERROR_BUSY &&
        (accelerator_plugin_name(raw) || dispatcher_specific_context(raw))) ||
       (raw.code == GST_RESOURCE_ERROR_NOT_FOUND && dispatcher_specific_context(raw)));

  if (find_structured_detail(raw, {"neat-diagnostic-id"}) == "neatkernelrunner.failure" &&
      find_structured_detail(raw, {"runtime-category"}).has_value())
    return kernel_runner_failure(std::move(raw));

  if (diagnostic_id == "neatprocesscvu.input_envelope_exceeded" ||
      contains_ci(text, "envelope violation")) {
    return input_capacity(std::move(raw));
  }
  if (diagnostic_id == "neatargmax.axis_out_of_range" ||
      (contains_ci(text, "field=axis") && contains_ci(text, "reason=out_of_range"))) {
    return axis_out_of_range(std::move(raw));
  }
  if (diagnostic_id == "neatargmax.tensor_dtype_missing" ||
      contains_ci(text, "field=dtype|format")) {
    return dtype_missing(std::move(raw));
  }
  if (diagnostic_id == kDecoderOutputPoolBelowRecommendationId ||
      (contains_ci(text, "num-buffers=") && (contains_ci(text, "below the decoder's recommended") ||
                                             contains_ci(text, "below the decoder minimum")))) {
    return decoder_output_pool_below_recommendation(std::move(raw));
  }
  if (diagnostic_id.find("output_pool_exhausted") != std::string::npos ||
      contains_ci(text, "failed to acquire output buffer from pool") ||
      contains_ci(text, "output pool starved")) {
    return output_pool_exhausted(std::move(raw));
  }
  const bool buffer_allocation_failed =
      contains_ci(text, "failed to allocate output buffer pool") ||
      contains_ci(text, "failed to allocate overflow output buffer");
  if (diagnostic_id.find("device_memory_exhausted") != std::string::npos ||
      (buffer_allocation_failed && device_memory_context(raw))) {
    return device_memory_exhausted(std::move(raw));
  }
  if (buffer_allocation_failed)
    return memory_allocation_failed(std::move(raw));
  if (diagnostic_id.find("dispatcher_unavailable") != std::string::npos ||
      contains_ci(text, "unable to get dispatcher") || documented_dispatcher_error) {
    return dispatcher_unavailable(std::move(raw));
  }
  if (diagnostic_id.find("accelerator_execution_failed") != std::string::npos ||
      contains_ci(text, "dispatcher run failed") ||
      contains_ci(text, "dispatcher async run failed")) {
    return accelerator_failed(std::move(raw));
  }
  if (diagnostic_id == "neatprocesscvu.input_contract_mismatch" ||
      (raw.factory_name == "neatprocesscvu" && contains_ci(text, "direct graph input") &&
       contains_ci(text, "segment") && contains_ci(text, "too small"))) {
    return input_contract_mismatch(std::move(raw));
  }
  if (diagnostic_id.find("buffer_too_small") != std::string::npos ||
      contains_ci(text, "buffer is too small") ||
      (contains_ci(text, "segment") && contains_ci(text, "too small"))) {
    return buffer_too_small(std::move(raw));
  }

  if (raw.factory_name == "rtspsrc" && diagnostic_id == "rtsp.video_caps_mismatch") {
    auto out = base(std::move(raw), error_codes::kMediaCaps, diagnostic_id,
                    "The RTSP server does not offer the configured video codec and payload_type.");
    add_fact(out, "Requested", find_structured_detail(out.raw, {"requested"}).value_or(""));
    add_fact(out, "Offered", find_structured_detail(out.raw, {"offered"}).value_or(""));
    out.actions = {"Set codec and payload_type to a video stream offered by the RTSP server."};
    return out;
  }
  if (raw.factory_name == "filesrc" && raw.domain_name == "gst-resource-error-quark" &&
      raw.code == GST_RESOURCE_ERROR_NOT_FOUND) {
    return file_not_found(std::move(raw));
  }
  if (raw.domain_name == "gst-resource-error-quark" &&
      raw.code == GST_RESOURCE_ERROR_NOT_AUTHORIZED && remote_source(raw)) {
    return authentication_failed(std::move(raw));
  }
  if (raw.factory_name == "multipartdemux" && raw.domain_name == "gst-stream-error-quark" &&
      raw.code == GST_STREAM_ERROR_DEMUX &&
      contains_ci(raw.debug, "Boundary not found in the multipart header")) {
    auto out = base(std::move(raw), error_codes::kMediaFormat, "http.multipart_boundary",
                    "The multipart boundary does not match the JPEG stream.");
    add_fact(out, "Boundary", find_detail(out.raw, {"boundary"}).value_or(""));
    out.actions = {
        "Check the server's multipart Content-Type and delimiters. Leave multipart_boundary empty "
        "for automatic detection or set it to the server's boundary."};
    return out;
  }
  if (raw.factory_name == "rtspsrc" &&
      (contains_ci(text, "failed to connect") || contains_ci(text, "could not open resource"))) {
    return rtsp_connection_failed(std::move(raw));
  }
  if ((raw.factory_name == "libcamerasrc" || contains_ci(raw.factory_name, "camera")) &&
      contains_ci(text, "could not find a camera")) {
    return camera_not_found(std::move(raw));
  }
  // libcamerasrc fails negotiation when the camera does not offer the requested size or format.
  if (raw.factory_name == "libcamerasrc" && contains_ci(text, "not-negotiated")) {
    return camera_configuration_unsupported(std::move(raw));
  }
  if (raw.factory_name == "h264parse" && contains_ci(text, "no valid frames")) {
    return invalid_h264(std::move(raw));
  }
  if ((raw.domain_name == "gst-core-error-quark" && raw.code == GST_CORE_ERROR_MISSING_PLUGIN) ||
      (raw.domain_name == "gst-stream-error-quark" &&
       raw.code == GST_STREAM_ERROR_CODEC_NOT_FOUND)) {
    return plugin_missing(std::move(raw));
  }

  if (raw.domain_name == "gst-resource-error-quark") {
    if (raw.code == GST_RESOURCE_ERROR_SETTINGS)
      return configuration_invalid(std::move(raw));
    if (raw.code == GST_RESOURCE_ERROR_NOT_FOUND &&
        find_structured_detail(raw, {"model-path", "model_path"}).has_value()) {
      return model_not_found(std::move(raw));
    }
    if (raw.code == GST_RESOURCE_ERROR_NOT_FOUND)
      return resource_not_found(std::move(raw));
    const bool permission_text = contains_ci(text, "permission denied") ||
                                 contains_ci(text, "operation not permitted") ||
                                 contains_ci(text, "access denied");
    const bool permission_open_error =
        permission_text &&
        (raw.code == GST_RESOURCE_ERROR_OPEN_READ || raw.code == GST_RESOURCE_ERROR_OPEN_WRITE ||
         raw.code == GST_RESOURCE_ERROR_OPEN_READ_WRITE);
    if (raw.code == GST_RESOURCE_ERROR_NOT_AUTHORIZED || permission_open_error) {
      std::string required_access = "access";
      if (raw.code == GST_RESOURCE_ERROR_OPEN_READ)
        required_access = "read";
      else if (raw.code == GST_RESOURCE_ERROR_OPEN_WRITE)
        required_access = "write";
      else if (raw.code == GST_RESOURCE_ERROR_OPEN_READ_WRITE)
        required_access = "read and write";
      NormalizedDiagnostic out =
          base(std::move(raw), error_codes::kPermissionDenied, "gstreamer.permission_denied",
               "The resource could not be opened with the required permissions.");
      add_fact(out, "Required access", required_access);
      out.actions = {
          "Confirm that the application user has " + required_access +
              " permission for the file or device.",
          "Correct the resource permissions and retry.",
      };
      return out;
    }
    if (raw.code == GST_RESOURCE_ERROR_NO_SPACE_LEFT) {
      const bool storage_failure = contains_ci(raw.factory_name, "filesink") ||
                                   contains_ci(raw.factory_name, "splitmuxsink") ||
                                   contains_ci(text, "no space left on device") ||
                                   contains_ci(text, "disk full");
      if (storage_failure) {
        NormalizedDiagnostic out =
            base(std::move(raw), error_codes::kDiskFull, "gstreamer.storage_full",
                 "The output resource does not have enough free space.");
        out.actions = {"Free space on the destination or choose another output location."};
        return out;
      }
      return memory_allocation_failed(std::move(raw));
    }
  }

  if ((raw.domain_name == "gst-core-error-quark" &&
       (raw.code == GST_CORE_ERROR_NEGOTIATION || raw.code == GST_CORE_ERROR_CAPS)) ||
      contains_ci(text, "not-negotiated") || contains_ci(text, "caps negotiation failed")) {
    return media_caps(std::move(raw));
  }
  if (raw.domain_name == "gst-stream-error-quark" && raw.code == GST_STREAM_ERROR_FORMAT) {
    return media_format(std::move(raw));
  }
  // pngparse reports a file that is not a PNG (ImageInputGroup ForcePng) as WRONG_TYPE.
  if (raw.domain_name == "gst-stream-error-quark" &&
      (raw.code == GST_STREAM_ERROR_DECODE ||
       (raw.factory_name == "pngparse" && raw.code == GST_STREAM_ERROR_WRONG_TYPE))) {
    NormalizedDiagnostic out =
        base(std::move(raw), error_codes::kDecodeFailed, "gstreamer.decode_failed",
             "The decoder could not decode the input stream.");
    out.actions = {
        "Confirm that the configured codec matches the input stream.",
        "Check that the encoded data is complete and not corrupted.",
    };
    return out;
  }
  if (raw.domain_name == "gst-stream-error-quark" && raw.code == GST_STREAM_ERROR_ENCODE) {
    NormalizedDiagnostic out =
        base(std::move(raw), error_codes::kEncodeFailed, "gstreamer.encode_failed",
             "The encoder could not encode the input frames.");
    out.actions = {"Verify the encoder format, resolution, and bitrate settings."};
    return out;
  }

  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kRuntimeElementFailed,
           diagnostic_id.empty() ? "gstreamer.unclassified_element_failure" : diagnostic_id,
           "A pipeline stage stopped while processing data.");
  if (safe_production_reason(reason))
    add_fact(out, "Reason", reason);
  out.actions = {
      "Correct the configuration of the reported stage and its upstream input.",
      "Restart the pipeline after correcting the first upstream failure.",
  };
  return out;
}

NormalizedDiagnostic classify_gst_parse_error(const GError* error,
                                              const std::string& pipeline_string) {
  RawGstError raw;
  if (error) {
    const char* domain = g_quark_to_string(error->domain);
    raw.domain_name = domain ? domain : "";
    raw.code = error->code;
    raw.message = truncate(error->message ? error->message : "");
  }
  raw.details["pipeline"] = truncate(pipeline_string);

  if (error && error->domain == GST_PARSE_ERROR) {
    if (error->code == GST_PARSE_ERROR_NO_SUCH_ELEMENT) {
      return plugin_missing(std::move(raw));
    }
    if (error->code == GST_PARSE_ERROR_NO_SUCH_PROPERTY ||
        error->code == GST_PARSE_ERROR_COULD_NOT_SET_PROPERTY) {
      NormalizedDiagnostic out =
          base(std::move(raw), error_codes::kPropertyInvalid, "gstreamer.property_invalid",
               "A GStreamer element property is unknown or invalid.");
      out.actions = {"Correct the property name/value using `gst-inspect-1.0 <element>`."};
      return out;
    }
    if (error->code == GST_PARSE_ERROR_SYNTAX) {
      NormalizedDiagnostic out =
          base(std::move(raw), error_codes::kPipelineSyntax, "gstreamer.pipeline_syntax",
               "The custom GStreamer pipeline fragment contains invalid syntax.");
      out.actions = {
          "Correct the fragment syntax.",
          "Validate the fragment with `gst-launch-1.0` before adding it to the graph.",
      };
      return out;
    }
  }

  NormalizedDiagnostic out =
      base(std::move(raw), error_codes::kParseLaunch, "gstreamer.parse_launch_failed",
           "GStreamer could not build the generated pipeline.");
  out.actions = {
      "Check the custom pipeline fragment and the properties of its elements.",
      "Verify that every required GStreamer plugin is installed.",
  };
  return out;
}

std::string render_diagnostic_body(const NormalizedDiagnostic& diagnostic,
                                   bool include_debug_details) {
  std::ostringstream out;
  out << diagnostic.title;
  if (!diagnostic.stage.empty())
    out << "\n\nStage: " << diagnostic.stage;
  if (!diagnostic.source.empty())
    out << "\nSource: " << diagnostic.source;
  for (const DiagnosticFact& fact : diagnostic.facts) {
    if (!fact.label.empty() && !fact.value.empty())
      out << "\n" << fact.label << ": " << fact.value;
  }
  if (!diagnostic.explanation.empty())
    out << "\n\n" << diagnostic.explanation;
  if (!diagnostic.actions.empty()) {
    out << "\n\nHow to fix:";
    for (const std::string& action : diagnostic.actions)
      out << "\n- " << action;
  }
  if (!diagnostic.diagnostic_id.empty())
    out << "\n\nDiagnostic ID: " << diagnostic.diagnostic_id;

  if (include_debug_details) {
    out << "\n\nTechnical details:";
    if (!diagnostic.raw.domain_name.empty())
      out << "\nGStreamer error: " << diagnostic.raw.domain_name << "/" << diagnostic.raw.code;
    if (!diagnostic.raw.factory_name.empty())
      out << "\nElement factory: " << diagnostic.raw.factory_name;
    if (!diagnostic.raw.message.empty())
      out << "\nMessage: " << diagnostic.raw.message;
    if (!diagnostic.raw.debug.empty())
      out << "\nDebug: " << diagnostic.raw.debug;
    for (const auto& [key, value] : diagnostic.raw.details) {
      if (key == "pipeline")
        continue;
      out << "\n" << key << ": " << value;
    }
  }
  // This is the final boundary for both the default exception text and optional verbose
  // GStreamer context. Keep it defensive even though capture paths redact known raw fields.
  return redact_gst_credentials(out.str());
}

int diagnostic_priority(const NormalizedDiagnostic& diagnostic) {
  if (find_detail(diagnostic.raw, {"neat-diagnostic-id", "neat_diagnostic_id", "diagnostic_id"})
          .has_value()) {
    return 200;
  }

  // A generic flow failure propagated to the source must yield to a specific stage error.
  if (diagnostic.diagnostic_id == "http.read_failed")
    return 20;

  if (diagnostic.error_code.rfind("resource.", 0) == 0 ||
      diagnostic.error_code.rfind("io.", 0) == 0 || diagnostic.error_code.rfind("codec.", 0) == 0 ||
      diagnostic.error_code.rfind("infra.", 0) == 0) {
    return 160;
  }
  if (diagnostic.error_code == error_codes::kInputCapacity ||
      diagnostic.error_code == error_codes::kInputShape ||
      diagnostic.error_code == error_codes::kTensorDtypeMissing ||
      diagnostic.error_code == error_codes::kOptionOutOfRange ||
      diagnostic.error_code == error_codes::kBufferTooSmall) {
    return 150;
  }
  if (diagnostic.error_code == error_codes::kMediaCaps)
    return 80;
  if (diagnostic.diagnostic_id.rfind("gstreamer.unclassified", 0) != 0 &&
      diagnostic.diagnostic_id.rfind("gstreamer.parse_launch_failed", 0) != 0) {
    return 100;
  }
  return 10;
}

} // namespace simaai::neat::pipeline_internal
