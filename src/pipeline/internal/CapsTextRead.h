#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

// The media type of a caps string (the name of its first structure) as gst_caps_from_string reads
// it, and whether the caps are fixed, worked out without GStreamer, for a process on the Dataflow
// backend: "" when GStreamer would not parse the string (or parses ANY, EMPTY or NONE). The grammar
// is GStreamer's: structures separated by ';', each a name (a letter, then letters, digits and
// /-_.:+, or a quoted string), optional caps features in parentheses, then ", field=value" pairs;
// a value optionally typed "(type)", then a list {..}, an array <..>, a range [..], a quoted
// string or a word of letters, digits and _-+/:. A typed value must read as its type (the int,
// uint, float, double, boolean, fraction, bitmask and string families, by GStreamer's names and
// short names); a range holds two or three numbers of one kind. Compared with gst_caps_from_string
// on every caps-like string literal of Core's sources, tests and docs, every prefix of each, and
// malformed variants (unit_caps_media_type_test).

#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <string>
#include <string_view>

namespace simaai::neat::pipeline_internal {

class CapsTextRead {
public:
  static std::string media_type(std::string_view caps) {
    CapsTextRead in(caps);
    return in.read();
  }
  // Whether the caps are fixed (gst_caps_is_fixed): one structure without a list, a range or the
  // features ANY.
  static bool fixed(std::string_view caps) {
    CapsTextRead in(caps);
    return !in.read().empty() && in.structures_ == 1U && !in.open_;
  }

private:
  explicit CapsTextRead(std::string_view text) : text_(text) {}

  std::string read() {
    if (text_ == "ANY" || text_ == "EMPTY" || text_ == "NONE") {
      return {};
    }
    std::string first;
    for (bool more = true; more;) {
      std::string name;
      if (!structure(&name)) {
        return {};
      }
      if (++structures_ == 1U) {
        first = name;
      }
      gap();
      more = take(';');
      if (more) {
        space();
        if (done()) {
          break; // a trailing ';'
        }
      }
    }
    gap();
    return done() ? first : std::string();
  }

  static bool word_char(char c) {
    const auto u = static_cast<unsigned char>(c);
    return std::isalnum(u) || c == '_' || c == '-' || c == '+' || c == '/' || c == ':' || c == '.';
  }
  bool done() const {
    return at_ >= text_.size();
  }
  char peek() const {
    return done() ? '\0' : text_[at_];
  }
  // Whitespace inside a value.
  void space() {
    while (!done() && std::isspace(static_cast<unsigned char>(text_[at_]))) {
      ++at_;
    }
  }
  // Whitespace between a structure's parts (names, ',', '=', ';'), where GStreamer also skips a
  // backslash that escapes a whitespace character.
  void gap() {
    while (!done()) {
      const auto c = static_cast<unsigned char>(text_[at_]);
      if (std::isspace(c) || (c == '\\' && at_ + 1 < text_.size() &&
                              std::isspace(static_cast<unsigned char>(text_[at_ + 1])))) {
        ++at_;
      } else {
        break;
      }
    }
  }
  bool take(char c) {
    if (peek() != c) {
      return false;
    }
    ++at_;
    return true;
  }
  // A word of letters, digits and _-+/:. (GStreamer's simple string), not empty.
  bool word(std::string* out) {
    const std::size_t start = at_;
    while (!done() && word_char(text_[at_])) {
      ++at_;
    }
    if (out) {
      *out = std::string(text_.substr(start, at_ - start));
    }
    return at_ > start;
  }
  // A double-quoted string, backslash escaping the next character.
  bool quoted(std::string* out) {
    if (!take('"')) {
      return false;
    }
    std::string value;
    while (!done() && text_[at_] != '"') {
      if (text_[at_] == '\\') {
        ++at_;
        if (done()) {
          return false;
        }
      }
      value += text_[at_++];
    }
    if (!take('"')) {
      return false;
    }
    if (out) {
      *out = value;
    }
    return true;
  }
  bool structure(std::string* name) {
    gap();
    if (peek() == '"') {
      if (!quoted(name)) {
        return false;
      }
    } else if (!word(name)) {
      return false;
    }
    // gst_structure_validate_name: a letter, then letters, digits and /-_.:+
    if (name->empty() || !std::isalpha(static_cast<unsigned char>((*name)[0]))) {
      return false;
    }
    for (const char c : *name) {
      if (!std::isalnum(static_cast<unsigned char>(c)) && c != '/' && c != '-' && c != '_' &&
          c != '.' && c != ':' && c != '+') {
        return false;
      }
    }
    if (take('(')) {
      // Caps features, up to ')' or the end (GStreamer reads an unclosed one to the end): none,
      // or features separated by ','.
      const std::size_t close = text_.find(')', at_);
      const std::string_view features =
          text_.substr(at_, close == std::string_view::npos ? std::string_view::npos : close - at_);
      at_ = close == std::string_view::npos ? text_.size() : close + 1;
      open_ = open_ || features == "ANY";
      if (!features.empty()) {
        // Features separated by ',', a backslash taking the next character as it is; spaces may
        // lead a feature, none may be in one (GStreamer judges the space character only).
        std::size_t i = 0;
        for (;;) {
          while (i < features.size() && features[i] == ' ') {
            ++i;
          }
          std::size_t length = 0;
          while (i < features.size() && features[i] != ',') {
            if (features[i] == ' ') {
              return false;
            }
            if (features[i] == '\\' && i + 1 < features.size()) {
              ++i;
              if (features[i] == ' ') {
                return false;
              }
            }
            ++i;
            ++length;
          }
          if (length == 0) {
            return false;
          }
          if (i >= features.size()) {
            break;
          }
          ++i; // the ','
        }
      }
    }
    for (;;) {
      gap();
      if (done() || peek() == ';') {
        return true;
      }
      if (!take(',')) {
        return false;
      }
      gap();
      if (done() || peek() == ';') {
        return true; // a trailing ','
      }
      if (!field()) {
        return false;
      }
    }
  }
  bool field() {
    if (!word(nullptr)) {
      return false;
    }
    gap();
    if (!take('=')) {
      return false;
    }
    return value();
  }
  bool value() {
    space();
    std::string type;
    if (take('(')) {
      space();
      if (!word(&type)) {
        return false;
      }
      space();
      if (!take(')')) {
        return false;
      }
      space();
    }
    open_ = open_ || peek() == '[' || peek() == '{';
    if (take('[')) {
      return items(']', type, true);
    }
    if (take('{')) {
      return items('}', type, false);
    }
    if (take('<')) {
      return items('>', type, false);
    }
    return scalar(type);
  }
  // A quoted string or a word, read as `type` (a quoted one is a string's only).
  bool scalar(const std::string& type) {
    std::string text;
    if (peek() == '"') {
      return quoted(&text) && (type.empty() || is_string(type));
    }
    return word(&text) && reads_as(type, text);
  }
  // The members of a list or an array, up to `close`; a typed one's members are of its type. As
  // GStreamer reads one: a ',' may lead the first member and follow the last, nowhere else.
  bool items(char close, const std::string& type, bool range) {
    if (range) {
      return range_items(type);
    }
    space();
    if (take(close)) {
      return true;
    }
    if (take(',')) {
      space();
      if (take(close)) {
        return true;
      }
    }
    for (;;) {
      space();
      if (type.empty() ? !value() : !scalar(type)) {
        return false;
      }
      space();
      if (take(close)) {
        return true;
      }
      if (!take(',')) {
        return false;
      }
      space();
      if (take(close)) {
        return true;
      }
    }
  }
  // A range [min, max] or [min, max, step]: numbers of one kind, the range's type when it has one
  // (int, double or fraction), else the kind the first reads as.
  bool range_items(const std::string& type) {
    char kind = type.empty() ? '\0' : numeric_kind_of_type(type);
    if (!type.empty() && kind == '\0') {
      return false;
    }
    std::size_t count = 0;
    for (;;) {
      space();
      std::string text;
      if (!word(&text)) {
        return false;
      }
      const char k = kind != '\0'
                         ? (reads_as(type.empty() ? kind_type(kind) : type, text) ? kind : '\0')
                         : numeric_kind(text);
      if (k == '\0' || (kind != '\0' && k != kind)) {
        return false;
      }
      kind = k;
      ++count;
      space();
      if (take(']')) {
        return count == 2U || count == 3U;
      }
      if (!take(',')) {
        return false;
      }
    }
  }
  static char numeric_kind_of_type(const std::string& type) {
    if (is_signed(type) || is_unsigned(type)) {
      return 'i';
    }
    if (is_real(type)) {
      return 'd';
    }
    if (is_fraction(type)) {
      return 'f';
    }
    return '\0';
  }
  static std::string kind_type(char kind) {
    return kind == 'i' ? "int" : kind == 'd' ? "double" : "fraction";
  }
  static char numeric_kind(const std::string& text) {
    if (integer(text, true)) {
      return 'i';
    }
    if (real(text)) {
      return 'd';
    }
    if (text.find('/') != std::string::npos && reads_as("fraction", text)) {
      return 'f';
    }
    return '\0';
  }
  static bool integer(const std::string& s, bool is_signed) {
    if (s.empty()) {
      return false;
    }
    errno = 0;
    char* end = nullptr;
    if (is_signed) {
      (void)std::strtoll(s.c_str(), &end, 0);
    } else {
      (void)std::strtoull(s.c_str(), &end, 0); // a negative one wraps, as GStreamer reads it
    }
    return errno == 0 && end && *end == '\0';
  }
  static bool real(const std::string& s) {
    if (s.empty()) {
      return false;
    }
    char* end = nullptr;
    (void)std::strtod(s.c_str(), &end);
    return end && *end == '\0';
  }
  static bool lower_is(const std::string& s, std::string_view word) {
    if (s.size() != word.size()) {
      return false;
    }
    for (std::size_t i = 0; i < s.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(s[i])) != word[i]) {
        return false;
      }
    }
    return true;
  }
  static bool is_string(const std::string& t) {
    return t == "string" || t == "str" || t == "s" || t == "gchararray";
  }
  static bool is_signed(const std::string& t) {
    return t == "int" || t == "i" || t == "gint" || t == "gint64" || t == "glong";
  }
  static bool is_unsigned(const std::string& t) {
    return t == "uint" || t == "u" || t == "guint" || t == "guint64" || t == "gulong" ||
           t == "guchar";
  }
  static bool is_real(const std::string& t) {
    return t == "float" || t == "f" || t == "gfloat" || t == "double" || t == "d" || t == "gdouble";
  }
  static bool is_fraction(const std::string& t) {
    return t == "fraction" || t == "GstFraction";
  }
  // Whether `text` reads as a value of `type` (empty: untyped, which reads as a string). A type
  // name this reader does not know is refused, as GStreamer refuses one it does not know (it also
  // refuses a value it cannot read of the types it knows and this reader does not model).
  static bool reads_as(const std::string& type, const std::string& text) {
    if (type.empty() || is_string(type)) {
      return true;
    }
    if (is_signed(type)) {
      return integer(text, true);
    }
    if (is_unsigned(type)) {
      return integer(text, false);
    }
    if (type == "bitmask" || type == "GstBitmask") {
      // As GStreamer reads one (a hexadecimal scan): a sign may lead, then a hex digit.
      const std::size_t first = !text.empty() && (text[0] == '+' || text[0] == '-') ? 1U : 0U;
      return first < text.size() && std::isxdigit(static_cast<unsigned char>(text[first]));
    }
    if (is_real(type)) {
      return real(text);
    }
    if (type == "boolean" || type == "bool" || type == "b" || type == "gboolean") {
      for (const char* w : {"true", "false", "yes", "no", "t", "f", "1", "0"}) {
        if (lower_is(text, w)) {
          return true;
        }
      }
      return false;
    }
    if (is_fraction(type)) {
      const std::size_t slash = text.find('/');
      if (slash == std::string::npos) {
        return integer(text, true);
      }
      const std::string denominator = text.substr(slash + 1);
      return integer(text.substr(0, slash), true) && integer(denominator, true) &&
             std::strtoll(denominator.c_str(), nullptr, 0) != 0;
    }
    return false;
  }

  std::string_view text_;
  std::size_t at_ = 0;
  std::size_t structures_ = 0;
  bool open_ = false; // a list, a range or the features ANY was read
};

} // namespace simaai::neat::pipeline_internal
