#include "model/internal/ModelArchiveLoader.h"
#include "pipeline/internal/Utf8Path.h"

#include <nlohmann/json.hpp>

#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <cerrno>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace simaai::neat::internal {
namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

enum class EntryClass { Directory, Json, SharedObject, Elf, Auxiliary };

struct TarEntry {
  std::string raw_path;
  std::string normalized_path;
  char type = '?';
  std::uint64_t size_bytes = 0;
  EntryClass entry_class = EntryClass::Directory;
};

struct ArchiveContents {
  std::vector<TarEntry> entries;
  ModelArchiveManifest manifest;
};

[[noreturn]] void throw_archive(ModelArchiveErrorClass code, const std::string& message);

// Paths cross this loader's interface as UTF-8.
using pipeline_internal::utf8_path;
using pipeline_internal::utf8_string;

// Standard output of a tar process that reads one archive.
struct TarPipe {
  FILE* file = nullptr;
#ifdef _WIN32
  HANDLE process = nullptr;
#endif
};

#ifdef _WIN32
struct HandleCloser {
  void operator()(HANDLE handle) const {
    ::CloseHandle(handle);
  }
};
using UniqueHandle = std::unique_ptr<void, HandleCloser>;

UniqueHandle checked_handle(HANDLE handle) {
  return UniqueHandle(handle == INVALID_HANDLE_VALUE ? nullptr : handle);
}

std::wstring wide_argument(const std::string& value) {
  const int size = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
                                         static_cast<int>(value.size()), nullptr, 0);
  if (!value.empty() && size <= 0) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: tar argument is not valid UTF-8");
  }
  std::wstring wide(static_cast<std::size_t>(size), L'\0');
  ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), static_cast<int>(value.size()),
                        wide.data(), size);
  return wide;
}

// Quotes one argument for the command-line parser of the C runtime.
std::wstring quote_argument(const std::wstring& value) {
  if (!value.empty() && value.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
    return value;
  }
  std::wstring out = L"\"";
  std::size_t backslashes = 0;
  for (const wchar_t ch : value) {
    if (ch == L'\\') {
      ++backslashes;
      continue;
    }
    out.append(ch == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
    out.push_back(ch);
    backslashes = 0;
  }
  out.append(backslashes * 2, L'\\');
  out.push_back(L'"');
  return out;
}

// Starts the tar.exe Windows ships in System32 without a shell or a console window, so that
// programs without a console (pythonw.exe, desktop applications) can load models. The child
// inherits only its three standard handles. Windows tar reads its arguments in the ANSI code
// page, so the archive is its standard input and tar never sees the path.
TarPipe open_tar_pipe(const std::vector<std::string>& options, const std::string& tar_path,
                      const std::vector<std::string>& members) {
  wchar_t directory[MAX_PATH];
  const UINT length = ::GetSystemDirectoryW(directory, MAX_PATH);
  if (length == 0 || length >= MAX_PATH) {
    return {};
  }
  const std::wstring program = std::wstring(directory, length) + L"\\tar.exe";
  std::wstring command_line = quote_argument(program);
  std::vector<std::string> args = options;
  args.emplace_back("-");
  if (!members.empty()) {
    args.emplace_back("--");
    args.insert(args.end(), members.begin(), members.end());
  }
  for (const auto& arg : args) {
    command_line += L' ' + quote_argument(wide_argument(arg));
  }

  SECURITY_ATTRIBUTES inheritable{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
  const UniqueHandle archive =
      checked_handle(::CreateFileW(utf8_path(tar_path).c_str(), GENERIC_READ, FILE_SHARE_READ,
                                   &inheritable, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
  const UniqueHandle discard_errors =
      checked_handle(::CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                   &inheritable, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
  HANDLE read_raw = nullptr;
  HANDLE write_raw = nullptr;
  if (!archive || !discard_errors || !::CreatePipe(&read_raw, &write_raw, &inheritable, 0)) {
    return {};
  }
  UniqueHandle read_end(read_raw);
  const UniqueHandle write_end(write_raw);
  if (!::SetHandleInformation(read_end.get(), HANDLE_FLAG_INHERIT, 0)) {
    return {};
  }

  HANDLE inherited[] = {archive.get(), write_end.get(), discard_errors.get()};
  SIZE_T attribute_bytes = 0;
  ::InitializeProcThreadAttributeList(nullptr, 1, 0, &attribute_bytes);
  std::vector<std::byte> attribute_storage(attribute_bytes);
  auto* attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attribute_storage.data());
  if (attribute_bytes == 0 ||
      !::InitializeProcThreadAttributeList(attributes, 1, 0, &attribute_bytes)) {
    return {};
  }
  STARTUPINFOEXW startup{};
  startup.StartupInfo.cb = sizeof(startup);
  startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
  startup.StartupInfo.hStdInput = archive.get();
  startup.StartupInfo.hStdOutput = write_end.get();
  startup.StartupInfo.hStdError = discard_errors.get();
  startup.lpAttributeList = attributes;
  PROCESS_INFORMATION process{};
  const bool started =
      ::UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                  sizeof(inherited), nullptr, nullptr) &&
      ::CreateProcessW(program.c_str(), command_line.data(), nullptr, nullptr, TRUE,
                       CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr,
                       &startup.StartupInfo, &process);
  ::DeleteProcThreadAttributeList(attributes);
  if (!started) {
    return {};
  }
  ::CloseHandle(process.hThread);

  const int fd = ::_open_osfhandle(reinterpret_cast<intptr_t>(read_end.get()), _O_RDONLY);
  FILE* file = fd == -1 ? nullptr : ::_fdopen(fd, "rb");
  if (fd != -1) {
    read_end.release(); // owned by fd, then by file
  }
  if (!file) {
    if (fd != -1) {
      ::_close(fd);
    }
    ::TerminateProcess(process.hProcess, 1);
    ::WaitForSingleObject(process.hProcess, INFINITE);
    ::CloseHandle(process.hProcess);
    return {};
  }
  return {file, process.hProcess};
}

// Returns tar's exit status after it has written everything or seen its output closed.
int close_tar_pipe(TarPipe& pipe) {
  ::fclose(pipe.file);
  DWORD exit_code = 1;
  if (::WaitForSingleObject(pipe.process, INFINITE) != WAIT_OBJECT_0 ||
      !::GetExitCodeProcess(pipe.process, &exit_code)) {
    exit_code = 1;
  }
  ::CloseHandle(pipe.process);
  return static_cast<int>(exit_code);
}
#else
std::string shell_quote(const std::string& value) {
  std::string out = "'";
  for (char c : value) {
    if (c == '\'') {
      out += "'\\''";
    } else {
      out.push_back(c);
    }
  }
  out += "'";
  return out;
}

TarPipe open_tar_pipe(const std::vector<std::string>& options, const std::string& tar_path,
                      const std::vector<std::string>& members) {
  std::string command = "tar";
  for (const auto& option : options) {
    command += ' ' + option;
  }
  command += ' ' + shell_quote(tar_path);
  if (!members.empty()) {
    command += " --";
    for (const auto& member : members) {
      command += ' ' + shell_quote(member);
    }
  }
  command += " 2>/dev/null";
  return {::popen(command.c_str(), "r")};
}

int close_tar_pipe(TarPipe& pipe) {
  return ::pclose(pipe.file);
}
#endif

FILE* open_archive_file(const std::string& path) {
#ifdef _WIN32
  return ::_wfopen(utf8_path(path).wstring().c_str(), L"rb");
#else
  return ::fopen(path.c_str(), "rb");
#endif
}

bool parse_uint64(const std::string& s, std::uint64_t* out) {
  if (!out || s.empty())
    return false;
  std::uint64_t value = 0;
  for (char c : s) {
    if (c < '0' || c > '9')
      return false;
    const std::uint64_t digit = static_cast<std::uint64_t>(c - '0');
    if (value > (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL) {
      return false;
    }
    value = value * 10ULL + digit;
  }
  *out = value;
  return true;
}

std::string strip_suffix(std::string value, const std::string& suffix) {
  if (value.size() < suffix.size())
    return value;
  if (value.compare(value.size() - suffix.size(), suffix.size(), suffix) != 0)
    return value;
  value.resize(value.size() - suffix.size());
  return value;
}

std::string package_name_from_archive(const fs::path& archive_path) {
  std::string name = utf8_string(archive_path.filename());
  name = strip_suffix(name, ".tar.gz");
  if (name.empty()) {
    name = "package";
  }
  return name;
}

[[noreturn]] void throw_archive(ModelArchiveErrorClass code, const std::string& message) {
  throw ModelArchiveError(code, message);
}

std::string physical_package_leaf(const ModelArchiveManifest& manifest,
                                  const ModelArchiveLoaderOptions& opt) {
  if (opt.physical_package_leaf.empty()) {
    return manifest.package_name;
  }
  const std::string& leaf = opt.physical_package_leaf;
  if (leaf == "." || leaf == ".." || std::any_of(leaf.begin(), leaf.end(), [](char c) {
        return c == '/' || c == '\\' || c == '\0';
      })) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: physical package leaf must be one path component");
  }
  return leaf;
}

bool has_canonical_archive_extension(std::string_view path) {
  constexpr std::string_view suffix = ".tar.gz";
  return path.size() >= suffix.size() && path.substr(path.size() - suffix.size()) == suffix;
}

bool output_space_check_enabled() {
  const char* raw = std::getenv("SIMA_NEAT_SPACE_CHECK");
  if (!raw || !*raw)
    return true;
  return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "false") != 0 &&
         std::strcmp(raw, "FALSE") != 0 && std::strcmp(raw, "off") != 0 &&
         std::strcmp(raw, "OFF") != 0;
}

std::string format_bytes(std::uint64_t bytes) {
  std::ostringstream oss;
  constexpr double kMiB = 1024.0 * 1024.0;
  constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
  if (bytes >= static_cast<std::uint64_t>(kGiB)) {
    oss << bytes << " bytes (" << (static_cast<double>(bytes) / kGiB) << " GiB)";
  } else if (bytes >= static_cast<std::uint64_t>(kMiB)) {
    oss << bytes << " bytes (" << (static_cast<double>(bytes) / kMiB) << " MiB)";
  } else {
    oss << bytes << " bytes";
  }
  return oss.str();
}

bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t* out) {
  if (!out)
    return false;
  if (a > std::numeric_limits<std::uint64_t>::max() - b)
    return false;
  *out = a + b;
  return true;
}

std::vector<std::string> tar_list_verbose(const std::string& tar_path) {
#ifdef _WIN32
  // Windows ships libarchive's bsdtar, whose verbose listing does not support
  // GNU tar's --full-time option and includes separate link-count/owner/group
  // fields. Keep numeric owners for deterministic parsing across localized
  // account names.
  TarPipe pipe = open_tar_pipe({"--numeric-owner", "-tvf"}, tar_path, {});
#else
  TarPipe pipe = open_tar_pipe({"--numeric-owner", "--full-time", "-tvf"}, tar_path, {});
#endif
  if (!pipe.file) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to open tar listing pipe");
  }

  std::vector<std::string> lines;
  char buffer[4096];
  while (::fgets(buffer, sizeof(buffer), pipe.file) != nullptr) {
    lines.emplace_back(buffer);
  }

  const int rc = close_tar_pipe(pipe);
  if (rc != 0) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: tar listing failed for " + tar_path);
  }
  return lines;
}

std::string trim(std::string s) {
  std::size_t b = 0;
  while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b])))
    ++b;
  std::size_t e = s.size();
  while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1])))
    --e;
  return s.substr(b, e - b);
}

bool is_valid_utf8(const std::string& text) {
  std::size_t i = 0;
  while (i < text.size()) {
    const unsigned char c = static_cast<unsigned char>(text[i]);
    if (c <= 0x7F) {
      ++i;
      continue;
    }

    std::size_t need = 0;
    std::uint32_t code = 0;
    std::uint32_t min_value = 0;
    if (c >= 0xC2 && c <= 0xDF) {
      need = 1;
      code = c & 0x1FU;
      min_value = 0x80U;
    } else if (c >= 0xE0 && c <= 0xEF) {
      need = 2;
      code = c & 0x0FU;
      min_value = 0x800U;
    } else if (c >= 0xF0 && c <= 0xF4) {
      need = 3;
      code = c & 0x07U;
      min_value = 0x10000U;
    } else {
      return false;
    }

    if (i + need >= text.size())
      return false;
    for (std::size_t k = 0; k < need; ++k) {
      const unsigned char cc = static_cast<unsigned char>(text[i + 1 + k]);
      if ((cc & 0xC0U) != 0x80U)
        return false;
      code = (code << 6U) | static_cast<std::uint32_t>(cc & 0x3FU);
    }

    if (code < min_value)
      return false; // overlong
    if (code >= 0xD800U && code <= 0xDFFFU)
      return false; // surrogate
    if (code > 0x10FFFFU)
      return false;
    i += need + 1;
  }
  return true;
}

bool contains_utf8_sequence(const std::string& text, const char* seq) {
  return text.find(seq) != std::string::npos;
}

bool contains_tar_octal_escape(const std::string& path) {
  if (path.size() < 4)
    return false;
  for (std::size_t i = 0; i + 3 < path.size(); ++i) {
    if (path[i] != '\\')
      continue;
    const bool d0 = (path[i + 1] >= '0' && path[i + 1] <= '7');
    const bool d1 = (path[i + 2] >= '0' && path[i + 2] <= '7');
    const bool d2 = (path[i + 3] >= '0' && path[i + 3] <= '7');
    if (d0 && d1 && d2)
      return true;
  }
  return false;
}

void replace_utf8_sequence(std::string& text, const char* seq, char replacement) {
  const std::string needle(seq);
  for (;;) {
    const std::size_t pos = text.find(needle);
    if (pos == std::string::npos)
      break;
    text.replace(pos, needle.size(), std::string(1, replacement));
  }
}

void normalize_unicode_path_confusables(std::string& path, const ModelArchiveLoaderOptions& opt) {
  struct Utf8Confusable {
    const char* bytes;
    char normalized;
    const char* label;
  };
  static const Utf8Confusable kConfusables[] = {
      {"\xEF\xBC\x8F", '/', "fullwidth slash U+FF0F"},
      {"\xE2\x88\x95", '/', "division slash U+2215"},
      {"\xEF\xBC\xBC", '\\', "fullwidth backslash U+FF3C"},
      {"\xEF\xBC\x8E", '.', "fullwidth dot U+FF0E"},
      {"\xE2\x80\xA4", '.', "dot leader U+2024"},
      {"\xEF\xB9\x92", '.', "small full stop U+FE52"},
  };

  for (const auto& c : kConfusables) {
    if (!contains_utf8_sequence(path, c.bytes))
      continue;
    if (opt.reject_unicode_path_confusables) {
      throw_archive(ModelArchiveErrorClass::PathTraversal,
                    std::string("path_traversal: unicode path confusable detected (") + c.label +
                        ")");
    }
    replace_utf8_sequence(path, c.bytes, c.normalized);
  }
}

std::string normalize_entry_path(const std::string& raw_path,
                                 const ModelArchiveLoaderOptions& opt) {
  if (raw_path.empty()) {
    throw_archive(ModelArchiveErrorClass::PathTraversal,
                  "path_traversal: empty archive entry path");
  }

  if (opt.reject_invalid_utf8_paths && contains_tar_octal_escape(raw_path)) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: archive entry path contains escaped non-UTF8 bytes");
  }

  if (opt.reject_invalid_utf8_paths && !is_valid_utf8(raw_path)) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: archive entry path is not valid UTF-8");
  }

  std::string normalized = raw_path;
  normalize_unicode_path_confusables(normalized, opt);
  for (char& c : normalized) {
    if (c == '\\')
      c = '/';
  }

  while (normalized.rfind("./", 0) == 0) {
    normalized.erase(0, 2);
  }

  if (normalized.empty()) {
    if (raw_path == "." || raw_path == "./") {
      return ".";
    }
    throw_archive(ModelArchiveErrorClass::PathTraversal,
                  "path_traversal: empty normalized archive entry path");
  }
  if (normalized.front() == '/') {
    throw_archive(ModelArchiveErrorClass::PathTraversal,
                  "path_traversal: absolute archive path is forbidden: " + raw_path);
  }

  if (normalized.size() >= 2 && std::isalpha(static_cast<unsigned char>(normalized[0])) &&
      normalized[1] == ':') {
    throw_archive(ModelArchiveErrorClass::PathTraversal,
                  "path_traversal: drive-prefixed archive path is forbidden: " + raw_path);
  }

  std::stringstream ss(normalized);
  std::string segment;
  while (std::getline(ss, segment, '/')) {
    if (segment.empty() || segment == ".")
      continue;
    if (segment == "..") {
      throw_archive(ModelArchiveErrorClass::PathTraversal,
                    "path_traversal: parent traversal segment forbidden: " + raw_path);
    }
  }

  return normalized;
}

EntryClass classify_entry(char type, const std::string& normalized_path,
                          bool reject_unsupported_file_types) {
  if (type == 'd') {
    return EntryClass::Directory;
  }
  if (type == 'l' || type == 'h') {
    throw_archive(ModelArchiveErrorClass::PathTraversal,
                  "path_traversal: link entries are forbidden: " + normalized_path);
  }
  if (type != '-') {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: unsupported tar entry type for " + normalized_path);
  }

  const std::string ext = fs::path(normalized_path).extension().string();
  if (ext == ".json")
    return EntryClass::Json;
  if (ext == ".so")
    return EntryClass::SharedObject;
  if (ext == ".elf")
    return EntryClass::Elf;
  if (ext == ".yaml" || ext == ".yml")
    return EntryClass::Auxiliary;

  if (reject_unsupported_file_types) {
    throw_archive(ModelArchiveErrorClass::SchemaError,
                  "schema_error: unsupported file type in archive: " + normalized_path);
  }
  return EntryClass::Directory;
}

TarEntry parse_tar_line(const std::string& line, const ModelArchiveLoaderOptions& opt,
                        bool reject_unsupported_file_types) {
  std::istringstream iss(line);

  std::string perms;
  std::string owner;
  std::string size_token;
  std::string date_token;
  std::string time_token;

#ifdef _WIN32
  std::string link_count;
  std::string group;
  std::string time_or_year_token;
  if (!(iss >> perms >> link_count >> owner >> group >> size_token >> date_token >> time_token >>
        time_or_year_token)) {
#else
  if (!(iss >> perms >> owner >> size_token >> date_token >> time_token)) {
#endif
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: malformed tar listing line: " + line);
  }

  std::string path;
  std::getline(iss, path);
  path = trim(path);

  const char type = perms.empty() ? '?' : perms.front();
  if ((type == 'l' || type == 'h')) {
    const std::size_t arrow = path.find(" -> ");
    if (arrow != std::string::npos) {
      path = path.substr(0, arrow);
      path = trim(path);
    }
  }

  std::uint64_t size_bytes = 0;
  if (!parse_uint64(size_token, &size_bytes)) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: invalid tar size token: " + size_token);
  }

  TarEntry entry;
  entry.raw_path = path;
  entry.normalized_path = normalize_entry_path(path, opt);
  entry.type = type;
  entry.size_bytes = size_bytes;
  entry.entry_class = classify_entry(type, entry.normalized_path, reject_unsupported_file_types);
  return entry;
}

class StrictJsonSax final : public nlohmann::json_sax<json> {
public:
  StrictJsonSax(std::size_t max_depth, bool reject_duplicate_keys)
      : max_depth_(max_depth), reject_duplicate_keys_(reject_duplicate_keys) {}

  bool null() override {
    return true;
  }
  bool boolean(bool) override {
    return true;
  }
  bool number_integer(number_integer_t) override {
    return true;
  }
  bool number_unsigned(number_unsigned_t) override {
    return true;
  }
  bool number_float(number_float_t, const string_t&) override {
    return true;
  }
  bool string(string_t&) override {
    return true;
  }
  bool binary(binary_t&) override {
    return fail("schema_error: binary JSON payload is not supported");
  }

  bool start_object(std::size_t) override {
    if (!enter_container())
      return false;
    object_keys_.emplace_back();
    return true;
  }

  bool key(string_t& val) override {
    if (object_keys_.empty()) {
      return fail("schema_error: malformed JSON object key state");
    }
    if (!reject_duplicate_keys_)
      return true;
    auto& keys = object_keys_.back();
    if (!keys.insert(val).second) {
      return fail("schema_error: duplicate key in JSON object: " + val);
    }
    return true;
  }

  bool end_object() override {
    if (object_keys_.empty()) {
      return fail("schema_error: malformed JSON object closure");
    }
    object_keys_.pop_back();
    return leave_container();
  }

  bool start_array(std::size_t) override {
    return enter_container();
  }

  bool end_array() override {
    return leave_container();
  }

  bool parse_error(std::size_t, const std::string&,
                   const nlohmann::detail::exception& ex) override {
    return fail(std::string("schema_error: ") + ex.what());
  }

  const std::string& error_message() const {
    return error_message_;
  }

private:
  bool enter_container() {
    ++depth_;
    if (depth_ > max_depth_) {
      return fail("schema_error: JSON depth exceeds limit");
    }
    return true;
  }

  bool leave_container() {
    if (depth_ == 0) {
      return fail("schema_error: malformed JSON depth accounting");
    }
    --depth_;
    return true;
  }

  bool fail(std::string message) {
    if (error_message_.empty()) {
      error_message_ = std::move(message);
    }
    return false;
  }

  std::size_t max_depth_ = 0;
  bool reject_duplicate_keys_ = true;
  std::size_t depth_ = 0;
  std::vector<std::unordered_set<std::string>> object_keys_;
  std::string error_message_;
};

json parse_json_entry_strict(const std::vector<std::uint8_t>& bytes, const std::string& entry_name,
                             const ModelArchiveLoaderOptions& opt) {
  StrictJsonSax sax(opt.max_json_depth, opt.reject_duplicate_json_keys);
  const bool sax_ok = json::sax_parse(bytes.begin(), bytes.end(), &sax);
  if (!sax_ok) {
    const std::string reason = sax.error_message().empty()
                                   ? "schema_error: failed strict JSON parse"
                                   : sax.error_message();
    throw_archive(ModelArchiveErrorClass::SchemaError, reason + " for entry '" + entry_name + "'");
  }

  try {
    return json::parse(bytes.begin(), bytes.end());
  } catch (const std::exception& e) {
    throw_archive(ModelArchiveErrorClass::SchemaError,
                  std::string("schema_error: failed to parse JSON entry '") + entry_name +
                      "': " + e.what());
  }
}

std::vector<std::uint8_t> read_tar_entry(const std::string& tar_path,
                                         const std::string& raw_entry_path, std::size_t max_bytes) {
  TarPipe pipe = open_tar_pipe({"-xOf"}, tar_path, {raw_entry_path});
  if (!pipe.file) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to read tar entry stream");
  }

  std::vector<std::uint8_t> out;
  std::array<std::uint8_t, 8192> buf{};

  while (true) {
    const std::size_t n = ::fread(buf.data(), 1, buf.size(), pipe.file);
    if (n > 0) {
      if (out.size() + n > max_bytes) {
        close_tar_pipe(pipe);
        throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                      "size_limit_exceeded: tar entry exceeds maximum allowed bytes");
      }
      out.insert(out.end(), buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(n));
    }

    if (n < buf.size()) {
      if (::feof(pipe.file))
        break;
      if (::ferror(pipe.file)) {
        close_tar_pipe(pipe);
        throw_archive(ModelArchiveErrorClass::InvalidArchive,
                      "invalid_archive: failed reading tar entry bytes");
      }
    }
  }

  const int rc = close_tar_pipe(pipe);
  if (rc != 0) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: tar entry extraction failed for " + raw_entry_path);
  }

  return out;
}

std::uint64_t planned_extracted_regular_bytes(const std::vector<TarEntry>& entries) {
  std::uint64_t total = 0;
  for (const auto& entry : entries) {
    if (entry.type != '-')
      continue;
    if (entry.entry_class == EntryClass::Directory)
      continue;
    if (!checked_add_u64(total, entry.size_bytes, &total)) {
      throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                    "size_limit_exceeded: total extracted archive size overflows uint64");
    }
  }
  return total;
}

void require_output_space(const fs::path& root, std::uint64_t extracted_bytes,
                          const ModelArchiveLoaderOptions& opt) {
  if (!opt.check_output_free_space || !output_space_check_enabled())
    return;

  std::uint64_t required = 0;
  if (!checked_add_u64(extracted_bytes, opt.min_output_free_bytes, &required)) {
    throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                  "size_limit_exceeded: requested extracted bytes plus free-space reserve "
                  "overflows uint64");
  }

  std::error_code ec;
  const auto space = fs::space(root, ec);
  if (ec) {
    throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                  "unable to determine free space for extraction root: " + utf8_string(root) +
                      " (" + ec.message() + ")");
  }

  const std::uint64_t available =
      space.available > static_cast<std::uintmax_t>(std::numeric_limits<std::uint64_t>::max())
          ? std::numeric_limits<std::uint64_t>::max()
          : static_cast<std::uint64_t>(space.available);
  if (available < required) {
    std::ostringstream oss;
    oss << "insufficient free space extracting model archive" << " path=" << utf8_string(root)
        << " extracted=" << format_bytes(extracted_bytes)
        << " reserve=" << format_bytes(opt.min_output_free_bytes)
        << " required=" << format_bytes(required) << " available=" << format_bytes(available)
        << " hint=set SIMA_MPK_EXTRACT_ROOT to a filesystem with enough space, "
           "or clean /data and /tmp on the target";
    throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable, oss.str());
  }
}

ModelArchiveErrorClass write_error_class_for_path(int saved_errno, const fs::path& path) {
  if (saved_errno == ENOSPC
#ifndef _WIN32
      || saved_errno == EDQUOT
#endif
  ) {
    return ModelArchiveErrorClass::OutputStorageUnavailable;
  }
  if (saved_errno == 0) {
    std::error_code ec;
    const auto space =
        fs::space(path.parent_path().empty() ? fs::path(".") : path.parent_path(), ec);
    if (!ec && space.available == 0) {
      return ModelArchiveErrorClass::OutputStorageUnavailable;
    }
  }
  return ModelArchiveErrorClass::InvalidArchive;
}

// Create the directory atomically and fail on an existing name, so a
// pre-created path on a shared temporary directory cannot capture staging.
fs::path make_staging_dir(const std::string& configured_base) {
  std::error_code ec;
  // No fallback to /tmp: an unusable staging base is a deliberate choice of filesystem that
  // failed, and quietly staging on the rootfs instead could fill it.
  const fs::path configured =
      configured_base.empty() ? fs::temp_directory_path(ec) : utf8_path(configured_base);
  if (ec) {
    throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                  "TMPDIR is unusable for archive staging (" + ec.message() + ")");
  }
  // Absolute, because a relative base is used verbatim: the snapshot
  // outlives a caller callback that may chdir, and both the tar reads and the destructor's
  // cleanup would then resolve against the wrong directory and leak the staging copy.
  const fs::path staging_base = fs::absolute(configured, ec);
  if (ec) {
    throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                  "failed to resolve the archive staging directory to an absolute path (" +
                      ec.message() + ")");
  }

#ifdef _WIN32
  static std::atomic<std::uint64_t> sequence{0};
  std::random_device random;
  for (unsigned attempt = 0; attempt < 128; ++attempt) {
    std::ostringstream leaf;
    leaf << ".sima_mpk_stage_" << std::hex << random() << random() << '_'
         << static_cast<unsigned long long>(::_getpid()) << '_'
         << sequence.fetch_add(1, std::memory_order_relaxed);
    const auto candidate = staging_base / leaf.str();
    if (::CreateDirectoryW(candidate.c_str(), nullptr))
      return candidate;
    const DWORD error = ::GetLastError();
    if (error != ERROR_ALREADY_EXISTS) {
      throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                    "failed to create archive staging directory at " + utf8_string(candidate) +
                        " (Windows error " + std::to_string(error) + ")");
    }
  }
  throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                "failed to allocate a unique archive staging directory");
#else
  const std::string templ = (staging_base / ".sima_mpk_stage_XXXXXX").string();
  std::vector<char> buf(templ.begin(), templ.end());
  buf.push_back('\0');
  errno = 0;
  if (::mkdtemp(buf.data()) == nullptr) {
    throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                  "failed to create archive staging directory at " + templ + " (" +
                      std::string(std::strerror(errno)) + ")");
  }
  return fs::path(buf.data());
#endif
}

// Both inflate buffers. Sized by measurement; bounded by uInt, the limit on one inflate call.
constexpr std::size_t kInflateBufferBytes = 1024UL * 1024UL;
static_assert(kInflateBufferBytes <= std::numeric_limits<uInt>::max(),
              "inflate buffers are handed to zlib as uInt");

// In-process gzip decoder, matching what `gzip -dc` accepts. Concatenated members are one logical
// stream, so stopping at the first end-of-stream marker would silently truncate a valid archive.
// An all-zero tail is block padding and ends the stream cleanly; nonzero trailing bytes are an
// error, as gzip reports with exit 2.
class GzipInflater {
public:
  explicit GzipInflater(const std::string& path) : in_(open_archive_file(path)) {
    if (in_ != nullptr && ::inflateInit2(&zs_, 16 + MAX_WBITS) == Z_OK) {
      stream_open_ = true;
    }
  }

  ~GzipInflater() {
    if (stream_open_)
      ::inflateEnd(&zs_);
    if (in_ != nullptr)
      ::fclose(in_);
  }

  GzipInflater(const GzipInflater&) = delete;
  GzipInflater& operator=(const GzipInflater&) = delete;

  bool ready() const noexcept {
    return in_ != nullptr && stream_open_;
  }

  // Corrupt, truncated, or trailing bytes beginning no member. Separates failure from a clean end.
  bool failed() const noexcept {
    return failed_;
  }

  // Up to `size` bytes, 0 at end of stream. A short result does not mean the stream ended.
  std::size_t read(char* dst, std::size_t size) {
    size = std::min(size, kInflateBufferBytes);
    while (!done_ && !failed_) {
      // Input ended with no end-of-stream marker: truncated.
      if (zs_.avail_in == 0 && !refill()) {
        failed_ = true;
        break;
      }
      zs_.next_out = reinterpret_cast<Bytef*>(dst);
      zs_.avail_out = static_cast<uInt>(size);
      const int rc = ::inflate(&zs_, Z_NO_FLUSH);
      const std::size_t produced = size - zs_.avail_out;

      if (rc == Z_STREAM_END) {
        if (more_member_data()) {
          if (::inflateReset(&zs_) != Z_OK) {
            failed_ = true;
            break;
          }
        } else {
          done_ = !failed_; // a clean end of input, not a read error mid-archive
        }
      } else if (rc != Z_OK && rc != Z_BUF_ERROR) {
        // Z_BUF_ERROR means no progress was possible, which the refill above resolves.
        failed_ = true;
        break;
      }

      if (produced > 0)
        return produced;
    }
    return 0;
  }

private:
  // Called at a member boundary. A nonzero byte may begin an adjacent member. A zero begins
  // terminal padding, so every byte through EOF must then remain zero, matching gzip's
  // trailing-data rule.
  bool more_member_data() {
    bool padding = false;
    for (;;) {
      while (zs_.avail_in > 0) {
        if (*zs_.next_in != 0) {
          if (padding)
            failed_ = true;
          return !padding;
        }
        padding = true;
        ++zs_.next_in;
        --zs_.avail_in;
      }
      if (!refill())
        return false;
    }
  }

  // False at end of input; sets failed() only for a read error.
  bool refill() {
    if (input_eof_)
      return false;
    const std::size_t n = ::fread(inbuf_.data(), 1, inbuf_.size(), in_);
    if (n == 0) {
      if (::ferror(in_) != 0)
        failed_ = true;
      input_eof_ = true;
      return false;
    }
    zs_.next_in = inbuf_.data();
    zs_.avail_in = static_cast<uInt>(n);
    return true;
  }

  FILE* in_ = nullptr;
  z_stream zs_{};
  bool stream_open_ = false;
  bool failed_ = false;
  bool done_ = false;
  bool input_eof_ = false;
  std::vector<unsigned char> inbuf_ = std::vector<unsigned char>(kInflateBufferBytes);
};

// The inflated size is unknown up front, so both guards are enforced as the bytes stream past.
std::atomic<std::uint64_t>& inflation_counter() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}

void inflate_archive_to_file(const std::string& archive_path, const fs::path& out_path,
                             const ModelArchiveLoaderOptions& opt) {
  const bool space_checked = opt.check_output_free_space && output_space_check_enabled();
  const fs::path staging_dir = out_path.parent_path();

  // Room left before the reserve would be breached. No value means free space could not be read,
  // which is never treated as unlimited: the reserve cannot be honoured blind.
  auto room_before_reserve = [&]() -> std::optional<std::uint64_t> {
    std::error_code space_ec;
    const auto space = fs::space(staging_dir, space_ec);
    // fs::space reports a value it cannot determine as -1 with ec left clear, which would
    // otherwise read as unlimited capacity.
    if (space_ec || space.available == static_cast<std::uintmax_t>(-1))
      return std::nullopt;
    const auto available = static_cast<std::uint64_t>(space.available);
    return available > opt.min_output_free_bytes ? available - opt.min_output_free_bytes : 0;
  };

  // Measured before gzip starts, so an unreadable staging filesystem costs no subprocess.
  std::uint64_t budget = 0;
  if (space_checked) {
    const auto room = room_before_reserve();
    if (!room) {
      throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                    "unable to determine free space for archive staging: " +
                        utf8_string(staging_dir));
    }
    budget = *room;
  }

  GzipInflater inflater(archive_path);
  if (!inflater.ready()) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to open archive for decompression: " + archive_path);
  }
  inflation_counter().fetch_add(1, std::memory_order_relaxed);

  errno = 0;
  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    const int saved_errno = errno;
    std::string msg = "failed to open archive staging file: " + utf8_string(out_path);
    if (saved_errno != 0) {
      msg += " (" + std::string(std::strerror(saved_errno)) + ")";
    }
    throw_archive(write_error_class_for_path(saved_errno, out_path), msg);
  }

  constexpr std::uint64_t kBudgetRefreshInterval = 64ULL * 1024ULL * 1024ULL;
  std::uint64_t since_refresh = 0;

  std::vector<char> buf(kInflateBufferBytes);
  std::uint64_t total = 0;

  while (true) {
    const std::size_t n = inflater.read(buf.data(), buf.size());
    if (n == 0)
      break;

    total += static_cast<std::uint64_t>(n);
    if (total > opt.max_inflated_archive_bytes) {
      throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                    "size_limit_exceeded: inflated archive exceeds configured maximum size");
    }

    if (space_checked) {
      // Exhausting the budget is re-measured rather than fatal: another writer may have freed
      // space since the last look.
      if (n > budget) {
        const auto room = room_before_reserve();
        if (!room) {
          throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                        "unable to determine free space for archive staging: " +
                            utf8_string(staging_dir));
        }
        budget = *room;
      }
      if (n > budget) {
        std::ostringstream oss;
        oss << "insufficient free space inflating model archive"
            << " path=" << utf8_string(staging_dir) << " inflated=" << format_bytes(total - n)
            << " reserve=" << format_bytes(opt.min_output_free_bytes) << " writable="
            << format_bytes(budget)
            // Model loading stages under the extraction base, so naming TMPDIR would send the
            // caller to a variable that no longer selects this filesystem.
            << " hint=set " << (opt.staging_base.empty() ? "TMPDIR" : "SIMA_MPK_EXTRACT_ROOT")
            << " to a filesystem with enough space";
        throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable, oss.str());
      }
      budget -= n;
      since_refresh += n;
      // Only ever tightens: our buffered writes may not be visible to fs::space yet, so a
      // larger number would over-credit us.
      if (since_refresh >= kBudgetRefreshInterval) {
        const auto room = room_before_reserve();
        if (!room) {
          throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                        "unable to determine free space for archive staging: " +
                            utf8_string(staging_dir));
        }
        budget = std::min(budget, *room);
        since_refresh = 0;
      }
    }

    errno = 0;
    out.write(buf.data(), static_cast<std::streamsize>(n));
    if (!out.good()) {
      const int saved_errno = errno;
      std::string msg = "failed writing archive staging file: " + utf8_string(out_path);
      if (saved_errno != 0) {
        msg += " (" + std::string(std::strerror(saved_errno)) + ")";
      }
      throw_archive(write_error_class_for_path(saved_errno, out_path), msg);
    }
  }

  // Before the flush: a decode failure is about the archive, not the staging filesystem.
  if (inflater.failed()) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to decompress archive: " + archive_path);
  }

  errno = 0;
  out.close();
  if (!out.good()) {
    const int saved_errno = errno;
    throw_archive(write_error_class_for_path(saved_errno, out_path),
                  "failed to flush archive staging file: " + utf8_string(out_path));
  }

  if (total == 0) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: archive decompressed to zero bytes: " + archive_path);
  }
}

// A private inflated copy, removed when it goes out of scope. Nothing reads the caller's path
// after this exists, so an archive swapped mid-load cannot diverge extraction from validation.
class ArchiveSnapshot {
public:
  ArchiveSnapshot(const std::string& archive_path, const ModelArchiveLoaderOptions& opt);
  ~ArchiveSnapshot();

  ArchiveSnapshot(const ArchiveSnapshot&) = delete;
  ArchiveSnapshot& operator=(const ArchiveSnapshot&) = delete;

  const std::string& source_path() const noexcept {
    return source_path_;
  }
  std::uint64_t source_size_bytes() const noexcept {
    return source_size_bytes_;
  }
  const std::string& tar_path() const noexcept {
    return tar_path_;
  }

private:
  std::string source_path_;
  std::uint64_t source_size_bytes_ = 0;
  fs::path dir_;
  std::string tar_path_;
};

ArchiveSnapshot::ArchiveSnapshot(const std::string& archive_path,
                                 const ModelArchiveLoaderOptions& opt)
    : source_path_(archive_path) {
  const fs::path archive_fs_path = utf8_path(archive_path);
  if (!has_canonical_archive_extension(utf8_string(archive_fs_path.filename()))) {
    throw_archive(ModelArchiveErrorClass::UnsupportedExtension,
                  "model archive must use .tar.gz: " + archive_path);
  }

  std::error_code ec;
  if (!fs::exists(archive_fs_path, ec) && !ec) {
    throw_archive(ModelArchiveErrorClass::NotFound,
                  "model archive does not exist: " + archive_path);
  }
  if (ec || !fs::is_regular_file(archive_fs_path, ec)) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: archive path does not exist or is not a regular file: " +
                      archive_path);
  }

  source_size_bytes_ = fs::file_size(archive_fs_path, ec);
  if (ec) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to read archive size: " + archive_path);
  }
  if (source_size_bytes_ > opt.max_archive_bytes) {
    throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                  "size_limit_exceeded: archive exceeds configured maximum size");
  }

  dir_ = make_staging_dir(opt.staging_base);
  const fs::path tar_fs_path = dir_ / "archive.tar";
  tar_path_ = utf8_string(tar_fs_path);

  // The compressed size is not a lower bound for the inflated size, so there is nothing to
  // pre-check: inflate_archive_to_file enforces the reserve per chunk.
  try {
    inflate_archive_to_file(archive_path, tar_fs_path, opt);
  } catch (...) {
    fs::remove_all(dir_, ec);
    throw;
  }
}

ArchiveSnapshot::~ArchiveSnapshot() {
  std::error_code ec;
  fs::remove_all(dir_, ec);
}

std::uint64_t stream_tar_entry_to_file(const std::string& tar_path,
                                       const std::string& raw_entry_path, const fs::path& out_path,
                                       std::size_t max_bytes) {
  TarPipe pipe = open_tar_pipe({"-xOf"}, tar_path, {raw_entry_path});
  if (!pipe.file) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to read tar entry stream");
  }

  errno = 0;
  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    const int saved_errno = errno;
    close_tar_pipe(pipe);
    std::string msg = "failed to open extraction output file: " + utf8_string(out_path);
    if (saved_errno != 0) {
      msg += " (" + std::string(std::strerror(saved_errno)) + ")";
    }
    throw_archive(write_error_class_for_path(saved_errno, out_path), msg);
  }

  std::array<char, 8192> buf{};
  std::uint64_t total = 0;

  while (true) {
    const std::size_t n = ::fread(buf.data(), 1, buf.size(), pipe.file);
    if (n > 0) {
      total += static_cast<std::uint64_t>(n);
      if (total > max_bytes) {
        close_tar_pipe(pipe);
        throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                      "size_limit_exceeded: extracted entry exceeds per-entry size limit");
      }
      errno = 0;
      out.write(buf.data(), static_cast<std::streamsize>(n));
      if (!out.good()) {
        const int saved_errno = errno;
        close_tar_pipe(pipe);
        std::string msg = "failed writing extracted entry: " + utf8_string(out_path);
        if (saved_errno != 0) {
          msg += " (" + std::string(std::strerror(saved_errno)) + ")";
        }
        throw_archive(write_error_class_for_path(saved_errno, out_path), msg);
      }
    }

    if (n < buf.size()) {
      if (::feof(pipe.file))
        break;
      if (::ferror(pipe.file)) {
        close_tar_pipe(pipe);
        throw_archive(ModelArchiveErrorClass::InvalidArchive,
                      "invalid_archive: failed reading tar entry bytes");
      }
    }
  }

  const int rc = close_tar_pipe(pipe);
  if (rc != 0) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: tar entry extraction failed for " + raw_entry_path);
  }

  return total;
}

// Relative extraction destination for an archive entry, under the package root's
// {etc,lib,share}/<filename> layout. Entries are flattened to basename, so distinct
// source paths can collide here (detected in validate_archive / extract_destination_for).
fs::path extract_destination_rel(const TarEntry& entry) {
  const std::string ext = fs::path(entry.normalized_path).extension().string();
  const fs::path name = fs::path(entry.normalized_path).filename();

  if (entry.entry_class == EntryClass::Json) {
    return fs::path("etc") / name;
  }
  if (ext == ".so") {
    return fs::path("lib") / name;
  }
  if (ext == ".elf") {
    return fs::path("share") / name;
  }
  return fs::path("etc") / name;
}

ArchiveContents validate_archive(const ArchiveSnapshot& snapshot,
                                 const ModelArchiveLoaderOptions& opt) {
  ArchiveContents out;

  out.manifest.archive_path = snapshot.source_path();
  out.manifest.archive_size_bytes = snapshot.source_size_bytes();
  out.manifest.package_name = package_name_from_archive(utf8_path(snapshot.source_path()));

  std::vector<std::string> listing = tar_list_verbose(snapshot.tar_path());
  if (listing.empty()) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: archive contains no entries");
  }
  if (listing.size() > opt.max_entries) {
    throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                  "size_limit_exceeded: archive has too many entries");
  }

  std::unordered_set<std::string> seen_paths;
  std::unordered_map<std::string, std::string> seen_destinations; // rel-dest -> source path
  std::size_t total_json_bytes = 0;

  for (const auto& line : listing) {
    TarEntry entry = parse_tar_line(line, opt, opt.reject_unsupported_file_types);

    if (!seen_paths.insert(entry.normalized_path).second) {
      throw_archive(ModelArchiveErrorClass::InvalidArchive,
                    "invalid_archive: duplicate archive entry path: " + entry.normalized_path);
    }

    // Distinct source paths can flatten to the same extraction destination and silently
    // overwrite each other. Detect that here, before any file is written. Default: warn
    // loudly; hard-reject only when opt.reject_destination_collisions is set.
    if (entry.type == '-' && entry.entry_class != EntryClass::Directory) {
      const std::string dst_rel = extract_destination_rel(entry).string();
      auto [it, inserted] = seen_destinations.emplace(dst_rel, entry.normalized_path);
      if (!inserted) {
        const std::string msg = "archive entries '" + it->second + "' and '" +
                                entry.normalized_path + "' both extract to '" + dst_rel + "'";
        if (opt.reject_destination_collisions) {
          throw_archive(ModelArchiveErrorClass::InvalidArchive,
                        "invalid_archive: destination collision: " + msg);
        }
        std::fprintf(stderr, "[neat] WARNING: %s; the later entry overwrites the earlier.\n",
                     msg.c_str());
      }
    }

    if (entry.type == '-' && entry.size_bytes > opt.max_entry_bytes) {
      throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                    "size_limit_exceeded: archive entry exceeds maximum allowed size: " +
                        entry.normalized_path);
    }

    if (entry.entry_class == EntryClass::Json) {
      total_json_bytes += static_cast<std::size_t>(entry.size_bytes);
      if (total_json_bytes > opt.max_total_json_bytes) {
        throw_archive(ModelArchiveErrorClass::SizeLimitExceeded,
                      "size_limit_exceeded: total JSON bytes exceed configured limit");
      }
    } else if (entry.entry_class == EntryClass::SharedObject ||
               entry.entry_class == EntryClass::Elf) {
      out.manifest.has_model_binary = true;
    }

    ModelArchiveEntry manifest_entry;
    manifest_entry.path = entry.raw_path;
    manifest_entry.normalized_path = entry.normalized_path;
    manifest_entry.type = entry.type;
    manifest_entry.size_bytes = entry.size_bytes;
    out.manifest.entries.push_back(std::move(manifest_entry));

    out.entries.push_back(std::move(entry));
  }

  bool has_mpk_manifest = false;
  for (const auto& entry : out.entries) {
    if (entry.entry_class != EntryClass::Json)
      continue;
    const std::string base = fs::path(entry.normalized_path).filename().string();
    constexpr std::string_view mpk_suffix = "_mpk.json";
    if (base != "mpk.json" &&
        (base.size() <= mpk_suffix.size() ||
         base.compare(base.size() - mpk_suffix.size(), mpk_suffix.size(), mpk_suffix) != 0)) {
      continue;
    }
    has_mpk_manifest = true;
    const std::vector<std::uint8_t> bytes =
        read_tar_entry(snapshot.tar_path(), entry.raw_path, opt.max_entry_bytes);

    (void)parse_json_entry_strict(bytes, entry.normalized_path, opt);
  }

  if (!has_mpk_manifest) {
    throw_archive(ModelArchiveErrorClass::SchemaError,
                  "schema_error: strict MPK contract required: archive contains no mpk.json or "
                  "*_mpk.json");
  }
  if (opt.require_model_binary && !out.manifest.has_model_binary) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: archive missing model binary artifacts (*.elf or *.so)");
  }

  return out;
}

fs::path extract_destination_for(const fs::path& package_root, const TarEntry& entry) {
  return package_root / extract_destination_rel(entry);
}

} // namespace

const char* model_archive_error_class_name(ModelArchiveErrorClass code) {
  switch (code) {
  case ModelArchiveErrorClass::InvalidArchive:
    return "invalid_archive";
  case ModelArchiveErrorClass::PathTraversal:
    return "path_traversal";
  case ModelArchiveErrorClass::SchemaError:
    return "schema_error";
  case ModelArchiveErrorClass::UnsupportedVersion:
    return "unsupported_version";
  case ModelArchiveErrorClass::SizeLimitExceeded:
    return "size_limit_exceeded";
  case ModelArchiveErrorClass::UnsupportedExtension:
    return "unsupported_extension";
  case ModelArchiveErrorClass::OutputStorageUnavailable:
    return "output_storage_unavailable";
  case ModelArchiveErrorClass::NotFound:
    return "not_found";
  }
  return "invalid_archive";
}

ModelArchiveError::ModelArchiveError(ModelArchiveErrorClass code, const std::string& message)
    : std::runtime_error(std::string(model_archive_error_class_name(code)) + ": " + message),
      code_(code) {}

ModelArchiveManifest ModelArchiveLoader::inspect(const std::string& archive_path,
                                                 const ModelArchiveLoaderOptions& opt) {
  const ArchiveSnapshot snapshot(archive_path, opt);
  return validate_archive(snapshot, opt).manifest;
}

ModelArchiveExtractResult ModelArchiveLoader::extract(const std::string& archive_path,
                                                      const std::string& output_root,
                                                      const ModelArchiveLoaderOptions& opt) {
  return extract(
      archive_path, [&output_root](const ModelArchiveManifest&) { return output_root; }, opt);
}

ModelArchiveExtractResult
ModelArchiveLoader::extract(const std::string& archive_path,
                            const ChooseModelArchiveOutputRoot& choose_output_root,
                            const ModelArchiveLoaderOptions& opt) {
  const ArchiveSnapshot snapshot(archive_path, opt);
  ArchiveContents validated = validate_archive(snapshot, opt);

  // Absolute because the returned paths get baked into extracted JSON configs. Not normalized:
  // collapsing ".." lexically would disagree with how the caller resolved the same path.
  std::error_code ec;
  const fs::path root = fs::absolute(utf8_path(choose_output_root(validated.manifest)), ec);
  if (ec) {
    throw_archive(ModelArchiveErrorClass::OutputStorageUnavailable,
                  "failed to resolve extraction root to an absolute path (" + ec.message() + ")");
  }
  fs::create_directories(root, ec);
  if (ec) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to create output root: " + utf8_string(root));
  }

  const fs::path package_root = root / utf8_path(physical_package_leaf(validated.manifest, opt));
  fs::remove_all(package_root, ec);
  if (ec) {
    throw_archive(ModelArchiveErrorClass::InvalidArchive,
                  "invalid_archive: failed to remove previous extraction output: " +
                      utf8_string(package_root));
  }
  ec.clear();
  // The snapshot is already written, so on a shared filesystem this covers both coexisting.
  require_output_space(root, planned_extracted_regular_bytes(validated.entries), opt);
  try {
    fs::create_directories(package_root / "etc", ec);
    if (ec) {
      throw_archive(ModelArchiveErrorClass::InvalidArchive,
                    "invalid_archive: failed to create etc dir under output root");
    }
    fs::create_directories(package_root / "lib", ec);
    if (ec) {
      throw_archive(ModelArchiveErrorClass::InvalidArchive,
                    "invalid_archive: failed to create lib dir under output root");
    }
    fs::create_directories(package_root / "share", ec);
    if (ec) {
      throw_archive(ModelArchiveErrorClass::InvalidArchive,
                    "invalid_archive: failed to create share dir under output root");
    }

    // Member at a time to stdout, never `tar -x` into a directory: tar must not be the one
    // choosing where bytes land.
    for (const auto& entry : validated.entries) {
      if (entry.type != '-')
        continue;
      if (entry.entry_class == EntryClass::Directory)
        continue;

      const fs::path dst = extract_destination_for(package_root, entry);
      (void)stream_tar_entry_to_file(snapshot.tar_path(), entry.raw_path, dst, opt.max_entry_bytes);
    }
  } catch (...) {
    fs::remove_all(package_root, ec);
    throw;
  }

  ModelArchiveExtractResult out;
  out.package_root = utf8_string(package_root);
  out.etc_dir = utf8_string(package_root / "etc");
  out.lib_dir = utf8_string(package_root / "lib");
  out.share_dir = utf8_string(package_root / "share");
  out.manifest = std::move(validated.manifest);
  return out;
}

std::uint64_t ModelArchiveLoader::inflation_count() {
  return inflation_counter().load(std::memory_order_relaxed);
}

} // namespace simaai::neat::internal
