#include "genai/GenAIModel.h"
#include "genai/GenAIServer.h"
#include "genai_direct_serve_test_utils.h"
#include "genai_http_stream_test_utils.h"
#include "genai_test_utils.h"
#include "test_utils.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {
std::atomic<int> g_watched_port{-1};
std::atomic<bool> g_watched_port_opened{false};
} // namespace

// The server's listen() calls resolve to this definition first, so a test can see that a port
// was opened even when no connection was ever accepted.
extern "C" int listen(int fd, int backlog) noexcept {
  sockaddr_in addr{};
  socklen_t len = sizeof(addr);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0 &&
      addr.sin_family == AF_INET && ntohs(addr.sin_port) == g_watched_port.load())
    g_watched_port_opened = true;
  return static_cast<int>(::syscall(SYS_listen, fd, backlog));
}

namespace {

constexpr const char* kTextModelEnv = "SIMA_TEST_LLIMA_TEXT_MODEL";
constexpr const char* kVlmModelEnv = "SIMA_TEST_LLIMA_VLM_MODEL";
constexpr const char* kAsrModelEnv = "SIMA_TEST_LLIMA_ASR_MODEL";
constexpr const char* kExpectedText = "The capital of Germany is Berlin.";
constexpr const char* kExpectedAsrText = "tell me a joke please";
constexpr const char* kExpectedTranslation = "please tell me a joke";

std::string trim_text(std::string value) {
  const auto first = value.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return {};
  }
  const auto last = value.find_last_not_of(" \t\r\n");
  return value.substr(first, last - first + 1);
}

std::string normalize_transcript(const std::string& text) {
  std::string out;
  bool pending_space = false;
  for (const unsigned char ch : text) {
    if (std::isalnum(ch)) {
      if (pending_space && !out.empty()) {
        out.push_back(' ');
      }
      out.push_back(static_cast<char>(std::tolower(ch)));
      pending_space = false;
    } else {
      pending_space = true;
    }
  }
  return out;
}

std::string read_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("failed to read file: " + path.string());
  }
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

std::string base64_encode(const std::string& bytes) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((bytes.size() + 2U) / 3U) * 4U);
  std::uint32_t value = 0;
  int bits = -6;
  for (const unsigned char ch : bytes) {
    value = (value << 8U) | ch;
    bits += 8;
    while (bits >= 0) {
      out.push_back(kAlphabet[(value >> bits) & 0x3FU]);
      bits -= 6;
    }
  }
  if (bits > -6) {
    out.push_back(kAlphabet[((value << 8U) >> (bits + 8)) & 0x3FU]);
  }
  while (out.size() % 4U != 0U) {
    out.push_back('=');
  }
  return out;
}

fs::path fixture_path(const char* repo_root_arg, const fs::path& rel) {
  fs::path path = fs::path(repo_root_arg) / rel;
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) {
    throw std::runtime_error("missing fixture: " + path.string());
  }
  return path;
}

int choose_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error(std::string("socket failed: ") + std::strerror(errno));
  }

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string error = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("bind failed while choosing server port: " + error);
  }

  socklen_t len = sizeof(addr);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
    const std::string error = std::strerror(errno);
    ::close(fd);
    throw std::runtime_error("getsockname failed while choosing server port: " + error);
  }
  const int port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}

class ServerGuard {
public:
  explicit ServerGuard(simaai::neat::genai::GenAIServer& server_in) : server(server_in) {}
  ~ServerGuard() {
    server.stop();
  }

  ServerGuard(const ServerGuard&) = delete;
  ServerGuard& operator=(const ServerGuard&) = delete;

private:
  simaai::neat::genai::GenAIServer& server;
};

httplib::Client make_client(int port) {
  httplib::Client client("127.0.0.1", port);
  client.set_connection_timeout(5, 0);
  client.set_read_timeout(180, 0);
  client.set_write_timeout(30, 0);
  return client;
}

Json parse_response(const httplib::Result& result, const std::string& label) {
  if (!result) {
    throw std::runtime_error(label + " request failed: " + httplib::to_string(result.error()));
  }
  if (result->status != 200) {
    throw std::runtime_error(label + " returned HTTP " + std::to_string(result->status) + ": " +
                             result->body);
  }
  return Json::parse(result->body);
}

void wait_for_server(int port) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (std::chrono::steady_clock::now() < deadline) {
    auto client = make_client(port);
    if (auto result = client.Get("/v1/models"); result && result->status == 200) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  throw std::runtime_error("GenAIServer did not become ready on port " + std::to_string(port));
}

void require_model_list_contains(int port) {
  auto client = make_client(port);
  const Json body = parse_response(client.Get("/v1/models"), "GET /v1/models");
  std::vector<std::string> names;
  for (const auto& item : body.at("data")) {
    names.push_back(item.at("id").get<std::string>());
  }
  for (const char* expected : {"llm", "vlm", "asr"}) {
    require(std::find(names.begin(), names.end(), expected) != names.end(),
            std::string("GET /v1/models missing registered model: ") + expected);
  }
}

// kExpectedText is what the default text model answers. A model chosen through
// SIMA_TEST_LLIMA_TEXT_MODEL can answer correctly in other words, so then any non-empty text
// passes.
void request_text_completion(int port, bool default_text_model) {
  auto client = make_client(port);
  const Json request = {
      {"model", "llm"},
      {"messages",
       Json::array({{{"role", "user"}, {"content", "What is the capital of Germany?"}}})},
      {"max_tokens", 24},
      {"stream", false},
  };
  const Json body =
      parse_response(client.Post("/v1/chat/completions", request.dump(), "application/json"),
                     "POST /v1/chat/completions text");
  const std::string text = body.at("choices").at(0).at("message").at("content").get<std::string>();
  std::cout << "GENAI_SERVER_TEXT text=" << text << "\n";
  if (default_text_model) {
    require(trim_text(text) == kExpectedText, "server text completion returned unexpected text");
  } else {
    std::cout << "GENAI_SERVER_TEXT exact check not run: text model is not the default\n";
    require(!trim_text(text).empty(), "server text completion expected non-empty text");
  }
}

std::string request_completion_id(int port, const std::string& endpoint, bool stream) {
  auto client = make_client(port);
  Json request = {{"model", "llm"}, {"max_tokens", 4}, {"stream", stream}};
  if (endpoint == "/v1/chat/completions") {
    request["messages"] = Json::array({{{"role", "user"}, {"content", "Say hi."}}});
  } else {
    request["prompt"] = "Say hi.";
  }
  const std::string label = "POST " + endpoint + (stream ? " stream" : "") + " id";
  auto result = client.Post(endpoint, request.dump(), "application/json");
  if (!stream) {
    return parse_response(result, label).at("id").get<std::string>();
  }
  if (!result || result->status != 200) {
    parse_response(result, label);
  }

  // Every chunk of one streamed response must carry the same id.
  std::string id;
  std::istringstream lines(result->body);
  for (std::string line; std::getline(lines, line);) {
    if (line.rfind("data: ", 0) != 0 || line == "data: [DONE]") {
      continue;
    }
    const auto chunk_id = Json::parse(line.substr(6)).at("id").get<std::string>();
    require(id.empty() || chunk_id == id, label + " returned chunks with different ids");
    id = chunk_id;
  }
  require(!id.empty(), label + " returned no chunks");
  return id;
}

void require_unique_completion_ids(int port) {
  const std::vector<std::pair<std::string, std::string>> cases = {
      {"/v1/chat/completions", "chatcmpl-"},
      {"/v1/completions", "cmpl-"},
  };
  std::set<std::string> seen;
  for (const auto& [endpoint, prefix] : cases) {
    for (const bool stream : {false, false, true, true}) {
      const auto id = request_completion_id(port, endpoint, stream);
      std::cout << "GENAI_SERVER_ID endpoint=" << endpoint << " stream=" << stream << " id=" << id
                << "\n";
      require(id.rfind(prefix, 0) == 0, endpoint + " id missing prefix " + prefix + ": " + id);
      require(seen.insert(id).second, endpoint + " reused completion id " + id);
    }
  }
}

// For requests the server must reject: checks the status and returns the error object,
// putting the status and body in the message when either is not what was expected.
Json parse_error_response(const httplib::Result& result, int expected_status,
                          const std::string& label) {
  require(static_cast<bool>(result),
          label + ": request failed" + (result ? "" : ": " + httplib::to_string(result.error())));
  const std::string seen = "HTTP " + std::to_string(result->status) + ": " + result->body;
  require(result->status == expected_status,
          label + ": expected HTTP " + std::to_string(expected_status) + ", got " + seen);
  const Json body = Json::parse(result->body, nullptr, false);
  require(!body.is_discarded() && body.contains("error") && body.at("error").is_object(),
          label + ": expected an error object, got " + seen);
  return body.at("error");
}

// A model context rejection carries one code on every text route: a 400 error object, one SSE
// error event before [DONE], or one final NDJSON object.
void require_context_error(const httplib::Result& result, const std::string& route, bool stream,
                           const std::string& label) {
  require(static_cast<bool>(result),
          label + ": request failed" + (result ? "" : ": " + httplib::to_string(result.error())));
  const std::string seen = "HTTP " + std::to_string(result->status) + ": " + result->body;
  require(result->status == (stream ? 200 : 400),
          label + ": expected the model context error, got " + seen);
  constexpr const char* kCode = "context_length_exceeded";
  const std::string& text = result->body;
  if (!stream) {
    const auto body = Json::parse(text, nullptr, false);
    const bool ok = !body.is_discarded() && body.contains("error") &&
                    body.at("error").is_object() &&
                    body.at("error").value("type", Json()) == "invalid_request_error" &&
                    body.at("error").value("code", Json()) == kCode;
    require(ok, label + ": expected error.code " + std::string(kCode) + ", got " + seen);
  } else if (route.starts_with("/api/")) {
    const auto body = text.ends_with('\n') && text.find('\n') + 1 == text.size()
                          ? Json::parse(text, nullptr, false)
                          : Json(nullptr);
    const bool ok = body.is_object() && body.value("error", Json()).is_string() &&
                    body.value("done", Json()) == true && body.value("code", Json()) == kCode;
    require(ok, label + ": expected one NDJSON error with code " + std::string(kCode) + ", got " +
                    seen);
  } else {
    constexpr std::string_view kPrefix = "data: ";
    constexpr std::string_view kDone = "\n\ndata: [DONE]\n\n";
    const bool framed = text.starts_with(kPrefix) && text.ends_with(kDone) &&
                        text.find("\n\n") + kDone.size() == text.size();
    const auto body =
        framed
            ? Json::parse(text.substr(kPrefix.size(), text.size() - kPrefix.size() - kDone.size()),
                          nullptr, false)
            : Json(nullptr);
    const bool ok = body.is_object() && body.value("error", Json()).is_object() &&
                    body.at("error").value("code", Json()) == kCode;
    require(ok, label + ": expected one SSE error with code " + std::string(kCode) +
                    " and [DONE], got " + seen);
  }
}

Json post_chat(int port, const Json& request, const std::string& label) {
  auto client = make_client(port);
  return parse_response(client.Post("/v1/chat/completions", request.dump(), "application/json"),
                        "POST /v1/chat/completions " + label);
}

// The fields of an OpenAI chat completion that clients read before the generated text.
void require_chat_completion_shape(const Json& body, const std::string& label) {
  require(body.at("object") == "chat.completion", label + ": object should be chat.completion");
  require(body.at("model") == "llm", label + ": model should echo the requested model");
  require(body.at("id").is_string() && !body.at("id").get<std::string>().empty(),
          label + ": id should be a non-empty string");
  require(body.at("created").is_number_integer(), label + ": created should be an integer");
  const Json& choice = body.at("choices").at(0);
  require(choice.at("index") == 0, label + ": first choice should have index 0");
  require(choice.at("message").at("role") == "assistant",
          label + ": message role should be assistant");
  require(choice.at("finish_reason").is_string(), label + ": finish_reason should be a string");
}

const Json& weather_and_time_tools() {
  static const Json tools = Json::array({
      {{"type", "function"},
       {"function",
        {{"name", "get_time"},
         {"description", "Get the current local time for a city"},
         {"parameters",
          {{"type", "object"},
           {"properties", {{"city", {{"type", "string"}}}}},
           {"required", Json::array({"city"})}}}}}},
      {{"type", "function"},
       {"function",
        {{"name", "get_weather"},
         {"description", "Get the current weather for a city"},
         {"parameters",
          {{"type", "object"},
           {"properties",
            {{"city", {{"type", "string"}}},
             {"unit", {{"type", "string"}, {"enum", Json::array({"celsius", "fahrenheit"})}}}}},
           {"required", Json::array({"city"})}}}}}},
  });
  return tools;
}

const Json* find_tool(const Json& tools, const std::string& name) {
  for (const Json& tool : tools) {
    if (tool.at("function").at("name") == name) {
      return &tool;
    }
  }
  return nullptr;
}

bool is_one_of(const Json& value, std::initializer_list<const char*> allowed) {
  for (const char* candidate : allowed) {
    if (value == candidate) {
      return true;
    }
  }
  return false;
}

// Which tool the model calls, if any, is up to the model. What the server guarantees is a
// consistent answer, checked here against the paths that build it:
// - chat_message_response sends content null with tool calls, and the text otherwise;
// - VisionLanguageModel sets finish_reason to tool_calls or stop, and length takes
//   precedence when the token limit is reached;
// - llima's try_parse_tool_calls keeps only declared tool names and object arguments,
//   and the server passes its id, type and arguments string through unchanged.
// A malformed call the parser can't read comes back as text and passes here; that path
// needs a fixed-output parser test in llima.
void require_tool_calls_or_text(const Json& choice, const Json& tools, const std::string& label) {
  const Json& message = choice.at("message");
  const bool has_calls = message.contains("tool_calls") && !message.at("tool_calls").empty();
  if (!has_calls) {
    require(is_one_of(choice.at("finish_reason"), {"stop", "length"}),
            label + ": without tool calls finish_reason should be stop or length");
    require(message.at("content").is_string(),
            label + ": without tool calls content should be a string");
    return;
  }
  require(is_one_of(choice.at("finish_reason"), {"tool_calls", "length"}),
          label + ": with tool calls finish_reason should be tool_calls or length");
  require(message.at("content").is_null(), label + ": with tool calls content should be null");
  for (const Json& call : message.at("tool_calls")) {
    require(call.at("type") == "function", label + ": tool call type should be function");
    require(call.at("id").is_string() && !call.at("id").get<std::string>().empty(),
            label + ": tool call id should be a non-empty string");
    const std::string name = call.at("function").at("name").get<std::string>();
    require(find_tool(tools, name) != nullptr,
            label + ": tool call names an undeclared tool: " + name);
    // OpenAI sends the arguments as a JSON string, not as an object.
    require(call.at("function").at("arguments").is_string(),
            label + ": tool call arguments should be a JSON string");
    const Json arguments =
        Json::parse(call.at("function").at("arguments").get<std::string>(), nullptr, false);
    require(arguments.is_object(), label + ": tool call arguments should parse to an object");
  }
}

// Integration scenario pinned to the CI text model (kDefaultTextModelName). The server
// ignores sampling parameters and llima decodes greedily, so the answer is stable for a
// given model and llima build: the weather question must come back as get_weather for Paris.
// get_weather is declared second, so a server that kept only the first tool would fail. The
// consistency checks below accept a text answer, so without this one a server that stopped
// passing tools to the model, or a parser that stopped reading calls, would still pass.
// Revisit the expectation when the CI text model or llima's decoding changes. main() runs
// this only when the default text model is selected.
void request_pinned_weather_tool_call(int port) {
  const std::string label = "pinned weather tool call";
  const Json body = post_chat(
      port,
      {{"model", "llm"},
       {"stream", false},
       {"max_tokens", 96},
       {"tools", weather_and_time_tools()},
       {"messages",
        Json::array({{{"role", "user"}, {"content", "What's the weather in Paris in celsius?"}}})}},
      label);
  require_chat_completion_shape(body, label);
  const Json& choice = body.at("choices").at(0);
  std::cout << "GENAI_SERVER_PINNED_TOOL_CALL message=" << choice.at("message").dump() << "\n";
  require_tool_calls_or_text(choice, weather_and_time_tools(), label);
  const Json& message = choice.at("message");
  require(message.contains("tool_calls") && !message.at("tool_calls").empty(),
          label + ": the CI model should answer with a tool call");
  bool called_weather_for_paris = false;
  for (const Json& call : message.at("tool_calls")) {
    if (call.at("function").at("name") != "get_weather") {
      continue;
    }
    const Json arguments =
        Json::parse(call.at("function").at("arguments").get<std::string>(), nullptr, false);
    require(arguments.is_object() && arguments.contains("city") && arguments.at("city").is_string(),
            label + ": get_weather should have a string city argument, got " + call.dump());
    std::string city = arguments.at("city").get<std::string>();
    for (char& ch : city) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    called_weather_for_paris = called_weather_for_paris || city == "paris";
  }
  require(called_weather_for_paris, label +
                                        ": the CI model should call get_weather for Paris, got " +
                                        message.at("tool_calls").dump());
}

void request_with_tools(int port) {
  // A time question and a question that needs no tool; the weather question is the pinned
  // scenario above. The model may or may not call a tool for each; every answer must be
  // consistent with the declared tools.
  for (const char* question :
       {"What time is it in Paris right now?", "Say hello in French, one word."}) {
    const std::string label = std::string("tools: ") + question;
    const Json body =
        post_chat(port,
                  {{"model", "llm"},
                   {"stream", false},
                   {"max_tokens", 96},
                   {"tools", weather_and_time_tools()},
                   {"messages", Json::array({{{"role", "user"}, {"content", question}}})}},
                  label);
    require_chat_completion_shape(body, label);
    const Json& choice = body.at("choices").at(0);
    std::cout << "GENAI_SERVER_TOOLS question=" << question
              << " finish_reason=" << choice.at("finish_reason").get<std::string>()
              << " message=" << choice.at("message").dump() << "\n";
    require_tool_calls_or_text(choice, weather_and_time_tools(), label);
  }
}

void request_tool_choice_none(int port) {
  // With tool_choice "none" the server does not parse tool calls (tool_calls_enabled is
  // false), so the answer can't contain any. This does not show whether the tool
  // descriptions reached the model.
  const std::string label = "tool_choice none";
  const Json body = post_chat(
      port,
      {{"model", "llm"},
       {"stream", false},
       {"max_tokens", 96},
       {"tools", weather_and_time_tools()},
       {"tool_choice", "none"},
       {"messages",
        Json::array({{{"role", "user"}, {"content", "What's the weather in Paris in celsius?"}}})}},
      label);
  require_chat_completion_shape(body, label);
  const Json& choice = body.at("choices").at(0);
  require(!choice.at("message").contains("tool_calls"),
          label + ": the answer should not contain tool calls");
  require(choice.at("message").at("content").is_string(), label + ": content should be a string");
  require(is_one_of(choice.at("finish_reason"), {"stop", "length"}),
          label + ": finish_reason should be stop or length");
}

void reject_invalid_tool_options(int port) {
  // apply_tool_options validates these before generation and answers 400.
  const std::vector<std::pair<Json, std::string>> requests = {
      {{{"model", "llm"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", "get_weather"}},
       "tools must be an array"},
      {{{"model", "llm"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Hello"}}})},
        {"tools", weather_and_time_tools()},
        {"tool_choice", "required"}},
       "Only tool_choice 'auto' or 'none' is supported"},
  };
  for (const auto& [request, expected_message] : requests) {
    const std::string label = "invalid tool options (" + expected_message + ")";
    auto client = make_client(port);
    const Json error = parse_error_response(
        client.Post("/v1/chat/completions", request.dump(), "application/json"), 400, label);
    require(error.value("type", Json()) == "invalid_request_error",
            label + ": error type should be invalid_request_error, got " + error.dump());
    require(error.value("message", Json()) == expected_message,
            label + ": unexpected error message, got " + error.dump());
  }
}

constexpr const char* kTextRoutes[] = {"/v1/chat/completions", "/v1/completions", "/api/chat",
                                       "/api/generate"};

Json text_request(std::string_view route, bool stream) {
  Json body = {{"model", "llm"}, {"stream", stream}, {"max_tokens", 1}};
  if (route.find("chat") != route.npos) {
    body["messages"] = {{{"role", "user"}, {"content", "What is the capital of Germany?"}}};
  } else {
    body["prompt"] = "What is the capital of Germany?";
  }
  return body;
}

void require_text_success(httplib::Client& client, const std::string& route, const Json& body) {
  const auto response = client.Post(route, body.dump(), "application/json");
  const std::string label = route + " valid request";
  require(response && response->status == 200, label + " did not succeed");
  if (body.at("stream") == true) {
    std::istringstream lines(response->body);
    int terminal = 0;
    bool natural_finish = false;
    const bool openai = route.starts_with("/v1/");
    for (std::string line; std::getline(lines, line);) {
      if (line.empty())
        continue;
      if (line == "data: [DONE]") {
        ++terminal;
        continue;
      }
      require(terminal == 0, label + " sent data after the terminal event");
      require(!openai || line.starts_with("data: "), label + " expected SSE");
      const auto chunk = Json::parse(openai ? line.substr(6) : line);
      require(!chunk.contains("error"), label + " returned " + line);
      if (openai) {
        natural_finish |= !chunk.at("choices").at(0).at("finish_reason").is_null();
      } else if (chunk.at("done") == true) {
        ++terminal;
        natural_finish = chunk.at("done_reason") != "interrupted";
      }
    }
    require(terminal == 1 && natural_finish, label + " expected one natural completion");
  } else {
    const auto result = Json::parse(response->body);
    require(result.at("model") == "llm" && !result.contains("error"), label + " returned an error");
  }
}

// done_reason and eval_count of an Ollama reply: the body, or the final line of a stream.
std::pair<std::string, int> ollama_finish(httplib::Client& client, const std::string& route,
                                          const Json& body) {
  const auto response = client.Post(route, body.dump(), "application/json");
  require(response && response->status == 200, route + " did not succeed: " + body.dump());
  Json last;
  std::istringstream lines(response->body);
  for (std::string line; std::getline(lines, line);)
    if (!line.empty())
      last = Json::parse(line);
  require(last.is_object() && last.value("done", false),
          route + " did not finish: " + response->body);
  return {last.value("done_reason", std::string{}), last.value("eval_count", 0)};
}

void check_request_validation(int port) {
  auto client = make_client(port);
  for (const std::string route : kTextRoutes) {
    const bool chat = route.find("chat") != route.npos;
    const bool ollama = route.starts_with("/api/");
    for (const bool stream : {false, true}) {
      const auto valid = text_request(route, stream);
      auto reject = [&](const std::string& body, const std::string& message, int status = 400) {
        const auto response = client.Post(route, body, "application/json");
        const std::string label =
            route + (stream ? " streaming" : " synchronous") + ": " + Json(body).dump();
        const auto error = parse_error_response(response, status, label);
        require(response->get_header_value("Content-Type").starts_with("application/json"),
                label + ": invalid input must not start a stream");
        require(error.at("type") == "invalid_request_error", label + ": wrong error type");
        require_contains(error.at("message").get<std::string>(), message, label);
        require_text_success(client, route, valid);
      };
      auto replace = [&](const char* field, const Json& value, const char* message) {
        auto bad = valid;
        bad[field] = value;
        reject(bad.dump(), message);
      };

      reject("{bad json", "Malformed JSON request body");
      reject("", "Malformed JSON request body");
      constexpr char kMalformedSuffix[] = "\0junk";
      reject(valid.dump() + std::string(kMalformedSuffix, sizeof(kMalformedSuffix) - 1),
             "Malformed JSON request body");
      auto escaped_nul = valid;
      escaped_nul["unused"] = std::string(1, '\0');
      require_text_success(client, route, escaped_nul);
      reject("[]", "JSON object");
      replace("model", 42, "model");
      auto unknown = valid;
      unknown["model"] = "not-registered";
      reject(unknown.dump(), "Unknown model: not-registered", 404);

      auto missing = valid;
      missing.erase(chat ? "messages" : "prompt");
      reject(missing.dump(), chat ? "messages array" : "prompt");
      if (chat) {
        replace("messages", nullptr, "messages array");
        replace("messages", Json::array(), "messages");
        replace("messages", Json::array({"hi"}), "object");
        auto bad_message = [&](const Json& message, const char* field) {
          replace("messages", Json::array({message}), field);
        };
        bad_message({{"role", 2}, {"content", "hello"}}, "role");
        bad_message({{"content", nullptr}}, "messages");
        bad_message({{"content", ""}}, "messages");
        bad_message({{"content", Json::array({{{"type", "text"}, {"text", ""}}})}}, "messages");
        // An empty final user turn is refused instead of answering the turn before it.
        for (const Json& empty : {Json(""), Json::array({{{"type", "text"}, {"text", ""}}})}) {
          const Json empty_turn = {{"role", "user"}, {"content", empty}};
          auto final_empty = valid;
          final_empty["messages"].push_back(empty_turn);
          reject(final_empty.dump(), "empty user message");
          auto earlier_empty = valid;
          earlier_empty["messages"].insert(earlier_empty["messages"].begin(), empty_turn);
          require_text_success(client, route, earlier_empty);
        }
        bad_message({{"content", 42}}, "content");
        auto bad_part = [&](const Json& part, const char* field) {
          bad_message({{"content", Json::array({part})}}, field);
        };
        bad_part(42, "object");
        bad_part({{"type", 1}}, "type");
        bad_part({{"type", "text"}, {"text", 2}}, "text");
        bad_part({{"type", "input_audio"}, {"input_audio", {{"data", "YWJj"}, {"format", 2}}}},
                 "input_audio");
        bad_part({{"type", "input_audio"}, {"input_audio", {{"data", 2}, {"format", "wav"}}}},
                 "input_audio");
        bad_part({{"type", "image_url"}}, "image_url");
        bad_part({{"type", "image_url"}, {"image_url", {{"url", 2}}}}, "image_url");

        auto tool_history = valid;
        const Json arguments = ollama ? Json{{"city", "Berlin"}} : Json(R"({"city":"Berlin"})");
        tool_history["messages"].push_back(
            {{"role", "assistant"},
             {"content", nullptr},
             {"tool_calls",
              Json::array({{{"id", "call_weather"},
                            {"type", "function"},
                            {"function", {{"name", "get_weather"}, {"arguments", arguments}}}}})}});
        tool_history["messages"].push_back(
            {{"role", "tool"}, {"tool_call_id", "call_weather"}, {"content", "Sunny"}});
        tool_history["tools"] = weather_and_time_tools();
        require_text_success(client, route, tool_history);
      } else {
        replace("prompt", 42, "prompt");
        replace("prompt", Json::array({"hello", 42}), "prompt");
        if (!ollama) {
          auto multiple = valid;
          multiple["prompt"] = Json::array({"Say hello.", "Use one word."});
          require_text_success(client, route, multiple);
        }
      }

      const auto bad_limits = Json::array({-5, 64.0, "64", true, 65536, 70000, 4294967296ULL,
                                           4294967297ULL, 18446744073709551615ULL});
      for (const auto& limit : bad_limits) {
        replace("max_tokens", limit, "max_tokens");
        // Even a shadowed alias must be checked.
        replace("max_completion_tokens", limit, "max_completion_tokens");
        if (ollama)
          replace("options", {{"num_predict", limit}}, "options.num_predict");
      }
      for (const int sentinel : {-1, -2}) {
        replace("max_tokens", sentinel, "max_tokens");
        replace("max_completion_tokens", sentinel, "max_completion_tokens");
      }
      if (ollama) {
        replace("options", "invalid", "options");
        replace("options", {{"num_predict", -3}}, "options.num_predict");
        // Ollama's num_predict -1 and -2 and null options set no limit: without max_tokens they
        // finish like a request without any limit, not after one token.
        auto unlimited = valid;
        unlimited.erase("max_tokens");
        const auto control = ollama_finish(client, route, unlimited);
        require(control.second > 1, route + ": the control without a limit gave one token");
        for (const Json& options :
             {Json(nullptr), Json{{"num_predict", -1}}, Json{{"num_predict", -2}}}) {
          auto accepted = unlimited;
          accepted["options"] = options;
          const auto finish = ollama_finish(client, route, accepted);
          require(finish.first == control.first && finish.second > 1,
                  route + " options " + options.dump() + ": expected no limit like the control (" +
                      control.first + "), got " + finish.first + " after " +
                      std::to_string(finish.second) + " tokens");
        }
      }

      auto boundary = valid;
      boundary["max_completion_tokens"] = 65535;
      if (ollama)
        boundary["options"] = {{"num_predict", 65535}};
      require_text_success(client, route, boundary);
      boundary["max_tokens"] = nullptr;
      boundary["max_completion_tokens"] = 1;
      require_text_success(client, route, boundary);
      if (ollama) {
        boundary["max_completion_tokens"] = nullptr;
        boundary["options"]["num_predict"] = 1;
        require_text_success(client, route, boundary);
        boundary["max_tokens"] = 1;
        boundary["options"]["num_predict"] = nullptr;
        require_text_success(client, route, boundary);
      }

      auto zero = valid;
      zero["max_tokens"] = 0;
      zero["max_completion_tokens"] = 65535;
      if (chat)
        zero["messages"][0]["content"] = "Say hello, then stop.";
      else
        zero["prompt"] = "Say hello, then stop.";
      require_text_success(client, route, zero);

      // The maximum itself passes HTTP validation; the smaller fixture context rejects it later.
      auto context = valid;
      context["max_tokens"] = 65535;
      require_context_error(client.Post(route, context.dump(), "application/json"), route, stream,
                            route + ": maximum token limit must reach the model context check");
      require_text_success(client, route, valid);
    }
  }
}

Json long_text_request(const std::string& route, const std::string& model = "llm") {
  auto request = text_request(route, true);
  request["model"] = model;
  request["max_tokens"] = 1024;
  const char* prompt = "Write the numbers from 1 to 2000 separated by commas. Do not stop early.";
  if (request.contains("prompt"))
    request["prompt"] = prompt;
  else
    request["messages"][0]["content"] = prompt;
  return request;
}

void check_disconnected_streams(int port) {
  auto client = make_client(port);
  for (const std::string route : kTextRoutes) {
    // Compare with a complete reply on the same fixture, not a fixed device-speed assumption.
    const auto body = long_text_request(route).dump();
    const auto start = std::chrono::steady_clock::now();
    const auto reference = simaai::neat::test::read_text_stream(port, route, body, [] {});
    const auto full_time = std::chrono::steady_clock::now() - start;
    require(reference.first_text && reference.body.size() > 4096,
            route + ": long control did not generate enough text to test abandonment");
    const bool openai = route.starts_with("/v1/");
    require(reference.body.find("request_cancelled") == std::string::npos &&
                reference.body.find("\"error\":") == std::string::npos &&
                (openai ? reference.body.ends_with("data: [DONE]\n\n")
                        : reference.body.find("\"done\":true") != std::string::npos),
            route + ": the connected control did not finish naturally");

    const auto disconnected = simaai::neat::test::read_text_stream(port, route, body, [] {}, true);
    require(disconnected.body.find("data: [DONE]") == std::string::npos &&
                disconnected.body.find("\"done\":true") == std::string::npos,
            route + ": reset happened after the terminal event");
    const auto followup_start = std::chrono::steady_clock::now();
    require_text_success(client, route, text_request(route, false));
    const auto followup_time = std::chrono::steady_clock::now() - followup_start;
    require(followup_time < full_time * 3 / 4,
            route + ": next request waited for the abandoned reply");
    const auto stop = parse_response(client.Post("/stop", "", "application/json"), "/stop");
    require(stop.at("cancelled_streams") == 0, route + ": orphaned active stream");
  }
}

void check_stop_requests(int port) {
  const std::string route = "/v1/chat/completions";
  using namespace simaai::neat::test;
  for (const bool select : {true, false}) {
    std::promise<void> first;
    auto ready = first.get_future();
    auto reader = std::async(std::launch::async, [&] {
      return read_text_stream(port, route, long_text_request(route).dump(),
                              [&] { first.set_value(); });
    });
    require(ready.wait_for(kFirstChunkDeadline) == std::future_status::ready,
            "/stop test did not receive generated text");
    auto client = make_client(port);
    constexpr char kNulStopBody[] = "{\"model\":\"llm\"}\0junk";
    for (const auto& bad : std::initializer_list<std::string>{
             "{bad json", "[]", R"({"model":2})", R"({"model":null})",
             std::string(kNulStopBody, sizeof(kNulStopBody) - 1)}) {
      const auto error = parse_error_response(client.Post("/stop", bad, "application/json"), 400,
                                              "/stop: " + Json(bad).dump());
      require(error.at("type") == "invalid_request_error", "/stop returned the wrong error type");
    }
    parse_error_response(client.Post("/stop", R"({"model":"unknown"})", "application/json"), 404,
                         "/stop");
    if (select) {
      // Both query and multipart selectors take precedence over a JSON selector.
      const auto query = parse_response(
          client.Post("/stop?model=vlm", R"({"model":"llm"})", "application/json"), "/stop query");
      require(query.at("model") == "vlm" && query.at("cancelled_streams") == 0,
              "/stop did not honor the query selector");
      const httplib::MultipartFormDataItems form = {{"model", "vlm", "", ""}};
      const auto file = parse_response(client.Post("/stop", form), "/stop form");
      require(file.at("model") == "vlm" && file.at("cancelled_streams") == 0,
              "/stop did not honor the multipart selector");
    }
    const auto result =
        parse_response(client.Post("/stop", select ? R"({"model":"llm","unused":"\u0000"})" : "",
                                   "application/json"),
                       "/stop");
    require(result.at("model") == (select ? "llm" : "*") && result.at("cancelled_streams") == 1,
            "valid /stop must still find the active stream after malformed requests");
    require_cancelled_openai_stream(reader.get());
  }
}

void stop_during_stream(int port, simaai::neat::genai::GenAIServer& server,
                        const std::string& route) {
  using namespace simaai::neat::test;
  std::promise<void> first;
  auto ready = first.get_future();
  auto reader = std::async(std::launch::async, [&] {
    return read_text_stream(port, route, long_text_request(route).dump(),
                            [&] { first.set_value(); });
  });
  const bool got_text = ready.wait_for(kFirstChunkDeadline) == std::future_status::ready;
  server.stop();
  require(got_text, "server stop test did not receive generated text");
  const auto capture = reader.get();
  if (!route.starts_with("/api/")) {
    require_cancelled_openai_stream(capture);
    return;
  }
  // An Ollama-compatible stream ends with exactly one final line, which says interrupted.
  const auto done = capture.body.find("\"done\":true");
  const auto last = capture.body.rfind('\n', capture.body.size() - 2);
  const auto final_line = Json::parse(capture.body.substr(last == std::string::npos ? 0 : last));
  require(capture.first_text && done != std::string::npos &&
              capture.body.find("\"done\":true", done + 1) == std::string::npos &&
              final_line.value("done", false) &&
              final_line.value("done_reason", "") == "interrupted",
          route + ": stop() must end the stream with one interrupted final line: " + capture.body);
}

void request_multi_turn(int port) {
  // The server must accept a history with an assistant turn and answer it like any request.
  // This checks that the request is accepted and answered, not what the model remembers.
  // The non-empty answer depends on the model; the server does not guarantee it.
  const Json body = post_chat(
      port,
      {{"model", "llm"},
       {"stream", false},
       {"max_tokens", 96},
       {"messages", Json::array({{{"role", "user"}, {"content", "My name is Alice. Remember it."}},
                                 {{"role", "assistant"}, {"content", "Got it, Alice."}},
                                 {{"role", "user"},
                                  {"content", "What is my name? Reply with the name only."}}})}},
      "multi-turn");
  require_chat_completion_shape(body, "multi-turn");
  const std::string text = body.at("choices").at(0).at("message").at("content").get<std::string>();
  std::cout << "GENAI_SERVER_MULTI_TURN text=" << text << "\n";
  require(!trim_text(text).empty(), "multi-turn: expected a text answer");
}

void reject_unknown_model(int port) {
  auto client = make_client(port);
  const Json request = {{"model", "no-such-model"},
                        {"messages", Json::array({{{"role", "user"}, {"content", "Hello"}}})}};
  const Json error =
      parse_error_response(client.Post("/v1/chat/completions", request.dump(), "application/json"),
                           404, "unknown model");
  require(error.value("type", Json()) == "invalid_request_error",
          "unknown model: error type should be invalid_request_error, got " + error.dump());
  require(error.value("message", Json()).is_string(),
          "unknown model: error message should be a string, got " + error.dump());
  require_contains(error.at("message").get<std::string>(), "no-such-model",
                   "unknown model: error message should name the model");
}

void request_streamed_chunks(int port) {
  auto client = make_client(port);
  const Json request = {
      {"model", "llm"},
      {"stream", true},
      {"max_tokens", 8},
      {"messages",
       Json::array({{{"role", "user"}, {"content", "What is the capital of Germany?"}}})}};
  const auto response = client.Post("/v1/chat/completions", request.dump(), "application/json");
  require(static_cast<bool>(response),
          "streamed chat completion request failed: " + httplib::to_string(response.error()));
  require(response->status == 200, "streamed chat completion returned HTTP " +
                                       std::to_string(response->status) + ": " + response->body);
  std::vector<Json> chunks;
  bool done = false;
  std::size_t start = 0;
  const std::string& body = response->body;
  while (start < body.size()) {
    std::size_t end = body.find('\n', start);
    if (end == std::string::npos) {
      end = body.size();
    }
    const std::string line = trim_text(body.substr(start, end - start));
    start = end + 1;
    if (line.rfind("data:", 0) != 0) {
      continue;
    }
    const std::string payload = trim_text(line.substr(5));
    if (payload == "[DONE]") {
      done = true;
      break;
    }
    Json chunk = Json::parse(payload, nullptr, false);
    require(!chunk.is_discarded(), "stream chunk is not valid JSON: " + payload);
    // A generation error arrives as its own chunk under HTTP 200.
    require(!chunk.contains("error"), "stream returned an error chunk: " + payload);
    chunks.push_back(std::move(chunk));
  }
  require(done, "stream should end with data: [DONE]");
  require(!chunks.empty(), "stream should send at least one chunk before [DONE]");
  const std::string id = chunks.front().at("id").get<std::string>();
  std::string streamed_text;
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    const Json& chunk = chunks.at(i);
    require(chunk.at("object") == "chat.completion.chunk",
            "stream chunks should have object chat.completion.chunk");
    require(chunk.at("id") == id, "every chunk of one stream should carry the same id");
    // chat_chunk sets finish_reason null on content chunks and only the final chunk ends it.
    const Json& finish_reason = chunk.at("choices").at(0).at("finish_reason");
    const Json& delta = chunk.at("choices").at(0).value("delta", Json::object());
    if (delta.contains("content") && delta.at("content").is_string()) {
      streamed_text += delta.at("content").get<std::string>();
    }
    if (i + 1 < chunks.size()) {
      require(finish_reason.is_null(), "only the last stream chunk should carry finish_reason");
    } else {
      require(is_one_of(finish_reason, {"stop", "length"}),
              "the last stream chunk should finish with stop or length");
    }
  }
  std::cout << "GENAI_SERVER_STREAM text=" << streamed_text << "\n";
  // Non-empty text depends on the model; the server only forwards what the model emits.
  require(!trim_text(streamed_text).empty(),
          "the stream should carry generated text, got body: " + body);
}

void check_context_limits(int port, const fs::path& model_dir) {
  const auto config = Json::parse(read_file(model_dir / "devkit/vlm_config.json"));
  const auto window = config.at("pipeline_cfg").at("max_num_tokens").get<std::size_t>();
  std::string oversized;
  for (std::size_t i = 0; i <= window; ++i) {
    oversized += " lorem ipsum";
  }
  for (const bool stream : {false, true}) {
    auto client = make_client(port);
    Json request = {{"model", "llm"},
                    {"max_tokens", 1},
                    {"stream", stream},
                    {"messages", Json::array({{{"role", "user"}, {"content", oversized}}})}};
    require_context_error(client.Post("/v1/chat/completions", request.dump(), "application/json"),
                          "/v1/chat/completions", stream,
                          std::string("oversized prompt") + (stream ? " stream" : ""));

    request["messages"][0]["content"] = "What is the capital of Germany?";
    const auto limited = client.Post("/v1/chat/completions", request.dump(), "application/json");
    require(limited && limited->status == 200, "generation after context error failed");
    require_contains(limited->body, "\"finish_reason\":\"length\"",
                     "token limit was reported as a normal stop");
  }
}

void request_named_contexts(int port, simaai::neat::genai::GenAIServer& server) {
  const Json request = {
      {"model", "llm"},
      {"cache_id", "session-a"},
      {"messages",
       Json::array({{{"role", "user"}, {"content", "What is the capital of Germany?"}}})},
      {"max_tokens", 24},
      {"stream", false},
  };

  auto post = [&](const Json& body, const std::string& label) {
    auto client = make_client(port);
    return parse_response(client.Post("/v1/chat/completions", body.dump(), "application/json"),
                          label);
  };
  const Json first = post(request, "POST /v1/chat/completions session-a cold");
  const std::string first_text =
      first.at("choices").at(0).at("message").at("content").get<std::string>();
  require(!trim_text(first_text).empty(), "server text completion returned unexpected text");
  require(first.at("cache_created").get<bool>(), "cold request should create session-a");
  require(first.at("usage").at("cached_prompt_tokens").get<std::uint32_t>() == 0U,
          "cold request should not report cached prompt tokens");

  const Json second = post(request, "POST /v1/chat/completions session-a warm");
  const std::string second_text =
      second.at("choices").at(0).at("message").at("content").get<std::string>();
  require(trim_text(second_text) == trim_text(first_text),
          "warm server text completion changed generated text");
  require(!second.at("cache_created").get<bool>(), "warm request should reuse session-a");
  require(second.at("usage").at("cached_prompt_tokens").get<std::uint32_t>() > 0U,
          "warm request should report cached prompt tokens");

  Json second_session = request;
  second_session["cache_id"] = "session-b";
  (void)post(second_session, "POST /v1/chat/completions session-b cold");
  require(server.cache_count("llm") == 2U, "server should report two assigned caches");

  Json over_capacity = request;
  over_capacity["cache_id"] = "session-c";
  auto client = make_client(port);
  const auto rejected =
      client.Post("/v1/chat/completions", over_capacity.dump(), "application/json");
  require(rejected != nullptr, "capacity request failed without an HTTP response");
  require(rejected->status == 429, "cache capacity should return HTTP 429");
  const Json rejected_body = Json::parse(rejected->body);
  require(rejected_body.at("error").at("type") == "cache_capacity_error",
          "cache capacity should return the typed server error");

  const Json remove_body = parse_response(
      client.Post("/remove_cache", R"({"model":"llm","cache_id":"session-a"})", "application/json"),
      "POST /remove_cache");
  require(remove_body.at("removed").get<bool>(), "session-a should be removed");
  require(server.cache_count("llm") == 1U, "server cache count should decrease after removal");

  (void)parse_response(client.Post("/clear_caches", R"({"model":"llm"})", "application/json"),
                       "POST /clear_caches");
  require(server.cache_count("llm") == 0U, "server cache clear should release all IDs");
  std::cout << "GENAI_SERVER_TEXT text=" << first_text << "\n";
}

void reject_unsupported_thinking(int port) {
  const std::vector<std::pair<std::string, Json>> requests = {
      {"/v1/chat/completions",
       {{"model", "llm"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Hello"}}})},
        {"enable_thinking", true},
        {"stream", true}}},
      {"/v1/completions",
       {{"model", "llm"}, {"prompt", "Hello"}, {"enable_thinking", true}, {"stream", true}}},
      {"/api/chat",
       {{"model", "llm"},
        {"messages", Json::array({{{"role", "user"}, {"content", "Hello"}}})},
        {"think", true},
        {"stream", true}}},
      {"/api/generate", {{"model", "llm"}, {"prompt", "Hello"}, {"think", true}, {"stream", true}}},
  };

  for (const auto& [path, request] : requests) {
    auto client = make_client(port);
    const auto response = client.Post(path, request.dump(), "application/json");
    require(response != nullptr, path + " unsupported-thinking request failed");
    require(response->status == 400, path + " should reject unsupported thinking with HTTP 400");
    const Json body = Json::parse(response->body);
    require(body.at("error").at("message") == "Thinking is not supported for this model",
            path + " returned an unexpected unsupported-thinking error");
  }
}

void validate_lora_requests(int port) {
  const std::vector<std::pair<std::string, Json>> bad_requests = {
      {"/set_lora", {{"model", "llm"}, {"name", "../adapter"}}},
      {"/set_lora", {{"model", "llm"}}},
      {"/unset_lora", Json::object()},
      {"/unset_lora", {{"model", "asr"}}},
  };
  for (const auto& [path, request] : bad_requests) {
    auto client = make_client(port);
    const auto response = client.Post(path, request.dump(), "application/json");
    require(response != nullptr, path + " validation request failed");
    require(response->status == 400, path + " should reject invalid LoRA input with HTTP 400");
  }

  auto client = make_client(port);
  const auto unknown = client.Post("/unset_lora", R"({"model":"unknown"})", "application/json");
  require(unknown != nullptr, "/unset_lora unknown-model request failed");
  require(unknown->status == 404, "/unset_lora should reject an unknown model with HTTP 404");
}

void request_image_completion(int port, const fs::path& image_path) {
  auto client = make_client(port);
  const std::string data_uri = "data:image/jpeg;base64," + base64_encode(read_file(image_path));
  const Json request = {
      {"model", "vlm"},
      {"messages",
       Json::array(
           {{{"role", "user"},
             {"content",
              Json::array({{{"type", "text"}, {"text", "Describe this image in a short phrase."}},
                           {{"type", "image_url"}, {"image_url", {{"url", data_uri}}}}})}}})},
      {"max_tokens", 48},
      {"stream", false},
  };
  const Json body =
      parse_response(client.Post("/v1/chat/completions", request.dump(), "application/json"),
                     "POST /v1/chat/completions image");
  const std::string text = body.at("choices").at(0).at("message").at("content").get<std::string>();
  std::cout << "GENAI_SERVER_VLM text=" << text << "\n";
  require(!trim_text(text).empty(), "server image chat expected non-empty generated text");

  auto media_only = request;
  media_only["messages"][0]["content"].erase(0);
  media_only["max_tokens"] = 1;
  (void)parse_response(client.Post("/v1/chat/completions", media_only.dump(), "application/json"),
                       "POST /v1/chat/completions media-only turn");
}

// The expected transcripts are what the default ASR model produces. A model chosen through
// SIMA_TEST_LLIMA_ASR_MODEL only has to produce some text; the other fields are still checked.
void request_audio(int port, const fs::path& audio_path, const std::string& endpoint,
                   const std::string& task, const std::string& expected_text,
                   const std::string& expected_language, bool default_asr_model) {
  auto client = make_client(port);
  httplib::MultipartFormDataItems items = {
      {"model", "asr", "", ""},
      {"file", read_file(audio_path), audio_path.filename().string(), "audio/wav"},
  };
  const Json body = parse_response(client.Post(endpoint, items), "POST " + endpoint);
  const std::string text = body.at("text").get<std::string>();
  std::cout << "GENAI_SERVER_ASR text=" << text << "\n";
  if (default_asr_model) {
    require(normalize_transcript(text) == expected_text,
            "server audio " + task + " returned unexpected text");
  } else {
    std::cout << "GENAI_SERVER_ASR exact check not run: ASR model is not the default\n";
    require(!trim_text(text).empty(), "server audio " + task + " returned no text");
  }
  require(body.at("task") == task, "server audio response should report task=" + task);
  require(body.at("language") == expected_language,
          "server audio request should report detected language " + expected_language);
  const double no_speech_prob = body.at("no_speech_prob").get<double>();
  require(std::isfinite(no_speech_prob), "server audio no_speech_prob should be finite");
  require(no_speech_prob >= 0.0 && no_speech_prob <= 1.0,
          "server audio no_speech_prob should be within [0, 1]");
  require(std::isfinite(body.at("avg_logprob").get<double>()),
          "server audio avg_logprob should be finite");
}

// Sends a transcription with optional form fields and returns the text, or the joined chunks
// when streaming.
std::string transcribe_with_fields(int port, const fs::path& audio_path,
                                   const httplib::MultipartFormDataItems& fields, bool stream,
                                   const std::string& label) {
  auto client = make_client(port);
  httplib::MultipartFormDataItems items = {
      {"model", "asr", "", ""},
      {"file", read_file(audio_path), audio_path.filename().string(), "audio/wav"},
  };
  items.insert(items.end(), fields.begin(), fields.end());
  if (stream) {
    items.push_back({"stream", "true", "", ""});
  }
  const auto result = client.Post("/v1/audio/transcriptions", items);
  if (!stream) {
    return parse_response(result, label).at("text").get<std::string>();
  }
  require(result && result->status == 200,
          label + ": expected HTTP 200, got " +
              (result ? std::to_string(result->status) + ": " + result->body
                      : httplib::to_string(result.error())));
  std::string text;
  std::istringstream lines(result->body);
  for (std::string line; std::getline(lines, line);) {
    if (line.rfind("data:", 0) != 0 || trim_text(line.substr(5)) == "[DONE]") {
      continue;
    }
    const Json chunk = Json::parse(line.substr(5));
    require(!chunk.contains("error"), label + ": stream reported " + chunk.dump());
    text += chunk.at("text").get<std::string>();
  }
  return text;
}

// The prompt changes the default model's transcript of this recording from
// " Why is the sky blue?" to " why is the sky blue".
void request_audio_prompt(int port, const fs::path& audio_path, bool default_asr_model) {
  const std::string style_prompt = "hey there how are you doing today";
  const std::string plain = transcribe_with_fields(port, audio_path, {}, false, "no prompt");
  const std::string prompted =
      transcribe_with_fields(port, audio_path, {{"prompt", style_prompt, "", ""}}, false, "prompt");
  std::cout << "GENAI_SERVER_ASR_PROMPT plain=" << plain << " prompted=" << prompted << "\n";
  require(transcribe_with_fields(port, audio_path, {{"initial_prompt", style_prompt, "", ""}},
                                 false, "initial_prompt") == prompted,
          "initial_prompt should match prompt");
  require(trim_text(transcribe_with_fields(port, audio_path, {{"prompt", style_prompt, "", ""}},
                                           true, "streamed prompt")) == trim_text(prompted),
          "streamed prompted transcript should match the non-streamed one");
  if (default_asr_model) {
    require(prompted != plain, "prompt should change the transcript");
    require_contains(normalize_transcript(prompted), "why is the sky blue",
                     "prompted transcript should keep the speech");
  }

  auto client = make_client(port);
  for (const bool stream : {false, true}) {
    for (const auto& fields : std::vector<httplib::MultipartFormDataItems>{
             {{"prompt", "sky", "", ""}, {"initial_prompt", "sky", "", ""}},
             {{"prompt", "<|en|> sky", "", ""}}}) {
      httplib::MultipartFormDataItems items = {
          {"model", "asr", "", ""},
          {"file", read_file(audio_path), audio_path.filename().string(), "audio/wav"},
          {"stream", stream ? "true" : "false", "", ""},
      };
      items.insert(items.end(), fields.begin(), fields.end());
      (void)parse_error_response(client.Post("/v1/audio/transcriptions", items), 400,
                                 "invalid prompt fields, stream=" + std::to_string(stream));
    }
  }
  require(transcribe_with_fields(port, audio_path, {}, false, "no prompt after errors") == plain,
          "a later request without a prompt should be unchanged");
}

// /stop must cancel a streamed transcription that has started but not yet delivered text. A
// direct stream on the same model reads a FIFO, which keeps the HTTP stream queued until the test
// writes the audio. /stop only reaches HTTP streams, so the direct stream is not cancelled.
void stop_queued_audio_stream(int port, simaai::neat::genai::GenAIModel& model,
                              const fs::path& audio_path, bool default_asr_model) {
  // A reader that stops early makes the FIFO write fail with EPIPE instead of killing the test.
  std::signal(SIGPIPE, SIG_IGN);
  const fs::path pipe =
      fs::temp_directory_path() / ("genai_server_stop_" + std::to_string(::getpid()) + ".wav");
  fs::remove(pipe);
  require(::mkfifo(pipe.c_str(), 0600) == 0, std::string{"mkfifo failed: "} + std::strerror(errno));
  struct PipeGuard {
    fs::path path;
    ~PipeGuard() {
      std::error_code ec;
      fs::remove(path, ec);
    }
  } pipe_guard{pipe};

  // Destroyed in reverse order: the writer releases the direct stream, the HTTP request then
  // finishes, and the direct stream ends last.
  simaai::neat::genai::GenerationRequest hold;
  hold.audio_file = pipe;
  auto active = model.stream(hold);
  httplib::Result streamed;
  std::jthread client_thread;
  struct Writer {
    int fd = -1;
    std::string audio;
    void release() {
      if (fd < 0)
        return;
      for (std::size_t offset = 0; offset < audio.size();) {
        const auto written = ::write(fd, audio.data() + offset, audio.size() - offset);
        if (written <= 0)
          break;
        offset += static_cast<std::size_t>(written);
      }
      ::close(fd);
      fd = -1;
    }
    ~Writer() {
      release();
    }
  } writer{-1, read_file(audio_path)};

  // Opening the writer confirms that the direct stream holds the model and waits for audio.
  const auto open_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while ((writer.fd = ::open(pipe.c_str(), O_WRONLY | O_NONBLOCK)) < 0) {
    require(errno == ENXIO && std::chrono::steady_clock::now() < open_deadline,
            "direct ASR stream did not open the audio FIFO");
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ::fcntl(writer.fd, F_SETFL, ::fcntl(writer.fd, F_GETFL) & ~O_NONBLOCK);

  const httplib::MultipartFormDataItems items = {
      {"model", "asr", "", ""},
      {"file", read_file(audio_path), audio_path.filename().string(), "audio/wav"},
      {"stream", "true", "", ""},
  };
  client_thread = std::jthread([&] {
    auto client = make_client(port);
    streamed = client.Post("/v1/audio/transcriptions", items);
  });

  std::size_t cancelled = 0;
  const auto stop_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (cancelled == 0 && std::chrono::steady_clock::now() < stop_deadline) {
    auto client = make_client(port);
    const Json body = parse_response(
        client.Post("/stop", Json{{"model", "asr"}}.dump(), "application/json"), "POST /stop");
    cancelled = body.at("cancelled_streams").get<std::size_t>();
    if (cancelled == 0)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  require(cancelled == 1, "/stop should cancel the queued streamed transcription");

  writer.release();
  client_thread.join();
  require(streamed && streamed->status == 200,
          "stopped stream: expected HTTP 200, got " +
              (streamed ? std::to_string(streamed->status) + ": " + streamed->body
                        : httplib::to_string(streamed.error())));
  std::string text;
  Json final_chunk;
  std::istringstream lines(streamed->body);
  for (std::string line; std::getline(lines, line);) {
    if (line.rfind("data:", 0) != 0 || trim_text(line.substr(5)) == "[DONE]") {
      continue;
    }
    final_chunk = Json::parse(line.substr(5));
    require(!final_chunk.contains("error"), "stopped stream reported " + final_chunk.dump());
    text += final_chunk.at("text").get<std::string>();
  }
  std::cout << "GENAI_SERVER_ASR_STOP final=" << final_chunk.dump() << "\n";
  require(final_chunk.value("finish_reason", std::string{}) == "interrupted",
          "stopped stream should finish as interrupted");
  require(trim_text(text).empty(), "stopped stream should not deliver text");

  std::string active_text;
  std::string active_finish;
  for (auto sample = active.next(); sample.has_value(); sample = active.next()) {
    active_text += sample->text;
    if (sample->is_final)
      active_finish = sample->finish_reason;
  }
  require(active_finish == "stop", "/stop should not cancel the direct ASR stream");
  if (default_asr_model) {
    require(normalize_transcript(active_text) == kExpectedAsrText,
            "direct ASR stream returned unexpected text");
  }
}

std::set<fs::path> audio_uploads() {
  std::set<fs::path> uploads;
  for (const auto& entry : fs::directory_iterator(fs::temp_directory_path())) {
    if (entry.path().filename().string().starts_with("sima-neat-openai-audio-"))
      uploads.insert(entry.path());
  }
  return uploads;
}

void check_asr_stream(int port, const fs::path& audio_path) {
  const std::string route = "/v1/audio/transcriptions?model=asr&stream=true";
  const std::string boundary = "NeatAsrStreamBoundary";
  const auto wav = read_file(audio_path);
  const std::string body =
      "--" + boundary +
      "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"test.wav\""
      "\r\nContent-Type: audio/wav\r\n\r\n" +
      wav + "\r\n--" + boundary + "--\r\n";
  const auto before = audio_uploads();
  const auto content_type = "multipart/form-data; boundary=" + boundary;
  const auto require_upload_removed = [&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (audio_uploads() != before && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(audio_uploads() == before, "ASR provider retained the uploaded file");
  };
  for (const bool reset : {false, true}) {
    const auto capture =
        simaai::neat::test::read_text_stream(port, route, body, [] {}, reset, content_type);
    require(capture.first_text, "ASR stream did not produce any text: " + capture.body);
    if (!reset) {
      require(capture.body.ends_with("data: [DONE]\n\n") &&
                  capture.body.find("data: [DONE]") == capture.body.rfind("data: [DONE]"),
              "ASR stream must finish with a single [DONE]");
      require_contains(capture.body, "\"object\":\"audio.transcription.done\"",
                       "ASR stream omitted its terminal object");
    }
    require_upload_removed();
  }

  // A /stop while the client stays connected ends the stream with one interrupted done object.
  for (const std::string result : {"transcription", "translation"}) {
    const std::string stop_route = "/v1/audio/" + result + "s?model=asr&stream=true";
    std::promise<void> first;
    auto ready = first.get_future();
    auto reader = std::async(std::launch::async, [&] {
      return simaai::neat::test::read_text_stream(
          port, stop_route, body, [&] { first.set_value(); }, false, content_type);
    });
    require(ready.wait_for(simaai::neat::test::kFirstChunkDeadline) == std::future_status::ready,
            stop_route + ": no audio text before /stop");
    auto client = make_client(port);
    const auto stopped =
        parse_response(client.Post("/stop", R"({"model":"asr"})", "application/json"), "/stop");
    require(stopped.at("cancelled_streams") == 1, stop_route + ": /stop found no active stream");
    const auto capture = reader.get();
    std::vector<Json> events;
    for (std::size_t start = 0, end = 0;
         (end = capture.body.find('\n', start)) != std::string::npos; start = end + 1) {
      const std::string_view line(capture.body.data() + start, end - start);
      if (line.starts_with("data: {"))
        events.push_back(Json::parse(line.substr(6)));
    }
    const std::string done_object = "audio." + result + ".done";
    const auto is_done = [&](const Json& event) {
      return event.value("object", "") == done_object;
    };
    require(std::count_if(events.begin(), events.end(), is_done) == 1 && is_done(events.back()) &&
                events.back().value("finish_reason", "") == "interrupted" &&
                capture.body.ends_with("data: [DONE]\n\n") &&
                capture.body.find("data: [DONE]") == capture.body.rfind("data: [DONE]"),
            stop_route + ": /stop must end the stream with one interrupted " + done_object +
                " and one [DONE]: " + capture.body);
    require_upload_removed();
  }
}

bool serves_models(int port) {
  httplib::Client client("127.0.0.1", port);
  client.set_connection_timeout(1, 0);
  client.set_read_timeout(5, 0);
  const auto result = client.Get("/v1/models");
  return result && result->status == 200;
}

// stop() while start() or serve() warms up must end that startup. A direct stream holds the
// model, so the warm-up waits behind it until the test cancels the stream.
void check_stop_during_warmup(const std::shared_ptr<simaai::neat::genai::GenAIModel>& model,
                              bool background) {
  using namespace std::chrono_literals;
  const char* api = background ? "start()" : "serve()";
  const int port = choose_free_port();
  g_watched_port_opened = false;
  g_watched_port = port;
  simaai::neat::genai::GenAIServer server({"127.0.0.1", static_cast<std::uint16_t>(port)});
  server.add_model("llm", model);
  simaai::neat::genai::GenerationRequest request;
  request.prompt = "Write the numbers from 1 to 2000 separated by commas. Do not stop early.";
  request.max_new_tokens = 1024;
  auto stream = model->stream(request);
  bool generating = false;
  for (auto sample = stream.next(); sample && !sample->is_final; sample = stream.next()) {
    generating = !sample->text.empty();
    if (generating)
      break;
  }
  require(generating, std::string(api) + ": the direct stream produced no text");

  // Warm-up takes one more owner of each registered model while it waits.
  const auto baseline = model.use_count();
  auto starting = std::async(std::launch::async, [&] {
    if (background)
      server.start();
    else
      server.serve();
  });
  const auto deadline = std::chrono::steady_clock::now() + 60s;
  while (model.use_count() <= baseline && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(5ms);
  const bool warming = model.use_count() > baseline;
  server.stop();
  stream.cancel();
  std::optional<simaai::neat::genai::TokenSample> last;
  for (auto sample = stream.next(); sample; sample = stream.next())
    last = std::move(sample);

  // Own the startup until it ends: a listener that escaped the stop is stopped once reachable.
  bool escaped = false;
  while (starting.wait_for(20ms) != std::future_status::ready) {
    if (!escaped && serves_models(port)) {
      escaped = true;
      server.stop();
    }
  }
  std::string error;
  try {
    starting.get();
  } catch (const std::exception& e) {
    error = e.what();
  }
  if (background && error.empty()) {
    escaped = serves_models(port);
    server.stop();
  }
  g_watched_port = -1;

  require(warming, std::string(api) + " did not reach the warm-up behind the direct stream");
  require(last && last->is_final && last->finish_reason == "interrupted",
          std::string(api) + ": the direct stream was not interrupted");
  if (background) {
    require_contains(error, "GenAIServer::start: stopped during warm-up",
                     "start() must report a stop during warm-up");
  } else {
    require(error.empty(), "serve() stopped during warm-up threw: " + error);
  }
  require(!g_watched_port_opened,
          std::string(api) + " opened the port after stop() during warm-up");
  require(!escaped, std::string(api) + " listened after stop() during warm-up");
  require(server.model_names().empty(), std::string(api) + " kept models after the stop");
  require(!serves_models(port), std::string(api) + " left the port served");
  server.add_model("llm", model);
  server.start();
  require(serves_models(port), std::string(api) + ": restart after the stop did not serve");
  server.stop();
}

} // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      throw std::runtime_error("genai_server_http_test requires repository root argument");
    }

    const fs::path text_model_dir = simaai::neat::test::resolve_genai_model_dir(
        kTextModelEnv, simaai::neat::test::kDefaultTextModelName, "LLiMa text",
        "devkit/vlm_config.json");
    const fs::path vlm_model_dir = simaai::neat::test::resolve_genai_model_dir(
        kVlmModelEnv, simaai::neat::test::kDefaultVlmModelName, "LLiMa VLM",
        "devkit/vlm_config.json");
    const fs::path asr_model_dir = simaai::neat::test::resolve_genai_model_dir(
        kAsrModelEnv, simaai::neat::test::kDefaultAsrModelName, "LLiMa ASR",
        "devkit/whisper_config.json");
    const fs::path image_path = fixture_path(argv[1], "tests/images/people.jpg");
    const fs::path audio_path = fixture_path(argv[1], "tests/assets/genai/audio.wav");
    const fs::path german_audio_path = fixture_path(argv[1], "tests/assets/genai/audio_de.wav");
    const fs::path sky_audio_path =
        fixture_path(argv[1], "tests/assets/genai/why_is_the_sky_blue.wav");
    const int port = choose_free_port();

    std::cout << "GENAI_SERVER text_model_dir=" << text_model_dir << "\n";
    std::cout << "GENAI_SERVER vlm_model_dir=" << vlm_model_dir << "\n";
    std::cout << "GENAI_SERVER asr_model_dir=" << asr_model_dir << "\n";
    std::cout << "GENAI_SERVER port=" << port << "\n";

    simaai::neat::genai::GenAIServerOptions options;
    options.host = "127.0.0.1";
    options.port = port;
    options.enable_cache_management = true;
    simaai::neat::genai::GenAIServer server(options);
    ServerGuard guard(server);
    simaai::neat::genai::GenAIModelOptions text_model_options;
    text_model_options.max_cache_slots = 2;
    server.add_model(text_model_dir, "llm", text_model_options);
    server.add_model(vlm_model_dir, "vlm");
    auto asr_model = std::make_shared<simaai::neat::genai::GenAIModel>(asr_model_dir);
    server.add_model("asr", asr_model);
    server.start();
    wait_for_server(port);

    require_model_list_contains(port);
    reject_unsupported_thinking(port);
    reject_unknown_model(port);
    reject_invalid_tool_options(port);
    validate_lora_requests(port);
    const bool default_text_model =
        text_model_dir.filename() == simaai::neat::test::kDefaultTextModelName;
    const bool default_asr_model =
        asr_model_dir.filename() == simaai::neat::test::kDefaultAsrModelName;
    server.clear_caches("llm");
    request_named_contexts(port, server);
    request_text_completion(port, default_text_model);
    require_unique_completion_ids(port);
    request_streamed_chunks(port);
    // The pinned scenario expects the answer of the default text model. With another model
    // selected through SIMA_TEST_LLIMA_TEXT_MODEL the scenario is not run; the remaining new
    // checks need only a model that answers with text.
    if (default_text_model) {
      request_pinned_weather_tool_call(port);
    } else {
      std::cout << "GENAI_SERVER_PINNED_TOOL_CALL not run: text model "
                << text_model_dir.filename().string() << " is not the default\n";
    }
    request_with_tools(port);
    request_tool_choice_none(port);
    request_multi_turn(port);
    check_context_limits(port, text_model_dir);
    request_image_completion(port, image_path);
    request_audio(port, audio_path, "/v1/audio/transcriptions", "transcribe", kExpectedAsrText,
                  "en", default_asr_model);
    request_audio(port, german_audio_path, "/v1/audio/translations", "translate",
                  kExpectedTranslation, "de", default_asr_model);
    request_audio_prompt(port, sky_audio_path, default_asr_model);
    stop_queued_audio_stream(port, *asr_model, audio_path, default_asr_model);

    std::vector<std::string> failures;
    auto regression = [&](const char* name, auto run) {
      try {
        run();
        std::cout << "GENAI_SERVER_REGRESSION " << name << " PASS\n";
      } catch (const std::exception& e) {
        failures.emplace_back(std::string{name} + ": " + e.what());
      }
    };
    regression("request-validation", [&] { check_request_validation(port); });
    regression("disconnected-streams", [&] { check_disconnected_streams(port); });
    regression("stop-route", [&] { check_stop_requests(port); });
    regression("asr-stream", [&] { check_asr_stream(port, audio_path); });
    regression("background-stop", [&] {
      stop_during_stream(port, server, "/v1/completions");
      require(server.model_names().empty(), "background stop did not release its model registry");
    });
    server.stop();
    regression("restart", [&] {
      server.add_model(text_model_dir, "llm", text_model_options);
      server.start();
      request_text_completion(port, default_text_model);
      stop_during_stream(port, server, "/api/chat");
    });
    // One text model for the remaining servers, so the warm-up cases can hold it.
    const auto text_model =
        std::make_shared<simaai::neat::genai::GenAIModel>(text_model_dir, text_model_options);
    regression("direct-serve-stop", [&] {
      server.add_model("llm", text_model);
      simaai::neat::test::with_direct_genai_server(server, port, std::chrono::seconds(30), [&] {
        stop_during_stream(port, server, "/v1/chat/completions");
      });
      require(server.model_names().empty(), "direct serve did not release models after draining");
    });
    regression("start-warmup-stop", [&] { check_stop_during_warmup(text_model, true); });
    regression("serve-warmup-stop", [&] { check_stop_during_warmup(text_model, false); });
    for (const auto& failure : failures)
      std::cerr << "[ERR] " << failure << "\n";
    if (!failures.empty())
      return 1;
    std::cout << "[OK] genai_server_http_test passed\n";
    return 0;
  } catch (const SkipTest& e) {
    return skip_long_test(e.what());
  } catch (const std::exception& e) {
    if (is_dispatcher_unavailable(e.what())) {
      return skip_long_test("dispatcher unavailable");
    }
    std::cerr << "[ERR] " << e.what() << "\n";
    return 1;
  }
}
