#pragma once

#include "test_utils.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <sys/socket.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace simaai::neat::test {

inline constexpr auto kFirstChunkDeadline = std::chrono::seconds(45);

struct HttpStreamCapture {
  std::string body;
  bool first_text = false;
};

inline bool is_text_chunk(const nlohmann::json& chunk, std::string_view route) {
  if (chunk.contains("error"))
    return false;
  if (route == "/api/chat")
    return !chunk.at("done").get<bool>() &&
           !chunk.at("message").value("content", std::string{}).empty();
  if (route == "/api/generate")
    return !chunk.at("done").get<bool>() && !chunk.at("response").get<std::string>().empty();
  if (route.starts_with("/v1/audio/"))
    return !chunk.value("text", std::string{}).empty();

  const auto& choice = chunk.at("choices").at(0);
  if (!choice.at("finish_reason").is_null())
    return false;
  return route == "/v1/chat/completions"
             ? !choice.at("delta").value("content", std::string{}).empty()
             : !choice.at("text").get<std::string>().empty();
}

template <class OnFirstText>
HttpStreamCapture read_text_stream(int port, const std::string& route, const std::string& body,
                                   OnFirstText on_first_text, bool reset = false,
                                   const std::string& content_type = "application/json") {
  httplib::Client client("127.0.0.1", port);
  client.set_connection_timeout(5, 0);
  client.set_read_timeout(90, 0);
  client.set_write_timeout(10, 0);
  if (reset) {
    client.set_socket_options([](socket_t socket) {
      const struct linger immediate_reset {
        1, 0
      };
      require(::setsockopt(socket, SOL_SOCKET, SO_LINGER, &immediate_reset,
                           sizeof(immediate_reset)) == 0,
              "could not configure the test client's reset");
    });
  }
  HttpStreamCapture capture;
  std::size_t start = 0;
  int status = 0;
  std::string content_types;
  std::size_t content_type_count = 0;
  httplib::Request request;
  request.method = "POST";
  request.path = route;
  request.headers.emplace("Content-Type", content_type);
  request.body = body;
  request.response_handler = [&](const httplib::Response& response) {
    status = response.status;
    // Checked after send(), so a wrong header cannot skip the cancellation controls below.
    const auto [first, last] = response.headers.equal_range("Content-Type");
    for (auto it = first; it != last; ++it, ++content_type_count)
      content_types += (content_types.empty() ? "" : ", ") + it->second;
    return true;
  };
  request.content_receiver = [&](const char* data, std::size_t size, std::uint64_t, std::uint64_t) {
    capture.body.append(data, size);
    if (status != 200 || capture.first_text)
      return true;
    for (auto end = capture.body.find('\n', start); end != std::string::npos;
         end = capture.body.find('\n', start)) {
      std::string_view line(capture.body.data() + start, end - start);
      start = end + 1;
      if (line.starts_with("data: "))
        line.remove_prefix(6);
      if (line.empty() || line == "[DONE]")
        continue;
      const auto chunk = nlohmann::json::parse(line);
      if (is_text_chunk(chunk, route)) {
        capture.first_text = true;
        on_first_text();
        return !reset;
      }
    }
    return true;
  };
  const auto response = client.send(request);
  require(status == 200, route + " stream did not start: " + capture.body);
  const std::string expected_type =
      route.starts_with("/api/") ? "application/x-ndjson" : "text/event-stream";
  require(content_type_count == 1 && content_types == expected_type,
          route + " stream must send one Content-Type " + expected_type + ", got " +
              std::to_string(content_type_count) + ": " + content_types);
  if (reset) {
    require(!response && response.error() == httplib::Error::Canceled && capture.first_text,
            route + " did not reset after the first generated text chunk: " + capture.body);
  } else {
    require(static_cast<bool>(response),
            route + " stream failed: " + httplib::to_string(response.error()));
  }
  return capture;
}

inline void require_cancelled_openai_stream(const HttpStreamCapture& capture) {
  require(capture.first_text, "cancellation test never received generated text");
  constexpr std::string_view kDone = "data: [DONE]\n\n";
  const auto cancelled = capture.body.find("\"type\":\"request_cancelled\"");
  const auto done = capture.body.find(kDone);
  require(cancelled != std::string::npos && done > cancelled && capture.body.ends_with(kDone),
          "expected request_cancelled followed by [DONE]: " + capture.body);
  require(capture.body.find(kDone, done + kDone.size()) == std::string::npos &&
              capture.body.find("\"finish_reason\":\"stop\"") == std::string::npos &&
              capture.body.find("\"finish_reason\":\"length\"") == std::string::npos,
          "cancelled stream also sent a natural completion");
}

} // namespace simaai::neat::test
