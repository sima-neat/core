#include "genai/GenAIServer.h"
#include "genai/internal/GenAIServerStreaming.h"
#include "genai_direct_serve_test_utils.h"
#include "test_main.h"

#include <nlohmann/json.hpp>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using simaai::neat::genai::GenAIServer;
using simaai::neat::genai::GenAIServerOptions;

// True when a TCP connection to the loopback port is accepted right now.
bool can_connect(uint16_t port) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  require(fd >= 0, "socket() failed");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  require(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton failed");
  const bool ok = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0;
  ::close(fd);
  return ok;
}

// A free loopback port: bind an ephemeral one and release it again.
uint16_t pick_free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  require(fd >= 0, "socket() failed");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  require(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton failed");
  socklen_t len = sizeof(addr);
  const bool ok = ::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
                  ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0;
  ::close(fd);
  require(ok, "could not reserve a free loopback port");
  return ntohs(addr.sin_port);
}

// A port that another server listens on must be reported to the caller of start() instead of
// being shared, and the same object must start once that port is free.
void start_reports_busy_port_and_can_be_retried() {
  GenAIServerOptions options;
  options.host = "127.0.0.1";
  options.port = pick_free_port();
  GenAIServer first(options);
  first.start();

  GenAIServer second(options);
  const std::string expected = "failed to listen on 127.0.0.1:" + std::to_string(options.port);
  bool threw = false;
  try {
    second.start();
  } catch (const std::runtime_error& e) {
    threw = true;
    require_contains(e.what(), expected, "unexpected start() error");
  }
  first.stop();
  require(threw, "start() on a port another server listens on must throw std::runtime_error");

  second.start();
  second.stop();
}

// stop() right after start() must return instead of waiting on a server that never closes.
void stop_right_after_start_returns() {
  GenAIServerOptions options;
  options.host = "127.0.0.1";
  options.port = 0;

  for (int i = 0; i < 20; ++i) {
    GenAIServer server(options);
    server.start();
    server.stop();
  }
}

// Once start() returns the server must already accept connections, and serve() and a second
// start() must refuse to run a second listener on the same object.
void started_server_accepts_connections_and_rejects_serve() {
  GenAIServerOptions options;
  options.host = "127.0.0.1";
  options.port = pick_free_port();
  GenAIServer server(options);
  server.start();

  require(can_connect(options.port), "start() returned before the server accepted connections");

  bool threw = false;
  try {
    server.serve();
  } catch (const std::runtime_error& e) {
    threw = true;
    require_contains(e.what(), "already running", "unexpected serve() error");
  }
  require(threw, "serve() on a started server must throw std::runtime_error");

  threw = false;
  try {
    server.start();
  } catch (const std::runtime_error& e) {
    threw = true;
    require_contains(e.what(), "already started", "unexpected start() error");
  }
  require(threw, "start() on a started server must throw std::runtime_error");
  server.stop();
}

// start() while serve() blocks on another thread must throw on the caller's thread.
void start_while_serve_is_running_throws() {
  GenAIServerOptions options;
  options.host = "127.0.0.1";
  options.port = pick_free_port();
  GenAIServer server(options);

  simaai::neat::test::with_direct_genai_server(server, options.port, std::chrono::seconds(10), [&] {
    bool threw = false;
    try {
      server.start();
    } catch (const std::runtime_error& e) {
      threw = true;
      require_contains(e.what(), "already running", "unexpected start() error");
    }
    require(threw, "start() while serve() is running must throw std::runtime_error");
  });
}

void direct_serve_can_restart_after_stop_and_caller_join() {
  GenAIServerOptions options;
  options.host = "127.0.0.1";
  options.port = pick_free_port();
  GenAIServer server(options);

  server.stop();
  {
    GenAIServer blocker(options);
    blocker.start();
    bool threw = false;
    try {
      server.serve();
    } catch (const std::runtime_error& e) {
      require_contains(e.what(), "failed to listen", "unexpected direct serve bind failure");
      threw = true;
    }
    require(threw, "a prior stop hid the bind failure from a later serve");
  }

  for (int run = 0; run < 2; ++run) {
    simaai::neat::test::with_direct_genai_server(server, options.port, std::chrono::seconds(10),
                                                 [] {});
  }
  // Destruction, not a second caller, owns the join on the background path.
  server.start();
}

void direct_serve_timeout_still_stops_and_joins() {
  const auto port = pick_free_port();
  GenAIServer server({"127.0.0.1", port});
  bool timed_out = false;
  try {
    simaai::neat::test::with_direct_genai_server(server, port, std::chrono::seconds(0), [] {
      require(false, "direct serve check ran after the deadline");
    });
  } catch (const std::runtime_error& e) {
    require_contains(e.what(), "did not become ready", "unexpected direct serve timeout error");
    timed_out = true;
  }
  require(timed_out, "expired readiness deadline must fail the test");
  server.start();
  server.stop();
}

// Replacing a started server by move assignment must stop it, so the replacement can serve the
// same port.
void move_assignment_stops_the_replaced_server() {
  const auto port = pick_free_port();
  GenAIServer server({"127.0.0.1", port});
  server.start();
  require(can_connect(port), "start() returned before the server accepted connections");
  server = GenAIServer({"127.0.0.1", port});
  require(!can_connect(port), "move assignment left the replaced server listening");
  server.start();
  require(can_connect(port), "the replacement did not serve the same port");
  server.stop();
}

void queued_provider_admission_and_late_stop_source() {
  simaai::neat::genai::internal::ActiveStreams streams;
  streams.open();
  using Registration = simaai::neat::genai::internal::ActiveStreams::Registration;

  Registration queued(streams, "selected");
  Registration peer(streams, "peer");
  require(queued && peer, "running server rejected a stream");
  std::stop_source peer_stop;
  peer.attach(peer_stop);
  require(streams.cancel("selected") == 1 && !peer_stop.stop_requested(),
          "selective cancellation reached the peer stream");

  std::stop_source selected_stop;
  queued.attach(selected_stop);
  require(selected_stop.stop_requested(), "stop was lost before stop-source attachment");

  streams.close();
  require(streams.cancel(std::nullopt) == 2 && peer_stop.stop_requested(),
          "shutdown did not see the registrations already admitted");
  Registration late(streams, "selected");
  require(!late && streams.cancel(std::nullopt) == 2,
          "a queued provider was admitted after shutdown closed registration");
}

void unentered_audio_provider_releases_upload() {
  using simaai::neat::genai::internal::set_audio_content_provider;
  using simaai::neat::genai::internal::TempFileGuard;
  const httplib::MultipartFormData file{"file", "test", "test.wav", "audio/wav"};
  std::optional<httplib::Response> retained;
  std::filesystem::path path;
  bool entered = false;
  {
    httplib::Response response;
    auto upload = std::make_shared<TempFileGuard>(file);
    path = upload->path();
    set_audio_content_provider(
        response, std::move(upload),
        [&](const std::string&, httplib::DataSink&) { return entered = true; });
    retained.emplace(response);
    require(std::filesystem::exists(path), "response did not retain the upload");
  }
  require(std::filesystem::exists(path), "the copied provider lost its upload too soon");
  retained.reset();
  require(!entered && !std::filesystem::exists(path), "unentered provider leaked its upload");
}

void empty_registry_rejects_bad_text_body() {
  const auto port = pick_free_port();
  GenAIServer server({"127.0.0.1", port});
  server.start();
  httplib::Client client("127.0.0.1", port);
  client.set_connection_timeout(5, 0);
  client.set_read_timeout(5, 0);
  client.set_write_timeout(5, 0);
  constexpr char kNulTextBody[] = "{\"model\":\"llm\"}\0junk";
  for (const char* route :
       {"/v1/chat/completions", "/v1/completions", "/api/chat", "/api/generate"}) {
    for (const auto& body :
         std::initializer_list<std::string>{"{bad json", "", "[]", R"({"model":42})",
                                            std::string(kNulTextBody, sizeof(kNulTextBody) - 1)}) {
      const auto result = client.Post(route, body, "application/json");
      const auto label = std::string(route) + ": " + nlohmann::json(body).dump();
      require(result && result->status == 400 &&
                  result->get_header_value("Content-Type").starts_with("application/json"),
              label + " should be rejected as an HTTP 400 JSON response");
      const auto payload = nlohmann::json::parse(result->body);
      require(payload.at("error").at("type") == "invalid_request_error", label + " error type");
    }
  }
}

void failed_terminal_write_does_not_finish_the_sink() {
  httplib::DataSink sink;
  int writes = 0;
  int completions = 0;
  bool writable = false;
  sink.write = [&](const char*, std::size_t) {
    ++writes;
    return writable;
  };
  sink.done = [&] { ++completions; };
  require(!simaai::neat::genai::internal::finish_sink(sink, "terminal"),
          "terminal provider write did not propagate failure");
  require(writes == 1 && completions == 0, "a failed write must not write again or call done");
  writable = true;
  require(simaai::neat::genai::internal::finish_sink(sink, "terminal") && writes == 2 &&
              completions == 1,
          "terminal provider write must call done exactly once on success");
}

} // namespace

RUN_TEST("unit_genai_server_port_in_use_regression_test", ([] {
           start_reports_busy_port_and_can_be_retried();
           stop_right_after_start_returns();
           started_server_accepts_connections_and_rejects_serve();
           start_while_serve_is_running_throws();
           direct_serve_can_restart_after_stop_and_caller_join();
           direct_serve_timeout_still_stops_and_joins();
           move_assignment_stops_the_replaced_server();
           queued_provider_admission_and_late_stop_source();
           unentered_audio_provider_releases_upload();
           failed_terminal_write_does_not_finish_the_sink();
           empty_registry_rejects_bad_text_body();
         }));
