#pragma once

#include "genai/GenAIServer.h"
#include "test_utils.h"

#include <httplib.h>

#include <chrono>
#include <exception>
#include <future>
#include <string>

namespace simaai::neat::test {

template <class Check>
void with_direct_genai_server(genai::GenAIServer& server, int port,
                              std::chrono::steady_clock::duration ready_timeout, Check check) {
  using namespace std::chrono_literals;
  httplib::Client client("127.0.0.1", port);
  client.set_connection_timeout(1, 0);
  client.set_read_timeout(1, 0);
  client.set_write_timeout(1, 0);
  const auto deadline = std::chrono::steady_clock::now() + ready_timeout;
  auto serving = std::async(std::launch::async, [&] { server.serve(); });
  std::exception_ptr failure;
  bool listening = false;
  bool ready_in_time = false;
  // A failed deadline still owns serve(): stop only after it can close the listener.
  while (serving.wait_for(0ms) != std::future_status::ready) {
    try {
      if (!listening) {
        const auto result = client.Get("/v1/models");
        listening = result && result->status == 200;
        ready_in_time = listening && std::chrono::steady_clock::now() < deadline;
        if (ready_in_time && !failure)
          check();
      }
      if (listening) {
        server.stop();
        break;
      }
    } catch (...) {
      if (!failure)
        failure = std::current_exception();
    }
    serving.wait_for(20ms);
  }
  try {
    serving.get();
  } catch (...) {
    if (!failure)
      throw;
  }
  if (failure)
    std::rethrow_exception(failure);
  require(ready_in_time, "GenAIServer did not become ready on port " + std::to_string(port));
}

} // namespace simaai::neat::test
