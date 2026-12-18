#include "genai/GenAIModel.h"
#include "genai/GenAIServer.h"
#include "genai_http_stream_test_utils.h"
#include "genai_test_utils.h"
#include "test_utils.h"

#include <httplib.h>
#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <future>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>

using namespace simaai::neat::genai;

namespace {
int free_port() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  require(fd >= 0, "Could not create port-probe socket");
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    throw std::runtime_error("Could not bind port-probe socket");
  }
  socklen_t size = sizeof(addr);
  const auto status = ::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &size);
  ::close(fd);
  require(status == 0, "Could not read port-probe socket");
  return ntohs(addr.sin_port);
}

void check_http(const std::shared_ptr<GenAIModel>& model) {
  const auto port = static_cast<uint16_t>(free_port());
  GenAIServer server({"127.0.0.1", port, true});
  server.add_model("llm", model);
  server.add_model("alias", model);
  server.start();
  httplib::Client client("127.0.0.1", port);
  client.set_connection_timeout(5, 0);
  client.set_read_timeout(120, 0);
  client.set_write_timeout(10, 0);
  for (int i = 0; i < 100; ++i) {
    if (const auto ready = client.Get("/v1/models"); ready && ready->status == 200)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  require(server.cache_count("llm") == 0, "Server warmup retained an assigned slot");
  auto post = [&](const std::string& route, const Json& body, int status) {
    const auto response = client.Post(route, body.dump(), "application/json");
    require(response && response->status == status, "Unexpected HTTP status for " + route);
    return Json::parse(response->body);
  };
  Json request = {{"model", "llm"}, {"cache_id", "a"}, {"prompt", "Say hello."}, {"max_tokens", 8}};
  auto cold = post("/v1/completions", request, 200);
  require(cold.at("cache_created") == true, "HTTP cold context was not created");
  require(cold.at("usage").at("cached_prompt_tokens") == 0, "HTTP cold context reused tokens");
  request["model"] = "alias";
  auto warm = post("/v1/completions", request, 200);
  require(warm.at("cache_created") == false, "Aliases did not share the cache pool");
  require(warm.at("usage").at("cached_prompt_tokens").get<unsigned>() > 0,
          "HTTP warm context did not reuse tokens");
  request["cache_id"] = "b";
  post("/v1/completions", request, 200);
  request["cache_id"] = "c";
  require(post("/v1/completions", request, 429).at("error").at("type") == "cache_capacity_error",
          "HTTP capacity error lost its type");
  request["stream"] = true;
  auto response = client.Post("/v1/completions", request.dump(), "application/json");
  require(response && response->status == 200 &&
              response->body.find("cache_capacity_error") != std::string::npos &&
              response->body.find("[DONE]") != std::string::npos,
          "SSE capacity failure did not finish with a typed error");
  require(post("/api/generate", request, 200).at("code") == "cache_capacity_error",
          "Ollama capacity failure did not finish with a typed error");
  post("/remove_cache", {{"model", 42}, {"cache_id", "a"}}, 400);
  post("/clear_caches", {{"model", nullptr}}, 400);
  // The JSON parser stops at a raw NUL, so a valid prefix must not act on the cache.
  constexpr char kNulSuffix[] = "\0junk";
  for (const auto& [route, body] :
       {std::pair<std::string, Json>{"/remove_cache", {{"model", "llm"}, {"cache_id", "a"}}},
        std::pair<std::string, Json>{"/clear_caches", {{"model", "llm"}}}}) {
    const auto malformed = body.dump() + std::string(kNulSuffix, sizeof(kNulSuffix) - 1);
    const auto response = client.Post(route, malformed, "application/json");
    require(response && response->status == 400,
            route + ": a body with a raw NUL must be rejected with HTTP 400");
    require(server.cache_count("llm") == 2, route + ": a malformed body changed associations");
  }
  require(server.cache_count("llm") == 2, "Invalid cache requests changed associations");
  post("/remove_cache", {{"model", "llm"}, {"cache_id", "a"}}, 200);
  require(server.cache_count("alias") == 1, "HTTP removal did not release a slot");
  require(post("/remove_cache", {{"model", "llm"}, {"cache_id", "a"}}, 200).at("removed") == false,
          "Removal should be idempotent");
  request["cache_id"] = "";
  post("/v1/completions", request, 400);
  post("/clear_caches", {{"model", "alias"}}, 200);
  require(server.cache_count("llm") == 0, "HTTP clear retained cache associations");

  std::optional<httplib::Result> streaming;
  std::jthread reader([&] {
    httplib::Client stream_client("127.0.0.1", port);
    stream_client.set_read_timeout(120, 0);
    const Json body = {
        {"model", "llm"},
        {"stream", true},
        {"max_tokens", 256},
        {"messages",
         {{{"role", "user"}, {"content", "Count from 1 to 1000, writing every number."}}}}};
    streaming.emplace(stream_client.Post("/v1/chat/completions", body.dump(), "application/json"));
  });
  bool stopped = false;
  for (int attempt = 0; attempt < 100 && !stopped; ++attempt) {
    stopped = post("/stop", {{"model", "llm"}}, 200).at("cancelled_streams") == 1;
    if (!stopped)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  reader.join();
  require(stopped && streaming && *streaming && (*streaming)->status == 200,
          "HTTP stop did not cancel an active stream");
  const auto& cancelled_body = (*streaming)->body;
  const auto cancellation = cancelled_body.find("request_cancelled");
  require(cancellation != std::string::npos &&
              cancelled_body.find("data: [DONE]", cancellation) != std::string::npos,
          "OpenAI SSE cancellation did not send an error followed by completion");
  require(server.cache_count("llm") == 0, "Cancelled stream retained an assigned cache");

  request["model"] = "llm";
  request["cache_id"] = "a";
  auto after_stop = client.Post("/v1/completions", request.dump(), "application/json");
  require(after_stop && after_stop->status == 200 &&
              after_stop->body.find("\"cache_created\":true") != std::string::npos &&
              after_stop->body.find("data: [DONE]") != std::string::npos,
          "The next stream did not complete and retain its cache after cancellation");

  // Qualify the save point using a connected cancellation, not elapsed time.
  server.clear_caches("llm");
  using namespace simaai::neat::test;
  const std::string route = "/v1/chat/completions";
  const auto fresh = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  Json long_request = {
      {"model", "llm"},
      {"cache_id", "cancel-control-" + fresh},
      {"stream", true},
      {"max_tokens", 1024},
      {"messages",
       {{{"role", "user"},
         {"content",
          "Write the numbers from 1 to 2000 separated by commas. Do not stop early."}}}}};
  std::promise<void> first;
  auto ready = first.get_future();
  auto control = std::async(std::launch::async, [&] {
    return read_text_stream(port, route, long_request.dump(), [&] { first.set_value(); });
  });
  require(ready.wait_for(kFirstChunkDeadline) == std::future_status::ready,
          "cache save-point control never received generated text");
  require(post("/stop", {{"model", "llm"}}, 200).at("cancelled_streams") == 1,
          "cache save-point control was not active at the first chunk");
  require_cancelled_openai_stream(control.get());
  const bool releases_before_save = server.cache_count("llm") == 0;
  server.clear_caches("llm");

  long_request["cache_id"] = "abandoned-" + fresh;
  request["cache_id"] = "completed-" + fresh;
  request["stream"] = false;
  auto peer_request = request;
  peer_request["model"] = "alias";
  peer_request["stream"] = true;
  std::promise<void> peer_headers;
  auto peer_ready = peer_headers.get_future();
  std::future<httplib::Result> peer;
  const auto abandoned = read_text_stream(
      port, route, long_request.dump(),
      [&] {
        // Queue a peer on the same model before resetting the original connection.
        peer = std::async(std::launch::async, [&] {
          httplib::Client peer_client("127.0.0.1", port);
          peer_client.set_connection_timeout(5, 0);
          peer_client.set_read_timeout(90, 0);
          peer_client.set_write_timeout(10, 0);
          httplib::Request req;
          req.method = "POST";
          req.path = "/v1/completions";
          req.headers.emplace("Content-Type", "application/json");
          req.body = peer_request.dump();
          req.response_handler = [&](const httplib::Response&) {
            peer_headers.set_value();
            return true;
          };
          return peer_client.send(req);
        });
        require(peer_ready.wait_for(std::chrono::seconds(10)) == std::future_status::ready,
                "peer did not start before the controlled disconnect");
      },
      true);
  require(abandoned.body.find("data: [DONE]") == std::string::npos,
          "abandoned cache test did not reset before the terminal event");

  const auto completed = peer.get();
  require(completed && completed->status == 200 &&
              completed->body.find("\"cache_created\":true") != std::string::npos &&
              completed->body.ends_with("data: [DONE]\n\n") &&
              completed->body.find("request_cancelled") == std::string::npos,
          "peer stream did not complete naturally and create a separate fresh cache");
  const auto terminal = post("/stop", {{"model", "llm"}}, 200);
  require(terminal.at("cancelled_streams") == 0, "disconnected stream remained active");
  require(post("/v1/completions", request, 200).at("cache_created") == false,
          "naturally completed cache was not retained");
  if (releases_before_save) {
    require(server.cache_count("llm") == 1,
            "disconnect retained the interrupted cache before its reusable state was saved");
  } else {
    std::cout << "GENAI_KV_CACHE first-chunk slot release unqualified: "
                 "the cancellation control already retained reusable state\n";
  }

  server.clear_caches("llm");
  server.stop();
  GenerationRequest existing;
  existing.prompt = "Say hello.";
  existing.max_new_tokens = 8;
  existing.cache_id = "a";
  model->run(existing);
  existing.cache_id = "b";
  model->run(existing);
  server.add_model("llm", model);
  server.start();
  require(server.cache_count("llm") == 2, "Startup changed pre-existing associations");
  require(model->run(existing).metrics.cached_prompt_tokens > 0,
          "Startup invalidated a pre-existing prompt context");
  server.stop();

  GenAIServer default_server({"127.0.0.1", port});
  default_server.add_model("llm", model);
  default_server.start();
  for (int i = 0; i < 100; ++i) {
    if (const auto ready = client.Get("/v1/models"); ready && ready->status == 200)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  auto disabled = client.Post("/clear_caches", R"({"model":"llm"})", "application/json");
  require(disabled && disabled->status == 404, "Cache management was enabled by default");
  require(default_server.cache_count("llm") == 2, "Disabled route changed cache state");
  default_server.stop();
}
} // namespace

int main() {
  try {
    const auto path = simaai::neat::test::resolve_genai_model_dir(
        "SIMA_TEST_LLIMA_TEXT_MODEL", simaai::neat::test::kDefaultTextModelName, "LLiMa text",
        "devkit/vlm_config.json");
    auto model = std::make_shared<GenAIModel>(path, GenAIModelOptions{2});
    GenerationRequest a;
    a.prompt = "What is the capital of Germany?";
    a.max_new_tokens = 24;
    a.cache_id = "a";
    auto invalid = a;
    invalid.cache_id = "invalid";
    invalid.max_new_tokens = UINT16_MAX;
    bool bad_budget = false;
    try {
      model->run(invalid);
    } catch (const std::length_error&) {
      bad_budget = true;
    }
    require(bad_budget && model->cache_count() == 0, "Invalid first use claimed a slot");
    auto b = a;
    b.prompt = "What is the capital of France?";
    b.cache_id = "b";
    const auto gold_a = model->run(a);
    const auto gold_b = model->run(b);
    require(gold_a.metrics.cache_created && gold_b.metrics.cache_created,
            "New public API contexts were not created");
    require(!gold_a.text.empty() && !gold_b.text.empty(), "Expected generated text");
    const auto warm_a = model->run(a);
    require(warm_a.text == gold_a.text && warm_a.metrics.cached_prompt_tokens > 0 &&
                !warm_a.metrics.cache_created,
            "A/B/A did not retain A");
    auto stream = model->stream(b);
    std::string text;
    bool final = false;
    while (const auto sample = stream.next()) {
      require(!final, "Stream returned a sample after completion");
      require(model->cache_count() == 2, "Cache count was unavailable during streaming");
      text += sample->text;
      if (sample->is_final) {
        final = true;
        require(sample->metrics.cached_prompt_tokens > 0 && !sample->metrics.cache_created,
                "Streaming lost warm-context metrics");
      }
    }
    require(final && text == gold_b.text, "Warm B stream changed output or omitted completion");
    auto excess = a;
    excess.cache_id = "excess";
    bool typed = false;
    try {
      model->run(excess);
    } catch (const CacheCapacityError&) {
      typed = true;
    }
    require(typed, "Direct API lost the capacity exception type");
    require(model->cache_count() == 2 && model->cache_bytes_per_slot() > 0,
            "Cache count or memory accounting incorrect");
    require(model->remove_cache("a"), "Direct removal failed");
    a.cache_id.reset();
    require(model->run(a).metrics.cache_created, "Legacy context did not acquire released slot");
    require(model->cache_count() == 2, "Legacy context bypassed slot accounting");
    model->clear_caches();
#if defined(SIMA_WITH_OPENCV)
    if (model->accepts_image()) {
      GenerationRequest image;
      image.prompt = "Name the dominant color.";
      image.system_prompt = "Describe what you see.";
      for (int i = 0; i < 80; ++i)
        *image.system_prompt += " Use precise words.";
      image.max_new_tokens = 24;
      image.cache_id = "red";
      const cv::Mat red(64, 64, CV_8UC3, cv::Scalar(0, 0, 255));
      const cv::Mat blue(64, 64, CV_8UC3, cv::Scalar(255, 0, 0));
      image.images = {red};
      const auto red_result = model->run(image);
      image.cache_id = "blue";
      image.images = {blue};
      const auto blue_result = model->run(image);
      require(red_result.metrics.cached_prompt_tokens == 0 &&
                  blue_result.metrics.cached_prompt_tokens == 0,
              "Independent image contexts should start cold");
      image.cache_id = "red";
      image.images = {red};
      const auto red_again = model->run(image);
      require(red_again.text == red_result.text && red_again.metrics.cached_prompt_tokens > 0,
              "Image identity was not retained across context switches");
      image.images = {blue};
      const auto changed = model->run(image);
      require(changed.text == blue_result.text && changed.metrics.cached_prompt_tokens == 0 &&
                  !changed.metrics.cache_created,
              "Changing pixels did not invalidate the selected context");
      image.cache_id = "blue";
      const auto unchanged = model->run(image);
      require(unchanged.text == blue_result.text && unchanged.metrics.cached_prompt_tokens > 0,
              "Changing one image context invalidated another");
      model->clear_caches();
      std::cout << "GENAI_KV_CACHE_IMAGE result=PASS\n";
    }
#endif
    check_http(model);
    std::cout << "GENAI_KV_CACHE result=PASS\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "GENAI_KV_CACHE result=FAIL error=" << error.what() << '\n';
    return 1;
  }
}
