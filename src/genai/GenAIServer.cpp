#include "genai/GenAIServer.h"

#include "genai/GenAIInternal.h"
#include "genai/internal/Base64Media.h"
#include "genai/internal/GenAIServerStreaming.h"
#include "genai/GenAIModel.h"

extern "C" {
#include <libavformat/avformat.h>
}

#include <httplib.h>
#include <nlohmann/json.hpp>

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/imgcodecs.hpp>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace simaai::neat::genai {
namespace {

using internal::finish_sink;
using internal::write_sink;

std::uint64_t unix_time_s() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                        std::chrono::system_clock::now().time_since_epoch())
                                        .count());
}

// OpenAI-style response id: a per-process random salt plus a monotonic counter, so ids never
// repeat within one server and are very unlikely to repeat across restarts.
std::string make_completion_id(const char* prefix) {
  static const std::uint64_t process_salt = [] {
    std::random_device rd;
    return (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
  }();
  static std::atomic<std::uint64_t> counter{0};
  const std::uint64_t sequence = counter.fetch_add(1, std::memory_order_relaxed);
  char suffix[33];
  std::snprintf(suffix, sizeof(suffix), "%016" PRIx64 "%016" PRIx64, process_salt, sequence);
  return std::string(prefix) + suffix;
}

nlohmann::json parse_json_body(const httplib::Request& req) {
  // The parser can treat a literal NUL as EOF and ignore the rest of the body.
  if (const auto nul = req.body.find('\0'); nul != std::string::npos) {
    throw std::invalid_argument("Malformed JSON request body at byte " + std::to_string(nul + 1) +
                                ": unescaped NUL; send valid JSON");
  }
  try {
    return nlohmann::json::parse(req.body);
  } catch (const Json::parse_error& e) {
    throw std::invalid_argument("Malformed JSON request body at byte " + std::to_string(e.byte) +
                                "; send valid JSON");
  } catch (const Json::out_of_range&) {
    throw std::invalid_argument("Malformed JSON request body: number is out of range; "
                                "send valid JSON with representable numbers");
  }
}

std::string request_model_name(const nlohmann::json& body, const char* where) {
  if (!body.is_object()) {
    throw std::invalid_argument(std::string(where) +
                                ": request body must be a JSON object; send an object");
  }
  const auto model = body.find("model");
  if (model == body.end())
    return {};
  if (!model->is_string()) {
    throw std::invalid_argument(std::string(where) +
                                ": model must be a string; send a served model name");
  }
  return model->get<std::string>();
}

void validate_http_text_request(const GenerationRequest& request) {
  try {
    internal::validate_text_generation_request(request);
  } catch (const std::runtime_error& e) {
    throw std::invalid_argument(e.what());
  }
}

void set_json(httplib::Response& res, const nlohmann::json& body, int status = 200) {
  res.status = status;
  res.set_content(body.dump(), "application/json");
}

void set_error(httplib::Response& res, const std::string& message, int status) {
  set_json(res, {{"error", {{"message", message}, {"type", "invalid_request_error"}}}}, status);
}

nlohmann::json cancellation_error() {
  return {{"error", {{"message", "Request was interrupted"}, {"type", "request_cancelled"}}}};
}

bool finish_cancelled_sse(httplib::DataSink& sink) {
  return finish_sink(sink, "data: " + cancellation_error().dump() + "\n\ndata: [DONE]\n\n");
}

// One classification for both wire shapes: the OpenAI error object and Ollama's final line.
nlohmann::json generation_error(const std::exception& error, bool ollama = false) {
  nlohmann::json body =
      ollama ? nlohmann::json{{"error", error.what()}, {"done", true}}
             : nlohmann::json{
                   {"error", {{"message", error.what()}, {"type", "invalid_request_error"}}}};
  auto& fields = ollama ? body : body["error"];
  if (dynamic_cast<const CacheCapacityError*>(&error)) {
    fields[ollama ? "code" : "type"] = "cache_capacity_error";
  } else if (dynamic_cast<const std::length_error*>(&error)) {
    fields["code"] = "context_length_exceeded";
  }
  return body;
}

std::string ollama_stream_error(const std::exception& error) {
  return generation_error(error, true).dump() + "\n";
}

void set_error(httplib::Response& res, const std::exception& error) {
  set_json(res, generation_error(error),
           dynamic_cast<const CacheCapacityError*>(&error) ? 429
           : (dynamic_cast<const std::length_error*>(&error) ||
              dynamic_cast<const std::invalid_argument*>(&error))
               ? 400
               : 500);
}

std::optional<std::string> apply_cache_id(const nlohmann::json& body, GenerationRequest& request) {
  if (!body.contains("cache_id") || body.at("cache_id").is_null()) {
    return std::nullopt;
  }
  if (!body.at("cache_id").is_string() ||
      body.at("cache_id").get_ref<const std::string&>().empty()) {
    return "cache_id must be a non-empty string or null";
  }
  request.cache_id = body.at("cache_id").get<std::string>();
  return std::nullopt;
}

std::optional<std::string> apply_tool_options(const nlohmann::json& body,
                                              GenerationRequest& request) {
  if (body.contains("tools")) {
    if (!body.at("tools").is_array()) {
      return "tools must be an array";
    }
    const auto& tools = body.at("tools");
    for (std::size_t i = 0; i < tools.size(); ++i) {
      const auto& tool = tools.at(i);
      if (!tool.is_object() || !tool.contains("type") || tool.at("type") != "function" ||
          !tool.contains("function") || !tool.at("function").is_object() ||
          !tool.at("function").contains("name") || !tool.at("function").at("name").is_string() ||
          tool.at("function").at("name").get_ref<const std::string&>().empty()) {
        return "tools[" + std::to_string(i) +
               "] must contain type 'function' and a non-empty string function.name";
      }
    }
    request.tools = tools;
  }
  if (body.contains("tool_choice")) {
    const auto& choice = body.at("tool_choice");
    if (!choice.is_null() && (!choice.is_string() || (choice != "auto" && choice != "none"))) {
      return "Only tool_choice 'auto' or 'none' is supported";
    }
    request.tool_choice = choice;
  }
  return std::nullopt;
}

bool parse_bool_string(const std::string& value) {
  return value == "true" || value == "1" || value == "True" || value == "TRUE";
}

std::string normalize_model_name(std::string name) {
  auto starts_with = [](const std::string& text, const std::string& prefix) {
    return text.rfind(prefix, 0) == 0;
  };

  std::transform(name.begin(), name.end(), name.begin(),
                 [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
  for (const std::string& prefix : {"vlm-", "llm-", "asr-"}) {
    if (starts_with(name, prefix)) {
      name.erase(0, prefix.size());
      break;
    }
  }

  std::string out;
  bool last_dash = false;
  for (unsigned char ch : name) {
    const bool keep = std::isalnum(ch) || ch == '.' || ch == '_' || ch == '-';
    const char normalized = keep ? static_cast<char>(ch) : '-';
    if (normalized == '-') {
      if (!last_dash) {
        out.push_back(normalized);
      }
      last_dash = true;
    } else {
      out.push_back(normalized);
      last_dash = false;
    }
  }
  while (!out.empty() && out.front() == '-') {
    out.erase(out.begin());
  }
  while (!out.empty() && out.back() == '-') {
    out.pop_back();
  }
  return out;
}

nlohmann::json parse_config_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Unable to open GenAI model config: " + path.string());
  }
  try {
    return nlohmann::json::parse(in);
  } catch (const nlohmann::json::exception& e) {
    throw std::runtime_error("Malformed GenAI model config " + path.string() + ": " + e.what());
  }
}

std::string config_model_type(const std::filesystem::path& model_root) {
  const auto vlm_config = model_root / "devkit" / "vlm_config.json";
  const auto whisper_config = model_root / "devkit" / "whisper_config.json";
  std::error_code ec;
  if (std::filesystem::is_regular_file(vlm_config, ec)) {
    const auto config = parse_config_file(vlm_config);
    return config.value("model_type", std::string{});
  }
  if (std::filesystem::is_regular_file(whisper_config, ec)) {
    const auto config = parse_config_file(whisper_config);
    return config.value("model_type", std::string{});
  }
  return {};
}

std::string default_served_name(const std::filesystem::path& model_root) {
  std::string name = normalize_model_name(config_model_type(model_root));
  if (name.empty()) {
    name = normalize_model_name(internal::model_id_from_path(model_root));
  }
  if (name.empty()) {
    throw std::runtime_error("Unable to derive served model name from " + model_root.string());
  }
  return name;
}

std::optional<std::uint32_t> read_token_limit(const nlohmann::json& body, const char* key,
                                              const char* field, bool ollama_sentinels = false) {
  const auto value = body.find(key);
  if (value == body.end() || value->is_null())
    return std::nullopt;

  constexpr auto kMaxTokens = std::numeric_limits<std::uint16_t>::max();
  if (value->is_number_unsigned()) {
    const auto limit = value->get<std::uint64_t>();
    if (limit <= kMaxTokens)
      return static_cast<std::uint32_t>(limit);
  } else if (value->is_number_integer()) {
    const auto limit = value->get<std::int64_t>();
    if (limit >= 0 && limit <= kMaxTokens)
      return static_cast<std::uint32_t>(limit);
    // Ollama's -1 (no limit) and -2 (fill the context) set no limit of their own.
    if (ollama_sentinels && (limit == -1 || limit == -2))
      return std::nullopt;
  }
  throw std::invalid_argument(
      std::string(field) + ": expected " + (ollama_sentinels ? "-1, -2 or " : "") +
      "an integer from 0 to 65535, got " +
      (value->is_number() || value->is_boolean() ? value->dump() : value->type_name()) +
      "; supply a limit in range or omit the field");
}

std::optional<std::uint32_t> request_token_limit(const nlohmann::json& body, bool ollama = false) {
  const auto max_tokens = read_token_limit(body, "max_tokens", "max_tokens");
  const auto max_completion_tokens =
      read_token_limit(body, "max_completion_tokens", "max_completion_tokens");
  std::optional<std::uint32_t> num_predict;
  if (ollama && body.contains("options") && !body.at("options").is_null()) {
    const auto& options = body.at("options");
    if (!options.is_object()) {
      throw std::invalid_argument(
          "options: expected a JSON object; send an object or omit options");
    }
    num_predict = read_token_limit(options, "num_predict", "options.num_predict", true);
  }

  // Every supplied limit must be valid, even when another alias takes precedence.
  return max_tokens ? max_tokens : (max_completion_tokens ? max_completion_tokens : num_predict);
}

bool json_bool(const nlohmann::json& body, const char* key, bool default_value = false) {
  if (!body.contains(key)) {
    return default_value;
  }
  const auto& value = body.at(key);
  if (value.is_boolean()) {
    return value.get<bool>();
  }
  if (value.is_string()) {
    return parse_bool_string(value.get<std::string>());
  }
  return default_value;
}

bool request_enable_thinking(const nlohmann::json& body, bool ollama = false) {
  if (ollama) {
    return json_bool(body, "think", false);
  }
  bool enable_thinking = json_bool(body, "enable_thinking", false);
  if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
    enable_thinking =
        json_bool(body.at("chat_template_kwargs"), "enable_thinking", enable_thinking);
  }
  return enable_thinking;
}

// OpenAI exposes reasoning_effort at the top level; chat_template_kwargs wins,
// matching how enable_thinking is read above.
// Returns nullopt when either location holds a present but non-string value, so a
// malformed request cannot silently run at the default effort.
std::optional<std::string> request_reasoning_effort(const nlohmann::json& body,
                                                    const std::string& default_value = "low") {
  std::string effort = default_value;
  if (body.contains("reasoning_effort")) {
    if (!body.at("reasoning_effort").is_string()) {
      return std::nullopt;
    }
    effort = body.at("reasoning_effort").get<std::string>();
  }
  if (body.contains("chat_template_kwargs") && body.at("chat_template_kwargs").is_object()) {
    const auto& kwargs = body.at("chat_template_kwargs");
    if (kwargs.contains("reasoning_effort")) {
      if (!kwargs.at("reasoning_effort").is_string()) {
        return std::nullopt;
      }
      effort = kwargs.at("reasoning_effort").get<std::string>();
    }
  }
  return effort;
}

std::string choice_finish_reason(const std::string& finish_reason) {
  return finish_reason.empty() ? "stop" : finish_reason;
}

nlohmann::json openai_tool_calls_to_ollama(const Json& tool_calls) {
  nlohmann::json out = nlohmann::json::array();
  for (const auto& tool_call : tool_calls) {
    if (!tool_call.contains("function") || !tool_call.at("function").is_object()) {
      continue;
    }
    const auto& fn = tool_call.at("function");
    nlohmann::json args = nlohmann::json::object();
    if (fn.contains("arguments")) {
      const auto& value = fn.at("arguments");
      if (value.is_object()) {
        args = value;
      } else if (value.is_string()) {
        try {
          args = nlohmann::json::parse(value.get_ref<const std::string&>());
        } catch (const nlohmann::json::exception&) {
          args = nlohmann::json::object();
        }
      }
    }
    out.push_back({{"function",
                    {{"name", fn.value("name", std::string{})}, {"arguments", std::move(args)}}}});
  }
  return out;
}

// The assistant message of an /api/chat reply that calls tools, in Ollama's form: "content"
// is an empty string and each call's "arguments" is a JSON object. The streaming and the
// non-streaming reply both build the message here, so their tool calls and content cannot
// differ. The non-streaming reply also carries "thinking"; the streaming one sends it earlier.
nlohmann::json ollama_tool_call_message(const Json& tool_calls) {
  nlohmann::json message = {{"role", "assistant"}, {"content", ""}};
  message["tool_calls"] = openai_tool_calls_to_ollama(tool_calls);
  return message;
}

nlohmann::json chat_message_response(const GenerationResult& result, bool ollama = false) {
  nlohmann::json message;
  if (result.tool_calls.empty()) {
    message = {{"role", "assistant"}, {"content", result.text}};
  } else if (ollama) {
    message = ollama_tool_call_message(result.tool_calls);
  } else {
    message = {{"role", "assistant"}, {"content", nullptr}, {"tool_calls", result.tool_calls}};
  }
  if (!result.reasoning.empty()) {
    message[ollama ? "thinking" : "reasoning_content"] = result.reasoning;
  }
  return message;
}

void add_cache_metrics(nlohmann::json& body, const GenerationMetrics& metrics) {
  body["cached_prompt_tokens"] = metrics.cached_prompt_tokens;
  body["cache_created"] = metrics.cache_created;
}

GenerationMetrics metrics_with_ttft_once(GenerationMetrics metrics, bool& ttft_sent) {
  if (metrics.time_to_first_token_s <= 0.0) {
    return metrics;
  }
  if (ttft_sent) {
    metrics.time_to_first_token_s = 0.0;
    return metrics;
  }
  ttft_sent = true;
  return metrics;
}

std::string chat_chunk(const std::string& model_name, const std::string& completion_id,
                       std::uint64_t created, const std::string& text,
                       const std::optional<std::string>& finish_reason = std::nullopt,
                       const std::optional<GenerationMetrics>& metrics = std::nullopt,
                       bool reasoning = false) {
  nlohmann::json chunk;
  chunk["id"] = completion_id;
  chunk["object"] = "chat.completion.chunk";
  chunk["created"] = created;
  chunk["model"] = model_name;
  if (metrics.has_value()) {
    if (finish_reason.has_value())
      add_cache_metrics(chunk, *metrics);
    if (metrics->time_to_first_token_s > 0.0) {
      chunk["ttft"] = metrics->time_to_first_token_s;
    }
    if (metrics->tokens_per_second > 0.0) {
      chunk["tps"] = metrics->tokens_per_second;
    }
    if (metrics->generated_tokens > 0U) {
      chunk["generated_tokens"] = metrics->generated_tokens;
    }
  }

  nlohmann::json choice;
  choice["index"] = 0;
  if (finish_reason.has_value()) {
    choice["delta"] = nlohmann::json::object();
    choice["finish_reason"] = *finish_reason;
  } else {
    choice["delta"] = {{reasoning ? "reasoning_content" : "content", text}};
    choice["finish_reason"] = nullptr;
  }
  chunk["choices"] = nlohmann::json::array({choice});
  return "data: " + chunk.dump() + "\n\n";
}

std::string chat_tool_call_chunk(const std::string& model_name, const std::string& completion_id,
                                 std::uint64_t created, const Json& tool_calls,
                                 const GenerationMetrics& metrics) {
  nlohmann::json delta_tool_calls = nlohmann::json::array();
  for (std::size_t i = 0; i < tool_calls.size(); ++i) {
    nlohmann::json tool_call = tool_calls.at(i);
    tool_call["index"] = static_cast<int>(i);
    delta_tool_calls.push_back(std::move(tool_call));
  }

  nlohmann::json chunk;
  chunk["id"] = completion_id;
  chunk["object"] = "chat.completion.chunk";
  chunk["created"] = created;
  chunk["model"] = model_name;
  if (metrics.time_to_first_token_s > 0.0) {
    chunk["ttft"] = metrics.time_to_first_token_s;
  }
  if (metrics.tokens_per_second > 0.0) {
    chunk["tps"] = metrics.tokens_per_second;
  }
  if (metrics.generated_tokens > 0U) {
    chunk["generated_tokens"] = metrics.generated_tokens;
  }
  chunk["choices"] = nlohmann::json::array(
      {{{"index", 0}, {"delta", {{"tool_calls", delta_tool_calls}}}, {"finish_reason", nullptr}}});
  return "data: " + chunk.dump() + "\n\n";
}

std::string completion_chunk(const std::string& model_name, const std::string& completion_id,
                             std::uint64_t created, const std::string& text,
                             const std::optional<std::string>& finish_reason = std::nullopt,
                             const std::optional<GenerationMetrics>& metrics = std::nullopt) {
  nlohmann::json chunk;
  chunk["id"] = completion_id;
  chunk["object"] = "text_completion";
  chunk["created"] = created;
  chunk["model"] = model_name;
  if (metrics.has_value()) {
    if (finish_reason.has_value())
      add_cache_metrics(chunk, *metrics);
    if (metrics->time_to_first_token_s > 0.0) {
      chunk["ttft"] = metrics->time_to_first_token_s;
    }
    if (metrics->tokens_per_second > 0.0) {
      chunk["tps"] = metrics->tokens_per_second;
    }
    if (metrics->generated_tokens > 0U) {
      chunk["generated_tokens"] = metrics->generated_tokens;
    }
  }

  nlohmann::json choice;
  choice["index"] = 0;
  choice["text"] = finish_reason.has_value() ? "" : text;
  choice["finish_reason"] =
      finish_reason.has_value() ? nlohmann::json(*finish_reason) : nlohmann::json(nullptr);
  chunk["choices"] = nlohmann::json::array({choice});
  return "data: " + chunk.dump() + "\n\n";
}

const char* asr_task_name(ASRTask task) {
  return task == ASRTask::Translate ? "translate" : "transcribe";
}

const char* asr_result_name(ASRTask task) {
  return task == ASRTask::Translate ? "translation" : "transcription";
}

std::string audio_chunk(ASRTask task, const std::string& text, bool finished,
                        const std::optional<std::string>& finish_reason = std::nullopt,
                        const std::optional<GenerationMetrics>& metrics = std::nullopt,
                        const std::string& language = {},
                        std::optional<float> no_speech_prob = std::nullopt,
                        std::optional<float> avg_logprob = std::nullopt) {
  nlohmann::json chunk;
  const std::string object_prefix = std::string{"audio."} + asr_result_name(task);
  chunk["object"] = object_prefix + (finished ? ".done" : ".chunk");
  chunk["task"] = asr_task_name(task);
  chunk["text"] = text;
  if (finished) {
    chunk["finish_reason"] = finish_reason.value_or("stop");
    if (!language.empty()) {
      chunk["language"] = language;
    }
    if (no_speech_prob.has_value()) {
      chunk["no_speech_prob"] = *no_speech_prob;
    }
    if (avg_logprob.has_value()) {
      chunk["avg_logprob"] = *avg_logprob;
    }
  }
  if (metrics.has_value()) {
    if (metrics->time_to_first_token_s > 0.0) {
      chunk["ttft"] = metrics->time_to_first_token_s;
    }
    if (metrics->tokens_per_second > 0.0) {
      chunk["tps"] = metrics->tokens_per_second;
    }
    if (metrics->generated_tokens > 0U) {
      chunk["generated_tokens"] = metrics->generated_tokens;
    }
  }
  return "data: " + chunk.dump() + "\n\n";
}

std::string ollama_chat_line(const std::string& model_name, const std::string& text, bool done,
                             const std::optional<std::string>& finish_reason = std::nullopt,
                             const std::optional<GenerationMetrics>& metrics = std::nullopt,
                             bool reasoning = false) {
  nlohmann::json body;
  body["model"] = model_name;
  body["message"] = {{"role", "assistant"}, {"content", done ? "" : text}};
  if (!done && reasoning) {
    body["message"]["content"] = "";
    body["message"]["thinking"] = text;
  }
  body["done"] = done;
  if (done) {
    body["done_reason"] = finish_reason.value_or("stop");
  }
  if (metrics.has_value()) {
    if (done)
      add_cache_metrics(body, *metrics);
    if (metrics->time_to_first_token_s > 0.0) {
      body["ttft"] = metrics->time_to_first_token_s;
    }
    if (metrics->tokens_per_second > 0.0) {
      body["tps"] = metrics->tokens_per_second;
    }
    if (metrics->generated_tokens > 0U) {
      body["eval_count"] = metrics->generated_tokens;
    }
  }
  return body.dump() + "\n";
}

std::string ollama_generate_line(const std::string& model_name, const std::string& text, bool done,
                                 const std::optional<std::string>& finish_reason = std::nullopt,
                                 const std::optional<GenerationMetrics>& metrics = std::nullopt,
                                 bool reasoning = false) {
  nlohmann::json body;
  body["model"] = model_name;
  body["response"] = done || reasoning ? "" : text;
  if (!done && reasoning) {
    body["thinking"] = text;
  }
  body["done"] = done;
  if (done) {
    body["done_reason"] = finish_reason.value_or("stop");
  }
  if (metrics.has_value()) {
    if (done)
      add_cache_metrics(body, *metrics);
    if (metrics->time_to_first_token_s > 0.0) {
      body["ttft"] = metrics->time_to_first_token_s;
    }
    if (metrics->tokens_per_second > 0.0) {
      body["tps"] = metrics->tokens_per_second;
    }
    if (metrics->generated_tokens > 0U) {
      body["eval_count"] = metrics->generated_tokens;
    }
  }
  return body.dump() + "\n";
}

Tensor decode_chat_image(const std::vector<std::uint8_t>& bytes) {
#if defined(SIMA_WITH_OPENCV)
  const cv::Mat bgr = cv::imdecode(bytes, cv::IMREAD_COLOR);
  if (bgr.empty())
    throw std::invalid_argument("Failed to decode chat image data");
  return ImageList{bgr}.tensors().front();
#else
  throw std::runtime_error("Chat image input requires SIMA_WITH_OPENCV");
#endif
}

void append_openai_content_part(ChatMessage& message, const nlohmann::json& part) {
  if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) {
    throw std::invalid_argument(
        "Chat message content: each part must be an object with a string type");
  }
  const auto& type = part.at("type").get_ref<const std::string&>();
  if (type == "text") {
    if (!part.contains("text") || !part.at("text").is_string()) {
      throw std::invalid_argument("Chat message content: a text part requires string text");
    }
    const auto& text = part.at("text").get_ref<const std::string&>();
    if (!text.empty())
      message.parts.emplace_back(text);
  } else if (type == "input_audio") {
    const auto audio = part.find("input_audio");
    if (audio == part.end() || !audio->is_object() || !audio->contains("data") ||
        !audio->at("data").is_string() || !audio->contains("format") ||
        (audio->at("format") != "wav" && audio->at("format") != "mp3"))
      throw std::invalid_argument("input_audio requires base64 data and format wav or mp3");
    auto encoded = internal::normalize_base64_media(audio->at("data").get<std::string>());
    message.parts.emplace_back(
        EncodedAudio{std::move(encoded), audio->at("format").get<std::string>()});
  } else if (type == "image_url" || type == "image") {
    const auto image = part.find(type);
    if (image == part.end() ||
        (!image->is_string() &&
         (!image->is_object() || !image->contains("url") || !image->at("url").is_string()))) {
      throw std::invalid_argument("Chat message content: " + type +
                                  " requires a string or an object with a string url");
    }
    const auto& url =
        (image->is_string() ? *image : image->at("url")).get_ref<const std::string&>();
    const auto comma = url.find(',');
    if (comma == url.npos || !url.starts_with("data:image/") ||
        !std::string_view(url).substr(0, comma).ends_with(";base64"))
      throw std::invalid_argument("Chat image must be a base64 image data URI");
    message.parts.emplace_back(decode_chat_image(
        internal::decode_base64(internal::normalize_base64_media(url.substr(comma + 1)))));
  }
}

void append_ollama_media(ChatMessage& message, const nlohmann::json& attachments) {
  if (attachments.is_null())
    return;
  if (!attachments.is_array())
    throw std::invalid_argument("images must be an array of base64 media");
  for (const auto& attachment : attachments) {
    if (!attachment.is_string())
      throw std::invalid_argument("images must contain base64 strings");
    auto encoded = internal::normalize_base64_media(attachment.get<std::string>());
    auto bytes = internal::decode_base64(encoded);
    if (bytes.size() > INT_MAX - AVPROBE_PADDING_SIZE)
      throw std::invalid_argument("Media attachment is too large");
    const auto size = static_cast<int>(bytes.size());
    bytes.resize(size + AVPROBE_PADDING_SIZE);
    AVProbeData probe{.filename = "", .buf = bytes.data(), .buf_size = size};
    const auto* format = av_probe_input_format(&probe, 1);
    if (format &&
        (std::string_view(format->name) == "wav" || std::string_view(format->name) == "mp3")) {
      message.parts.emplace_back(EncodedAudio{std::move(encoded), format->name});
    } else {
      bytes.resize(size);
      message.parts.emplace_back(decode_chat_image(bytes));
    }
  }
  if (!message.content.empty() && !message.parts.empty()) {
    message.parts.emplace_back(std::move(message.content));
    message.content.clear();
  }
}

Tensor make_warmup_image() {
  std::vector<std::uint8_t> pixels(224U * 224U * 3U, 0U);
  Tensor tensor = Tensor::from_vector(std::move(pixels), {224, 224, 3}, TensorMemory::CPU);
  tensor.layout = TensorLayout::HWC;
  tensor.semantic.image = ImageSpec{ImageSpec::PixelFormat::RGB, ""};
  return tensor;
}

Tensor make_warmup_audio() {
  std::vector<float> samples(1600U, 0.0F);
  Tensor tensor = Tensor::from_vector(std::move(samples), {1600}, TensorMemory::CPU);
  tensor.semantic.audio = AudioSpec{
      .sample_rate = 16000,
      .channels = 1,
      .interleaved = true,
  };
  return tensor;
}

GenerationRequest make_warmup_request(const GenAIModel& model) {
  GenerationRequest request;
  request.max_new_tokens = 1;
  if (model.task() == GenAITask::ASR) {
    request.audio = make_warmup_audio();
    request.language = "en";
    return request;
  }

  request.prompt = "Hello";
  if (model.accepts_image()) {
    request.prompt = "Describe the image.";
    request.images = ImageList{make_warmup_image()};
  }
  return request;
}

std::vector<ChatMessage> parse_chat_messages(const nlohmann::json& body) {
  if (!body.contains("messages") || !body.at("messages").is_array()) {
    throw std::invalid_argument("Chat request requires messages array");
  }

  std::vector<ChatMessage> messages;
  for (const auto& item : body.at("messages")) {
    if (!item.is_object()) {
      throw std::invalid_argument("Chat request: each messages entry must be an object");
    }
    if (item.contains("role") && !item.at("role").is_string()) {
      throw std::invalid_argument("Chat request: message role must be a string");
    }
    ChatMessage message;
    message.role = item.value("role", "user");

    if (item.contains("content")) {
      const auto& content = item.at("content");
      if (content.is_string()) {
        message.content = content.get<std::string>();
      } else if (content.is_array()) {
        for (const auto& part : content) {
          append_openai_content_part(message, part);
        }
      } else if (!content.is_null()) {
        throw std::invalid_argument("Chat message content must be a string or an array");
      }
    }

    if (item.contains("images")) {
      append_ollama_media(message, item.at("images"));
    }

    if (item.contains("tool_calls") && item.at("tool_calls").is_array()) {
      message.tool_calls = item.at("tool_calls");
    } else if (item.contains("function_call") && item.at("function_call").is_object()) {
      const auto& function_call = item.at("function_call");
      message.tool_calls =
          Json::array({{{"id", "call_0"}, {"type", "function"}, {"function", function_call}}});
    }

    if (item.contains("tool_call_id") && item.at("tool_call_id").is_string()) {
      message.tool_call_id = item.at("tool_call_id").get<std::string>();
    }
    if (item.contains("name") && item.at("name").is_string()) {
      message.name = item.at("name").get<std::string>();
    }

    if (message.content.empty() && message.images.empty() && message.parts.empty() &&
        message.tool_calls.empty() && !message.tool_call_id.has_value()) {
      // Dropping an empty final user turn would answer the turn before it instead.
      if (message.role == "user" && &item == &body.at("messages").back()) {
        throw std::invalid_argument("Chat request: messages ends with an empty user message; send "
                                    "text, an image or audio in it");
      }
      continue;
    }
    messages.push_back(std::move(message));
  }
  if (messages.empty()) {
    throw std::invalid_argument("Chat request has no usable messages; send text, media or a "
                                "tool turn in messages");
  }
  return messages;
}

} // namespace

struct GenAIServer::Impl {
  explicit Impl(GenAIServerOptions options_in) : options(std::move(options_in)) {
    // httplib's default sets SO_REUSEPORT on Linux, which lets a second server bind the same
    // port and silently share its connections. SO_REUSEADDR alone still allows a quick restart
    // but makes a port that another server listens on fail to bind.
    http.set_socket_options([](socket_t sock) {
      int enable = 1;
      ::setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &enable, sizeof(enable));
    });
    // httplib marks itself running before it asks for this queue, so a stop() it missed before
    // then closes the listener here, before any accept; the default thread pool is kept.
    http.new_task_queue = [this, make_queue = std::move(http.new_task_queue)] {
      if (active_streams.closed())
        http.stop();
      return make_queue();
    };
    configure_routes();
  }

  ~Impl() {
    stop();
  }

  struct Entry {
    std::shared_ptr<GenAIModel> model;
  };

  void configure_routes() {
    http.Get("/v1/models",
             [this](const httplib::Request&, httplib::Response& res) { handle_models(res); });
    http.Post("/v1/chat/completions", [this](const httplib::Request& req, httplib::Response& res) {
      handle_chat(req, res);
    });
    http.Post("/v1/completions", [this](const httplib::Request& req, httplib::Response& res) {
      handle_completion(req, res);
    });
    http.Post("/v1/audio/transcriptions",
              [this](const httplib::Request& req, httplib::Response& res) {
                handle_audio(req, res, ASRTask::Transcribe);
              });
    http.Post("/audio/transcriptions", [this](const httplib::Request& req, httplib::Response& res) {
      handle_audio(req, res, ASRTask::Transcribe);
    });
    http.Post("/v1/audio/translations",
              [this](const httplib::Request& req, httplib::Response& res) {
                handle_audio(req, res, ASRTask::Translate);
              });
    http.Post("/audio/translations", [this](const httplib::Request& req, httplib::Response& res) {
      handle_audio(req, res, ASRTask::Translate);
    });
    http.Post("/api/chat", [this](const httplib::Request& req, httplib::Response& res) {
      handle_ollama_chat(req, res);
    });
    http.Post("/api/generate", [this](const httplib::Request& req, httplib::Response& res) {
      handle_ollama_generate(req, res);
    });
    http.Post("/stop", [this](const httplib::Request& req, httplib::Response& res) {
      handle_stop(req, res);
    });
    http.Post("/set_lora", [this](const httplib::Request& req, httplib::Response& res) {
      handle_lora(req, res, true);
    });
    http.Post("/unset_lora", [this](const httplib::Request& req, httplib::Response& res) {
      handle_lora(req, res, false);
    });
    auto options_handler = [](const httplib::Request&, httplib::Response& res) {
      set_cors(res);
      res.status = 200;
    };
    http.Options("/v1/models", options_handler);
    http.Options("/v1/chat/completions", options_handler);
    http.Options("/v1/completions", options_handler);
    http.Options("/v1/audio/transcriptions", options_handler);
    http.Options("/audio/transcriptions", options_handler);
    http.Options("/v1/audio/translations", options_handler);
    http.Options("/audio/translations", options_handler);
    http.Options("/api/chat", options_handler);
    http.Options("/api/generate", options_handler);
    http.Options("/stop", options_handler);
    http.Options("/set_lora", options_handler);
    http.Options("/unset_lora", options_handler);
    if (options.enable_cache_management) {
      http.Post("/remove_cache", [this](const httplib::Request& req, httplib::Response& res) {
        handle_cache(req, res, false);
      });
      http.Post("/clear_caches", [this](const httplib::Request& req, httplib::Response& res) {
        handle_cache(req, res, true);
      });
      http.Options("/remove_cache", options_handler);
      http.Options("/clear_caches", options_handler);
    }
  }

  static void set_cors(httplib::Response& res) {
    res.set_header("Access-Control-Allow-Origin", "*");
    res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
    res.set_header("Access-Control-Allow-Headers", "Content-Type");
  }

  std::string add_model(std::filesystem::path model_dir) {
    const auto info = internal::inspect_model_directory(model_dir);
    return add_model(info.package_root, default_served_name(info.root));
  }

  std::string add_model(std::filesystem::path model_dir, std::string served_name) {
    return add_model(std::move(model_dir), std::move(served_name), GenAIModelOptions{});
  }

  std::string add_model(std::filesystem::path model_dir, std::string served_name,
                        GenAIModelOptions model_options) {
    if (served_name.empty()) {
      throw std::invalid_argument("GenAIServer::add_model requires a non-empty served name");
    }
    const std::string registered_name = served_name;
    {
      std::lock_guard<std::mutex> lock(registry_mutex);
      if (registry.contains(served_name)) {
        throw std::runtime_error("OpenAI served model already exists: " + served_name);
      }
    }

    auto model = std::make_shared<GenAIModel>(std::move(model_dir), model_options);
    add_model(std::move(served_name), std::move(model));
    return registered_name;
  }

  void add_model(std::string served_name, std::shared_ptr<GenAIModel> model) {
    if (served_name.empty()) {
      throw std::invalid_argument("GenAIServer::add_model requires a non-empty served name");
    }
    if (!model) {
      throw std::invalid_argument("GenAIServer::add_model requires a non-null model");
    }
    std::lock_guard<std::mutex> lock(registry_mutex);
    if (registry.contains(served_name)) {
      throw std::runtime_error("OpenAI served model already exists: " + served_name);
    }
    registry.emplace(std::move(served_name), Entry{std::move(model)});
  }

  bool remove_model(const std::string& served_name) {
    std::lock_guard<std::mutex> lock(registry_mutex);
    return registry.erase(served_name) > 0U;
  }

  std::vector<std::string> model_names() const {
    std::lock_guard<std::mutex> lock(registry_mutex);
    std::vector<std::string> names;
    names.reserve(registry.size());
    for (const auto& [name, _] : registry) {
      names.push_back(name);
    }
    return names;
  }

  std::size_t cache_count(const std::string& served_name) const {
    auto model = find_model(served_name);
    if (!model) {
      throw std::invalid_argument("Unknown model: " + served_name);
    }
    return model->cache_count();
  }

  bool remove_cache(const std::string& served_name, const std::string& cache_id) {
    auto model = find_model(served_name);
    if (!model) {
      throw std::invalid_argument("Unknown model: " + served_name);
    }
    return model->remove_cache(cache_id);
  }

  void clear_caches(const std::string& served_name) {
    auto model = find_model(served_name);
    if (!model) {
      throw std::invalid_argument("Unknown model: " + served_name);
    }
    model->clear_caches();
  }

  std::shared_ptr<GenAIModel> find_model(const std::string& served_name) const {
    std::lock_guard<std::mutex> lock(registry_mutex);
    const auto it = registry.find(served_name);
    return it == registry.end() ? nullptr : it->second.model;
  }

  void handle_models(httplib::Response& res) const {
    set_cors(res);
    nlohmann::json data = nlohmann::json::array();
    for (const auto& name : model_names()) {
      data.push_back({{"id", name}, {"object", "model"}, {"owned_by", "simaai"}});
    }
    set_json(res, {{"object", "list"}, {"data", data}});
  }

  std::optional<std::string> stop_model_name(const httplib::Request& req) const {
    if (req.has_param("model")) {
      return req.get_param_value("model");
    }
    if (req.has_file("model")) {
      return req.get_file_value("model").content;
    }
    if (req.body.empty()) {
      return std::nullopt;
    }
    const auto body = parse_json_body(req);
    const auto model = request_model_name(body, "POST /stop");
    return model.empty() ? std::nullopt : std::optional<std::string>{model};
  }

  static std::string completion_prompt(const nlohmann::json& body) {
    if (!body.contains("prompt")) {
      throw std::invalid_argument("OpenAI completion request requires prompt");
    }
    const auto& prompt = body.at("prompt");
    if (prompt.is_string()) {
      return prompt.get<std::string>();
    }
    if (prompt.is_array()) {
      std::string out;
      for (const auto& item : prompt) {
        if (!item.is_string()) {
          throw std::invalid_argument("OpenAI completion prompt array must contain strings");
        }
        if (!out.empty()) {
          out.push_back('\n');
        }
        out += item.get<std::string>();
      }
      return out;
    }
    throw std::invalid_argument("OpenAI completion prompt must be string or string array");
  }

  std::shared_ptr<GenAIModel> require_model(const std::string& model_name, httplib::Response& res,
                                            const std::string& request_kind) const {
    if (model_name.empty()) {
      set_error(res, request_kind + " request requires model", 400);
      return nullptr;
    }
    auto model = find_model(model_name);
    if (!model) {
      set_error(res, "Unknown model: " + model_name, 404);
      return nullptr;
    }
    return model;
  }

  bool require_text_or_vision_model(const GenAIModel& model, const std::string& model_name,
                                    httplib::Response& res) const {
    if (model.task() == GenAITask::ASR) {
      set_error(res, "Model is not a text or vision-language model: " + model_name, 400);
      return false;
    }
    return true;
  }

  bool require_thinking_capability(const GenAIModel& model, const GenerationRequest& request,
                                   httplib::Response& res) const {
    if (request.enable_thinking && !GenAIServer::model_supports_thinking(model)) {
      set_error(res, "Thinking is not supported for this model", 400);
      return false;
    }
    return true;
  }

  bool require_reasoning_effort(const nlohmann::json& body, GenerationRequest& request,
                                httplib::Response& res) const {
    const auto effort = request_reasoning_effort(body);
    if (!effort || !internal::valid_reasoning_effort(*effort)) {
      set_error(res, "reasoning_effort must be 'low', 'medium' or 'high'", 400);
      return false;
    }
    request.reasoning_effort = *effort;
    return true;
  }

  void handle_stop(const httplib::Request& req, httplib::Response& res) {
    set_cors(res);
    try {
      const auto model_name = stop_model_name(req);
      if (model_name.has_value() && !find_model(*model_name)) {
        set_error(res, "Unknown model: " + *model_name, 404);
        return;
      }
      const auto cancelled = active_streams.cancel(model_name);
      set_json(res, {{"status", "stopping"},
                     {"model", model_name.value_or(std::string{"*"})},
                     {"cancelled_streams", cancelled}});
    } catch (const std::exception& e) {
      set_error(res, e);
    }
  }

  std::optional<std::pair<std::string, std::shared_ptr<GenAIModel>>>
  select_lora_model(const nlohmann::json& body, httplib::Response& res) const {
    std::string model_name;
    if (body.contains("model")) {
      if (!body.at("model").is_string() || body.at("model").get_ref<const std::string&>().empty()) {
        set_error(res, "LoRA model must be a non-empty string", 400);
        return std::nullopt;
      }
      model_name = body.at("model").get<std::string>();
    } else {
      std::lock_guard<std::mutex> lock(registry_mutex);
      for (const auto& [name, entry] : registry) {
        if (entry.model->task() == GenAITask::ASR) {
          continue;
        }
        if (!model_name.empty()) {
          set_error(res, "LoRA request requires model when multiple eligible models are served",
                    400);
          return std::nullopt;
        }
        model_name = name;
      }
    }

    if (model_name.empty()) {
      set_error(res, "LoRA request requires a text or vision-language model", 400);
      return std::nullopt;
    }
    auto model = find_model(model_name);
    if (!model) {
      set_error(res, "Unknown model: " + model_name, 404);
      return std::nullopt;
    }
    if (!require_text_or_vision_model(*model, model_name, res)) {
      return std::nullopt;
    }
    return std::pair{std::move(model_name), std::move(model)};
  }

  void handle_lora(const httplib::Request& req, httplib::Response& res, bool enable) {
    set_cors(res);
    nlohmann::json body;
    try {
      body = parse_json_body(req);
    } catch (const std::exception& e) {
      set_error(res, e.what(), 400);
      return;
    }
    if (!body.is_object()) {
      set_error(res, "LoRA request body must be a JSON object", 400);
      return;
    }

    std::string adapter_name;
    if (enable) {
      if (!body.contains("name") || !body.at("name").is_string()) {
        set_error(res, "LoRA request requires string name", 400);
        return;
      }
      adapter_name = body.at("name").get<std::string>();
    }

    auto selected = select_lora_model(body, res);
    if (!selected.has_value()) {
      return;
    }
    auto& [model_name, model] = *selected;
    try {
      if (enable) {
        model->set_lora(adapter_name);
      } else {
        model->unset_lora();
      }
      set_json(res, {{"status", "ok"},
                     {"model", model_name},
                     {"lora", enable ? nlohmann::json(adapter_name) : nlohmann::json(nullptr)}});
    } catch (const std::invalid_argument& e) {
      set_error(res, e.what(), 400);
    } catch (const std::filesystem::filesystem_error& e) {
      set_error(res, e.what(), 404);
    } catch (const std::exception& e) {
      set_error(res, e);
    }
  }

  void handle_cache(const httplib::Request& req, httplib::Response& res, bool clear_all) {
    set_cors(res);
    try {
      const auto body = parse_json_body(req);
      if (!body.is_object()) {
        set_error(res, "Cache request body must be a JSON object", 400);
        return;
      }
      const auto model_field = body.find("model");
      if (model_field == body.end() || !model_field->is_string()) {
        set_error(res, "Cache request requires a string model name", 400);
        return;
      }
      const auto& model_name = model_field->get_ref<const std::string&>();
      auto model = require_model(model_name, res, "Cache");
      if (!model || !require_text_or_vision_model(*model, model_name, res)) {
        return;
      }

      if (clear_all) {
        model->clear_caches();
        set_json(res, {{"status", "ok"}, {"model", model_name}, {"cache_count", 0}});
        return;
      }
      if (!body.contains("cache_id") || !body.at("cache_id").is_string() ||
          body.at("cache_id").get_ref<const std::string&>().empty()) {
        set_error(res, "Cache removal requires a non-empty string cache_id", 400);
        return;
      }
      const auto cache_id = body.at("cache_id").get<std::string>();
      const bool removed = model->remove_cache(cache_id);
      set_json(
          res,
          {{"status", "ok"}, {"model", model_name}, {"cache_id", cache_id}, {"removed", removed}});
    } catch (const internal::KVCacheBusyError& e) {
      set_error(res, e.what(), 409);
    } catch (const std::invalid_argument& e) {
      set_error(res, e.what(), 400);
    } catch (const std::exception& e) {
      set_error(res, e);
    }
  }

  void handle_chat(const httplib::Request& req, httplib::Response& res) {
    set_cors(res);
    try {
      const auto body = parse_json_body(req);
      const std::string model_name = request_model_name(body, "POST /v1/chat/completions");
      auto model = require_model(model_name, res, "OpenAI chat");
      if (!model) {
        return;
      }
      if (!require_text_or_vision_model(*model, model_name, res)) {
        return;
      }

      GenerationRequest request;
      if (const auto error = apply_cache_id(body, request)) {
        set_error(res, *error, 400);
        return;
      }
      request.enable_thinking = request_enable_thinking(body);
      if (!require_thinking_capability(*model, request, res)) {
        return;
      }
      if (!require_reasoning_effort(body, request, res)) {
        return;
      }
      request.messages = parse_chat_messages(body);
      if (const auto error = apply_tool_options(body, request)) {
        set_error(res, *error, 400);
        return;
      }
      internal::validate_chat_media(request, model->accepts_image(), model->accepts_audio());
      if (const auto max_tokens = request_token_limit(body)) {
        request.max_new_tokens = *max_tokens;
      }
      validate_http_text_request(request);
      const bool stream = json_bool(body, "stream");
      if (stream) {
        handle_chat_stream(res, model_name, std::move(model), std::move(request));
      } else {
        const auto result = model->run(request);
        if (result.finish_reason == "interrupted") {
          set_json(res, cancellation_error(), 409);
          return;
        }
        const nlohmann::json message = chat_message_response(result);
        set_json(res, {{"id", make_completion_id("chatcmpl-")},
                       {"object", "chat.completion"},
                       {"created", unix_time_s()},
                       {"model", model_name},
                       {"choices",
                        nlohmann::json::array(
                            {{{"index", 0},
                              {"message", message},
                              {"finish_reason", choice_finish_reason(result.finish_reason)}}})},
                       {"usage",
                        {{"completion_tokens", result.metrics.generated_tokens},
                         {"cached_prompt_tokens", result.metrics.cached_prompt_tokens}}},
                       {"cache_created", result.metrics.cache_created}});
      }
    } catch (const std::exception& e) {
      set_error(res, e);
    }
  }

  void handle_completion(const httplib::Request& req, httplib::Response& res) {
    set_cors(res);
    try {
      const auto body = parse_json_body(req);
      const std::string model_name = request_model_name(body, "POST /v1/completions");
      auto model = require_model(model_name, res, "OpenAI completion");
      if (!model) {
        return;
      }
      if (!require_text_or_vision_model(*model, model_name, res)) {
        return;
      }

      GenerationRequest request;
      if (const auto error = apply_cache_id(body, request)) {
        set_error(res, *error, 400);
        return;
      }
      request.enable_thinking = request_enable_thinking(body);
      if (!require_thinking_capability(*model, request, res)) {
        return;
      }
      if (!require_reasoning_effort(body, request, res)) {
        return;
      }
      request.prompt = completion_prompt(body);
      if (const auto max_tokens = request_token_limit(body)) {
        request.max_new_tokens = *max_tokens;
      }
      validate_http_text_request(request);
      const bool stream = json_bool(body, "stream");
      if (stream) {
        handle_completion_stream(res, model_name, std::move(model), std::move(request));
      } else {
        const auto result = model->run(request);
        if (result.finish_reason == "interrupted") {
          set_json(res, cancellation_error(), 409);
          return;
        }
        set_json(res, {{"id", make_completion_id("cmpl-")},
                       {"object", "text_completion"},
                       {"created", unix_time_s()},
                       {"model", model_name},
                       {"choices",
                        nlohmann::json::array(
                            {{{"index", 0},
                              {"text", result.text},
                              {"finish_reason", choice_finish_reason(result.finish_reason)}}})},
                       {"usage",
                        {{"completion_tokens", result.metrics.generated_tokens},
                         {"cached_prompt_tokens", result.metrics.cached_prompt_tokens}}},
                       {"cache_created", result.metrics.cache_created}});
      }
    } catch (const std::exception& e) {
      set_error(res, e);
    }
  }

  void handle_ollama_chat(const httplib::Request& req, httplib::Response& res) {
    set_cors(res);
    try {
      const auto body = parse_json_body(req);
      const std::string model_name = request_model_name(body, "POST /api/chat");
      auto model = require_model(model_name, res, "Ollama chat");
      if (!model) {
        return;
      }
      if (!require_text_or_vision_model(*model, model_name, res)) {
        return;
      }

      GenerationRequest request;
      if (const auto error = apply_cache_id(body, request)) {
        set_error(res, *error, 400);
        return;
      }
      request.enable_thinking = request_enable_thinking(body, true);
      if (!require_thinking_capability(*model, request, res)) {
        return;
      }
      if (!require_reasoning_effort(body, request, res)) {
        return;
      }
      request.messages = parse_chat_messages(body);
      if (const auto error = apply_tool_options(body, request)) {
        set_error(res, *error, 400);
        return;
      }
      internal::validate_chat_media(request, model->accepts_image(), model->accepts_audio());
      if (const auto max_tokens = request_token_limit(body, true)) {
        request.max_new_tokens = *max_tokens;
      }
      validate_http_text_request(request);
      const bool stream = json_bool(body, "stream", true);
      if (stream) {
        handle_ollama_chat_stream(res, model_name, std::move(model), std::move(request));
      } else {
        const auto result = model->run(request);
        set_json(res, {{"model", model_name},
                       {"message", chat_message_response(result, true)},
                       {"done", true},
                       {"done_reason", choice_finish_reason(result.finish_reason)},
                       {"eval_count", result.metrics.generated_tokens},
                       {"cached_prompt_tokens", result.metrics.cached_prompt_tokens},
                       {"cache_created", result.metrics.cache_created}});
      }
    } catch (const std::exception& e) {
      set_error(res, e);
    }
  }

  void handle_ollama_generate(const httplib::Request& req, httplib::Response& res) {
    set_cors(res);
    try {
      const auto body = parse_json_body(req);
      const std::string model_name = request_model_name(body, "POST /api/generate");
      auto model = require_model(model_name, res, "Ollama generate");
      if (!model) {
        return;
      }
      if (!require_text_or_vision_model(*model, model_name, res)) {
        return;
      }
      if (!body.contains("prompt") || !body.at("prompt").is_string()) {
        set_error(res, "Ollama generate request requires string prompt", 400);
        return;
      }

      ChatMessage message;
      message.role = "user";
      message.content = body.at("prompt").get<std::string>();
      if (body.contains("images")) {
        append_ollama_media(message, body.at("images"));
      }

      GenerationRequest request;
      if (const auto error = apply_cache_id(body, request)) {
        set_error(res, *error, 400);
        return;
      }
      request.enable_thinking = request_enable_thinking(body, true);
      if (!require_thinking_capability(*model, request, res)) {
        return;
      }
      if (!require_reasoning_effort(body, request, res)) {
        return;
      }
      request.messages.push_back(std::move(message));
      internal::validate_chat_media(request, model->accepts_image(), model->accepts_audio());
      if (const auto max_tokens = request_token_limit(body, true)) {
        request.max_new_tokens = *max_tokens;
      }
      validate_http_text_request(request);
      const bool stream = json_bool(body, "stream", true);
      if (stream) {
        handle_ollama_generate_stream(res, model_name, std::move(model), std::move(request));
      } else {
        const auto result = model->run(request);
        nlohmann::json response = {{"model", model_name},
                                   {"response", result.text},
                                   {"done", true},
                                   {"done_reason", choice_finish_reason(result.finish_reason)},
                                   {"eval_count", result.metrics.generated_tokens},
                                   {"cached_prompt_tokens", result.metrics.cached_prompt_tokens},
                                   {"cache_created", result.metrics.cache_created}};
        if (!result.reasoning.empty()) {
          response["thinking"] = result.reasoning;
        }
        set_json(res, std::move(response));
      }
    } catch (const std::exception& e) {
      set_error(res, e);
    }
  }

  void handle_chat_stream(httplib::Response& res, std::string model_name,
                          std::shared_ptr<GenAIModel> model, GenerationRequest request) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, model_name = std::move(model_name), model = std::move(model),
         request = std::move(request)](std::size_t, httplib::DataSink& sink) mutable {
          try {
            const auto created = unix_time_s();
            const auto completion_id = make_completion_id("chatcmpl-");
            internal::ActiveStreams::Registration active_stream{active_streams, model_name};
            if (!active_stream)
              return finish_cancelled_sse(sink);
            // Stream destruction requests stop and joins before deregistration.
            auto stream = model->stream(request);
            active_stream.attach(stream.get_stop_source());
            bool ttft_sent = false;
            for (auto sample = stream.next(); sample.has_value(); sample = stream.next()) {
              const auto metrics = metrics_with_ttft_once(sample->metrics, ttft_sent);
              if (sample->is_final) {
                if (sample->finish_reason == "interrupted") {
                  return finish_cancelled_sse(sink);
                }
                const auto final_chunk =
                    chat_chunk(model_name, completion_id, created, "",
                               choice_finish_reason(sample->finish_reason), metrics) +
                    "data: [DONE]\n\n";
                return finish_sink(sink, final_chunk);
              }
              if (!sample->tool_calls.empty()) {
                if (!write_sink(sink, chat_tool_call_chunk(model_name, completion_id, created,
                                                           sample->tool_calls, metrics)))
                  return false;
                continue;
              }
              const bool reasoning = !sample->reasoning.empty();
              const auto chunk = chat_chunk(model_name, completion_id, created,
                                            reasoning ? sample->reasoning : sample->text,
                                            std::nullopt, metrics, reasoning);
              if (!write_sink(sink, chunk))
                return false;
            }
            const auto done =
                chat_chunk(model_name, completion_id, created, "", "stop") + "data: [DONE]\n\n";
            return finish_sink(sink, done);
          } catch (const std::exception& e) {
            const auto error = generation_error(e);
            const std::string chunk = "data: " + error.dump() + "\n\ndata: [DONE]\n\n";
            return finish_sink(sink, chunk);
          }
        });
  }

  void handle_completion_stream(httplib::Response& res, std::string model_name,
                                std::shared_ptr<GenAIModel> model, GenerationRequest request) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    res.set_chunked_content_provider(
        "text/event-stream",
        [this, model_name = std::move(model_name), model = std::move(model),
         request = std::move(request)](std::size_t, httplib::DataSink& sink) mutable {
          try {
            const auto created = unix_time_s();
            const auto completion_id = make_completion_id("cmpl-");
            internal::ActiveStreams::Registration active_stream{active_streams, model_name};
            if (!active_stream)
              return finish_cancelled_sse(sink);
            auto stream = model->stream(request);
            active_stream.attach(stream.get_stop_source());
            for (auto sample = stream.next(); sample.has_value(); sample = stream.next()) {
              if (sample->is_final) {
                if (sample->finish_reason == "interrupted") {
                  return finish_cancelled_sse(sink);
                }
                const auto final_chunk =
                    completion_chunk(model_name, completion_id, created, "",
                                     choice_finish_reason(sample->finish_reason), sample->metrics) +
                    "data: [DONE]\n\n";
                return finish_sink(sink, final_chunk);
              }
              if (!write_sink(sink, completion_chunk(model_name, completion_id, created,
                                                     sample->text, std::nullopt, sample->metrics)))
                return false;
            }
            return finish_sink(sink,
                               completion_chunk(model_name, completion_id, created, "", "stop") +
                                   "data: [DONE]\n\n");
          } catch (const std::exception& e) {
            const auto error = generation_error(e);
            return finish_sink(sink, "data: " + error.dump() + "\n\ndata: [DONE]\n\n");
          }
        });
  }

  void handle_ollama_chat_stream(httplib::Response& res, std::string model_name,
                                 std::shared_ptr<GenAIModel> model, GenerationRequest request) {
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [this, model_name = std::move(model_name), model = std::move(model),
         request = std::move(request)](std::size_t, httplib::DataSink& sink) mutable {
          try {
            internal::ActiveStreams::Registration active_stream{active_streams, model_name};
            if (!active_stream)
              return finish_sink(sink, ollama_chat_line(model_name, "", true, "interrupted"));
            auto stream = model->stream(request);
            active_stream.attach(stream.get_stop_source());
            Json pending_tool_calls = nullptr;
            for (auto sample = stream.next(); sample.has_value(); sample = stream.next()) {
              if (sample->is_final) {
                if (!pending_tool_calls.is_null()) {
                  nlohmann::json body;
                  body["model"] = model_name;
                  body["message"] = ollama_tool_call_message(pending_tool_calls);
                  body["done"] = true;
                  body["done_reason"] = choice_finish_reason(sample->finish_reason);
                  add_cache_metrics(body, sample->metrics);
                  if (sample->metrics.time_to_first_token_s > 0.0) {
                    body["ttft"] = sample->metrics.time_to_first_token_s;
                  }
                  if (sample->metrics.tokens_per_second > 0.0) {
                    body["tps"] = sample->metrics.tokens_per_second;
                  }
                  if (sample->metrics.generated_tokens > 0U) {
                    body["eval_count"] = sample->metrics.generated_tokens;
                  }
                  return finish_sink(sink, body.dump() + "\n");
                }
                return finish_sink(sink,
                                   ollama_chat_line(model_name, "", true,
                                                    choice_finish_reason(sample->finish_reason),
                                                    sample->metrics));
              }
              if (!sample->tool_calls.empty()) {
                pending_tool_calls = std::move(sample->tool_calls);
                continue;
              }
              const bool reasoning = !sample->reasoning.empty();
              if (!write_sink(sink, ollama_chat_line(
                                        model_name, reasoning ? sample->reasoning : sample->text,
                                        false, std::nullopt, sample->metrics, reasoning)))
                return false;
            }
            return finish_sink(sink, ollama_chat_line(model_name, "", true, "stop"));
          } catch (const std::exception& e) {
            return finish_sink(sink, ollama_stream_error(e));
          }
        });
  }

  void handle_ollama_generate_stream(httplib::Response& res, std::string model_name,
                                     std::shared_ptr<GenAIModel> model, GenerationRequest request) {
    res.set_header("Cache-Control", "no-cache");
    res.set_chunked_content_provider(
        "application/x-ndjson",
        [this, model_name = std::move(model_name), model = std::move(model),
         request = std::move(request)](std::size_t, httplib::DataSink& sink) mutable {
          try {
            internal::ActiveStreams::Registration active_stream{active_streams, model_name};
            if (!active_stream)
              return finish_sink(sink, ollama_generate_line(model_name, "", true, "interrupted"));
            auto stream = model->stream(request);
            active_stream.attach(stream.get_stop_source());
            for (auto sample = stream.next(); sample.has_value(); sample = stream.next()) {
              if (sample->is_final) {
                return finish_sink(sink,
                                   ollama_generate_line(model_name, "", true,
                                                        choice_finish_reason(sample->finish_reason),
                                                        sample->metrics));
              }
              const bool reasoning = !sample->reasoning.empty();
              if (!write_sink(sink, ollama_generate_line(
                                        model_name, reasoning ? sample->reasoning : sample->text,
                                        false, std::nullopt, sample->metrics, reasoning)))
                return false;
            }
            return finish_sink(sink, ollama_generate_line(model_name, "", true, "stop"));
          } catch (const std::exception& e) {
            return finish_sink(sink, ollama_stream_error(e));
          }
        });
  }

  void handle_audio(const httplib::Request& req, httplib::Response& res, ASRTask task) {
    set_cors(res);
    try {
      std::string model_name;
      if (req.has_param("model")) {
        model_name = req.get_param_value("model");
      } else if (req.has_file("model")) {
        model_name = req.get_file_value("model").content;
      }
      if (model_name.empty()) {
        set_error(res,
                  std::string{"OpenAI audio "} + asr_result_name(task) + " request requires model",
                  400);
        return;
      }
      auto model = find_model(model_name);
      if (!model) {
        set_error(res, "Unknown model: " + model_name, 404);
        return;
      }
      if (model->task() != GenAITask::ASR) {
        set_error(res, "Model is not an ASR model: " + model_name, 400);
        return;
      }
      if (!req.has_file("file")) {
        set_error(res,
                  std::string{"OpenAI audio "} + asr_result_name(task) + " request requires file",
                  400);
        return;
      }

      std::string language = "auto";
      if (req.has_param("language")) {
        language = req.get_param_value("language");
      } else if (req.has_file("language")) {
        language = req.get_file_value("language").content;
      }

      bool stream = false;
      if (req.has_param("stream")) {
        stream = parse_bool_string(req.get_param_value("stream"));
      } else if (req.has_file("stream")) {
        stream = parse_bool_string(req.get_file_value("stream").content);
      }

      if (stream) {
        auto upload = std::make_shared<internal::TempFileGuard>(req.get_file_value("file"));
        handle_audio_stream(res, model_name, std::move(model), std::move(upload), language, task);
      } else {
        const internal::TempFileGuard upload{req.get_file_value("file")};
        GenerationRequest request;
        request.audio_file = upload.path();
        request.language = language;
        request.asr_task = task;
        const auto result = model->run(request);
        nlohmann::json body = {{"text", result.text},
                               {"model", model_name},
                               {"task", asr_task_name(task)},
                               {"language", result.language},
                               {"finish_reason", choice_finish_reason(result.finish_reason)}};
        if (result.no_speech_prob.has_value()) {
          body["no_speech_prob"] = *result.no_speech_prob;
        }
        if (result.avg_logprob.has_value()) {
          body["avg_logprob"] = *result.avg_logprob;
        }
        set_json(res, std::move(body));
      }
    } catch (const std::exception& e) {
      set_error(res, e.what(), 500);
    }
  }

  void handle_audio_stream(httplib::Response& res, std::string model_name,
                           std::shared_ptr<GenAIModel> model,
                           std::shared_ptr<internal::TempFileGuard> upload, std::string language,
                           ASRTask task) {
    res.set_header("Cache-Control", "no-cache");
    res.set_header("Connection", "keep-alive");
    internal::set_audio_content_provider(
        res, std::move(upload),
        [this, model_name = std::move(model_name), model = std::move(model),
         language = std::move(language),
         task](const std::string& audio_path, httplib::DataSink& sink) {
          try {
            GenerationRequest request;
            request.audio_file = audio_path;
            request.language = language;
            request.asr_task = task;
            internal::ActiveStreams::Registration active_stream{active_streams, model_name};
            if (!active_stream) {
              return finish_sink(sink,
                                 audio_chunk(task, "", true, "interrupted") + "data: [DONE]\n\n");
            }
            auto stream = model->stream(request);
            active_stream.attach(stream.get_stop_source());
            bool ttft_sent = false;
            for (auto sample = stream.next(); sample.has_value(); sample = stream.next()) {
              const auto metrics = metrics_with_ttft_once(sample->metrics, ttft_sent);
              if (sample->is_final) {
                const auto final_chunk =
                    audio_chunk(task, "", true, choice_finish_reason(sample->finish_reason),
                                metrics, sample->language, sample->no_speech_prob,
                                sample->avg_logprob) +
                    "data: [DONE]\n\n";
                return finish_sink(sink, final_chunk);
              }
              const auto chunk = audio_chunk(task, sample->text, false, std::nullopt, metrics);
              if (!write_sink(sink, chunk))
                return false;
            }
            const auto done = audio_chunk(task, "", true, "stop") + "data: [DONE]\n\n";
            return finish_sink(sink, done);
          } catch (const std::exception& e) {
            const nlohmann::json error = {
                {"object", std::string{"audio."} + asr_result_name(task) + ".error"},
                {"task", asr_task_name(task)},
                {"error", e.what()}};
            const std::string chunk = "data: " + error.dump() + "\n\ndata: [DONE]\n\n";
            return finish_sink(sink, chunk);
          }
        });
  }

  void warmup_models_once() {
    std::lock_guard warmup_lock(warmup_mutex);
    if (warmup_complete)
      return;

    std::vector<std::pair<std::string, std::shared_ptr<GenAIModel>>> models;
    {
      std::lock_guard<std::mutex> lock(registry_mutex);
      models.reserve(registry.size());
      for (const auto& [name, entry] : registry) {
        models.emplace_back(name, entry.model);
      }
    }

    std::set<const GenAIModel*> warmed;
    for (const auto& [name, model] : models) {
      if (!warmed.insert(model.get()).second)
        continue;
      try {
        model->warmup(make_warmup_request(*model));
      } catch (const std::exception& e) {
        throw std::runtime_error("GenAIServer warmup failed for model '" + name + "': " + e.what());
      }
    }

    warmup_complete = true;
  }

  void begin_serving() {
    std::lock_guard lock(lifecycle_mutex);
    if (running)
      throw std::runtime_error("GenAIServer is already running");
    active_streams.open();
    running = true;
  }

  void finish_serving() {
    std::unique_lock lock(lifecycle_mutex);
    if (active_streams.closed()) {
      lock.unlock();
      release_models();
      lock.lock();
    }
    running = false;
  }

  void serve() {
    begin_serving();
    try {
      warmup_models_once();
      // A stop() during warm-up ends this call without opening the port.
      if (!active_streams.closed() && !http.listen(options.host, options.port)) {
        if (!active_streams.closed())
          throw_listen_failure();
        // stop() asked for this end; only clear the "decommissioned" state of a failed bind.
        http.stop();
      }
    } catch (...) {
      finish_serving();
      throw;
    }
    finish_serving();
  }

  [[noreturn]] void throw_listen_failure() {
    // Nothing is serving here; this only clears the "decommissioned" state so a later start works.
    http.stop();
    throw std::runtime_error("GenAIServer failed to listen on " + options.host + ":" +
                             std::to_string(options.port));
  }

  void start() {
    {
      std::lock_guard lock(lifecycle_mutex);
      if (worker.joinable())
        throw std::runtime_error("GenAIServer is already started");
    }
    begin_serving();
    try {
      warmup_models_once();
      // Held until the listener is ready or has failed: a stop() closing admission in between
      // would leave the readiness wait below without an end.
      std::unique_lock lock(lifecycle_mutex);
      if (active_streams.closed()) {
        throw std::runtime_error("GenAIServer::start: stopped during warm-up; add models again "
                                 "before restarting");
      }
      // The worker binds and serves, so a failed thread launch never leaves the port bound. A
      // failed bind decommissions the server, which ends the readiness wait below; an exception
      // must not escape the worker, so its handler does the same.
      worker = std::thread([this] {
        try {
          (void)http.listen(options.host, options.port);
        } catch (...) {
          http.decommission();
        }
      });
      // httplib's stop() only closes a server whose accept loop is running, so wait for it.
      http.wait_until_ready();
      if (!http.is_running()) {
        worker.join();
        throw_listen_failure();
      }
    } catch (...) {
      finish_serving();
      throw;
    }
  }

  void stop() {
    bool serving;
    std::thread background;
    {
      std::lock_guard lock(lifecycle_mutex);
      active_streams.close();
      serving = running;
      background = std::move(worker);
    }
    // Streams that registered before close() can still attach their stop source after this.
    active_streams.cancel(std::nullopt);
    http.stop();
    if (background.joinable()) {
      background.join();
      finish_serving();
    } else if (!serving) {
      release_models();
    }
    // For direct serve(), its caller must join after the accept loop drains.
  }

  void release_models() {
    std::map<std::string, Entry> models_to_release;
    {
      std::lock_guard<std::mutex> lock(registry_mutex);
      models_to_release.swap(registry);
    }
    models_to_release.clear();

    {
      std::lock_guard<std::mutex> lock(warmup_mutex);
      warmup_complete = false;
    }
  }

  GenAIServerOptions options;
  httplib::Server http;
  mutable std::mutex registry_mutex;
  std::map<std::string, Entry> registry;
  internal::ActiveStreams active_streams;
  std::mutex warmup_mutex;
  bool warmup_complete = false;
  std::thread worker;
  std::mutex lifecycle_mutex;
  bool running = false;
};

GenAIServer::GenAIServer(GenAIServerOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

// Impl stops itself, so a server replaced by move assignment stops too.
GenAIServer::~GenAIServer() = default;

bool GenAIServer::model_supports_thinking(const GenAIModel& model) {
  return model.supports_thinking();
}

GenAIServer::GenAIServer(GenAIServer&&) noexcept = default;

GenAIServer& GenAIServer::operator=(GenAIServer&&) noexcept = default;

std::string GenAIServer::add_model(std::filesystem::path model_dir) {
  return impl_->add_model(std::move(model_dir));
}

std::string GenAIServer::add_model(std::filesystem::path model_dir, std::string served_name) {
  return impl_->add_model(std::move(model_dir), std::move(served_name));
}

std::string GenAIServer::add_model(std::filesystem::path model_dir, std::string served_name,
                                   GenAIModelOptions model_options) {
  return impl_->add_model(std::move(model_dir), std::move(served_name), model_options);
}

void GenAIServer::add_model(std::string served_name, std::shared_ptr<GenAIModel> model) {
  impl_->add_model(std::move(served_name), std::move(model));
}

bool GenAIServer::remove_model(const std::string& served_name) {
  return impl_->remove_model(served_name);
}

std::vector<std::string> GenAIServer::model_names() const {
  return impl_->model_names();
}

std::size_t GenAIServer::cache_count(const std::string& served_name) const {
  return impl_->cache_count(served_name);
}

bool GenAIServer::remove_cache(const std::string& served_name, const std::string& cache_id) {
  return impl_->remove_cache(served_name, cache_id);
}

void GenAIServer::clear_caches(const std::string& served_name) {
  impl_->clear_caches(served_name);
}

void GenAIServer::serve() {
  impl_->serve();
}

void GenAIServer::start() {
  impl_->start();
}

void GenAIServer::stop() {
  impl_->stop();
}

} // namespace simaai::neat::genai
