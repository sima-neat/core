#include "genai/GenAIInternal.h"
#include "test_main.h"

#include <functional>
#include <stdexcept>
#include <string>

// Verifies prompt/message/image request validation and conversion without
// loading real LLiMa model artifacts.
namespace {

void require_throws_contains(const std::function<void()>& fn, const std::string& expected) {
  try {
    fn();
  } catch (const std::exception& e) {
    require_contains(e.what(), expected, "unexpected exception text");
    return;
  }
  throw std::runtime_error("expected exception containing: " + expected);
}

} // namespace

RUN_TEST(
    "unit_genai_prompt_builder_test", ([] {
      using simaai::neat::genai::ChatMessage;
      using simaai::neat::genai::GenerationRequest;
      namespace internal = simaai::neat::genai::internal;

      require_throws_contains(
          [] { internal::validate_text_generation_request(GenerationRequest{}); },
          "requires prompt");

      GenerationRequest empty_cache_id;
      empty_cache_id.prompt = std::string{"hello"};
      empty_cache_id.cache_id = std::string{};
      require_throws_contains([&] { internal::validate_text_generation_request(empty_cache_id); },
                              "cache_id");

      GenerationRequest multiple;
      multiple.prompt = std::string{"hello"};
      multiple.messages.push_back(ChatMessage{.role = "user", .content = "hello"});
      require_throws_contains([&] { internal::validate_text_generation_request(multiple); },
                              "exactly one");

      GenerationRequest prompt;
      prompt.system_prompt = std::string{"You are concise."};
      prompt.prompt = std::string{"Explain NEAT."};
      const auto prompt_messages = internal::build_text_messages(prompt);
      require(prompt_messages.size() == 2U, "prompt messages size mismatch");
      require(prompt_messages[0].role == "system", "system role mismatch");
      require(prompt_messages[0].content == "You are concise.", "system content mismatch");
      require(prompt_messages[1].role == "user", "user role mismatch");
      require(prompt_messages[1].content == "Explain NEAT.", "user content mismatch");

      GenerationRequest with_cached;
      with_cached.prompt = std::string{"Describe it."};
      with_cached.use_cached_images = true;
      require(internal::build_text_messages(with_cached).back().use_cached_images,
              "top-level cached images must travel with the user message");

      GenerationRequest messages;
      messages.messages.push_back(ChatMessage{.role = "system", .content = "Be brief."});
      messages.messages.push_back(ChatMessage{.role = "user", .content = "Hi"});
      messages.messages.push_back(ChatMessage{.role = "assistant", .content = "Hello"});
      const auto converted = internal::build_text_messages(messages);
      require(converted.size() == 3U, "converted messages size mismatch");
      require(converted[0].role == "system", "converted system role mismatch");
      require(converted[1].role == "user", "converted user role mismatch");
      require(converted[2].role == "assistant", "converted assistant role mismatch");
      require(converted[2].content == "Hello", "converted assistant content mismatch");

      GenerationRequest empty_prompt;
      empty_prompt.prompt = std::string{};
      const auto empty_prompt_messages = internal::build_text_messages(empty_prompt);
      require(empty_prompt_messages.size() == 1U, "empty prompt messages size mismatch");
      require(empty_prompt_messages[0].role == "user", "empty prompt role mismatch");
      require(empty_prompt_messages[0].content.empty(), "empty prompt content should be preserved");

      GenerationRequest with_audio;
      with_audio.prompt = "Transcribe.";
      with_audio.audio_file = "speech.wav";
      const auto parts = internal::build_text_messages(with_audio).back().parts;
      require(parts.size() == 2 && std::get<std::filesystem::path>(parts[0]) == "speech.wav" &&
                  std::get<std::string>(parts[1]) == "Transcribe.",
              "prompt audio must precede the user instruction");
      with_audio.audio = simaai::neat::Tensor{};
      require_throws_contains([&] { internal::build_text_messages(with_audio); }, "either audio");
      GenerationRequest ambiguous;
      ambiguous.messages.push_back(
          ChatMessage{.role = "user", .content = "One", .parts = {std::string{"Two"}}});
      require_throws_contains([&] { internal::build_text_messages(ambiguous); },
                              "ChatMessage.parts");

      GenerationRequest message_with_top_level_images;
      message_with_top_level_images.messages.push_back(
          ChatMessage{.role = "user", .content = "hello"});
      message_with_top_level_images.images = {simaai::neat::Tensor{}};
      require_throws_contains(
          [&] { internal::validate_text_generation_request(message_with_top_level_images); },
          "top-level images");

      GenerationRequest direct_and_cached;
      direct_and_cached.prompt = std::string{"hello"};
      direct_and_cached.images = {simaai::neat::Tensor{}};
      direct_and_cached.use_cached_images = true;
      require_throws_contains(
          [&] { internal::validate_text_generation_request(direct_and_cached); }, "direct images");

      GenerationRequest cached_turn;
      cached_turn.messages.push_back(ChatMessage{.role = "user",
                                                 .use_cached_images = true,
                                                 .parts = {std::filesystem::path("speech.wav")}});
      internal::validate_text_generation_request(cached_turn);
      cached_turn.messages[0].parts.emplace_back(simaai::neat::Tensor{});
      require_throws_contains([&] { internal::validate_text_generation_request(cached_turn); },
                              "direct images");

      GenerationRequest two_cached_insertions;
      two_cached_insertions.messages.push_back(
          ChatMessage{.role = "user", .content = "first", .use_cached_images = true});
      two_cached_insertions.messages.push_back(
          ChatMessage{.role = "user", .content = "second", .use_cached_images = true});
      require_throws_contains(
          [&] { internal::validate_text_generation_request(two_cached_insertions); },
          "one cached image");

      GenerationRequest automatic_tools;
      automatic_tools.prompt = std::string{"weather"};
      automatic_tools.tools = {{{"type", "function"}, {"function", {{"name", "get_weather"}}}}};
      automatic_tools.tool_choice = "auto";
      internal::validate_text_generation_request(automatic_tools);
      require(internal::tool_calls_enabled(automatic_tools),
              "auto tool choice should enable tool calls");

      GenerationRequest malformed_tools = automatic_tools;
      malformed_tools.tools = nlohmann::json::array({nlohmann::json::object()});
      require_throws_contains([&] { internal::validate_text_generation_request(malformed_tools); },
                              "tools[0]");

      GenerationRequest disabled_tools = automatic_tools;
      disabled_tools.tool_choice = "none";
      internal::validate_text_generation_request(disabled_tools);
      require(!internal::tool_calls_enabled(disabled_tools),
              "none tool choice should disable tool calls");

      GenerationRequest unsupported_tool_choice = automatic_tools;
      unsupported_tool_choice.tool_choice = "required";
      require_throws_contains(
          [&] { internal::validate_text_generation_request(unsupported_tool_choice); },
          "only tool_choice 'auto' or 'none'");

      GenerationRequest effort_request;
      effort_request.prompt = std::string{"hello"};
      require(effort_request.reasoning_effort == "low", "reasoning_effort should default to low");
      internal::validate_text_generation_request(effort_request);

      for (const auto* effort : {"low", "medium", "high"}) {
        GenerationRequest accepted = effort_request;
        accepted.reasoning_effort = effort;
        internal::validate_text_generation_request(accepted);
        require(internal::valid_reasoning_effort(accepted.reasoning_effort),
                "documented reasoning_effort value should be accepted");
      }

      GenerationRequest invalid_effort = effort_request;
      invalid_effort.reasoning_effort = "extreme";
      require(!internal::valid_reasoning_effort(invalid_effort.reasoning_effort),
              "unknown reasoning_effort value should be rejected");
      require_throws_contains([&] { internal::validate_text_generation_request(invalid_effort); },
                              "reasoning_effort must be 'low', 'medium' or 'high'");

      // Effort is independent of whether reasoning is returned.
      GenerationRequest effort_without_thinking = effort_request;
      effort_without_thinking.reasoning_effort = "high";
      effort_without_thinking.enable_thinking = false;
      internal::validate_text_generation_request(effort_without_thinking);
    }));
