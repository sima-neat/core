#include "genai/GenAIInternal.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace simaai::neat::genai::internal {

bool tool_calls_enabled(const GenerationRequest& request) {
  return !request.tools.empty() &&
         !(request.tool_choice.is_string() && request.tool_choice == "none");
}

void validate_chat_media(const GenerationRequest& request, bool accepts_image, bool accepts_audio) {
  bool images = !request.images.empty() || request.use_cached_images;
  bool audio = request.audio.has_value() || request.audio_file.has_value();
  for (const auto& message : request.messages) {
    images |= !message.images.empty() || message.use_cached_images;
    for (const auto& part : message.parts) {
      if (const auto* tensor = std::get_if<Tensor>(&part)) {
        audio |= tensor->semantic.audio.has_value();
        images |= !tensor->semantic.audio.has_value();
      } else if (!std::holds_alternative<std::string>(part)) {
        audio = true;
      }
    }
  }
  if (images && !accepts_image)
    throw std::invalid_argument("Model does not accept image input");
  if (audio && !accepts_audio)
    throw std::invalid_argument("Model does not accept audio input");
}

bool valid_reasoning_effort(const std::string& effort) {
  return effort == "low" || effort == "medium" || effort == "high";
}

std::vector<ChatMessage> build_text_messages(const GenerationRequest& request) {
  validate_text_generation_request(request);

  if (!request.messages.empty()) {
    return request.messages;
  }

  std::vector<ChatMessage> messages;
  if (request.system_prompt.has_value()) {
    messages.push_back(ChatMessage{.role = "system", .content = *request.system_prompt});
  }
  ChatMessage user{.role = "user"};
  user.use_cached_images = request.use_cached_images;
  if (request.audio || request.audio_file) {
    for (const auto& image : request.images.tensors())
      user.parts.emplace_back(image);
    if (request.audio_file)
      user.parts.emplace_back(*request.audio_file);
    else {
      if (!request.audio->semantic.audio)
        throw std::invalid_argument("GenerationRequest::audio tensor is missing audio semantics");
      user.parts.emplace_back(*request.audio);
    }
    user.parts.emplace_back(*request.prompt);
  } else {
    user.images = request.images;
    user.content = *request.prompt;
  }
  messages.push_back(std::move(user));
  return messages;
}

void validate_text_generation_request(const GenerationRequest& request) {
  if (request.cache_id.has_value() && request.cache_id->empty()) {
    throw std::runtime_error("GenerationRequest::cache_id must not be empty");
  }
  const int text_source_count =
      (request.prompt.has_value() ? 1 : 0) + (request.messages.empty() ? 0 : 1);
  if (text_source_count == 0) {
    throw std::runtime_error("GenerationRequest requires prompt or messages");
  }
  if (text_source_count > 1) {
    throw std::runtime_error("GenerationRequest accepts exactly one of prompt or messages");
  }
  if (!request.messages.empty() && request.system_prompt.has_value()) {
    throw std::runtime_error("GenerationRequest::system_prompt is valid only with prompt");
  }
  if (!request.messages.empty() && (!request.images.empty() || request.use_cached_images)) {
    throw std::runtime_error(
        "GenerationRequest top-level images are valid only with prompt; attach images to "
        "ChatMessage when using messages");
  }
  if (!request.images.empty() && request.use_cached_images) {
    throw std::runtime_error("GenerationRequest cannot combine direct images with cached images");
  }
  if (request.audio && request.audio_file)
    throw std::invalid_argument("Use either audio or audio_file for a prompt");
  if (!request.messages.empty() && (request.audio || request.audio_file))
    throw std::invalid_argument("Attach audio to ChatMessage.parts when using messages");
  if (!request.tools.is_array()) {
    throw std::runtime_error("GenerationRequest::tools must be an array");
  }
  for (std::size_t i = 0; i < request.tools.size(); ++i) {
    const auto& tool = request.tools.at(i);
    if (!tool.is_object() || !tool.contains("type") || tool.at("type") != "function" ||
        !tool.contains("function") || !tool.at("function").is_object() ||
        !tool.at("function").contains("name") || !tool.at("function").at("name").is_string() ||
        tool.at("function").at("name").get_ref<const std::string&>().empty()) {
      throw std::runtime_error(
          "GenerationRequest::tools[" + std::to_string(i) +
          "] must contain type 'function' and a non-empty string function.name");
    }
  }
  if (!request.tool_choice.is_null()) {
    if (!request.tool_choice.is_string()) {
      throw std::runtime_error("GenerationRequest supports only tool_choice 'auto' or 'none'");
    }
    const auto choice = request.tool_choice.get<std::string>();
    if (choice != "auto" && choice != "none") {
      throw std::runtime_error("GenerationRequest supports only tool_choice 'auto' or 'none'");
    }
  }

  if (!valid_reasoning_effort(request.reasoning_effort)) {
    throw std::runtime_error(
        "GenerationRequest::reasoning_effort must be 'low', 'medium' or 'high', got '" +
        request.reasoning_effort + "'");
  }

  std::size_t cached_image_uses = request.use_cached_images ? 1U : 0U;
  for (const auto& message : request.messages) {
    if (!message.parts.empty() && (!message.content.empty() || !message.images.empty()))
      throw std::invalid_argument("Use ChatMessage.parts or content and images for a turn");
    if (message.use_cached_images) {
      const auto is_image = [](const ChatContentPart& part) {
        const auto* tensor = std::get_if<Tensor>(&part);
        return tensor && !tensor->semantic.audio;
      };
      if (!message.images.empty() || std::ranges::any_of(message.parts, is_image))
        throw std::runtime_error("ChatMessage cannot combine direct images with cached images");
      ++cached_image_uses;
    }
  }
  if (cached_image_uses > 1U) {
    throw std::runtime_error("GenerationRequest accepts at most one cached image insertion point");
  }
}

void validate_asr_generation_request(const GenerationRequest& request) {
  const int audio_source_count =
      (request.audio.has_value() ? 1 : 0) + (request.audio_file.has_value() ? 1 : 0);
  if (audio_source_count == 0) {
    throw std::runtime_error("GenerationRequest requires audio or audio_file for ASR");
  }
  if (audio_source_count > 1) {
    throw std::runtime_error("GenerationRequest accepts exactly one of audio or audio_file");
  }
  if (request.prompt.has_value() || request.system_prompt.has_value() ||
      request.cache_id.has_value() || !request.messages.empty() || !request.tools.empty() ||
      !request.tool_choice.is_null()) {
    throw std::runtime_error("GenerationRequest text fields are not valid for ASRModel");
  }
  if (!request.images.empty() || request.use_cached_images) {
    throw std::runtime_error("GenerationRequest image fields are not valid for ASRModel");
  }
}

} // namespace simaai::neat::genai::internal
