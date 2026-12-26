#include "genai/VisionLanguageModel.h"
#include "genai/GenAIInternal.h"
#include "genai/internal/ModelOperations.h"
#include "genai/internal/PcmWav.h"
#include "pipeline/TensorAudio.h"

#include <sima_lmm/Chat.hpp>
#include <sima_lmm/ReasoningParser.hpp>
#include <sima_lmm/ToolCallParser.hpp>
#include <sima_lmm/VisionLanguageModel.hpp>

#include <glib.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <limits>
#include <mutex>
#include <sstream>
#include <stop_token>
#include <utility>

namespace simaai::neat::genai {
namespace {

cv::Mat require_genai_rgb_image_tensor(const Tensor& image) {
  if (image.dtype != TensorDType::UInt8) {
    throw std::runtime_error("GenAI image tensor must have UInt8 dtype");
  }
  if (image.layout != TensorLayout::HWC) {
    throw std::runtime_error("GenAI image tensor must use HWC layout");
  }
  if (image.shape.size() != 3U || image.shape[2] != 3) {
    throw std::runtime_error("GenAI image tensor must have shape [H, W, 3]");
  }
  if (!image.semantic.image.has_value() ||
      image.semantic.image->format != ImageSpec::PixelFormat::RGB) {
    throw std::runtime_error("GenAI image tensor must declare RGB image semantics");
  }
  return image.to_cv_mat_copy(ImageSpec::PixelFormat::RGB);
}

void validate_lora_adapter_name(const std::string& adapter_name) {
  if (adapter_name.empty() || adapter_name == "." || adapter_name == ".." ||
      std::filesystem::path(adapter_name).is_absolute() ||
      adapter_name.find('/') != std::string::npos || adapter_name.find('\\') != std::string::npos ||
      adapter_name.find('\0') != std::string::npos) {
    throw std::invalid_argument("LoRA adapter name must be one non-empty directory name");
  }
}

std::vector<std::string> tool_names_from_definitions(const Json& tools) {
  std::vector<std::string> names;
  if (!tools.is_array()) {
    return names;
  }

  for (const auto& tool : tools) {
    if (tool.is_object() && tool.contains("function") && tool.at("function").is_object() &&
        tool.at("function").contains("name") && tool.at("function").at("name").is_string()) {
      names.push_back(tool.at("function").at("name").get<std::string>());
    }
  }
  return names;
}

Json make_llima_message(const ChatMessage& message, const Json& content) {
  Json out;
  out["role"] = message.role;
  if (message.role == "assistant" && !message.tool_calls.empty()) {
    out["content"] = content == "" ? Json(nullptr) : content;
    out["tool_calls"] = message.tool_calls;
  } else {
    out["content"] = content;
  }
  if (message.tool_call_id.has_value()) {
    out["tool_call_id"] = *message.tool_call_id;
  }
  if (message.name.has_value()) {
    out["name"] = *message.name;
  }
  return out;
}

// LLiMa accepts encoded audio in memory. Preserve the tensor's float32 samples in a WAV.
EncodedAudio encode_pcm(const Tensor& tensor) {
  const auto pcm = tensor_to_pcm_audio(tensor);
  if (pcm.samples.size() > (UINT32_MAX - 36) / sizeof(float))
    throw std::length_error("Audio tensor exceeds the WAV container size");
  const auto bytes = static_cast<uint32_t>(pcm.samples.size() * sizeof(float));
  std::ostringstream wav;
  internal::write_float_wav_header(wav, pcm.sample_rate, bytes);
  static_assert(std::endian::native == std::endian::little);
  wav.write(reinterpret_cast<const char*>(pcm.samples.data()), bytes);
  const auto buffer = wav.view();
  std::unique_ptr<gchar, decltype(&g_free)> encoded(
      g_base64_encode(reinterpret_cast<const guchar*>(buffer.data()), buffer.size()), g_free);
  return {encoded.get(), "wav"};
}

Json message_content(const ChatMessage& message, std::size_t image_count,
                     std::vector<llima::ImageInput>& images) {
  if (!image_count && std::ranges::all_of(message.parts, [](const ChatContentPart& part) {
        return std::holds_alternative<std::string>(part);
      })) {
    std::string text = message.content;
    for (const auto& part : message.parts) {
      const auto& fragment = std::get<std::string>(part);
      if (!text.empty() && !fragment.empty())
        text += ' ';
      text += fragment;
    }
    return text;
  }
  auto content = Json::array();
  const Json image_placeholder = {{"type", "image"}, {"image", ""}};
  for (std::size_t i = 0; i < image_count; ++i)
    content.push_back(image_placeholder);
  auto append_audio = [&](const EncodedAudio& audio) {
    content.push_back(
        {{"type", "audio"}, {"audio", {{"data", audio.data}, {"format", audio.format}}}});
  };
  for (const auto& part : message.parts) {
    if (const auto* text = std::get_if<std::string>(&part)) {
      content.push_back({{"type", "text"}, {"text", *text}});
    } else if (const auto* tensor = std::get_if<Tensor>(&part)) {
      if (tensor->semantic.audio) {
        append_audio(encode_pcm(*tensor));
      } else {
        images.emplace_back(require_genai_rgb_image_tensor(*tensor));
        content.push_back(image_placeholder);
      }
    } else if (const auto* path = std::get_if<std::filesystem::path>(&part)) {
      content.push_back({{"type", "audio"}, {"audio", path->string()}});
    } else {
      append_audio(std::get<EncodedAudio>(part));
    }
  }
  if (message.parts.empty())
    content.push_back({{"type", "text"}, {"text", message.content}});
  return content;
}

std::string finish_reason(llima::FinishReason finish, bool tool_calls) {
  if (finish == llima::FinishReason::Cancelled)
    return "interrupted";
  if (finish == llima::FinishReason::Length)
    return "length";
  return tool_calls ? "tool_calls" : "stop";
}

} // namespace

struct VisionLanguageModel::Impl {
  explicit Impl(internal::ModelLoadContext context) : info(std::move(context.info)) {
    if (info.task != GenAITask::VisionLanguage)
      throw std::runtime_error("GenAI model directory is not a vision-language model: " +
                               info.root.string());

    internal::ensure_llima_runtime_connected();
    runtime = std::make_unique<llima::VisionLanguageModel>(
        info.root, llima::ModelOptions{.files = std::move(context.files),
                                       .max_cache_slots = context.options.max_cache_slots});
    if (info.draft_root) {
      llima::VisionLanguageModel draft(*info.draft_root, {.files = std::move(context.draft_files)});
      runtime->set_draft_vlm(&draft);
    }
    tool_call_format = runtime->get_tool_call_format();
    reasoning_format = llima::get_reasoning_format_for_model(runtime->get_model_type());
  }

  void validate_thinking_request(const GenerationRequest& request) const {
    if (request.enable_thinking && reasoning_format == llima::ReasoningFormat::None)
      throw std::invalid_argument("Thinking is not supported for this model");
  }

  bool prompt_opens_reasoning(const GenerationRequest& request) const {
    return reasoning_format == llima::ReasoningFormat::Gemma4 && !request.messages.empty() &&
           request.messages.back().role == "tool";
  }

  llima::ChatResult generate(const GenerationRequest& request, llima::GenerationOptions options) {
    if (!operations.lock(options.stop)) {
      llima::ChatResult cancelled;
      cancelled.finish = llima::FinishReason::Cancelled;
      return cancelled;
    }
    std::lock_guard lock(operations, std::adopt_lock);
    return generate_locked(request, std::move(options));
  }

  llima::ChatResult generate_locked(const GenerationRequest& request,
                                    llima::GenerationOptions options) {
    if (request.max_new_tokens > std::numeric_limits<uint16_t>::max())
      throw std::runtime_error("GenerationRequest::max_new_tokens exceeds LLiMa token limit");
    if (request.max_new_tokens)
      options.max_new_tokens = static_cast<uint16_t>(request.max_new_tokens);
    options.reject_oversized_prompt = true;
    options.cache_id = request.cache_id;

    internal::validate_chat_media(request, info.accepts_image, runtime->supports_audio());
    auto chat = runtime->create_chat();
    chat.set_enable_thinking(request.enable_thinking);
    chat.set_reasoning_effort(request.reasoning_effort);
    if (internal::tool_calls_enabled(request))
      chat.set_tools(request.tools);

    auto messages = Json::array();
    std::vector<llima::ImageInput> images;
    for (const auto& message : internal::build_text_messages(request)) {
      if (message.use_cached_images) {
        if (cached_images.empty())
          throw std::runtime_error("GenerationRequest requested cached images but none are cached");
        images.insert(images.end(), cached_images.begin(), cached_images.end());
      }
      for (const auto& tensor : message.images.tensors())
        images.emplace_back(require_genai_rgb_image_tensor(tensor));
      const auto count = message.use_cached_images ? cached_images.size() : message.images.size();
      messages.push_back(make_llima_message(message, message_content(message, count, images)));
    }
    chat.set_messages(std::move(messages));
    options.images = images;

    try {
      return runtime->generate(chat, options);
    } catch (const llima::CacheCapacityError& e) {
      throw CacheCapacityError(e.what());
    }
  }

  GenerationResult run(const GenerationRequest& request, std::stop_token stop = {}) {
    validate_thinking_request(request);
    GenerationResult result;
    llima::GenerationOptions options;
    options.stop = std::move(stop);
    options.callbacks.info = [&](const std::string& metric, double value) {
      if (metric == "ttft")
        result.metrics.time_to_first_token_s = value;
      if (metric == "tps")
        result.metrics.tokens_per_second = value;
    };
    const auto output = generate(request, std::move(options));
    result.metrics.generated_tokens = output.performance.generated_tokens;
    result.metrics.cached_prompt_tokens = output.performance.cached_prompt_tokens;
    result.metrics.cache_created = output.performance.cache_created;
    simaai::llima::ReasoningStreamParser reasoning_parser(reasoning_format, request.enable_thinking,
                                                          prompt_opens_reasoning(request));
    for (auto& event : reasoning_parser.add(output.text, true)) {
      if (event.reasoning) {
        result.reasoning += event.text;
      } else {
        result.text += event.text;
      }
    }
    if (internal::tool_calls_enabled(request)) {
      auto tool_calls = simaai::llima::try_parse_tool_calls(
          tool_call_format, result.text, tool_names_from_definitions(request.tools));
      if (!tool_calls.is_null()) {
        result.tool_calls = std::move(tool_calls);
        result.text.clear();
      }
    }
    result.finish_reason = finish_reason(output.finish, !result.tool_calls.empty());
    return result;
  }

  bool encode(const std::vector<Tensor>& images) {
    if (!info.accepts_image)
      throw std::runtime_error("VisionLanguageModel::encode requires a vision-capable model");
    if (images.empty())
      throw std::runtime_error("VisionLanguageModel::encode requires at least one image");
    std::vector<cv::Mat> pixels;
    pixels.reserve(images.size());
    for (const auto& image : images)
      pixels.push_back(require_genai_rgb_image_tensor(image));
    std::lock_guard lock(operations);
    cached_images = runtime->encode_images(pixels);
    cached_count.store(cached_images.size());
    return true;
  }

  internal::ModelDirectoryInfo info;
  std::unique_ptr<llima::VisionLanguageModel> runtime;
  llima::ToolCallFormat tool_call_format;
  llima::ReasoningFormat reasoning_format;
  // Adapter changes must wait for an in-flight request. Callbacks only touch request-local state.
  internal::ModelOperations operations;
  std::vector<llima::EncodedImage> cached_images;
  std::atomic<std::size_t> cached_count{0};
};

VisionLanguageModel::VisionLanguageModel(std::filesystem::path model_dir)
    : VisionLanguageModel(internal::local_model_context(model_dir)) {}

VisionLanguageModel::VisionLanguageModel(std::filesystem::path model_dir, GenAIModelOptions options)
    : VisionLanguageModel([&] {
        auto context = internal::local_model_context(model_dir);
        context.options = options;
        return context;
      }()) {}

VisionLanguageModel internal::ModelAccess::vision(ModelLoadContext context) {
  return VisionLanguageModel(std::move(context));
}

VisionLanguageModel::VisionLanguageModel(internal::ModelLoadContext context)
    : impl_(std::make_shared<Impl>(std::move(context))) {}

VisionLanguageModel::~VisionLanguageModel() = default;

VisionLanguageModel::VisionLanguageModel(VisionLanguageModel&&) noexcept = default;

VisionLanguageModel& VisionLanguageModel::operator=(VisionLanguageModel&&) noexcept = default;

bool VisionLanguageModel::accepts_audio() const {
  return impl_->runtime->supports_audio();
}

bool VisionLanguageModel::accepts_image() const {
  return impl_->info.accepts_image;
}

bool VisionLanguageModel::supports_thinking() const {
  return impl_->reasoning_format != simaai::llima::ReasoningFormat::None;
}

void VisionLanguageModel::warmup(const GenerationRequest& request) {
  std::lock_guard lock(impl_->operations);
  auto& runtime = *impl_->runtime;
  if (runtime.get_cache_count() != 0)
    return;
  // All slots are unassigned and no other caller can claim one until we return.
  try {
    (void)impl_->generate_locked(request, {});
  } catch (...) {
    runtime.clear_caches();
    throw;
  }
  runtime.clear_caches();
}

std::string VisionLanguageModel::model_id() const {
  return internal::model_id_from_path(impl_->info.package_root);
}

void VisionLanguageModel::set_lora(const std::string& adapter_name) {
  validate_lora_adapter_name(adapter_name);
  if (impl_->info.draft_root) {
    throw std::invalid_argument("Dynamic LoRA is not supported with speculative decoding");
  }
  std::lock_guard lock(impl_->operations);
  impl_->runtime->set_reloc(adapter_name);
}

void VisionLanguageModel::unset_lora() {
  if (impl_->info.draft_root) {
    throw std::invalid_argument("Dynamic LoRA is not supported with speculative decoding");
  }
  std::lock_guard lock(impl_->operations);
  impl_->runtime->unset_reloc();
}

std::size_t VisionLanguageModel::cache_count() const {
  return impl_->runtime->get_cache_count();
}

bool VisionLanguageModel::remove_cache(const std::string& cache_id) {
  std::unique_lock lock(impl_->operations, std::try_to_lock);
  if (!lock.owns_lock())
    throw internal::KVCacheBusyError("KV cache control requires an idle model");
  return impl_->runtime->remove_cache(cache_id);
}

void VisionLanguageModel::clear_caches() {
  std::unique_lock lock(impl_->operations, std::try_to_lock);
  if (!lock.owns_lock())
    throw internal::KVCacheBusyError("KV cache control requires an idle model");
  impl_->runtime->clear_caches();
}

std::size_t VisionLanguageModel::cache_bytes_per_slot() const {
  return impl_->runtime->get_cache_bytes_per_slot();
}

std::size_t VisionLanguageModel::cached_image_count() const {
  return impl_->cached_count.load();
}

bool VisionLanguageModel::encode(const Tensor& image) {
  return impl_->encode(std::vector<Tensor>{image});
}

bool VisionLanguageModel::encode(const std::vector<Tensor>& images) {
  return impl_->encode(images);
}

#if defined(SIMA_WITH_OPENCV)
bool VisionLanguageModel::encode(const cv::Mat& image) {
  return encode(std::vector<cv::Mat>{image});
}

bool VisionLanguageModel::encode(const std::vector<cv::Mat>& images) {
  const ImageList image_list(images);
  return impl_->encode(image_list.tensors());
}
#endif

GenerationResult VisionLanguageModel::run(const GenerationRequest& request) {
  return impl_->run(request);
}

GenerationResult internal::ModelAccess::run(VisionLanguageModel& model,
                                            const GenerationRequest& request,
                                            std::stop_token stop) {
  return model.impl_->run(request, std::move(stop));
}

GenerationStream VisionLanguageModel::stream(const GenerationRequest& request) {
  internal::validate_text_generation_request(request);
  impl_->validate_thinking_request(request);
  return GenerationStream([model = impl_, request](GenerationStream::Producer& producer,
                                                   std::stop_token stop) {
    llima::GenerationOptions options;
    options.stop = stop;
    options.callbacks.info = [&producer](const std::string& metric, double value) {
      if (metric == "ttft" || metric == "tps")
        producer.record_metric(metric, value);
    };
    const bool parse_tools = internal::tool_calls_enabled(request);
    simaai::llima::ToolCallStreamParser tool_parser(model->tool_call_format,
                                                    tool_names_from_definitions(request.tools));
    simaai::llima::ReasoningStreamParser reasoning_parser(
        model->reasoning_format, request.enable_thinking, model->prompt_opens_reasoning(request));
    bool emitted_tool_calls = false;
    auto handle_tool_parser_events =
        [&producer,
         &emitted_tool_calls](std::vector<simaai::llima::ToolCallStreamParser::Event> events) {
          for (auto& event : events) {
            TokenSample sample;
            sample.metrics = producer.current_metrics();
            if (std::holds_alternative<simaai::llima::ToolCallStreamParser::Content>(event)) {
              sample.text =
                  std::move(std::get<simaai::llima::ToolCallStreamParser::Content>(event).text);
            } else {
              sample.tool_calls =
                  std::move(std::get<simaai::llima::ToolCallStreamParser::ToolCalls>(event).calls);
              emitted_tool_calls = true;
            }
            producer.push(std::move(sample));
          }
        };
    options.callbacks.text = [&producer, parse_tools, &reasoning_parser, &tool_parser,
                              &handle_tool_parser_events](const std::string& text, bool stream_end,
                                                          bool) {
      for (auto& event : reasoning_parser.add(text, stream_end)) {
        if (event.reasoning) {
          TokenSample sample;
          sample.reasoning = std::move(event.text);
          sample.metrics = producer.current_metrics();
          producer.push(std::move(sample));
        } else if (parse_tools) {
          handle_tool_parser_events(tool_parser.add(event.text, false));
        } else {
          producer.record_text(event.text);
        }
      }
      if (stream_end && parse_tools) {
        handle_tool_parser_events(tool_parser.add("", true));
      }
    };
    const auto output = model->generate(request, std::move(options));
    TokenSample sample;
    sample.metrics = producer.current_metrics();
    sample.metrics.generated_tokens = output.performance.generated_tokens;
    sample.metrics.cached_prompt_tokens = output.performance.cached_prompt_tokens;
    sample.metrics.cache_created = output.performance.cache_created;
    sample.finish_reason = finish_reason(output.finish, emitted_tool_calls);
    return sample;
  });
}

} // namespace simaai::neat::genai
