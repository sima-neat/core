/**
 * @file
 * @brief Shared public vocabulary for NEAT GenAI APIs.
 */
#pragma once

#include "pipeline/Tensor.h"
#include "genai/GenAIValueTypes.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <variant>
#include <vector>

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/core/mat.hpp>
#endif

namespace simaai::neat::genai {

using Json = nlohmann::ordered_json;

class ASRModel;
class GenAIModel;
class GenAIServer;
class VisionLanguageModel;
class VisionLanguageActionModel;

/// Options fixed when a model and its bounded sequence cache pool are loaded.
struct GenAIModelOptions {
  /// Maximum number of reusable generation contexts, including the unnamed context when used.
  std::size_t max_cache_slots = 1;
};

/// A new context was requested while every cache slot was assigned.
class CacheCapacityError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/**
 * @brief Ordered image inputs for GenAI requests and chat messages.
 *
 * Tensor inputs are interpreted from their Tensor image metadata and VLM requests
 * require uint8 HWC RGB tensors. OpenCV cv::Mat overloads follow the existing
 * NEAT/OpenCV convention: 3-channel matrices are BGR and are converted to RGB
 * before they are stored in the request.
 */
class ImageList {
public:
  ImageList() = default;
  ImageList(std::initializer_list<Tensor> images);
  explicit ImageList(std::vector<Tensor> images);

  ImageList& operator=(std::initializer_list<Tensor> images);
  ImageList& operator=(std::vector<Tensor> images);

#if defined(SIMA_WITH_OPENCV)
  ImageList(std::initializer_list<cv::Mat> images);
  explicit ImageList(const std::vector<cv::Mat>& images);

  ImageList& operator=(std::initializer_list<cv::Mat> images);
  ImageList& operator=(const std::vector<cv::Mat>& images);
#endif

  bool empty() const;
  std::size_t size() const;
  const std::vector<Tensor>& tensors() const;
  std::vector<Tensor>& tensors();

private:
  std::vector<Tensor> images_;
};

/// A text fragment, RGB image or PCM tensor, local audio file, or encoded audio.
using ChatContentPart = std::variant<std::string, Tensor, std::filesystem::path, EncodedAudio>;

struct ChatMessage {
  std::string role;
  std::string content;
  ImageList images;
  bool use_cached_images = false;
  Json tool_calls = Json::array();
  std::optional<std::string> tool_call_id;
  std::optional<std::string> name;
  /// Ordered alternative to content and images, e.g. {std::filesystem::path{"speech.wav"},
  /// std::string{"Transcribe."}}. In Python, use pathlib.Path for a file and str for text.
  std::vector<ChatContentPart> parts;
};

struct GenerationRequest {
  std::optional<std::string> prompt;
  std::optional<std::string> system_prompt;
  std::vector<ChatMessage> messages;
  ImageList images;
  bool use_cached_images = false;
  std::optional<Tensor> audio;
  std::optional<std::filesystem::path> audio_file;
  /// ASR source language code/name, or `auto` to detect it.
  std::string language = "auto";
  /// Whisper decoding task. Ignored by non-ASR models.
  ASRTask asr_task = ASRTask::Transcribe;
  std::uint32_t max_new_tokens = 0;
  bool enable_thinking = false;
  Json tools = Json::array();
  Json tool_choice = nullptr;
  /// How much the model reasons: `low`, `medium` or `high`. Independent of
  /// `enable_thinking`, which controls whether reasoning is returned.
  std::string reasoning_effort = "low";
  /// Selects an independent prompt context; omitted uses the unnamed legacy context.
  std::optional<std::string> cache_id;
};

/**
 * @brief Inputs for one `VisionLanguageActionModel::run` call.
 *
 * Keep the tensors unchanged until `run` returns: the model reads them in place, except camera
 * frames outside EV74 memory, which it copies once.
 */
struct ActionRequest {
  /// Camera images in the compiled camera order, each uint8 HWC RGB, prepared for the policy by
  /// the Preproc kernel on the EV74. A default-constructed Tensor marks an optional camera as
  /// absent.
  ImageList images;
  /// Robot state as Float32 tensors whose values, concatenated, follow the compiled state order.
  TensorList state;
  /// Task instruction. Ignored when `tokens` is set.
  std::string instruction;
  /// Instruction token IDs (Int32, valid IDs only, no padding), used with `model_coordinates`.
  TensorList tokens;
  /// Optional Float32 initial noise [horizon, action lanes]; empty lets the model sample it.
  TensorList noise;
  /// Actions executed since the previous `run`, oldest first: one or more Float32 tensors
  /// [steps, action_dim], concatenated in list order, in the units `run` returns, so a slice of the
  /// previous `ActionResult::actions` is valid as it is.
  /// Empty: the model assumes every action of its previous answer was executed.
  /// Only for a policy that remembers the episode; other policies refuse a non-empty history.
  TensorList history;
  /// State, tokens and actions are already normalized, as LeRobot's saved processors produce.
  bool model_coordinates = false;
};

/// Output of one `VisionLanguageActionModel::run` call.
struct ActionResult {
  /// One Float32 tensor [horizon, action_dim].
  TensorList actions;
};

class GenerationStream {
public:
  class iterator {
  public:
    using iterator_category = std::input_iterator_tag;
    using value_type = TokenSample;
    using difference_type = std::ptrdiff_t;
    using pointer = const TokenSample*;
    using reference = const TokenSample&;

    iterator() = default;

    reference operator*() const;
    pointer operator->() const;
    iterator& operator++();
    void operator++(int);

    friend bool operator==(const iterator& lhs, const iterator& rhs);
    friend bool operator!=(const iterator& lhs, const iterator& rhs) {
      return !(lhs == rhs);
    }

  private:
    explicit iterator(GenerationStream* stream);
    void advance();

    GenerationStream* stream_ = nullptr;
    std::optional<TokenSample> current_;

    friend class GenerationStream;
  };

  ~GenerationStream();

  GenerationStream(GenerationStream&&) noexcept;
  GenerationStream& operator=(GenerationStream&&) noexcept;

  GenerationStream(const GenerationStream&) = delete;
  GenerationStream& operator=(const GenerationStream&) = delete;

  std::optional<TokenSample> next();
  void cancel();
  iterator begin();
  iterator end();

private:
  struct Impl;
  class Producer {
  public:
    void record_metric(const std::string& metric, double value);
    void record_text(const std::string& text);
    void push(TokenSample sample);
    GenerationMetrics current_metrics() const;

  private:
    explicit Producer(Impl& impl);

    Impl& impl_;

    friend struct Impl;
  };
  using ProducerFn = std::function<TokenSample(Producer&, std::stop_token)>;

  explicit GenerationStream(ProducerFn producer);
  std::stop_source get_stop_source() const;

  std::unique_ptr<Impl> impl_;

  friend class ASRModel;
  friend class GenAIServer;
  friend class VisionLanguageModel;
};

} // namespace simaai::neat::genai
