/**
 * @file
 * @brief Public NEAT handle for LLiMa text and vision-language models.
 */
#pragma once

#include "genai/GenAITypes.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#if defined(SIMA_WITH_OPENCV)
#include <opencv2/core/mat.hpp>
#endif

namespace simaai::neat::genai {

namespace internal {
struct ModelLoadContext;
struct ModelAccess;
} // namespace internal

class VisionLanguageModel {
public:
  explicit VisionLanguageModel(std::filesystem::path model_dir);
  VisionLanguageModel(std::filesystem::path model_dir, GenAIModelOptions options);
  ~VisionLanguageModel();

  VisionLanguageModel(VisionLanguageModel&&) noexcept;
  VisionLanguageModel& operator=(VisionLanguageModel&&) noexcept;

  VisionLanguageModel(const VisionLanguageModel&) = delete;
  VisionLanguageModel& operator=(const VisionLanguageModel&) = delete;

  bool accepts_image() const;
  bool accepts_audio() const;
  std::string model_id() const;
  void set_lora(const std::string& adapter_name);
  void unset_lora();
  std::size_t cache_count() const;
  bool remove_cache(const std::string& cache_id);
  void clear_caches();
  std::size_t cache_bytes_per_slot() const;
  std::size_t cached_image_count() const;
  bool encode(const Tensor& image);
  bool encode(const std::vector<Tensor>& images);
#if defined(SIMA_WITH_OPENCV)
  bool encode(const cv::Mat& image);
  bool encode(const std::vector<cv::Mat>& images);
#endif
  GenerationResult run(const GenerationRequest& request);
  GenerationStream stream(const GenerationRequest& request);

private:
  explicit VisionLanguageModel(internal::ModelLoadContext context);
  friend struct internal::ModelAccess;
  bool supports_thinking() const;
  void warmup(const GenerationRequest& request);

  struct Impl;
  std::shared_ptr<Impl> impl_;

  friend class GenAIModel;
  friend class GenerationStream;
};

} // namespace simaai::neat::genai
