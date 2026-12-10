#pragma once

#include "genai/GenAITypes.h"
#include "genai/ModelDirectory.h"

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace simaai::llima {
class FileProvider;
}

namespace simaai::neat::genai::internal {

struct KVCacheBusyError : std::logic_error {
  using std::logic_error::logic_error;
};

struct ModelLoadContext {
  ModelDirectoryInfo info;
  std::shared_ptr<simaai::llima::FileProvider> files;
  std::shared_ptr<simaai::llima::FileProvider> draft_files;
  GenAIModelOptions options;
};

ModelLoadContext local_model_context(const std::filesystem::path& root);
ModelLoadContext
provider_model_context(const std::filesystem::path& root,
                       std::shared_ptr<simaai::llima::FileProvider> files,
                       std::shared_ptr<simaai::llima::FileProvider> draft_files = {});
struct ModelAccess {
  static GenAIModel create(ModelLoadContext context);
  static VisionLanguageModel vision(ModelLoadContext context);
  static ASRModel asr(ModelLoadContext context);
};

std::string model_id_from_path(const std::filesystem::path& path);
std::vector<ChatMessage> build_text_messages(const GenerationRequest& request);
void validate_text_generation_request(const GenerationRequest& request);
bool tool_calls_enabled(const GenerationRequest& request);
void validate_chat_media(const GenerationRequest& request, bool accepts_image, bool accepts_audio);
bool valid_reasoning_effort(const std::string& effort);
void validate_asr_generation_request(const GenerationRequest& request);
void ensure_llima_runtime_connected();

/// Checks from its metadata alone, without mapping it, that a tensor is a uint8 HWC RGB image.
void validate_genai_rgb_image(const Tensor& image);

/// Maps a uint8 HWC RGB image tensor for reading without copying its pixels. Throws when the
/// tensor is not such an image or cannot be mapped in place.
CvMatView map_genai_rgb_image(const Tensor& image);

} // namespace simaai::neat::genai::internal
