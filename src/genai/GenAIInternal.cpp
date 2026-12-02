#include "genai/GenAIInternal.h"

#include <sima_lmm/ImageProcessor.hpp>
#include <sima_lmm/FileProvider.hpp>
#include <sima_lmm/MlaModel.hpp>
#include <sima_lmm/Setup.hpp>
#include <sima_lmm/Utils.hpp>

#include <spdlog/spdlog.h>

#include <mutex>

namespace simaai::neat::genai::internal {
ModelLoadContext provider_model_context(const std::filesystem::path& root,
                                        std::shared_ptr<simaai::llima::FileProvider> files,
                                        std::shared_ptr<simaai::llima::FileProvider> draft_files) {
  if (!files)
    throw std::invalid_argument("GenAI asset provider is required");
  const bool vlm = files->Exists("devkit/vlm_config.json");
  const bool asr = files->Exists("devkit/whisper_config.json");
  if (vlm == asr)
    throw std::runtime_error(
        "Model must contain exactly one devkit/vlm_config.json or devkit/whisper_config.json");
  const auto config = nlohmann::json::parse(
      *files->OpenStream(vlm ? "devkit/vlm_config.json" : "devkit/whisper_config.json"));
  const auto role = vlm ? speculative_role(config) : std::nullopt;
  if (role.has_value() != bool(draft_files) || role.value_or(false))
    throw std::invalid_argument(
        "Speculative-decoding package must contain one target and one draft model");
  ModelDirectoryInfo info;
  info.package_root = info.root = root;
  if (draft_files) {
    if (!draft_files->Exists("devkit/vlm_config.json") ||
        draft_files->Exists("devkit/whisper_config.json") ||
        speculative_role(nlohmann::json::parse(
            *draft_files->OpenStream("devkit/vlm_config.json"))) != std::optional<bool>(true))
      throw std::invalid_argument("Speculative-decoding draft must declare is_draft=true");
    info.draft_root = draft_files->Reserve("devkit/vlm_config.json").parent_path().parent_path();
  }
  info.task = vlm ? GenAITask::VisionLanguage : GenAITask::ASR;
  info.accepts_text = vlm;
  info.accepts_image = vlm && has_vision_capability(config);
  info.accepts_audio = asr;
  return {std::move(info), std::move(files), std::move(draft_files), {}};
}

ModelLoadContext local_model_context(const std::filesystem::path& root) {
  auto info = inspect_model_directory(root);
  auto files = std::make_shared<simaai::llima::DiskFileProvider>(info.root);
  auto draft_files = info.draft_root
                         ? std::make_shared<simaai::llima::DiskFileProvider>(*info.draft_root)
                         : nullptr;
  return {std::move(info), std::move(files), std::move(draft_files), {}};
}

std::string model_id_from_path(const std::filesystem::path& path) {
  const auto name = path.filename().string();
  return name.empty() ? path.string() : name;
}

void ensure_llima_runtime_connected() {
  static std::once_flag once;
  std::call_once(once, [] {
    simaai::llima::SetLogLevel(spdlog::level::warn);
    simaai::llima::ConnectMlaRt({});
    simaai::llima::MlaModelWithBuffer::ReadEnvVars();
    simaai::llima::ImageProcessor::ReadEnvVars();
    simaai::llima::InitializeDefaultSampleFiles();
  });
}

} // namespace simaai::neat::genai::internal
