#pragma once
#include "genai/GenAIValueTypes.h"
#include <array>
#include <filesystem>
#include <optional>
#include <string_view>

namespace simaai::neat::genai::internal {
struct ModelDirectoryInfo {
  std::filesystem::path package_root;
  std::filesystem::path root;
  std::optional<std::filesystem::path> draft_root;
  GenAITask task = GenAITask::VisionLanguage;
  bool accepts_text = false;
  bool accepts_image = false;
};
/// devkit/ config files that name a model's task; a model directory has exactly one.
inline constexpr std::array<const char*, 3> kTaskConfigs = {
    "vlm_config.json", "whisper_config.json", "vla_config.json"};
ModelDirectoryInfo inspect_model_directory(const std::filesystem::path& model_dir);
/// Task and capabilities named by one devkit config (vlm/whisper/vla_config.json); no paths set.
ModelDirectoryInfo task_info(std::string_view config_name, const nlohmann::json& config);
bool has_vision_capability(const nlohmann::json& config);
std::optional<bool> speculative_role(const nlohmann::json& config);
} // namespace simaai::neat::genai::internal
