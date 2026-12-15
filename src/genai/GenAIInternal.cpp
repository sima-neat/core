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
  std::string config_name;
  std::size_t config_count = 0;
  for (const char* name : kTaskConfigs) {
    if (files->exists(std::string("devkit/") + name)) {
      config_name = name;
      ++config_count;
    }
  }
  if (config_count != 1)
    throw std::runtime_error("Model must contain exactly one devkit/vlm_config.json, "
                             "devkit/whisper_config.json or devkit/vla_config.json");
  const auto config = nlohmann::json::parse(*files->open_stream("devkit/" + config_name));
  ModelDirectoryInfo info = task_info(config_name, config);
  const bool vlm = info.task == GenAITask::VisionLanguage;
  const auto role = vlm ? speculative_role(config) : std::nullopt;
  if (role.has_value() != bool(draft_files) || role.value_or(false))
    throw std::invalid_argument(
        "Speculative-decoding package must contain one target and one draft model");
  info.package_root = info.root = root;
  if (draft_files) {
    if (!draft_files->exists("devkit/vlm_config.json") ||
        draft_files->exists("devkit/whisper_config.json") ||
        speculative_role(nlohmann::json::parse(
            *draft_files->open_stream("devkit/vlm_config.json"))) != std::optional<bool>(true))
      throw std::invalid_argument("Speculative-decoding draft must declare is_draft=true");
    info.draft_root = draft_files->reserve("devkit/vlm_config.json").parent_path().parent_path();
  }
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

void validate_genai_rgb_image(const Tensor& image) {
  if (image.dtype != TensorDType::UInt8)
    throw std::invalid_argument("GenAI image tensor must have UInt8 dtype");
  if (image.layout != TensorLayout::HWC)
    throw std::invalid_argument("GenAI image tensor must use HWC layout");
  if (image.shape.size() != 3U || image.shape[0] <= 0 || image.shape[1] <= 0 || image.shape[2] != 3)
    throw std::invalid_argument("GenAI image tensor must have shape [H, W, 3]");
  if (!image.semantic.image.has_value() ||
      image.semantic.image->format != ImageSpec::PixelFormat::RGB)
    throw std::invalid_argument("GenAI image tensor must declare RGB image semantics");
}

CvMatView map_genai_rgb_image(const Tensor& image) {
  validate_genai_rgb_image(image);
  auto view = image.map_cv_mat_view(ImageSpec::PixelFormat::RGB);
  if (!view.has_value())
    throw std::invalid_argument("GenAI image tensor cannot be read in place; pass a dense, "
                                "CPU-mappable uint8 HWC RGB tensor");
  return std::move(*view);
}

std::string model_id_from_path(const std::filesystem::path& path) {
  const auto name = path.filename().string();
  return name.empty() ? path.string() : name;
}

void ensure_llima_runtime_connected() {
  static std::once_flag once;
  std::call_once(once, [] {
    simaai::llima::set_log_level(spdlog::level::warn);
    simaai::llima::connect_mla_rt({});
    simaai::llima::MlaModelWithBuffer::read_env_vars();
    simaai::llima::ImageProcessor::read_env_vars();
    simaai::llima::initialize_default_sample_files();
  });
}

} // namespace simaai::neat::genai::internal
