#include "genai/ModelDirectory.h"
#include <fstream>
#include <stdexcept>

namespace simaai::neat::genai::internal {
namespace {

bool is_existing_directory(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_directory(path, ec);
}

bool is_existing_regular_file(const std::filesystem::path& path) {
  std::error_code ec;
  return std::filesystem::is_regular_file(path, ec);
}

nlohmann::json parse_json_file(const std::filesystem::path& path) {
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

bool has_task_config(const std::filesystem::path& runtime_root) {
  for (const char* name : kTaskConfigs) {
    if (is_existing_regular_file(runtime_root / "devkit" / name))
      return true;
  }
  return false;
}

std::optional<std::filesystem::path> resolve_draft_model(std::filesystem::path& model_root) {
  for (const auto& runtime_root : {model_root, model_root / "sima_files"}) {
    if (!has_task_config(runtime_root)) {
      continue;
    }
    const auto config_path = runtime_root / "devkit" / "vlm_config.json";
    if (is_existing_regular_file(config_path) &&
        speculative_role(parse_json_file(config_path)).has_value()) {
      throw std::runtime_error(
          model_root.string() +
          " is part of a speculative-decoding pair; pass its parent directory so both the "
          "target and draft models are loaded together");
    }
    model_root = runtime_root;
    return std::nullopt;
  }

  std::optional<std::filesystem::path> target;
  std::optional<std::filesystem::path> draft;
  bool target_is_speculative = false;
  for (const auto& entry : std::filesystem::directory_iterator(model_root)) {
    if (!entry.is_directory()) {
      continue;
    }
    const auto runtime_root = entry.path();
    const auto config_path = runtime_root / "devkit" / "vlm_config.json";
    if (!is_existing_regular_file(config_path)) {
      continue;
    }

    const auto role = speculative_role(parse_json_file(config_path));
    const bool is_draft = role.value_or(false);
    auto& path = is_draft ? draft : target;
    if (path.has_value()) {
      throw std::runtime_error(std::string("Multiple ") + (is_draft ? "draft" : "target") +
                               " models found under " + model_root.string());
    }
    path = runtime_root;
    if (!is_draft) {
      target_is_speculative = role.has_value();
    }
  }

  if (!target.has_value() && !draft.has_value()) {
    return std::nullopt;
  }
  if (!target.has_value()) {
    throw std::runtime_error("Speculative-decoding package missing target model: " +
                             model_root.string());
  }
  if (target_is_speculative != draft.has_value()) {
    throw std::runtime_error("Speculative-decoding package must contain one target and one draft "
                             "model: " +
                             model_root.string());
  }
  model_root = *target;
  return draft;
}

} // namespace

namespace {
bool has_vision_model_name(const nlohmann::json& config) {
  const auto it = config.find("vision_model_name");
  if (it == config.end()) {
    return false;
  }
  if (it->is_string()) {
    return !it->get<std::string>().empty();
  }
  return it->is_array() && !it->empty();
}
} // namespace

bool has_vision_capability(const nlohmann::json& config) {
  return config.contains("vm_cfg") && !config.at("vm_cfg").is_null() && config.contains("mm_cfg") &&
         !config.at("mm_cfg").is_null() && has_vision_model_name(config);
}

std::optional<bool> speculative_role(const nlohmann::json& config) {
  const auto spec = config.value("lm_cfg", nlohmann::json::object())
                        .value("speculative_decoding_cfg", nlohmann::json{});
  if (spec.is_null())
    return std::nullopt;
  return spec.value("is_draft", false);
}

ModelDirectoryInfo inspect_model_directory(const std::filesystem::path& model_dir) {
  std::error_code ec;
  const std::filesystem::path canonical = std::filesystem::weakly_canonical(model_dir, ec);
  const std::filesystem::path package_root = ec ? std::filesystem::absolute(model_dir) : canonical;

  if (!is_existing_directory(package_root)) {
    throw std::runtime_error("GenAI model directory does not exist: " + package_root.string());
  }

  auto normalized = package_root;
  const auto draft_root = resolve_draft_model(normalized);

  const auto devkit_dir = normalized / "devkit";
  if (!is_existing_directory(devkit_dir)) {
    throw std::runtime_error("GenAI model directory missing devkit/: " + normalized.string());
  }

  const auto elf_dir = normalized / "elf_files";
  if (!is_existing_directory(elf_dir)) {
    throw std::runtime_error("GenAI model directory missing elf_files/: " + normalized.string());
  }

  const char* task_config = nullptr;
  for (const char* name : kTaskConfigs) {
    if (!is_existing_regular_file(devkit_dir / name))
      continue;
    if (task_config) {
      throw std::runtime_error(std::string("GenAI model directory has both ") + task_config +
                               " and " + name + ": " + normalized.string());
    }
    task_config = name;
  }
  if (!task_config) {
    throw std::runtime_error("GenAI model directory missing vlm_config.json, whisper_config.json "
                             "or vla_config.json: " +
                             normalized.string());
  }

  const nlohmann::json config = parse_json_file(devkit_dir / task_config);
  ModelDirectoryInfo info = task_info(task_config, config);
  info.package_root = package_root;
  info.root = normalized;
  info.draft_root = draft_root;
  return info;
}

ModelDirectoryInfo task_info(std::string_view config_name, const nlohmann::json& config) {
  ModelDirectoryInfo info;
  if (config_name == "vlm_config.json") {
    info.task = GenAITask::VisionLanguage;
    info.accepts_text = true;
    info.accepts_image = has_vision_capability(config);
  } else if (config_name == "whisper_config.json") {
    info.task = GenAITask::ASR;
  } else if (config_name == "vla_config.json") {
    info.task = GenAITask::VisionLanguageAction;
    info.accepts_text = true;
    info.accepts_image = true;
  } else {
    throw std::invalid_argument("Unknown GenAI model config: " + std::string(config_name));
  }
  return info;
}

} // namespace simaai::neat::genai::internal
