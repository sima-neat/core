#include "genai/GenAIModel.h"
#include "genai/ASRModel.h"
#include "genai/GenAIInternal.h"
#include "genai/VisionLanguageModel.h"

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace simaai::neat::genai {

struct GenAIModel::Impl {
  explicit Impl(internal::ModelLoadContext context)
      : info(context.info), model(make_model(std::move(context))) {}

  // A vision-language-action model is only identified here; VisionLanguageActionModel runs it.
  using ModelVariant = std::variant<VisionLanguageModel, ASRModel, std::monostate>;

  static ModelVariant make_model(internal::ModelLoadContext context) {
    if (context.options.max_cache_slots == 0)
      throw std::invalid_argument("max_cache_slots must be positive");
    switch (context.info.task) {
    case GenAITask::VisionLanguage:
      return internal::ModelAccess::vision(std::move(context));
    case GenAITask::ASR:
      if (context.options.max_cache_slots != 1)
        throw std::invalid_argument("Multiple KV caches are not supported for ASR models");
      return internal::ModelAccess::asr(std::move(context));
    case GenAITask::VisionLanguageAction:
      if (context.options.max_cache_slots != 1)
        throw std::invalid_argument(
            "Multiple KV caches are not supported for vision-language-action models");
      return std::monostate{};
    }
    throw std::runtime_error("Unsupported GenAI task");
  }

  // Generation on this handle, LoRA and KV caches belong to vision-language models.
  VisionLanguageModel& vision(const std::string& feature) {
    if (auto* vision_model = std::get_if<VisionLanguageModel>(&model))
      return *vision_model;
    throw unsupported(feature);
  }

  std::invalid_argument unsupported(const std::string& feature) const {
    if (info.task == GenAITask::VisionLanguageAction)
      return std::invalid_argument(feature +
                                   " is not supported for vision-language-action models; use "
                                   "VisionLanguageActionModel");
    return std::invalid_argument(feature + " is not supported for ASR models");
  }

  internal::ModelDirectoryInfo info;
  ModelVariant model;
};

GenAIModel::GenAIModel(std::filesystem::path model_dir)
    : GenAIModel(internal::local_model_context(model_dir)) {}

GenAIModel::GenAIModel(std::filesystem::path model_dir, GenAIModelOptions options)
    : GenAIModel([&] {
        auto context = internal::local_model_context(model_dir);
        context.options = options;
        return context;
      }()) {}

GenAIModel::GenAIModel(internal::ModelLoadContext context)
    : impl_(std::make_unique<Impl>(std::move(context))) {}

GenAIModel internal::ModelAccess::create(ModelLoadContext context) {
  return GenAIModel(std::move(context));
}

GenAIModel::~GenAIModel() = default;

GenAIModel::GenAIModel(GenAIModel&&) noexcept = default;

GenAIModel& GenAIModel::operator=(GenAIModel&&) noexcept = default;

GenAITask GenAIModel::task() const {
  return impl_->info.task;
}

bool GenAIModel::accepts_text() const {
  return impl_->info.accepts_text;
}

bool GenAIModel::accepts_image() const {
  return impl_->info.accepts_image;
}

bool GenAIModel::accepts_audio() const {
  return std::visit(
      [](const auto& model) {
        if constexpr (std::is_same_v<std::decay_t<decltype(model)>, std::monostate>)
          return false;
        else
          return model.accepts_audio();
      },
      impl_->model);
}

bool GenAIModel::supports_thinking() const {
  const auto* model = std::get_if<VisionLanguageModel>(&impl_->model);
  return model && model->supports_thinking();
}

void GenAIModel::warmup(const GenerationRequest& request) {
  if (auto* model = std::get_if<VisionLanguageModel>(&impl_->model)) {
    model->warmup(request);
  } else {
    (void)run(request);
  }
}

std::string GenAIModel::model_id() const {
  return internal::model_id_from_path(impl_->info.package_root);
}

void GenAIModel::set_lora(const std::string& adapter_name) {
  impl_->vision("Dynamic LoRA").set_lora(adapter_name);
}

void GenAIModel::unset_lora() {
  impl_->vision("Dynamic LoRA").unset_lora();
}

std::size_t GenAIModel::cache_count() const {
  return impl_->vision("KV caches").cache_count();
}

bool GenAIModel::remove_cache(const std::string& cache_id) {
  return impl_->vision("KV caches").remove_cache(cache_id);
}

void GenAIModel::clear_caches() {
  impl_->vision("KV caches").clear_caches();
}

std::size_t GenAIModel::cache_bytes_per_slot() const {
  return impl_->vision("KV caches").cache_bytes_per_slot();
}

GenerationResult GenAIModel::run(const GenerationRequest& request) {
  return std::visit(
      [&](auto& model) -> GenerationResult {
        if constexpr (std::is_same_v<std::decay_t<decltype(model)>, std::monostate>)
          throw impl_->unsupported("GenerationRequest");
        else
          return model.run(request);
      },
      impl_->model);
}

GenerationStream GenAIModel::stream(const GenerationRequest& request) {
  return std::visit(
      [&](auto& model) -> GenerationStream {
        if constexpr (std::is_same_v<std::decay_t<decltype(model)>, std::monostate>)
          throw impl_->unsupported("GenerationRequest");
        else
          return model.stream(request);
      },
      impl_->model);
}

} // namespace simaai::neat::genai
