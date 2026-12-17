#include "genai/GenAIModel.h"
#include "genai/ASRModel.h"
#include "genai/GenAIInternal.h"
#include "genai/VisionLanguageModel.h"

#include <stdexcept>
#include <utility>
#include <variant>

namespace simaai::neat::genai {

struct GenAIModel::Impl {
  explicit Impl(internal::ModelLoadContext context)
      : info(context.info), model(make_model(std::move(context))) {}

  using ModelVariant = std::variant<VisionLanguageModel, ASRModel>;

  static ModelVariant make_model(internal::ModelLoadContext context) {
    if (context.options.max_cache_slots == 0)
      throw std::invalid_argument("max_cache_slots must be positive");
    switch (context.info.task) {
    case GenAITask::VisionLanguage:
      return internal::ModelAccess::vision(std::move(context));
    case GenAITask::ASR:
      if (context.options.max_cache_slots != 1)
        throw std::invalid_argument("Multiple KV caches are not supported for ASR models");
      if (context.options.image_token_merge != 0.0)
        throw std::invalid_argument("Image token merging is not supported for ASR models");
      return internal::ModelAccess::asr(std::move(context));
    }
    throw std::runtime_error("Unsupported GenAI task");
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
  return std::visit([](const auto& model) { return model.accepts_audio(); }, impl_->model);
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
  auto* model = std::get_if<VisionLanguageModel>(&impl_->model);
  if (!model) {
    throw std::invalid_argument("Dynamic LoRA is not supported for ASR models");
  }
  model->set_lora(adapter_name);
}

void GenAIModel::unset_lora() {
  auto* model = std::get_if<VisionLanguageModel>(&impl_->model);
  if (!model) {
    throw std::invalid_argument("Dynamic LoRA is not supported for ASR models");
  }
  model->unset_lora();
}

std::size_t GenAIModel::cache_count() const {
  const auto* model = std::get_if<VisionLanguageModel>(&impl_->model);
  if (!model) {
    throw std::invalid_argument("KV caches are not supported for ASR models");
  }
  return model->cache_count();
}

bool GenAIModel::remove_cache(const std::string& cache_id) {
  auto* model = std::get_if<VisionLanguageModel>(&impl_->model);
  if (!model) {
    throw std::invalid_argument("KV caches are not supported for ASR models");
  }
  return model->remove_cache(cache_id);
}

void GenAIModel::clear_caches() {
  auto* model = std::get_if<VisionLanguageModel>(&impl_->model);
  if (!model) {
    throw std::invalid_argument("KV caches are not supported for ASR models");
  }
  model->clear_caches();
}

std::size_t GenAIModel::cache_bytes_per_slot() const {
  const auto* model = std::get_if<VisionLanguageModel>(&impl_->model);
  if (!model) {
    throw std::invalid_argument("KV caches are not supported for ASR models");
  }
  return model->cache_bytes_per_slot();
}

GenerationResult GenAIModel::run(const GenerationRequest& request) {
  return std::visit([&](auto& model) { return model.run(request); }, impl_->model);
}

GenerationStream GenAIModel::stream(const GenerationRequest& request) {
  return std::visit([&](auto& model) { return model.stream(request); }, impl_->model);
}

} // namespace simaai::neat::genai
