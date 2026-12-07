#include "genai/VisionLanguageActionModel.h"
#include "genai/GenAIInternal.h"
#include "genai/internal/ModelOperations.h"

#include <sima_lmm/ActionModel.hpp>

#include <cstdint>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat::genai {
namespace {

std::size_t element_count(const Tensor& tensor) {
  std::size_t count = 1;
  for (const auto dim : tensor.shape)
    count *= static_cast<std::size_t>(dim);
  return count;
}

// A tensor the model reads in place, mapped for the duration of one request.
struct MappedValues {
  Mapping mapping;
  std::size_t count = 0;
};

MappedValues map_dense(const Tensor& tensor, const std::string& what) {
  if (!tensor.is_dense() || !tensor.is_contiguous())
    throw std::invalid_argument("ActionRequest::" + what + " tensors must be dense and contiguous");
  MappedValues values{tensor.map_read(), element_count(tensor)};
  if (!values.mapping.data && values.count != 0)
    throw std::invalid_argument("ActionRequest::" + what + " tensor cannot be mapped for reading");
  return values;
}

// Float32 values the engine reads as one span. A single tensor is read in place; several are
// concatenated in list order into `joined`.
std::span<const float> float_values(const TensorList& tensors, const std::string& what,
                                    std::vector<MappedValues>& mappings,
                                    std::vector<float>& joined) {
  mappings.clear();
  for (const auto& tensor : tensors) {
    if (tensor.dtype != TensorDType::Float32)
      throw std::invalid_argument("ActionRequest::" + what + " tensors must have Float32 dtype");
    mappings.push_back(map_dense(tensor, what));
  }
  if (mappings.size() == 1)
    return {static_cast<const float*>(mappings.front().mapping.data), mappings.front().count};
  for (const auto& values : mappings) {
    const auto* data = static_cast<const float*>(values.mapping.data);
    joined.insert(joined.end(), data, data + values.count);
  }
  return joined;
}

std::vector<std::uint32_t> token_ids(const TensorList& tokens) {
  std::vector<std::uint32_t> ids;
  for (const auto& tensor : tokens) {
    if (tensor.dtype != TensorDType::Int32)
      throw std::invalid_argument("ActionRequest::tokens tensors must have Int32 dtype");
    const auto values = map_dense(tensor, "tokens");
    const auto* data = static_cast<const std::int32_t*>(values.mapping.data);
    for (std::size_t i = 0; i < values.count; ++i) {
      if (data[i] < 0)
        throw std::invalid_argument("ActionRequest::tokens contains a negative token ID: " +
                                    std::to_string(data[i]));
      ids.push_back(static_cast<std::uint32_t>(data[i]));
    }
  }
  return ids;
}

// The result owns the engine's buffer, so the actions are not copied.
Tensor actions_tensor(simaai::llima::ActionResult result) {
  auto actions = std::make_shared<std::vector<float>>(std::move(result.actions));
  const std::size_t bytes = actions->size() * sizeof(float);
  if (actions->size() != std::size_t{result.horizon} * result.action_dim)
    throw std::runtime_error("LLiMa action model returned " + std::to_string(actions->size()) +
                             " values for horizon " + std::to_string(result.horizon) +
                             " and action_dim " + std::to_string(result.action_dim));
  Tensor tensor;
  tensor.dtype = TensorDType::Float32;
  tensor.layout = TensorLayout::Unknown;
  tensor.shape = {static_cast<std::int64_t>(result.horizon),
                  static_cast<std::int64_t>(result.action_dim)};
  tensor.strides_bytes = {static_cast<std::int64_t>(result.action_dim * sizeof(float)),
                          static_cast<std::int64_t>(sizeof(float))};
  tensor.device = {DeviceType::CPU, 0};
  tensor.read_only = true;
  tensor.storage = make_cpu_external_storage(actions->data(), bytes, actions, true);
  return tensor;
}

} // namespace

struct VisionLanguageActionModel::Impl {
  explicit Impl(internal::ModelLoadContext context) : info(std::move(context.info)) {
    if (info.task != GenAITask::VisionLanguageAction)
      throw std::runtime_error("GenAI model directory is not a vision-language-action model: " +
                               info.root.string());
    internal::ensure_llima_runtime_connected();
    runtime = std::make_unique<simaai::llima::ActionModel>(
        info.root, simaai::llima::ActionModelOptions{.files = std::move(context.files)});
  }

  ActionResult run(const ActionRequest& request) {
    // Images are read in place; an empty Tensor marks an absent optional camera.
    std::vector<CvMatView> views;
    std::vector<cv::Mat> images;
    views.reserve(request.images.size());
    images.reserve(request.images.size());
    for (const auto& image : request.images.tensors()) {
      if (image.shape.empty() && !image.storage) {
        images.emplace_back();
        continue;
      }
      views.push_back(internal::map_genai_rgb_image(image));
      images.push_back(views.back().mat);
    }

    std::vector<MappedValues> state_mappings, noise_mappings;
    std::vector<float> joined_state, joined_noise;
    const std::vector<std::uint32_t> tokens = token_ids(request.tokens);
    if (!tokens.empty() && !request.model_coordinates)
      throw std::invalid_argument("ActionRequest::tokens requires model_coordinates");

    simaai::llima::ActionRequest engine_request;
    engine_request.images = images;
    engine_request.state = float_values(request.state, "state", state_mappings, joined_state);
    engine_request.instruction = request.instruction;
    engine_request.tokens = tokens;
    engine_request.model_coordinates = request.model_coordinates;
    engine_request.noise = float_values(request.noise, "noise", noise_mappings, joined_noise);

    std::lock_guard lock(operations);
    try {
      ActionResult result;
      result.actions.push_back(actions_tensor(runtime->run(engine_request)));
      return result;
    } catch (const simaai::llima::NonFiniteActionError& e) {
      throw std::runtime_error(e.what());
    }
  }

  internal::ModelDirectoryInfo info;
  std::unique_ptr<simaai::llima::ActionModel> runtime;
  internal::ModelOperations operations;
};

VisionLanguageActionModel::VisionLanguageActionModel(std::filesystem::path model_dir)
    : impl_(std::make_unique<Impl>(internal::local_model_context(model_dir))) {}

VisionLanguageActionModel::~VisionLanguageActionModel() = default;

VisionLanguageActionModel::VisionLanguageActionModel(VisionLanguageActionModel&&) noexcept =
    default;

VisionLanguageActionModel&
VisionLanguageActionModel::operator=(VisionLanguageActionModel&&) noexcept = default;

std::string VisionLanguageActionModel::model_id() const {
  return internal::model_id_from_path(impl_->info.package_root);
}

ActionResult VisionLanguageActionModel::run(const ActionRequest& request) {
  return impl_->run(request);
}

void VisionLanguageActionModel::clear_caches() {
  std::unique_lock lock(impl_->operations, std::try_to_lock);
  if (!lock.owns_lock())
    throw internal::KVCacheBusyError("Cache control requires an idle model");
  impl_->runtime->clear_caches();
}

} // namespace simaai::neat::genai
