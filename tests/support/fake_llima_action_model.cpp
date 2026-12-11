#include "fake_llima_action_model.h"

#include <sima_lmm/MlaModel.hpp>

#include <stdexcept>

namespace fake_llima {

Engine& engine() {
  static Engine instance;
  return instance;
}

} // namespace fake_llima

namespace simaai::llima {

// The fake engine needs no accelerator.
void connect_mla_rt(const std::vector<std::string>&) {}

struct ActionModel::Impl {};

ActionModel::ActionModel(std::filesystem::path, ActionModelOptions)
    : impl_(std::make_unique<Impl>()) {}

ActionModel::~ActionModel() = default;

ActionResult ActionModel::run(const ActionRequest& request) {
  auto& engine = fake_llima::engine();
  fake_llima::SeenRequest seen;
  for (const auto& image : request.images) {
    seen.image_data.push_back(image.data);
    seen.image_rows.push_back(image.rows);
    seen.image_cols.push_back(image.cols);
    seen.image_steps.push_back(image.step[0]);
  }
  seen.state_data = request.state.data();
  seen.state.assign(request.state.begin(), request.state.end());
  seen.instruction = std::string(request.instruction);
  seen.tokens.assign(request.tokens.begin(), request.tokens.end());
  seen.noise.assign(request.noise.begin(), request.noise.end());
  seen.history_data = request.history.data();
  seen.history.assign(request.history.begin(), request.history.end());
  seen.model_coordinates = request.model_coordinates;
  seen.prepared.assign(request.prepared.begin(), request.prepared.end());
  engine.seen = std::move(seen);
  if (!engine.memory && !request.history.empty())
    throw std::invalid_argument(fake_llima::kNoMemoryRefusal);
  if (engine.non_finite)
    throw NonFiniteActionError(*engine.non_finite);

  ActionResult result;
  result.horizon = engine.horizon;
  result.action_dim = engine.action_dim;
  for (std::uint32_t i = 0; i < engine.horizon * engine.action_dim; ++i)
    result.actions.push_back(static_cast<float>(i));
  engine.returned_actions = result.actions.data();
  return result;
}

void ActionModel::clear_caches() {
  ++fake_llima::engine().clear_count;
}

const ActionModelInfo& ActionModel::get_info() const {
  static ActionModelInfo info;
  info.camera_inputs = fake_llima::engine().camera_inputs;
  info.action_dim = fake_llima::engine().action_dim;
  return info;
}

std::vector<CameraStep> ActionModel::camera_recipe(size_t camera, uint32_t height,
                                                   uint32_t width) const {
  auto& engine = fake_llima::engine();
  engine.recipe_calls.push_back({static_cast<std::uint32_t>(camera), height, width});
  return engine.recipe;
}

} // namespace simaai::llima
