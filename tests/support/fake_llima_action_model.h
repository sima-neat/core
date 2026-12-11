#pragma once

// Test double for LLiMa's action-model runtime. A test executable links sima_neat and
// fake_llima_action_model.cpp and exports its symbols. The fake defines LLiMa's ActionModel and
// connect_mla_rt, so sima_neat's calls across the LLiMa library boundary reach the fake engine
// instead of the installed runtime and the accelerator.

#include <sima_lmm/ActionModel.hpp>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace fake_llima {

/// The engine's refusal of a history sent to a policy that does not remember the episode.
inline constexpr const char* kNoMemoryRefusal =
    "This policy keeps no memory of the episode; its requests take no history";

/// What the fake engine saw in its last run() call.
struct SeenRequest {
  std::vector<const unsigned char*> image_data;
  std::vector<int> image_rows, image_cols;
  std::vector<std::size_t> image_steps;
  const float* state_data = nullptr;
  std::vector<float> state;
  std::string instruction;
  std::vector<std::uint32_t> tokens;
  std::vector<float> noise;
  const float* history_data = nullptr;
  std::vector<float> history;
  bool model_coordinates = false;
  std::vector<simaai::llima::PreparedCamera> prepared;
};

struct Engine {
  SeenRequest seen;
  std::uint32_t horizon = 2;
  std::uint32_t action_dim = 3;
  /// Whether the policy remembers the episode; one that does not refuses a non-empty history.
  bool memory = false;
  /// Set to make run() report non-finite actions.
  std::optional<std::string> non_finite;
  /// Address of the action buffer the last run() returned.
  const float* returned_actions = nullptr;
  int clear_count = 0;
  /// Reported by get_info(); empty describes no camera.
  std::vector<simaai::llima::CameraInput> camera_inputs;
  /// What camera_recipe() returns for every camera and frame size.
  std::vector<simaai::llima::CameraStep> recipe;
  /// Frame sizes camera_recipe() was asked for, as (camera, height, width).
  std::vector<std::array<std::uint32_t, 3>> recipe_calls;
};

Engine& engine();

} // namespace fake_llima
