/**
 * @file
 * @brief Public NEAT handle for LLiMa vision-language-action models.
 */
#pragma once

#include "genai/GenAITypes.h"

#include <filesystem>
#include <memory>
#include <string>

namespace simaai::neat::genai {

/**
 * @brief Runs a compiled robot policy: camera images, robot state and an instruction in,
 * a chunk of actions out.
 *
 * The step count and the action horizon are fixed when the model is compiled. The model loads
 * when it is constructed and rejects a directory compiled for another SDK or platform, or a
 * policy whose camera preparation this Neat release cannot run on the EV74.
 */
class VisionLanguageActionModel {
public:
  explicit VisionLanguageActionModel(std::filesystem::path model_dir);
  ~VisionLanguageActionModel();

  VisionLanguageActionModel(VisionLanguageActionModel&&) noexcept;
  VisionLanguageActionModel& operator=(VisionLanguageActionModel&&) noexcept;

  VisionLanguageActionModel(const VisionLanguageActionModel&) = delete;
  VisionLanguageActionModel& operator=(const VisionLanguageActionModel&) = delete;

  std::string model_id() const;
  /// Runs the policy once. Throws `std::invalid_argument` when the request does not match the
  /// compiled model and `std::runtime_error` when the model produces non-finite actions.
  ActionResult run(const ActionRequest& request);
  /// Drops state kept between requests, such as uploaded inputs reused for an unchanged request.
  /// For a policy that remembers the episode it also starts a new episode: the next request has
  /// nothing executed before it.
  void clear_caches();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace simaai::neat::genai
