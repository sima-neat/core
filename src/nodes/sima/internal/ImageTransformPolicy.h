#pragma once

#include "nodes/sima/ImageTransform.h"
#include "nodes/sima/internal/PreprocStep.h"

namespace simaai::neat {
class Preproc;
namespace internal {
enum class ImageTransformMode { Resize, ColorConvert, Normalization, Step };
// Immutable application policy, never a session, producer loan or numerical implementation.
struct ImageTransformPolicy {
  ImageTransformMode mode = ImageTransformMode::Resize;
  ImageColorOptions color;
  std::string colorimetry;
  ImageSurfaceLayout surface = ImageSurfaceLayout::Native;
  int max_input_width = 0;
  int max_input_height = 0;
  std::optional<std::array<unsigned char, 3>> yuv_padding;
  // Present exactly when mode is Step; step_policy() is the one place that sets either.
  std::optional<PreprocStep> step;
  bool raw_output() const {
    if (mode == ImageTransformMode::Step)
      return step && step->output == PreprocStep::Output::UInt8;
    return mode != ImageTransformMode::Normalization;
  }
  bool dynamic_input() const {
    return mode == ImageTransformMode::Resize;
  }
};
ImageTransformPolicy step_policy(PreprocStep step);
struct ImageTransformAccess {
  static const ImageTransformPolicy* policy(const Preproc&);
  static void set_policy(Preproc&, std::shared_ptr<const ImageTransformPolicy>);
};
} // namespace internal
} // namespace simaai::neat
