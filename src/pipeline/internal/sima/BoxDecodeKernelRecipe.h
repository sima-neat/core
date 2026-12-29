#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "model/PreprocessPlan.h"
#include <array>
#include <optional>
#include <string>
#include "pipeline/internal/contract/PluginCompiledContracts.h"

namespace simaai::neat::pipeline_internal::sima {

// Nominal geometry belongs to the admitted decode recipe, even for identity
// model-shaped input with no resize operation. Explicit provenance still wins.
constexpr ResizeMode default_boxdecode_resize_mode(BoxDecodeType type) {
  return (type == BoxDecodeType::Ssd || type == BoxDecodeType::Detr ||
          type == BoxDecodeType::DetrFocal || type == BoxDecodeType::EdgeTamSeg ||
          type == BoxDecodeType::EdgeTamTrack || type == BoxDecodeType::EfficientSam ||
          type == BoxDecodeType::EfficientSam3)
             ? ResizeMode::Stretch
             : ResizeMode::Letterbox;
}

struct BoxDecodeGeometryOptions {
  int model_width = 0, model_height = 0;
  int original_width = 0, original_height = 0;
  ResizeMode resize = ResizeMode::Letterbox;
  // Checked producer transform: original = model * scale + offset (x, y).
  // Complete-geometry profiles retain this together with the original extent.
  std::optional<std::array<float, 4>> model_to_original;
  bool complete_geometry = false;
  bool uniform_transform_required = false;
  // A source-driven cold seed must never substitute for per-frame authority.
  bool require_frame_transform = false;
  // Use full-frame mapping when the frame supplies no affine.
  bool frame_affine_optional = false;
  // Reject frames that cover only part of the source image.
  bool full_frame_only = false;
  // Pose, segmentation and 91-class SSD: an identity affine counts only where the placement
  // confirms it, and a decode in explicit coordinates passes the full-frame guard.
  bool strict_identity = false;
  std::string profile;
};
// Axis-aligned profiles that can consume a producer affine, subject to numerical admission.
bool boxdecode_supports_axis_aligned_transform(const BoxDecodeStagePayload&);
// Pose, segmentation and 91-class multiclass SSD: whether the installed kernel takes the affine
// is known only at admission, which retries a refused transform as a guarded whole-frame decode.
bool boxdecode_transform_is_kernel_dependent(const BoxDecodeStagePayload&);
// Segment Anything: the resize each model was trained on (MobileSAM a top-left
// letterbox, the others a stretch).
ResizeMode sam_required_resize(BoxDecodeType);
// One prompt-decoder run's plane choice for Kernels profile sam_mask: "fixed"
// (plane first), "best_iou" (best IoU of [first, first + count)) or
// "stability" (plane 0 when stable, else best IoU of [first, first + count)).
struct SamMaskSelection {
  const char* mode = "fixed";
  int first = 0;
  int count = 1;
};
// Model::Options::multimask_output for a model's decoder with C mask channels,
// as upstream predict(multimask_output=...) answers it. Throws
// std::invalid_argument, naming the model, for a combination it cannot answer.
SamMaskSelection resolve_sam_mask_selection(BoxDecodeType, int masks, bool multimask_output);
struct BoxDecodeKernelRecipeResult {
  CompiledKernelContract compiled;
  std::size_t decode_member = 0;
  // The executable has no transform: admission must guard every frame before use.
  bool whole_frame_fallback = false;
};
// Cold lowering only: immutable numerical admission, explicit format transforms
// and Core wire publication. No input bytes, device connection or per-frame math.
// Geometry must come from node/preprocess contracts, never guessed from heads.
BoxDecodeKernelRecipeResult prepare_boxdecode_kernel(const CompiledBoxDecodeContract&,
                                                     const BoxDecodeGeometryOptions&);
} // namespace simaai::neat::pipeline_internal::sima
