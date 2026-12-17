#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif
#include "pipeline/internal/sima/BoxDecodeKernelRecipe.h"
#include <simaai/scheduler/client/stage.h>
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
namespace simaai::neat::pipeline_internal::sima {
// The image a prepared Segment Anything plan was admitted for, as its preprocess
// facts published it: the original size, the resize mode, the model canvas and
// the scaled image's {x, y, width, height} on that canvas.
struct BoxDecodeFixedImage {
  int original_width = 0, original_height = 0;
  std::string resize_mode;
  int canvas_width = 0, canvas_height = 0;
  std::array<int, 4> placed{};
};
// A centered placement can round the odd pixel toward either edge.
bool boxdecode_pads_off_center(std::int64_t left, std::int64_t right, std::int64_t top,
                               std::int64_t bottom);
// The metadata token of a decoder resize mode ("letterbox", "stretch" or "crop").
std::string_view boxdecode_resize_token(ResizeMode);
// Placement facts as a frame or the cold seed publishes them, in the GstSimaMeta field encoding
// (compact facts convert with canvas = resized, scaled = placed extent and the remaining pads).
struct BoxDecodePublishedPlacement {
  std::int64_t original_width = 0, original_height = 0;
  // Empty when the producer published no resize mode.
  std::string_view resize_mode;
  std::int64_t resized_width = 0, resized_height = 0, scaled_width = 0, scaled_height = 0;
  std::int64_t pad_left = 0, pad_right = 0, pad_top = 0, pad_bottom = 0;
  // A published source rectangle {x, y, width, height} and whether the producer selected it as the
  // ROI (compact has_roi, GstSimaMeta preproc_roi_enable or an ROI list). Only a selected one is
  // the source: a stage that selects no ROI publishes there the part of its own input it placed.
  std::array<std::int64_t, 4> rect{};
  bool roi_selected = false;
};
// Where the source sits on the model canvas, normalised once for both metadata readers and the
// cold seed.
struct BoxDecodePlacement {
  std::int64_t original_width = 0, original_height = 0;
  // The effective resize mode: the published one, else the decoder's.
  std::string_view resize;
  // A Crop's canvas is resized_* (its scaled_* may be the window before the crop), else the
  // decoder's model canvas; otherwise the placed extent (scaled_*, else resized_*) plus the pads.
  // Zero when unknown.
  std::int64_t canvas_width = 0, canvas_height = 0;
  // {x, y, width, height} of the scaled source on the canvas. A Crop fills the canvas.
  std::array<std::int64_t, 4> placed{};
  // The published pads: left, right, top, bottom.
  std::array<std::int64_t, 4> pads{};
  // The selected ROI, else the whole image.
  std::array<std::int64_t, 4> source{};
  // The rectangle the producer placed, when it published one: the ROI, or the window a Preproc that
  // does not scale keeps of a larger source.
  std::optional<std::array<std::int64_t, 4>> rect;
};
// `model_width` and `model_height` are the decoder's model canvas, zero when it is not known yet.
BoxDecodePlacement boxdecode_placement(const BoxDecodePublishedPlacement&, ResizeMode decoder,
                                       std::int64_t model_width, std::int64_t model_height);
// A letterbox whose published pads differ by more than the centring remainder, with or without
// placed extents.
bool boxdecode_placement_off_center(const BoxDecodePlacement&);
enum class BoxDecodeMapping { WholeFrame, Affine, Refused };
// One rule for the cold seed and every frame. A published affine (all zero is none) is the
// transform. An identity counts as one only when the placement confirms it: the source, or the
// rectangle its producer placed, sits unscaled at the same position on the canvas, or a Crop
// (CropGeometry.h) cuts the source unscaled to the canvas or, after a later stage that does not
// scale, to the placed extent. A Crop or an ROI must confirm it; a whole frame with no placed
// extent to check counts unless the pads are off-center or whole-frame mapping is permitted.
// Without a transform, a Crop, an off-center letterbox and an ROI are refused; a whole frame takes
// the whole-frame mapping.
BoxDecodeMapping boxdecode_mapping(const std::array<double, 6>& model_to_original,
                                   const BoxDecodePlacement&, bool whole_frame_permitted);
// Why boxdecode_mapping() refused this placement.
const char* boxdecode_refusal(const BoxDecodePlacement&);
// Whether a model-to-original affine maps the scaled image's {x, y, width, height}
// on the canvas onto the whole original image, to within half a canvas pixel (below
// the resolution masks are decoded at): the one transform the Segment Anything mask
// kernel reproduces. A crop or ROI composed before the resize maps it onto part of
// the image instead.
bool boxdecode_affine_covers_image(const std::array<double, 6>& model_to_original,
                                   int original_width, int original_height,
                                   const std::array<std::int64_t, 4>& placed,
                                   double tolerance = 0.5);
// One scale for an oriented profile, moving no point of the image by more than half a model pixel.
// Empty when X and Y differ by more than whole-pixel rounding explains, such as after a stretch.
std::optional<std::array<double, 6>>
boxdecode_uniform_affine(const std::array<double, 6>& model_to_original, int original_width,
                         int original_height, const std::array<std::int64_t, 4>& placed);
// Install only on the numerical BoxDecode member. Explicit original-size
// properties retain their precedence; otherwise each frame supplies geometry.
void attach_boxdecode_geometry_resolver(KernelStageRecipe&, std::size_t member,
                                        BoxDecodeGeometryOptions, bool original_size_from_metadata,
                                        bool require_resize_metadata);
// For outputs sized by the original image (Segment Anything). The prepared plan keeps
// its image and preprocessing. Every run needs at least one input with the image's
// facts (inputs without facts, such as prompts, are skipped); a frame whose facts report
// an ROI list, another size, resize mode, canvas or placement, or an affine that does not
// cover the whole image, fails loudly.
void attach_boxdecode_fixed_image_guard(KernelStageRecipe&, std::size_t member,
                                        BoxDecodeFixedImage);
} // namespace simaai::neat::pipeline_internal::sima
