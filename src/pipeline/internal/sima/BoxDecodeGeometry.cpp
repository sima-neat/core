#include "pipeline/internal/sima/BoxDecodeGeometry.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/sima/KernelStageRecipe.h"
#include <gstsimaaitensorbuffer_meta.h>
#include <simaai/scheduler/client/kernel.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace simaai::neat::pipeline_internal::sima {
bool boxdecode_pads_off_center(std::string_view resize_mode, ResizeMode decoder, std::int64_t left,
                               std::int64_t right, std::int64_t top, std::int64_t bottom) {
  return (resize_mode == "letterbox" ||
          (resize_mode.empty() && decoder == ResizeMode::Letterbox)) &&
         (std::abs(left - right) > 1 || std::abs(top - bottom) > 1);
}
bool boxdecode_identity_confirmed(const BoxDecodeIdentityFacts& facts, bool strict) {
  const std::array<std::int64_t, 4> whole{0, 0, facts.width, facts.height};
  if (!strict)
    return facts.placed == whole || facts.placed == facts.rect;
  if (facts.roi && !facts.rect)
    return false;
  const auto source = facts.roi && facts.rect ? *facts.rect : whole;
  return facts.placed == source &&
         (!facts.crop || (facts.canvas_width == source[2] && facts.canvas_height == source[3]));
}
namespace {
namespace rt = ::simaai::scheduler::client;
namespace scheduler = ::simaai::scheduler::client;
using Transform = std::array<float, 4>;
struct Geometry {
  int width = 0, height = 0, model_width = 0, model_height = 0;
  std::string_view resize;
  std::optional<Transform> transform;
  // Canvas and the scaled image's {x, y, width, height} on it, normalized as
  // sam_boxdecode_geometry() admits them.
  std::int64_t canvas_width = 0, canvas_height = 0;
  std::array<std::int64_t, 4> placed{};
  bool roi_list = false;
  // The published model-to-original affine; legacy metadata may omit it.
  std::optional<std::array<double, 6>> affine;
  // An ROI-list buffer with several slots carries one affine per slot, but one BoxDecode call
  // takes one frame transform.
  bool roi_ambiguous = false;
  // A single-slot ROI list that holds no valid ROI has no crop to decode.
  bool roi_empty = false;
  // The frame was preprocessed from an ROI list, a crop or a window of the source; set for the
  // full-frame guard and the strict profiles.
  bool partial = false;
  // A letterbox placed off-center: its pads alone show that the whole-frame mapping is wrong.
  bool off_center = false;
};
// A published affine differing from the whole-image mapping by up to this many model
// pixels still describes a full frame (preprocess rounds the placed extent).
constexpr double kFullFrameTolerance = 1.5;
bool affine_published(const std::array<double, 6>& matrix) {
  return std::any_of(matrix.begin(), matrix.end(), [](double value) { return value != 0.; });
}
constexpr std::array affine_matrix_names{"preproc_affine_m00", "preproc_affine_m01",
                                         "preproc_affine_m02", "preproc_affine_m10",
                                         "preproc_affine_m11", "preproc_affine_m12"};
constexpr std::array affine_alias_names{"preproc_affine_scale_x", "preproc_affine_scale_y",
                                        "preproc_affine_offset_x", "preproc_affine_offset_y"};
rt::Error invalid(const char* message) {
  return {rt::ErrorCode::InvalidRequest, "boxdecode.geometry", message};
}
rt::Result<Transform> checked_transform(std::array<double, 6> matrix, bool uniform,
                                        const Geometry& geometry) {
  for (const auto value : matrix)
    if (!std::isfinite(value))
      return invalid("preprocess affine must be finite");
  if (matrix[1] != 0. || matrix[3] != 0. || matrix[0] <= 0. || matrix[4] <= 0.)
    return invalid("preprocess affine requires positive axis-aligned scales without shear");
  if (uniform) {
    const auto isotropic =
        boxdecode_uniform_affine(matrix, geometry.width, geometry.height, geometry.placed);
    if (!isotropic)
      return invalid("oriented boxes require equal authoritative affine scales");
    matrix = *isotropic;
  }
  // PreprocFrameAdapter and the Scheduler facts serializer publish SOURCE from
  // DESTINATION coordinates: original = model * scale + offset. Do not invert.
  Transform result{static_cast<float>(matrix[0]), static_cast<float>(matrix[4]),
                   static_cast<float>(matrix[2]), static_cast<float>(matrix[5])};
  for (const auto value : result)
    if (!std::isfinite(value))
      return invalid("preprocess affine cannot be represented as FP32");
  if (result[0] <= 0.f || result[1] <= 0.f)
    return invalid("preprocess affine scales underflow FP32");
  return result;
}
rt::Error ambiguous_roi_list() {
  return invalid("one BoxDecode frame requires one unambiguous preprocessing transform: an "
                 "ROI-list frame with several slots carries one affine per slot; preprocess one "
                 "ROI per frame (ROI-list capacity 1)");
}
bool has_preprocess_fields(const GstStructure* meta) {
  for (gint i = 0, n = gst_structure_n_fields(meta); i < n; ++i)
    if (std::string_view(gst_structure_nth_field_name(meta, i)).starts_with("preproc_"))
      return true;
  return false;
}
rt::Error empty_roi_list() {
  return invalid("an ROI-list frame without exactly one valid ROI has no crop to decode; "
                 "preprocess one valid ROI per frame");
}
// What a frame's metadata says, read once from either representation (compact facts or
// GstSimaMeta) and interpreted by one set of rules.
struct Published {
  // The six affine coefficients when the frame carries a complete matrix (or its aliases).
  std::optional<std::array<double, 6>> matrix;
  // A partial, mistyped or conflicting transform; reported only where a transform is needed.
  const char* affine_error = nullptr;
  // The frame has no ROI, list, crop or window field: a default identity affine then names no crop.
  bool plain = false;
  // The source rectangle Preproc published, when it published one.
  std::optional<std::array<std::int64_t, 4>> source_rect;
  // The producer selected an ROI (compact has_roi or a list; GstSimaMeta: enabled, list or rect).
  bool roi = false;
  // ROI-list state: slot capacity and valid ROIs, when the frame is a list.
  std::optional<std::int64_t> capacity, valid_rois;
};
// An all-zero matrix is "no affine"; facts with only dimensions serialize a default identity.
// Strict and off-center frames must confirm it; plain ones only where the affine is optional.
enum class AffineState { Absent, Present, Malformed };
// The published resize mode; without one, a strict profile reads the decoder's.
bool crop_frame(const Geometry& geometry, const BoxDecodeGeometryOptions& options) {
  return geometry.resize == "crop" ||
         (options.strict_identity && geometry.resize.empty() && options.resize == ResizeMode::Crop);
}
AffineState classify_affine(const Published& frame, const Geometry& geometry, bool affine_optional,
                            bool strict, bool crop = false) {
  constexpr std::array<double, 6> identity{1., 0., 0., 0., 1., 0.};
  if (frame.affine_error)
    return AffineState::Malformed;
  if (!frame.matrix || !affine_published(*frame.matrix))
    return AffineState::Absent;
  if (*frame.matrix != identity)
    return AffineState::Present;
  if (strict || geometry.off_center)
    return boxdecode_identity_confirmed({geometry.width, geometry.height, geometry.placed,
                                         geometry.model_width, geometry.model_height,
                                         frame.source_rect, frame.roi, crop},
                                        strict)
               ? AffineState::Present
               : AffineState::Absent;
  const bool confirmed =
      geometry.placed == std::array<std::int64_t, 4>{0, 0, geometry.width, geometry.height};
  return affine_optional && frame.plain && !confirmed ? AffineState::Absent : AffineState::Present;
}
// A frame preprocessed from an ROI list, a crop or a window of the source: its affine does not map
// the scaled image onto the whole original image. The full-frame guard and strict profiles ask.
bool partial_frame(const Published& frame, const Geometry& geometry, AffineState state) {
  if (geometry.roi_ambiguous || geometry.resize == "crop")
    return true;
  // The published rectangle is exact; the rounding tolerance serves frames only the affine
  // describes.
  if (frame.source_rect &&
      *frame.source_rect != std::array<std::int64_t, 4>{0, 0, geometry.width, geometry.height})
    return true;
  return state == AffineState::Present && geometry.width > 0 && geometry.height > 0 &&
         geometry.placed[2] > 0 && geometry.placed[3] > 0 &&
         !boxdecode_affine_covers_image(*frame.matrix, geometry.width, geometry.height,
                                        geometry.placed, kFullFrameTolerance);
}
std::optional<rt::Error> interpret(const Published& frame, Geometry& geometry,
                                   const BoxDecodeGeometryOptions& options) {
  geometry.roi_ambiguous =
      geometry.roi_list && (!frame.capacity || *frame.capacity != 1 || !frame.valid_rois);
  geometry.roi_empty = geometry.roi_list && !geometry.roi_ambiguous && *frame.valid_rois != 1;
  const auto state = classify_affine(frame, geometry, options.frame_affine_optional,
                                     options.strict_identity, crop_frame(geometry, options));
  geometry.affine = frame.matrix;
  // The full-frame guard reads dimensions-only metadata by the same rule, whatever the profile.
  if (options.full_frame_only || options.strict_identity)
    geometry.partial =
        partial_frame(frame, geometry, classify_affine(frame, geometry, true, false)) ||
        geometry.roi_empty || geometry.off_center;
  // Contradicting affine fields are an error for every reader, not only for those that map boxes.
  if (state == AffineState::Malformed)
    return invalid(frame.affine_error);
  if (!options.complete_geometry)
    return std::nullopt;
  if (geometry.roi_ambiguous)
    return ambiguous_roi_list();
  if (geometry.roi_empty)
    return empty_roi_list();
  // Only genuinely dimensions-only frames take the recipe's fallback; a published partial ROI
  // without a usable transform has none, nor (strict) an ROI selected without its rectangle.
  if (state == AffineState::Absent &&
      (frame.source_rect ? *frame.source_rect !=
                               std::array<std::int64_t, 4>{0, 0, geometry.width, geometry.height}
                         : options.strict_identity && frame.roi))
    return invalid("an ROI frame published no usable model-to-original transform");
  if (state == AffineState::Absent && geometry.off_center)
    return invalid("SimaBoxDecode: off-center letterbox has no model-to-original transform; "
                   "publish the frame affine or center the letterbox");
  if (state == AffineState::Present) {
    auto transform = checked_transform(*frame.matrix, options.uniform_transform_required, geometry);
    if (const auto* error = std::get_if<rt::Error>(&transform))
      return *error;
    geometry.transform = std::get<Transform>(transform);
  }
  return std::nullopt;
}
rt::Result<Geometry> read_geometry(GstBuffer* buffer, const BoxDecodeGeometryOptions& options) {
  if (!buffer)
    return invalid("input buffer is absent");
  std::string error;
  const auto* frame = ::simaai::gst::tensor_buffer_frame_metadata(buffer, &error);
  if (!error.empty())
    return invalid("compact frame metadata is malformed");
  if (frame) {
    const auto* facts = ::simaai::gst::tensor_buffer_preprocess_facts(frame->preprocess);
    if (!facts)
      return Geometry{};
    if (facts->original_width < 1 || facts->original_width > 1048576 ||
        facts->original_height < 1 || facts->original_height > 1048576)
      return invalid("original image dimensions must be 1..1048576");
    Geometry geometry{static_cast<int>(facts->original_width),
                      static_cast<int>(facts->original_height),
                      static_cast<int>(facts->resized_width),
                      static_cast<int>(facts->resized_height),
                      facts->resize_mode,
                      {},
                      facts->resized_width,
                      facts->resized_height,
                      facts->placed,
                      facts->roi_list};
    Published published;
    published.matrix = facts->affine;
    if (facts->primary[2] > 0 && facts->primary[3] > 0)
      published.source_rect = facts->primary;
    published.roi = facts->has_roi || facts->roi_list;
    const auto& placed = facts->placed;
    geometry.off_center =
        placed[2] > 0 && placed[3] > 0 &&
        boxdecode_pads_off_center(facts->resize_mode, options.resize, placed[0],
                                  facts->resized_width - placed[0] - placed[2], placed[1],
                                  facts->resized_height - placed[1] - placed[3]);
    if (facts->roi_list) {
      published.capacity = facts->capacity;
      published.valid_rois = std::int64_t(facts->counts[1]);
    }
    published.plain = !facts->has_roi && !facts->roi_list && facts->resize_mode != "crop" &&
                      (!published.source_rect ||
                       *published.source_rect ==
                           std::array<std::int64_t, 4>{0, 0, geometry.width, geometry.height});
    if (auto failure = interpret(published, geometry, options))
      return *failure;
    return geometry;
  }
  auto* custom = sima_meta_find(buffer);
  const auto* meta = custom ? gst_custom_meta_get_structure(custom) : nullptr;
  // Buffer and frame bookkeeping without preprocessing facts describes no image.
  if (!meta || !has_preprocess_fields(meta))
    return Geometry{};
  Geometry geometry;
  Published published;
  gst_structure_get_int(meta, "preproc_original_width", &geometry.width);
  gst_structure_get_int(meta, "preproc_original_height", &geometry.height);
  if (const auto* mode = gst_structure_get_string(meta, "preproc_resize_mode"))
    geometry.resize = mode;
  int resized_width = 0, resized_height = 0;
  {
    int scaled_width = 0, scaled_height = 0;
    int left = 0, right = 0, top = 0, bottom = 0;
    gst_structure_get_int(meta, "preproc_resized_width", &resized_width);
    gst_structure_get_int(meta, "preproc_resized_height", &resized_height);
    gst_structure_get_int(meta, "preproc_scaled_width", &scaled_width);
    gst_structure_get_int(meta, "preproc_scaled_height", &scaled_height);
    gst_structure_get_int(meta, "preproc_pad_left", &left);
    gst_structure_get_int(meta, "preproc_pad_right", &right);
    gst_structure_get_int(meta, "preproc_pad_top", &top);
    gst_structure_get_int(meta, "preproc_pad_bottom", &bottom);
    gboolean roi_list = FALSE;
    gst_structure_get_boolean(meta, "preproc_roi_list_enable", &roi_list);
    geometry.roi_list = roi_list;
    if (roi_list) {
      // A list without its capacity or valid count cannot be told apart from a multi-slot one.
      int capacity = 0, count = 0;
      if (gst_structure_get_int(meta, "preproc_roi_capacity", &capacity))
        published.capacity = capacity;
      if (gst_structure_get_int(meta, "preproc_roi_count", &count))
        published.valid_rois = count;
    }
    const std::int64_t width = scaled_width > 0 ? scaled_width : resized_width;
    const std::int64_t height = scaled_height > 0 ? scaled_height : resized_height;
    geometry.placed = {left, top, width, height};
    geometry.canvas_width = width + left + right;
    geometry.canvas_height = height + top + bottom;
    geometry.off_center =
        boxdecode_pads_off_center(geometry.resize, options.resize, left, right, top, bottom);
  }
  {
    std::array<double, 6> matrix{};
    std::array<double, 4> alias{};
    std::size_t matrix_fields = 0, alias_fields = 0;
    bool matrix_valid = true, alias_valid = true;
    for (std::size_t i = 0; i < matrix.size(); ++i) {
      if (!gst_structure_has_field(meta, affine_matrix_names[i]))
        continue;
      ++matrix_fields;
      matrix_valid &= bool(gst_structure_get_double(meta, affine_matrix_names[i], &matrix[i]));
    }
    for (std::size_t i = 0; i < alias.size(); ++i) {
      if (!gst_structure_has_field(meta, affine_alias_names[i]))
        continue;
      ++alias_fields;
      alias_valid &= bool(gst_structure_get_double(meta, affine_alias_names[i], &alias[i]));
    }
    if (matrix_fields && (matrix_fields != matrix.size() || !matrix_valid))
      published.affine_error = "preprocess affine matrix is partial or has invalid field types";
    else if (alias_fields && (alias_fields != alias.size() || !alias_valid))
      published.affine_error = "preprocess affine aliases are partial or have invalid field types";
    else if (matrix_fields && alias_fields &&
             matrix != std::array<double, 6>{alias[0], 0., alias[2], 0., alias[1], alias[3]})
      published.affine_error = "preprocess affine matrix and aliases disagree";
    if (!published.affine_error) {
      if (matrix_fields)
        published.matrix = matrix;
      else if (alias_fields)
        published.matrix = std::array<double, 6>{alias[0], 0., alias[2], 0., alias[1], alias[3]};
    }
  }
  {
    gboolean roi = FALSE;
    gst_structure_get_boolean(meta, "preproc_roi_enable", &roi);
    published.plain =
        !roi && !geometry.roi_list && !gst_structure_has_field(meta, "preproc_roi_rects") &&
        !gst_structure_has_field(meta, "preproc_roi_count") && geometry.resize != "crop";
    int x = 0, y = 0, w = 0, h = 0;
    if (roi && gst_structure_get_int(meta, "preproc_roi_x", &x) &&
        gst_structure_get_int(meta, "preproc_roi_y", &y) &&
        gst_structure_get_int(meta, "preproc_roi_width", &w) &&
        gst_structure_get_int(meta, "preproc_roi_height", &h) && w > 0 && h > 0) {
      published.source_rect = {x, y, w, h};
    } else if (const auto* rects = gst_structure_get_value(meta, "preproc_roi_rects");
               rects && GST_VALUE_HOLDS_LIST(rects) && gst_value_list_get_size(rects) >= 4) {
      std::array<std::int64_t, 4> rect{};
      bool typed = true;
      for (guint i = 0; i < 4; ++i) {
        const auto* value = gst_value_list_get_value(rects, i);
        typed &= value && G_VALUE_HOLDS_INT(value);
        if (typed)
          rect[i] = g_value_get_int(value);
      }
      if (typed && rect[2] > 0 && rect[3] > 0)
        published.source_rect = rect;
    }
    published.roi = roi || geometry.roi_list || published.source_rect.has_value();
  }
  if (options.complete_geometry) {
    // PreprocessRuntimeMeta::resized_* is the size before padding (Core's own projection writes
    // the canvas there and the placed image in scaled_*). The model canvas is the placed image
    // plus its pads, as compile_boxdecode_kernel() computes it; a crop publishes its canvas.
    const bool crop = crop_frame(geometry, options);
    geometry.model_width = crop ? resized_width : static_cast<int>(geometry.canvas_width);
    geometry.model_height = crop ? resized_height : static_cast<int>(geometry.canvas_height);
  }
  if (auto failure = interpret(published, geometry, options))
    return *failure;
  return geometry;
}
struct Cache {
  struct Entry {
    int width = 0, height = 0;
    std::optional<Transform> transform;
    rt::PreparedSelection operation;
  };
  // Per-admission bounded cache. Entries retain values, never metadata views.
  std::mutex mutex;
  rt::PreparedSelection base;
  std::array<Entry, 4> variants;
  std::size_t next = 0;
};
} // namespace
void attach_boxdecode_geometry_resolver(KernelStageRecipe& recipe, std::size_t member_index,
                                        BoxDecodeGeometryOptions options,
                                        bool original_size_from_metadata,
                                        bool require_resize_metadata) {
  if (!original_size_from_metadata && !require_resize_metadata && !options.complete_geometry &&
      !options.full_frame_only)
    return;
  const auto& member = recipe.members.at(member_index);
  std::optional<rt::KernelVariant> variant;
  if (original_size_from_metadata || options.complete_geometry) {
    auto bound = scheduler::bind_kernel_variant(
        member.executable, options.complete_geometry ? "image_geometry" : "image_size");
    if (const auto* error = std::get_if<rt::Error>(&bound))
      throw std::invalid_argument("BoxDecode geometry: " + error->message);
    variant = std::get<rt::KernelVariant>(std::move(bound));
    const auto fields = variant->fields();
    if (variant->contract_policy() != rt::KernelVariantPolicy::PreserveContract ||
        fields.size() != (options.complete_geometry ? 2U : 1U) || fields.front() != "image_size" ||
        (options.complete_geometry && fields[1] != "model_to_original"))
      throw std::invalid_argument("BoxDecode geometry: incompatible image geometry capability");
  }
  recipe.resolver_factories.push_back(
      {member_index,
       [variant = std::move(variant), options, original_size_from_metadata,
        require_resize_metadata]() -> KernelStageRecipe::Resolver {
         return [cache = std::make_shared<Cache>(), variant, options, original_size_from_metadata,
                 require_resize_metadata](
                    const rt::VariantPreparer& preparer,
                    std::span<GstBuffer* const> buffers) -> rt::Result<rt::PreparedSelection> {
           const auto& base = preparer.base();
           if (!base || buffers.empty())
             return invalid("prepared operation and input buffers are required");
           Geometry selected, described;
           bool found = false, found_transform_authority = false, partial = false,
                override_conflict = false, affine_missing = false, heads_agree = true;
           for (auto* buffer : buffers) {
             auto parsed = read_geometry(buffer, options);
             if (const auto* error = std::get_if<rt::Error>(&parsed))
               return *error;
             const auto geometry = std::get<Geometry>(parsed);
             partial |= geometry.partial;
             if (!geometry.resize.empty()) {
               if (!selected.resize.empty() && selected.resize != geometry.resize)
                 return invalid("input head carriers disagree on resize mode");
               selected.resize = geometry.resize;
             }
             if (options.complete_geometry) {
               if ((!options.frame_affine_optional || geometry.transform) &&
                   (geometry.model_width || geometry.model_height) &&
                   (geometry.model_width != options.model_width ||
                    geometry.model_height != options.model_height))
                 return invalid("preprocess destination dimensions differ from the checked model");
               if (geometry.transform || geometry.width || geometry.height) {
                 if (found_transform_authority && selected.transform != geometry.transform) {
                   if (!options.strict_identity || (selected.transform && geometry.transform))
                     return invalid("input head carriers disagree on preprocessing transform");
                   affine_missing = true;
                 }
                 // `described` keeps the first size, placement and affine that the heads publish.
                 if (!found_transform_authority)
                   described = geometry;
                 heads_agree &=
                     described.width == geometry.width && described.height == geometry.height;
                 if (geometry.placed[2] > 0 && geometry.placed[3] > 0) {
                   if (described.placed[2] <= 0 || described.placed[3] <= 0)
                     described.placed = geometry.placed;
                   heads_agree &= described.placed == geometry.placed;
                 }
                 if (!selected.transform && geometry.transform) {
                   selected.transform = geometry.transform;
                   described.affine = geometry.affine;
                 }
                 found_transform_authority = true;
               }
               if (geometry.transform && !original_size_from_metadata &&
                   (geometry.width != options.original_width ||
                    geometry.height != options.original_height)) {
                 // An explicit original size names another coordinate space than the
                 // frame's source: it keeps its established precedence over the affine.
                 if (!options.frame_affine_optional)
                   return invalid(
                       "preprocess affine source dimensions conflict with explicit image size");
                 override_conflict = true;
               }
             }
             // Explicit image dimensions retain their established precedence.
             if (!original_size_from_metadata || (geometry.width == 0 && geometry.height == 0))
               continue;
             if (geometry.width < 1 || geometry.width > 1048576 || geometry.height < 1 ||
                 geometry.height > 1048576)
               return invalid("original image dimensions are missing or invalid");
             if (found && (selected.width != geometry.width || selected.height != geometry.height))
               return invalid("input head carriers disagree on image geometry");
             selected.width = geometry.width;
             selected.height = geometry.height;
             found = true;
           }
           // Strict: heads may omit the affine of one whole frame whose other facts agree.
           if (affine_missing && (partial || !heads_agree ||
                                  (described.placed[2] > 0 && described.placed[3] > 0 &&
                                   !boxdecode_affine_covers_image(
                                       *described.affine, described.width, described.height,
                                       described.placed, kFullFrameTolerance))))
             return invalid("input head carriers disagree on preprocessing transform");
           // A strict profile decodes in an explicit coordinate space through the same guard.
           if ((options.full_frame_only || (options.strict_identity && override_conflict)) &&
               partial)
             return invalid(
                 ("SimaBoxDecode: " + options.profile +
                  " maps boxes over the whole frame, but this frame was preprocessed from an ROI, "
                  "a crop or a window of the source, or is an off-center letterbox; without a "
                  "model-to-original transform, preprocess the whole frame with centered "
                  "placement")
                     .c_str());
           const std::string_view expected_resize =
               options.resize == ResizeMode::Stretch ? "stretch"
               : options.resize == ResizeMode::Crop  ? "crop"
                                                     : "letterbox";
           if (require_resize_metadata && selected.resize.empty())
             return invalid("required resize-mode metadata is missing");
           if (!selected.resize.empty() && selected.resize != expected_resize)
             return invalid("preprocess resize mode differs from the checked decode geometry");
           if (!original_size_from_metadata) {
             selected.width = options.original_width;
             selected.height = options.original_height;
           } else if (!found) {
             return invalid("original image dimensions require preprocess metadata");
           }
           if (!options.complete_geometry && !original_size_from_metadata)
             return base;
           if (options.complete_geometry) {
             if (options.require_frame_transform &&
                 (!found_transform_authority || !selected.transform))
               return invalid(
                   "source-driven complete geometry requires per-frame preprocess affine");
             // The cold seed only prepared the kernel: a frame without geometry of its own takes
             // the whole-frame mapping (or is refused below), never the seed's affine.
             if (override_conflict)
               selected.transform = std::nullopt;
             if (options.uniform_transform_required &&
                 (!selected.transform || (*selected.transform)[0] <= 0 ||
                  (*selected.transform)[0] != (*selected.transform)[1] ||
                  !std::all_of(selected.transform->begin(), selected.transform->end(),
                               [](float value) { return std::isfinite(value); })))
               return invalid("oriented boxes require a positive uniform explicit transform");
             if (options.resize == ResizeMode::Crop && !selected.transform)
               return invalid("crop decoding requires the actual model-to-original affine");
           }
           if (selected.width == options.original_width &&
               selected.height == options.original_height &&
               selected.transform == options.model_to_original)
             return base;
           std::lock_guard lock(cache->mutex);
           if (cache->base != base) {
             cache->base = base;
             cache->variants = {};
             cache->next = 0;
           }
           for (const auto& entry : cache->variants)
             if (entry.operation && entry.width == selected.width &&
                 entry.height == selected.height && entry.transform == selected.transform)
               return entry.operation;
           std::array<std::optional<::simaai::scheduler::client::ParameterValue>, 2> values{
               ::simaai::scheduler::client::ParameterValue{
                   ::simaai::scheduler::client::ParameterArray{selected.width, selected.height}},
               {}};
           if (selected.transform) {
             const auto& t = *selected.transform;
             values[1] = ::simaai::scheduler::client::ParameterArray{t[0], t[1], t[2], t[3]};
           }
           auto prepared = preparer.prepare(
               *variant, {{}, {}, {values.data(), options.complete_geometry ? 2U : 1U}});
           if (const auto* error = std::get_if<rt::Error>(&prepared))
             return *error;
           auto operation = std::get<rt::PreparedSelection>(std::move(prepared));
           cache->variants[cache->next] = {selected.width, selected.height, selected.transform,
                                           operation};
           cache->next = (cache->next + 1) % cache->variants.size();
           return operation;
         };
       }});
}
bool boxdecode_affine_covers_image(const std::array<double, 6>& a, int original_width,
                                   int original_height, const std::array<std::int64_t, 4>& placed,
                                   double tolerance) {
  if (!std::all_of(a.begin(), a.end(), [](double value) { return std::isfinite(value); }) ||
      a[1] != 0. || a[3] != 0. || a[0] <= 0. || a[4] <= 0. || placed[2] < 1 || placed[3] < 1)
    return false;
  // Where an original image edge lands on the canvas, against the placed rectangle's edge.
  const auto lands = [tolerance](double scale, double offset, double edge, std::int64_t expected) {
    return std::abs((edge - offset) / scale - double(expected)) <= tolerance + 1e-6;
  };
  return lands(a[0], a[2], 0., placed[0]) &&
         lands(a[0], a[2], original_width, placed[0] + placed[2]) &&
         lands(a[4], a[5], 0., placed[1]) &&
         lands(a[4], a[5], original_height, placed[1] + placed[3]);
}
std::optional<std::array<double, 6>>
boxdecode_uniform_affine(const std::array<double, 6>& a, int original_width, int original_height,
                         const std::array<std::int64_t, 4>& placed) {
  if (a[0] == a[4])
    return a;
  // A later image stage publishes the whole canvas as `placed`; only the image's part counts.
  const double left = std::max(double(placed[0]), -a[2] / a[0]);
  const double top = std::max(double(placed[1]), -a[5] / a[4]);
  const double width =
      std::min(double(placed[0] + placed[2]), (original_width - a[2]) / a[0]) - left;
  const double height =
      std::min(double(placed[1] + placed[3]), (original_height - a[5]) / a[4]) - top;
  if (!(width > 0.) || !(height > 0.))
    return std::nullopt;
  // An isotropic resize by one axis's scale would give the other side a fractional extent;
  // rounding to whole pixels moves that extent by less than one.
  const double difference = std::abs(a[0] - a[4]);
  const bool x_limits = height * difference < a[0];
  const bool y_limits = width * difference < a[4];
  if (!x_limits && !y_limits)
    return std::nullopt;
  // When either scale fits, the longer side's moves the image less.
  const double scale = x_limits && (!y_limits || width >= height) ? a[0] : a[4];
  auto uniform = a;
  uniform[2] += (left + width / 2) * (a[0] - scale);
  uniform[5] += (top + height / 2) * (a[4] - scale);
  uniform[0] = uniform[4] = scale;
  return uniform;
}
void attach_boxdecode_fixed_image_guard(KernelStageRecipe& recipe, std::size_t member_index,
                                        BoxDecodeFixedImage image) {
  if (member_index >= recipe.members.size() || image.original_width < 1 ||
      image.original_height < 1 || image.canvas_width < 1 || image.canvas_height < 1 ||
      image.resize_mode.empty())
    throw std::invalid_argument(
        "BoxDecode fixed image guard requires a member, the image size and its preprocessing");
  recipe.resolver_factories.push_back(
      {member_index, [image = std::move(image)]() -> KernelStageRecipe::Resolver {
         return [image](const rt::VariantPreparer& preparer,
                        std::span<GstBuffer* const> buffers) -> rt::Result<rt::PreparedSelection> {
           const auto& base = preparer.base();
           if (!base || buffers.empty())
             return invalid("prepared operation and input buffers are required");
           bool described = false;
           for (auto* buffer : buffers) {
             auto parsed = read_geometry(buffer, {});
             if (const auto* error = std::get_if<rt::Error>(&parsed))
               return *error;
             const auto& geometry = std::get<Geometry>(parsed);
             // An input without preprocess facts (a prompt) describes no image.
             if (!geometry.width && !geometry.height)
               continue;
             described = true;
             // As cold admission requires: one image, not an ROI list.
             if (geometry.roi_list)
               return invalid("Segment Anything decodes one image; ROI-list preprocessing is not "
                              "admitted");
             if (geometry.width != image.original_width || geometry.height != image.original_height)
               return invalid("the prepared output is sized for another original image; a new "
                              "frame size requires a new runner");
             // The kernel maps masks back with the admitted resize, canvas and placement.
             if (geometry.resize != image.resize_mode ||
                 geometry.canvas_width != image.canvas_width ||
                 geometry.canvas_height != image.canvas_height ||
                 !std::equal(image.placed.begin(), image.placed.end(), geometry.placed.begin()))
               return invalid("the frame was preprocessed with another resize mode, canvas or "
                              "placement than the prepared plan; other preprocessing requires a "
                              "new runner");
             // The kernel ignores the affine, so a crop composed before the resize would
             // place the masks over the whole image.
             if (geometry.affine &&
                 !boxdecode_affine_covers_image(*geometry.affine, image.original_width,
                                                image.original_height, geometry.placed))
               return invalid("the frame's preprocess affine does not map the scaled image onto "
                              "the whole image (a crop or ROI before the resize, or facts without "
                              "that affine); Segment Anything masks cover the whole image resized "
                              "once");
           }
           // Every run decodes for an image: without its facts the masks would silently use the
           // previous image's geometry.
           if (!described)
             return invalid("Segment Anything decoding needs the image's semantic.preprocess facts "
                            "on its inputs on every run; pass the encoder outputs, for example "
                            "through .dsp()");
           return base;
         };
       }});
}
} // namespace simaai::neat::pipeline_internal::sima
