/**
 * @file
 * @ingroup model
 * @brief Preprocess intent (what the user asked for) plus the resolved plan (what runs).
 *
 * `PreprocessOptions` is the **intent layer** — what the application says it wants
 * (resize to 640×640, normalize ImageNet-style, etc.). `ResolvedPreprocessPlan` is the
 * **plan layer** — what the framework actually compiled, including which preprocess
 * graph family was chosen (`Preproc` / `Quant` / `Tess` / `QuantTess`) and the
 * negotiated MLA-side contract. The route planner produces the latter from the former
 * plus the model's MPK contract.
 *
 * @see Model — the type that produces these
 */
#pragma once

#include "nodes/sima/PreprocMath.h"

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {

/**
 * @brief Tri-state knob: let the planner decide, force on, or force off.
 *
 * Used pervasively across `PreprocessOptions` so the application can express "I don't
 * care, do the right thing" (`Auto`) without losing the ability to override.
 * @ingroup model
 */
enum class AutoFlag {
  Auto = 0, ///< Planner decides based on model contract and inputs.
  On = 1,   ///< Force this stage on.
  Off = 2,  ///< Force this stage off.
};

/// What kind of input the user is feeding the preprocess pipeline.
/// @ingroup model
enum class InputKind {
  Auto = 0,   ///< Planner infers from caps / sample type.
  Image = 1,  ///< Decoded image (planar/packed pixels).
  Tensor = 2, ///< Already-shaped tensor with any adapters required by the MPK.
};

/// Color format hint for the color-convert stage.
/// @ingroup model
enum class PreprocessColorFormat {
  Auto = 0,  ///< Planner picks based on caps/contract.
  RGB = 1,   ///< Packed 8-bit RGB.
  BGR = 2,   ///< Packed 8-bit BGR.
  GRAY8 = 3, ///< 8-bit single-channel grayscale.
  NV12 = 4,  ///< Y plane + interleaved UV plane (semi-planar 4:2:0).
  I420 = 5,  ///< Y, U, V planes (planar 4:2:0).
  NV16 = 6,  ///< Y plane + interleaved UV plane (semi-planar 4:2:2).
  YUYV = 7,  ///< Packed Y0 U Y1 V, input only.
};

/// Common normalize presets — convenient shorthand for famous mean/stddev pairs.
/// @ingroup model
enum class NormalizePreset {
  None = 0,      ///< Use the explicit `mean`/`stddev` fields.
  ImageNet = 1,  ///< Standard ImageNet stats.
  COCO_YOLO = 2, ///< Stats commonly used by YOLO-family detectors trained on COCO.
};

/// Which preprocess graph family the planner selected. The four variants correspond to
/// the four corners of the dtype-contract decision tree (BF16/INT8 × inside/outside MLA tess).
/// @ingroup model
enum class PreprocessGraphFamily {
  Disabled = 0,  ///< No preprocess graph (model accepts raw tensors).
  Preproc = 1,   ///< Preprocess only; quant/tess happen inside the MLA.
  Quant = 2,     ///< Preprocess + quant; tess happens inside the MLA.
  Tess = 3,      ///< Preprocess + tess; quant happens inside the MLA.
  QuantTess = 4, ///< Preprocess + quant + tess; nothing happens inside the MLA.
};

/// Which option a legacy `Transform` entry configures.
/// @ingroup model
enum class TransformType {
  Resize = 0,        ///< Resize / letterbox / crop.
  ColorConvert = 1,  ///< Color-format conversion.
  LayoutConvert = 2, ///< Axis permutation metadata.
  Normalize = 3,     ///< Mean/stddev normalization.
  Quantize = 4,      ///< INT8 quantization.
  Tessellate = 5,    ///< MLA-tile reshuffle.
};

/// Where a letterbox places the resized image on the model canvas.
/// @ingroup model
enum class LetterboxPlacement {
  Center = 0, ///< Split the padding evenly between both sides of each axis (YOLO convention).
  /// Image at the canvas origin; all padding on the right and bottom. The shorter side rounds to
  /// the nearest pixel, as Segment Anything resizes (a centered letterbox rounds it up).
  TopLeft = 1,
};

/// Resize / letterbox / crop parameters.
/// @ingroup model
struct ResizeSpec {
  /// Auto resizes when a resize field or the COCO_YOLO preset asks for it; on an image route
  /// without either it reports the fit the Model applies anyway, a centered letterbox into the
  /// model input padded with 0. On resizes to the model input with these settings. Off accepts
  /// only model-sized frames, whichever node or source feeds the Model.
  AutoFlag enable = AutoFlag::Auto;
  /// @deprecated Since 0.7. Leave at zero to use the compiled model's input width.
  int width = 0;
  /// @deprecated Since 0.7. Leave at zero to use the compiled model's input height.
  int height = 0;
  ResizeMode mode = ResizeMode::Letterbox; ///< How to handle aspect-ratio mismatch.
  /// Letterbox fill value (default 114, YOLO convention). A letterbox inferred by Auto pads with 0;
  /// an explicit 114 cannot be told apart from this default, so set enable = On to pad with 114.
  int pad_value = 114;
  /// @deprecated Since 0.7. Use interpolation. Removal is planned for 1.0.
  std::string scaling_type = "BILINEAR";
  /// Typed sampler; omitted retains scaling_type and its legacy Bilinear default.
  /// When set, the legacy default is ignored; a conflicting nondefault string is rejected.
  std::optional<ResizeInterpolation> interpolation;
  /// Resize the shorter source axis before center cropping. Crop only; absent means cover.
  std::optional<int> shorter_side;
  /// Image placement on the canvas. Valid only with `mode == Letterbox`. Last, so existing
  /// positional initializers keep their meaning.
  LetterboxPlacement placement = LetterboxPlacement::Center;
};

/// Color-format conversion parameters.
/// @ingroup model
struct ColorConvertSpec {
  /// @deprecated Since 0.7. Set the input and output formats directly. Removal is planned for 1.0.
  AutoFlag enable = AutoFlag::Auto;
  PreprocessColorFormat input_format =
      PreprocessColorFormat::Auto; ///< Source color format (or `Auto` to infer from caps).
  PreprocessColorFormat output_format =
      PreprocessColorFormat::Auto; ///< Target color format (or `Auto` to use the contract).
};

/// Legacy axis-permutation metadata parameters.
/// @ingroup model
struct LayoutConvertSpec {
  AutoFlag enable = AutoFlag::Auto; ///< On/off/auto.
  std::vector<int> perm;            ///< Axis permutation recorded in the output metadata.

  /// True iff `perm` was explicitly set.
  bool has_perm() const {
    return !perm.empty();
  }
};

/// Mean/stddev normalization parameters.
///
/// On Model image input, `Auto` resolves On: pixels are divided by 255, then `mean`/`stddev`
/// apply (0 and 1 unless set; a preset replaces them unless `has_explicit_stats`). Fixed
/// source arithmetic uses `rescale_factor` instead of /255. Tensor input stays unnormalized.
/// Set `Off` for models trained on raw `[0, 255]` pixels (on the `Normalize` transform when
/// `transforms` are set).
/// @ingroup model
struct NormalizeSpec {
  AutoFlag enable = AutoFlag::Auto;
  std::array<float, 3> mean = {0.0f, 0.0f, 0.0f};   ///< Per-channel mean to subtract.
  std::array<float, 3> stddev = {1.0f, 1.0f, 1.0f}; ///< Per-channel stddev to divide by.
  bool has_explicit_stats =
      false; ///< True iff the application set these explicitly (vs. preset/default).
};

/// INT8 (or other low-precision) quantization parameters.
/// @ingroup model
struct QuantizeSpec {
  AutoFlag enable = AutoFlag::Auto; ///< On/off/auto.
  int zero_point = 0;               ///< Zero-point offset (`q = round(x/scale) + zero_point`).
  double scale = 0.0;               ///< Scale factor; `0` means "use the model's calibration".
  std::string output_dtype;         ///< Target dtype name (e.g., `"int8"`, `"uint8"`).
};

/// MLA tessellation (tile-shuffle) parameters.
/// @ingroup model
struct TessellateSpec {
  AutoFlag enable = AutoFlag::Auto; ///< On/off/auto.
  std::vector<int> slice_shape;     ///< Tile shape (typically `{H, W, C}`); empty means "use the
                                    ///< contract's geometry".

  /// Replace `slice_shape` with the given shape.
  void set_slice_shape(std::vector<int> shape) {
    slice_shape = std::move(shape);
  }

  /// Read element `index` of `shape`, returning `0` if out of bounds.
  static int shape_dim(const std::vector<int>& shape, std::size_t index) {
    return shape.size() > index ? shape[index] : 0;
  }

  /// Slice height (first dim of `slice_shape`), or 0 if not set.
  int slice_height() const {
    return shape_dim(slice_shape, 0);
  }

  /// Slice width (second dim of `slice_shape`), or 0 if not set.
  int slice_width() const {
    return shape_dim(slice_shape, 1);
  }

  /// Slice channel count (last dim, when shape has rank ≥ 3); 0 otherwise.
  int slice_channels() const {
    return slice_shape.size() >= 3 ? slice_shape.back() : 0;
  }

  /// True iff `slice_shape` carries a complete `H × W × C` triple.
  bool has_slice_shape() const {
    return slice_height() > 0 && slice_width() > 0 && slice_channels() > 0;
  }
};

/**
 * @brief Per-stage flags recording which preprocess fields the user set explicitly.
 *
 * The route planner uses this to distinguish "user wants this" from "user left the
 * default", so it can choose a different compiled graph without overwriting an explicit
 * intent.
 * @ingroup model
 */
struct PreprocessExplicitKnobs {
  bool resize = false;              ///< User explicitly configured `ResizeSpec`.
  bool color_convert = false;       ///< User explicitly configured `ColorConvertSpec`.
  bool layout_convert = false;      ///< User explicitly configured `LayoutConvertSpec`.
  bool normalize = false;           ///< User explicitly enabled/disabled normalize.
  bool normalize_stats = false;     ///< User explicitly set `mean`/`stddev`.
  bool quantize_enable = false;     ///< User explicitly enabled/disabled quantize.
  bool quantize_params = false;     ///< User explicitly set `zero_point`/`scale`.
  bool tessellate_enable = false;   ///< User explicitly enabled/disabled tessellate.
  bool tessellate_geometry = false; ///< User explicitly set `slice_shape`.
};

/**
 * @brief Legacy per-stage override for `PreprocessOptions::transforms`.
 * @ingroup model
 */
struct Transform {
  TransformType type = TransformType::Resize; ///< Which spec field is active.
  ResizeSpec resize;                          ///< Active when `type == Resize`.
  ColorConvertSpec color_convert;             ///< Active when `type == ColorConvert`.
  /// @deprecated Since 0.7. Supply inputs in the layout required by the model.
  LayoutConvertSpec layout_convert;
  NormalizeSpec normalize; ///< Active when `type == Normalize`.
  /// @deprecated Since 0.7. Use the model package's quantization. Removal is planned for 1.0.
  QuantizeSpec quantize;
  /// @deprecated Since 0.7. Use the model package's tile geometry. Removal is planned for 1.0.
  TessellateSpec tessellate;
};

/**
 * @brief User-facing preprocess intent — what the application asks for.
 *
 * The planner takes this plus the model's MPK contract and produces a
 * `ResolvedPreprocessPlan`. Most fields default to `Auto`/zero; set only what you need
 * to override.
 * @ingroup model
 */
struct PreprocessOptions {
  InputKind kind = InputKind::Auto; ///< Whether inputs are images or pre-shaped tensors.
  AutoFlag enable = AutoFlag::Auto; ///< Legacy preprocessing control; `Off` retains MPK-required
                                    ///< adapters and does not select MLA-only execution.

  int input_max_width = 0;  ///< Input-width capacity; `0` uses the image default (1920 px).
  int input_max_height = 0; ///< Input-height capacity; `0` uses the image default (1080 px).
  int input_max_depth = 0;  ///< Channel capacity; `0` infers it from the input image format.

  ResizeSpec resize;              ///< Resize / letterbox / crop intent.
  ColorConvertSpec color_convert; ///< Color-format conversion intent.
  /// @deprecated Since 0.7. Supply inputs in the layout required by the model.
  /// Removal is planned for 1.0.
  LayoutConvertSpec layout_convert;
  NormalizeSpec normalize; ///< Normalize intent.
  /// @deprecated Since 0.7. Use the model package's quantization. Removal is planned for 1.0.
  QuantizeSpec quantize;
  /// @deprecated Since 0.7. Use the model package's tile geometry. Removal is planned for 1.0.
  TessellateSpec tessellate;

  /// Non-empty lists override the per-stage specs. The last entry of each type supplies the spec.
  /// @deprecated Since 0.7. Set `resize`, `color_convert`, and `normalize` directly.
  /// Removal is planned for 1.0.
  std::vector<Transform> transforms;
  NormalizePreset preset =
      NormalizePreset::None; ///< If non-`None`, supplies `mean`/`stddev` defaults.

  /// Original FP32 source multiplier (RGB/Gray before resize; YUV after its decode boundary).
  /// Presence selects fixed source arithmetic;
  /// normalize.mean/stddev then mean a post-resize subtraction/division, with no implied /255.
  /// It applies with normalize On or Off. Unset under fixed arithmetic, Model image input with
  /// normalize Auto and no has_explicit_stats or preset (bare mean/stddev too) gets 1/255.
  std::optional<float> rescale_factor;
  /// Original positive FP32 INT8 step, never reconstructed from a reciprocal.
  /// Model routes require agreement with the MPK quantizer; zero point stays model-owned.
  std::optional<float> quantization_step;
  PreprocColorConversionPlacement color_conversion_placement =
      PreprocColorConversionPlacement::AfterResize;
  PreprocFloatingConversion floating_conversion = PreprocFloatingConversion::Legacy;
};

/**
 * @brief Per-input contract describing what the preprocess stage expects to receive.
 *
 * Several of these may exist if the model has multiple inputs. Used by the planner to
 * validate caps and by GStreamer caps negotiation.
 * @ingroup model
 */
struct PreprocessContract {
  std::string media_type; ///< Media type string (e.g., `"video/x-raw"`, `"application/x-tensor"`).
  std::string format;     ///< Format identifier (e.g., `"RGB"`, `"NV12"`).
  int width = 0;          ///< Required width (px), or `0` if unbounded.
  int height = 0;         ///< Required height (px), or `0` if unbounded.
  int depth = 0;          ///< Required channel count, or `0` if unbounded.
  int max_width = 0;      ///< Upper-bound width (px), or `0` if unbounded.
  int max_height = 0;     ///< Upper-bound height (px), or `0` if unbounded.
  int max_depth = 0;      ///< Upper-bound channel count, or `0` if unbounded.
};

/**
 * @brief Metadata-side contract — names and fields the preprocess stage requires.
 *
 * Gates the preprocess Node against missing GstSimaMeta fields at build time.
 * @ingroup model
 */
struct PreprocessMetaContract {
  std::string meta_name = "GstSimaMeta";    ///< Metadata struct name (defaults to GstSimaMeta).
  std::vector<std::string> required_fields; ///< Field names that must be present on every buffer.
};

/**
 * @brief Final resolved plan — what the framework actually compiled and runs.
 *
 * Produced by the route planner from `PreprocessOptions` + MPK contract. Carries the
 * effective options, which graph family was chosen, the path to the compiled graph
 * config, and the negotiated input/MLA contracts.
 *
 * @see PreprocessOptions for the input intent
 * @ingroup model
 */
struct ResolvedPreprocessPlan {
  PreprocessOptions requested; ///< Original options as supplied by the application.
  PreprocessOptions effective; ///< Post-planning options — defaults filled in, conflicts resolved.
  PreprocessExplicitKnobs explicit_knobs; ///< Which fields the application set explicitly.

  InputKind resolved_kind = InputKind::Image; ///< Concrete input kind chosen by the planner.
  bool transforms_override = false; ///< True iff `requested.transforms` was non-empty and used.
  bool enabled = true;              ///< False iff preprocess was disabled entirely.
  PreprocessGraphFamily graph_family =
      PreprocessGraphFamily::Preproc; ///< Which preprocess graph family was selected.
  std::string graph_kernel;           ///< Kernel name backing the graph (CVU/EV74 entry point).
  std::string graph_config_path;      ///< Filesystem path to the compiled graph config (inside the
                                      ///< unpacked model archive).

  std::vector<PreprocessContract>
      ingress_contracts; ///< Per-input ingress contracts (multi-input models have multiple).
  PreprocessContract mla_contract;      ///< Contract describing the tensor handed to the MLA.
  PreprocessMetaContract meta_contract; ///< Required GstSimaMeta fields.

  std::vector<std::string>
      warnings; ///< Non-fatal advisories (e.g., "preset overridden by explicit stats").

  /// Render a multi-line debug summary of the plan — used in `Graph::describe()` and reports.
  /// Render a multi-line debug summary of the plan — used in `Graph::describe()` and reports.
  std::string to_debug_string() const;
};

} // namespace simaai::neat
