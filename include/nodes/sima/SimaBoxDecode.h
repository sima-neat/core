/**
 * @file
 * @ingroup nodes_sima
 * @brief `SimaBoxDecode` Node — postprocess box decode + NMS for object-detection models.
 *
 * Runs through the Neat BoxDecode postprocess backend. Consumes the raw detection-head tensor(s)
 * emitted by the MLA, applies
 * detector-specific box decoding (grid/anchor or raw-distance decode, score activation,
 * thresholding, top-K, and NMS), and returns surviving detections as BoxDecode payloads.
 * Place at the tail of an object-detection pipeline, or use the model-managed Graph route
 * that inserts it from the MPK postprocess contract. The decode family is enumerated in
 * `pipeline/BoxDecodeType.h`; the structured output helpers live in
 * `pipeline/DetectionTypes.h`.
 *
 * @see pipeline/BoxDecodeType.h
 * @see pipeline/DetectionTypes.h
 * @see docs/reference/boxdecode_decode_types.md
 */
#pragma once

#include "builder/PreprocessMetaRequirement.h"
#include "builder/Node.h"
#include "builder/InputContractConfigurable.h"
#include "builder/NodeContractConfigurable.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"
#include "model/PreprocessPlan.h"
#include "pipeline/BoxDecodeType.h"
#include "pipeline/BoxDecodeOptions.h"
#include "pipeline/FeatureTypes.h"
#ifdef SIMA_NEAT_INTERNAL
#include "model/internal/ModelRouteRetarget.h"
#include "pipeline/internal/sima/BoxDecodeStaticContractExtractor.h"
#endif

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace simaai::neat {
class Model;
} // namespace simaai::neat

namespace simaai::neat {

struct BoxDecodeOptionsInternal;

/**
 * @brief Postprocess Node that converts detection-head tensors into task-specific results.
 *
 * `SimaBoxDecode` is the postprocessing node used by object-detection graphs after MLA
 * inference. It reads the model output tensors, decodes them according to the selected
 * `BoxDecodeType`, applies confidence filtering and NMS, and emits a detection tensor. Detection
 * models parse it as boxes; pose and segmentation models can also parse the appended keypoints or
 * masks.
 *
 * @details
 * **When to use it.**
 *
 * - Use the `Model` constructor for normal model-pack and Graph applications. The model
 *   archive supplies the tensor layout, quantization, class count, and resize information
 *   needed by the decoder.
 * - Use the raw-geometry constructor only when you are wiring detection-head tensors
 *   yourself and can provide the original image size, model input size, and decode family.
 *
 * **Inputs.**
 *
 * The node expects the raw detection output tensors produced by the model. For MPK-backed
 * models, Neat reads the packaged contract and preserves the model's tensor order, physical
 * layout, slices, dtype, and score domain automatically. Application code normally only
 * chooses the decode family (`BoxDecodeType`) and filtering thresholds.
 *
 * **Outputs.**
 *
 * Detection-family output starts with a `BBOX` payload. Use `decode_bbox_tensor()`,
 * `decode_bbox()`, or `stages::BoxDecodeResults()` when you only need boxes. For task-specific
 * payloads, use `decode_pose()` to get boxes plus `[N, 17, 3]` keypoints, or
 * `decode_segmentation()` to get boxes plus masks. YOLO uses model-grid `[N, H, W]`
 * soft masks (at the prototype size, such as `[N, 160, 160]` or `[N, 144, 192]`);
 * Segment Anything uses original-size binary masks. See
 * `SegmentationDecodeTensors` for how the masks relate to the box coordinates.
 * `BoxDecodeType::YoloXSegPose` carries masks and keypoints in one payload; consume it with
 * `decode_segmentation_pose()` to get all three tensors at once. `decode_bbox()` still works on
 * it if you only need boxes, since the payload is box-leading.
 * `BoxDecodeType::SuperPoint` instead emits a type-honest `FEATURE_POINTS_V1` payload; consume it
 * with `decode_superpoint()` or `stages::SuperPointResults()`. Use `SimaRender` downstream when
 * you want an annotated video/image stream.
 *
 * **Supported families.**
 *
 * Supported decode families include YOLO, YOLOv5/v7/v8/v9/v10 detection and segmentation
 * variants, YOLOv8 pose, YOLO26 detection/pose/segmentation, YOLOv6, YOLOX, and four prepared SSD
 * profiles (SSD300-v1 softmax @300, SSD-Mobile-300-v1 sigmoid @300, SSD-Mobile-320-v1 sigmoid
 * @320, and SSDlite-Mobile-320-v1 softmax @320, all stretch-resize), plus DETR, EfficientDet,
 * CenterNet, SuperPoint and RCNN stage 1. RCNN uses top_k per area level and emits four
 * count-plus-FP16 proposal groups for stage two, not ordinary BBOX records.
 * `BoxDecodeType::Unspecified` is only a sentinel and fails before runtime. SuperPoint requires an
 * explicit numerical profile unless an authoritative MPK record supplies one; Neat never infers
 * that profile from tensor geometry.
 *
 * **Score and layout notes.**
 *
 * Some models output probabilities; others output logits that must be activated before
 * thresholding. Model packs carry this information when available. If you are manually
 * wiring tensors, choose the decode type and decode option that match your exported head
 * format. Do not infer correctness from tensor rank alone: sliced, padded, packed, and
 * dense outputs can have the same logical shape while requiring different handling. The
 * model-aware path handles these details for supported model packs.
 * `BoxDecodeType::YoloV5` specifically consumes three undecoded packed heads in P3/P4/P5
 * order and uses the standard YOLOv5 anchor table; custom AutoAnchor tables are not supported.
 *
 * @see pipeline/BoxDecodeType.h
 * @see pipeline/DetectionTypes.h
 * @see SimaRender
 *
 * @ingroup nodes_sima
 */
class SimaBoxDecode final : public Node,
                            public InputContractConfigurable,
                            public OutputSpecProvider,
                            public PreprocessMetaRequirementProvider,
                            public NodeContractProvider,
                            public NodeContractConfigurable {
public:
  /// Construct a standalone decoder with named options. Geometry/layout arguments retain the
  /// same meaning as the positional overload below.
  explicit SimaBoxDecode(const BoxDecodeOptions& options, const std::string& element_name = "",
                         int original_width = 0, int original_height = 0, int model_width = 0,
                         int model_height = 0,
                         BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto,
                         std::optional<BoxDecodeSourceStorage> source_storage = std::nullopt,
                         std::optional<bool> detess = std::nullopt,
                         std::optional<bool> dequant = std::nullopt);

  /**
   * @brief Construct from raw geometry — for graphs without a bound `Model`.
   *
   * @param decode_type          Decoder variant (see `BoxDecodeType`).
   * @param detection_threshold  Score threshold; boxes below are dropped. Zero permits zero scores.
   * @param nms_iou_threshold    NMS IoU threshold; zero skips YOLO26 NMS, not other NMS profiles.
   * @param top_k                Positive output cap for bounding-box decoding. Zero is
   *                             unspecified and must be resolved before build; it does not
   *                             request unlimited output. SuperPoint uses its profile default.
   * @param element_name         Optional GStreamer element name.
   * @param original_width       Width of the unscaled source frame (used for box rescaling).
   * @param original_height      Height of the unscaled source frame.
   * @param model_width          Input width the model was trained for.
   * @param model_height         Input height the model was trained for.
   * @param decode_type_option   Decoder sub-variant selector (`Auto` to defer to the model).
   * @param source_storage       Explicit source byte layout of the upstream head tensors. Required
   *                             for hand-built graphs that decode without a model pack (the
   * upstream contract does not carry packing flags, so it cannot be inferred); leave as
   * `std::nullopt` when a model pack supplies it. Contract compilation fails fast if it is neither
   * model-pack-supplied nor set.
   * @param detess               Explicit override: do the upstream heads need detessellation before
   *                             decode? `std::nullopt` keeps the standalone default (no detess) /
   *                             model-pack value. Set for hand-built graphs whose upstream delivers
   *                             tessellated heads.
   * @param dequant              Explicit override: do the upstream heads need dequantization before
   *                             decode? `std::nullopt` keeps the standalone default (derived from
   *                             the input dtype) / model-pack value. When `true`, the upstream must
   *                             carry quant scale/zero-point.
   */
  explicit SimaBoxDecode(BoxDecodeType decode_type, double detection_threshold = 0.0,
                         double nms_iou_threshold = 0.0, int top_k = 0,
                         const std::string& element_name = "", int original_width = 0,
                         int original_height = 0, int model_width = 0, int model_height = 0,
                         BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto,
                         std::optional<BoxDecodeSourceStorage> source_storage = std::nullopt,
                         std::optional<bool> detess = std::nullopt,
                         std::optional<bool> dequant = std::nullopt);
  /**
   * @brief Raw-geometry overload with an explicit external preprocessing resize assertion.
   *
   * SSD accepts only `ResizeMode::Stretch`. Passing `std::nullopt` preserves the metadata-driven
   * behavior of the compatibility overload; no resize mode is silently assumed.
   */
  explicit SimaBoxDecode(BoxDecodeType decode_type, double detection_threshold,
                         double nms_iou_threshold, int top_k, const std::string& element_name,
                         int original_width, int original_height, int model_width, int model_height,
                         BoxDecodeTypeOption decode_type_option,
                         std::optional<BoxDecodeSourceStorage> source_storage,
                         std::optional<bool> detess, std::optional<bool> dequant,
                         std::optional<ResizeMode> resize_mode_override);
  /**
   * @brief Construct from a bound `Model` — pulls geometry and routing flags from the model.
   *
   * @param model                Source model (provides input shape, routing hints, etc.).
   * @param decode_type          Decoder variant (see `BoxDecodeType`).
   * @param detection_threshold  Score threshold (`0.0` = inherit the resolved Model value).
   * @param nms_iou_threshold    NMS IoU threshold (`0.0` = inherit the resolved Model value).
   * @param top_k                Output cap (`0` = inherit the resolved Model value, not unlimited).
   * @param element_name         Optional GStreamer element name.
   * @param route_tess_needed    Override: does the route need a tess stage upstream?
   * @param route_quant_needed   Override: does the route need a quant stage upstream?
   * @param original_width       Width of the unscaled source frame.
   * @param original_height      Height of the unscaled source frame.
   * @param model_width          Optional override: model-input width. `0` = derive from the
   *                             model pack (default). When set, the value flows through to the
   *                             decoder kernel's spatial knobs; the model-managed
   *                             `compiled_contract` still drives quant / decode-family / tensor
   *                             layout, so callers can override geometry without falling off the
   *                             model-managed contract path.
   * @param model_height         Optional override: model-input height. Same semantics as
   *                             `model_width`. Both must be set together (or both zero).
   * @param resize_mode_override Optional override: explicit preprocess resize mode
   *                             (`Stretch`/`Letterbox`/`Crop`). Use when running the model
   *                             without an upstream `Preproc` stage and the per-buffer
   *                             `preproc_resize_mode` meta isn't being written by an
   *                             upstream element. If this route performs preprocessing, the
   *                             override must match its resolved resize mode. When set, the
   *                             contract drops
   *                             `preproc_resize_mode` from the required-meta list so buffers
   *                             flow through cleanly; otherwise the value is sourced from
   *                             per-buffer `GstSimaaiPreprocessMeta` as before.
   * @param decode_type_option   Decoder sub-variant selector.
   */
  explicit SimaBoxDecode(const simaai::neat::Model& model, BoxDecodeType decode_type,
                         double detection_threshold = 0.0, double nms_iou_threshold = 0.0,
                         int top_k = 0, const std::string& element_name = "",
                         std::optional<bool> route_tess_needed = std::nullopt,
                         std::optional<bool> route_quant_needed = std::nullopt,
                         int original_width = 0, int original_height = 0, int model_width = 0,
                         int model_height = 0,
                         std::optional<ResizeMode> resize_mode_override = std::nullopt,
                         BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto);

  /// Model-bound named-options overload. Explicit SuperPoint profile options take precedence over
  /// `Model::Options`, which in turn takes precedence over MPK metadata.
  explicit SimaBoxDecode(const simaai::neat::Model& model, const BoxDecodeOptions& options,
                         const std::string& element_name = "",
                         std::optional<bool> route_tess_needed = std::nullopt,
                         std::optional<bool> route_quant_needed = std::nullopt,
                         int original_width = 0, int original_height = 0, int model_width = 0,
                         int model_height = 0,
                         std::optional<ResizeMode> resize_mode_override = std::nullopt,
                         BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto);
#ifdef SIMA_NEAT_INTERNAL
  /// Internal constructor: takes a pre-extracted static contract (used by the planner).
  explicit SimaBoxDecode(
      const pipeline_internal::sima::BoxDecodeStaticContract& contract, BoxDecodeType decode_type,
      double detection_threshold = 0.0, double nms_iou_threshold = 0.0, int top_k = 0,
      const std::string& element_name = {},
      const std::vector<std::string>& required_preprocess_meta_fields = {},
      std::optional<pipeline_internal::sima::ModelManagedRouteFlags> route_flags = std::nullopt,
      std::optional<pipeline_internal::sima::ModelBoxdecodeSemantics> model_semantics =
          std::nullopt,
      std::optional<bool> expect_resize = std::nullopt,
      std::optional<bool> expect_normalize = std::nullopt,
      std::optional<bool> expect_quantize = std::nullopt,
      std::optional<bool> expect_tessellate = std::nullopt, int original_width = 0,
      int original_height = 0, int model_width = 0, int model_height = 0,
      BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto);
#endif

  /// Type label for this Node kind.
  std::string kind() const override {
    return "SimaBoxDecode";
  }
  /// Whether the Node negotiates static or dynamic caps.
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  /// GStreamer fragment this Node emits.
  std::string backend_fragment(int node_index) const override;
  /// Deterministic element names this Node will create.
  std::vector<std::string> element_names(int node_index) const override;
  /// Negotiated downstream caps produced by this Node.
  OutputSpec output_spec(const OutputSpec& input) const override;
  /// Preprocess metadata fields this Node requires upstream.
  std::optional<PreprocessMetaRequirement> preprocess_meta_requirement() const override;
  /// Structural contract definition for this Node.
  NodeContractDefinition contract_definition() const override;
  /// Compile this Node's contract from the given input.
  bool compile_node_contract(const ContractCompileInput& input, CompiledNodeContract* out,
                             std::string* err) const override;
  /// Apply a compiled contract back into this Node.
  void apply_compiled_contract(const CompiledNodeContract& contract, std::string* err) override;
  /// Apply an input contract from upstream.
  void apply_input_contract(const InputContract& contract, std::string* err) override;

#ifdef SIMA_NEAT_INTERNAL
  const std::string& factory_internal() const;
  BoxDecodeType decode_type_internal() const;
  double detection_threshold_internal() const;
  double nms_iou_threshold_internal() const;
  int top_k_internal() const;
  int original_width_internal() const;
  int original_height_internal() const;
  // Explicit user geometry, before model-derived defaults; retained by retargeting.
  int model_width_internal() const;
  int model_height_internal() const;
  std::optional<ResizeMode> resize_mode_override_internal() const;
  std::shared_ptr<Node> retargeted_for_model_internal(const Model& model) const;
  BoxDecodeTypeOption decode_type_option_internal() const;
  const std::optional<pipeline_internal::sima::ModelBoxdecodeSemantics>&
  model_semantics_internal() const;
  const std::optional<pipeline_internal::sima::ModelManagedRouteFlags>&
  model_route_flags_internal() const;
  const std::optional<pipeline_internal::sima::BoxDecodeStaticContract>&
  model_static_contract_internal() const;
  const std::vector<std::string>& required_preprocess_meta_fields_internal() const;
  const std::shared_ptr<const internal::ModelLineageBinding>&
  model_lineage_binding_internal() const;
  internal::RequestedPostRouteKind requested_post_route_internal() const;
#endif

private:
  std::unique_ptr<BoxDecodeOptionsInternal> opt_;
  std::optional<InputContract> input_contract_;
};

} // namespace simaai::neat

namespace simaai::neat::nodes {
/// Convenience factory for `SimaBoxDecode` from raw geometry — see the class constructor docs.
std::shared_ptr<simaai::neat::Node> SimaBoxDecode(
    BoxDecodeType decode_type, double detection_threshold = 0.0, double nms_iou_threshold = 0.0,
    int top_k = 0, const std::string& element_name = "", int original_width = 0,
    int original_height = 0, int model_width = 0, int model_height = 0,
    BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto,
    std::optional<BoxDecodeSourceStorage> source_storage = std::nullopt,
    std::optional<bool> detess = std::nullopt, std::optional<bool> dequant = std::nullopt);
/// Raw-geometry factory overload with an explicit external preprocessing resize assertion.
std::shared_ptr<simaai::neat::Node>
SimaBoxDecode(BoxDecodeType decode_type, double detection_threshold, double nms_iou_threshold,
              int top_k, const std::string& element_name, int original_width, int original_height,
              int model_width, int model_height, BoxDecodeTypeOption decode_type_option,
              std::optional<BoxDecodeSourceStorage> source_storage, std::optional<bool> detess,
              std::optional<bool> dequant, std::optional<ResizeMode> resize_mode_override);
std::shared_ptr<simaai::neat::Node> SimaBoxDecode(
    const BoxDecodeOptions& options, const std::string& element_name = "", int original_width = 0,
    int original_height = 0, int model_width = 0, int model_height = 0,
    BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto,
    std::optional<BoxDecodeSourceStorage> source_storage = std::nullopt,
    std::optional<bool> detess = std::nullopt, std::optional<bool> dequant = std::nullopt);
/// Convenience factory for `SimaBoxDecode` from a bound `Model` — see the class constructor docs.
std::shared_ptr<simaai::neat::Node>
SimaBoxDecode(const simaai::neat::Model& model, BoxDecodeType decode_type,
              double detection_threshold = 0.0, double nms_iou_threshold = 0.0, int top_k = 0,
              const std::string& element_name = "",
              std::optional<bool> route_tess_needed = std::nullopt,
              std::optional<bool> route_quant_needed = std::nullopt, int original_width = 0,
              int original_height = 0, int model_width = 0, int model_height = 0,
              std::optional<ResizeMode> resize_mode_override = std::nullopt,
              BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto);
std::shared_ptr<simaai::neat::Node>
SimaBoxDecode(const simaai::neat::Model& model, const BoxDecodeOptions& options,
              const std::string& element_name = "",
              std::optional<bool> route_tess_needed = std::nullopt,
              std::optional<bool> route_quant_needed = std::nullopt, int original_width = 0,
              int original_height = 0, int model_width = 0, int model_height = 0,
              std::optional<ResizeMode> resize_mode_override = std::nullopt,
              BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto);
#ifdef SIMA_NEAT_INTERNAL
/// Internal-only factory used by the route planner with a pre-extracted static contract.
std::shared_ptr<simaai::neat::Node> SimaBoxDecode(
    const pipeline_internal::sima::BoxDecodeStaticContract& contract, BoxDecodeType decode_type,
    double detection_threshold = 0.0, double nms_iou_threshold = 0.0, int top_k = 0,
    const std::string& element_name = {},
    const std::vector<std::string>& required_preprocess_meta_fields = {},
    std::optional<pipeline_internal::sima::ModelManagedRouteFlags> route_flags = std::nullopt,
    std::optional<pipeline_internal::sima::ModelBoxdecodeSemantics> model_semantics = std::nullopt,
    std::optional<bool> expect_resize = std::nullopt,
    std::optional<bool> expect_normalize = std::nullopt,
    std::optional<bool> expect_quantize = std::nullopt,
    std::optional<bool> expect_tessellate = std::nullopt, int original_width = 0,
    int original_height = 0, int model_width = 0, int model_height = 0,
    BoxDecodeTypeOption decode_type_option = BoxDecodeTypeOption::Auto);
#endif
} // namespace simaai::neat::nodes
