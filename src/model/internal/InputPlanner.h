#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "model/Model.h"
#include "model/internal/ModelPack.h"
#include "model/internal/RoutePlanner.h"

#include <string>
#include <string_view>
#include <vector>

namespace simaai::neat::internal {

// Resolve the typed sampler and legacy compatibility string at the cold boundary.
std::string resolve_resize_scaling_type(const ResizeSpec&);

bool fixed_preprocess_arithmetic_requested(const PreprocessOptions&);
bool antialiased_preprocess_resize_requested(const PreprocessOptions&);

enum class RequiredPreprocessOp {
  Resize = 0,
  ColorConvert = 1,
  LayoutConvert = 2,
  Normalize = 3,
  Quantize = 4,
  Tessellate = 5,
};

enum class RequirementSeverity {
  HardError = 0,
  Warning = 1,
};

enum class RequirementSource {
  MlaContract = 0,
  GraphFamilyCapability = 1,
  GraphDefault = 2,
  Preset = 3,
  UserOverride = 4,
  RuntimeObserved = 5,
};

struct RequirementIssue {
  RequiredPreprocessOp op = RequiredPreprocessOp::Resize;
  RequirementSeverity severity = RequirementSeverity::Warning;
  RequirementSource source = RequirementSource::GraphDefault;
  std::string code;
  std::string reason;
  std::string fix_hint;
};

std::string requirement_issue_message(const RequirementIssue& issue);
std::string required_preprocess_op_name(RequiredPreprocessOp op);
std::string requirement_severity_name(RequirementSeverity severity);
std::string requirement_source_name(RequirementSource source);

struct GraphFamilyCapabilities {
  bool available = false;
  bool supports_resize = false;
  bool supports_color_convert = false;
  bool supports_layout_convert = false;
  bool supports_normalize = false;
  bool supports_quantize = false;
  bool supports_tessellate = false;
};

struct PreprocessCapabilities {
  GraphFamilyCapabilities preproc;
  GraphFamilyCapabilities quant;
  GraphFamilyCapabilities tess;
  GraphFamilyCapabilities quanttess;
  PreprocessGraphFamily tensor_auto_family = PreprocessGraphFamily::Disabled;
};

struct PreprocessPlannerResult {
  ResolvedPreprocessPlan resolved_plan;
  std::vector<RequirementIssue> requirement_issues;
  PipelineType pipeline_type = PipelineType::Preproc;
  bool include_preprocess_stage = true;
  bool include_postprocess_stage = true;
  bool infer_only_route = false;
  bool mla_tessellation = false;
  std::string route_selected_post_kind = "none";
  bool route_cast_symmetry_ok = true;
  std::vector<std::string> route_diagnostics;
  SessionRoutePlan session_route_plan;
  bool image_preprocess_requested = false;
  bool ignored_tensor_resize = false;
  // Resize resolved On only because the route's image Preproc fits every frame.
  bool resize_fit_inferred = false;
  // Resize was explicitly switched off on an image route: frames must match the model input size.
  bool requires_model_sized_frames = false;

  std::string modelpack_media_type;
  std::string modelpack_format;
  int modelpack_input_depth = 0;
  int modelpack_max_width = 0;
  int modelpack_max_height = 0;
  int modelpack_max_depth = 0;
  // Unconfigured normalize Auto resolved On for image ingress; reported by planner diagnostics.
  bool normalize_auto_without_config = false;
  bool normalize = false;
  std::vector<float> mean;
  std::vector<float> stddev;
};

PreprocessCapabilities inspect_preprocess_capabilities(const ModelPack& pack);
// Resolve authored operations before the route determines image normalization and fusion.
PreprocessPlannerResult prepare_preprocess(const Model::Options& options);
PreprocessPlannerResult finalize_preprocess(PreprocessPlannerResult plan,
                                            const PreprocessCapabilities& capabilities,
                                            bool image_ingress);
// image_ingress: the selected route starts with Preproc, where normalize Auto resolves On;
// capabilities.preproc then lists the quantize/tessellate that route fuses.
PreprocessPlannerResult plan_preprocess(const Model::Options& options,
                                        const PreprocessCapabilities& capabilities,
                                        bool image_ingress);

} // namespace simaai::neat::internal
