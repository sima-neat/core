#include "model/Model.h"
#include "model/internal/InputPlanner.h"
#include "pipeline/ErrorCodes.h"
#include "test_main.h"
#include "test_utils.h"

#include <array>
#include <functional>
#include <limits>
#include <utility>
#include <string>
#include <vector>

namespace {

using simaai::neat::AutoFlag;
using simaai::neat::InputKind;
using simaai::neat::LetterboxPlacement;
using simaai::neat::Model;
using simaai::neat::NormalizePreset;
using simaai::neat::PreprocessGraphFamily;
using simaai::neat::ResizeInterpolation;
using simaai::neat::ResizeMode;
using simaai::neat::Transform;
using simaai::neat::TransformType;
using simaai::neat::internal::GraphFamilyCapabilities;
using simaai::neat::internal::plan_preprocess;
using simaai::neat::internal::PreprocessCapabilities;
using simaai::neat::internal::PreprocessPlannerResult;

GraphFamilyCapabilities all_ops_family(bool available) {
  GraphFamilyCapabilities fam;
  fam.available = available;
  fam.supports_resize = true;
  fam.supports_color_convert = true;
  fam.supports_layout_convert = true;
  fam.supports_normalize = true;
  fam.supports_quantize = true;
  fam.supports_tessellate = true;
  return fam;
}

PreprocessCapabilities all_caps() {
  PreprocessCapabilities caps;
  caps.preproc = all_ops_family(true);
  caps.quant = all_ops_family(true);
  caps.tess = all_ops_family(true);
  caps.quanttess = all_ops_family(true);
  return caps;
}

bool has_warning(const PreprocessPlannerResult& out, const std::string& needle) {
  for (const auto& warn : out.resolved_plan.warnings) {
    if (warn.find(needle) != std::string::npos)
      return true;
  }
  return false;
}

void require_throws_contains(const std::function<void()>& fn, const std::string& needle,
                             const std::string& msg) {
  try {
    fn();
  } catch (const std::exception& e) {
    require_contains(e.what(), needle, msg);
    return;
  }
  throw std::runtime_error(msg + " (no exception)");
}

void invalid_preprocess_options(const PreprocessCapabilities& caps) {
  using namespace simaai::neat;
  const auto check = [&](const char* code, const char* reason, auto change) {
    Model::Options opt;
    change(opt.preprocess);
    require_neat_error([&] { (void)plan_preprocess(opt, caps); }, code, reason, reason);
  };
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  check(error_codes::kOptionOutOfRange, "preprocess.rescale_factor must be finite",
        [=](auto& p) { p.rescale_factor = nan; });
  for (float step : {nan, 0.f, -1.f}) {
    check(error_codes::kOptionOutOfRange,
          "preprocess.quantization_step must be finite and positive",
          [=](auto& p) { p.quantization_step = step; });
  }
  check(error_codes::kPipelineShape, "preprocess.layout_convert.enable=On requires a non-empty",
        [](auto& p) { p.layout_convert.enable = AutoFlag::On; });
  check(error_codes::kOptionOutOfRange, "perm must contain only non-negative axis indices",
        [](auto& p) { p.layout_convert.perm = {0, -1, 2}; });
  check(error_codes::kOptionOutOfRange, "perm must not contain duplicate axis indices",
        [](auto& p) { p.layout_convert.perm = {0, 1, 1}; });
  check(error_codes::kOptionOutOfRange, "preprocess.normalize.stddev values must be > 0",
        [](auto& p) {
          p.normalize.enable = AutoFlag::On;
          p.normalize.stddev = {1.f, 0.f, 1.f};
        });
  check(error_codes::kOptionOutOfRange, "requires finite means and nonzero finite divisors",
        [](auto& p) {
          p.rescale_factor = 1.f;
          p.normalize.enable = AutoFlag::On;
          p.normalize.stddev = {1.f, 0.f, 1.f};
        });
  check(error_codes::kOptionOutOfRange, "preprocess.resize.mode is invalid",
        [](auto& p) { p.resize.mode = static_cast<ResizeMode>(999); });
  check(error_codes::kOptionOutOfRange, "preprocess.color_conversion_placement is invalid",
        [](auto& p) {
          p.color_conversion_placement = static_cast<PreprocColorConversionPlacement>(999);
        });
  check(error_codes::kOptionOutOfRange, "preprocess.floating_conversion is invalid",
        [](auto& p) { p.floating_conversion = static_cast<PreprocFloatingConversion>(999); });
}

} // namespace

RUN_TEST(
    "unit_input_planner_semantics_test", ([] {
      PreprocessCapabilities caps = all_caps();
      invalid_preprocess_options(caps);
      using simaai::neat::error_codes::kOptionOutOfRange;
      using simaai::neat::error_codes::kPipelineShape;

      // Model and standalone Resize share the same typed sampler. Resolve it
      // before intent detection, route selection, snapshots and stage projection.
      {
        static_assert(static_cast<int>(ResizeInterpolation::Nearest) == 0);
        static_assert(static_cast<int>(ResizeInterpolation::BilinearAntialiased) == 4);
        const std::pair<ResizeInterpolation, const char*> samplers[] = {
            {ResizeInterpolation::Nearest, "NEAREST"},
            {ResizeInterpolation::Bilinear, "BILINEAR"},
            {ResizeInterpolation::Bicubic, "BICUBIC"},
            {ResizeInterpolation::BoxAverage, "INTERAREA"},
            {ResizeInterpolation::BilinearAntialiased, "BILINEAR_ANTIALIASED"}};
        Model::Options legacy;
        require(!legacy.preprocess.resize.interpolation &&
                    legacy.preprocess.resize.scaling_type == "BILINEAR",
                "legacy resize default changed");
        for (const auto& [sampler, token] : samplers) {
          Model::Options typed;
          typed.preprocess.resize.interpolation = sampler;
          const auto planned = plan_preprocess(typed, caps);
          require(planned.resolved_plan.effective.resize.scaling_type == token &&
                      planned.resolved_plan.effective.resize.enable == AutoFlag::On &&
                      planned.resolved_plan.resolved_kind == InputKind::Image &&
                      planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                  "typed sampler was ignored or lowered differently");
          typed.preprocess.resize.scaling_type = token;
          require(plan_preprocess(typed, caps).resolved_plan.effective.resize.scaling_type == token,
                  "matching legacy/typed samplers conflict");
        }
        legacy.preprocess.resize.scaling_type = "NEAREST_NEIGHBOUR";
        legacy.preprocess.resize.interpolation = ResizeInterpolation::Nearest;
        require(plan_preprocess(legacy, caps).resolved_plan.effective.resize.scaling_type ==
                    "NEAREST",
                "legacy nearest alias did not agree with typed Nearest");
        legacy.preprocess.resize.interpolation.reset();
        legacy.preprocess.resize.enable = AutoFlag::On;
        require(plan_preprocess(legacy, caps).resolved_plan.effective.resize.scaling_type ==
                    "NEAREST_NEIGHBOUR",
                "legacy-only string behavior changed");
        legacy.preprocess.resize.interpolation = ResizeInterpolation::Bicubic;
        require_neat_error([&] { (void)plan_preprocess(legacy, caps); },
                           simaai::neat::error_codes::kPipelineShape,
                           "preprocess.resize.interpolation conflicts with legacy scaling_type");
        legacy.preprocess.resize.interpolation = static_cast<ResizeInterpolation>(999);
        require_neat_error([&] { (void)plan_preprocess(legacy, caps); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "preprocess.resize.interpolation is invalid");
        Model::Options transformed;
        Transform resize_transform;
        resize_transform.type = TransformType::Resize;
        resize_transform.resize.interpolation = ResizeInterpolation::Nearest;
        transformed.preprocess.transforms.push_back(resize_transform);
        const auto transformed_plan = plan_preprocess(transformed, caps);
        require(transformed_plan.resolved_plan.effective.resize.enable == AutoFlag::On &&
                    transformed_plan.resolved_plan.effective.resize.scaling_type == "NEAREST" &&
                    transformed_plan.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                "typed legacy transform must preserve explicit resize intent");
        for (int fault = 0; fault < 4; ++fault) {
          Model::Options typed;
          typed.preprocess.resize.interpolation = ResizeInterpolation::Nearest;
          if (fault == 0)
            typed.preprocess.kind = InputKind::Tensor;
          if (fault == 1)
            typed.preprocess.enable = AutoFlag::Off;
          if (fault == 2)
            typed.preprocess.resize.enable = AutoFlag::Off;
          if (fault == 3)
            typed.preprocess.quantize.enable = AutoFlag::On;
          require_neat_error([&] { (void)plan_preprocess(typed, caps); }, kPipelineShape,
                             fault == 2   ? "resize.enable=Off"
                             : fault == 3 ? "Preproc image route"
                                          : "fixed image preprocessing");
        }
      }

      // Crop alone is explicit image intent; final output remains MPK-owned.
      {
        Model::Options opt;
        require(!opt.preprocess.resize.shorter_side, "legacy default selected a shorter side");
        opt.preprocess.resize.mode = ResizeMode::Crop;
        for (const auto shorter : {std::optional<int>{}, std::optional<int>{256}}) {
          opt.preprocess.resize.shorter_side = shorter;
          const auto planned = plan_preprocess(opt, caps);
          require(planned.resolved_plan.enabled &&
                      planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc &&
                      planned.resolved_plan.resolved_kind == InputKind::Image &&
                      planned.resolved_plan.effective.resize.enable == AutoFlag::On &&
                      planned.resolved_plan.effective.resize.shorter_side == shorter &&
                      planned.resolved_plan.effective.resize.width == 0 &&
                      planned.resolved_plan.effective.resize.height == 0,
                  "Crop was ignored or replaced output contract authority");
        }
        for (int fault = 0; fault < 7; ++fault) {
          auto bad = opt;
          if (fault == 0) {
            bad.preprocess.resize.mode = ResizeMode::Stretch;
            bad.preprocess.resize.shorter_side = 0;
          }
          if (fault == 1)
            bad.preprocess.resize.shorter_side = 0;
          if (fault == 2)
            bad.preprocess.resize.shorter_side = 4097;
          if (fault == 3)
            bad.preprocess.resize.enable = AutoFlag::Off;
          if (fault == 4)
            bad.preprocess.kind = InputKind::Tensor;
          if (fault == 5)
            bad.preprocess.enable = AutoFlag::Off;
          if (fault == 6)
            bad.preprocess.quantize.enable = AutoFlag::On;
          require_neat_error([&] { (void)plan_preprocess(bad, caps); },
                             fault == 1 || fault == 2 ? kOptionOutOfRange : kPipelineShape,
                             fault < 3    ? "shorter_side requires Crop and a size in 1..4096"
                             : fault == 3 ? "resize.enable=Off"
                             : fault == 6 ? "Preproc image route"
                                          : "fixed image preprocessing");
        }
        Model::Options transformed;
        Transform transform;
        transform.type = TransformType::Resize;
        transform.resize.mode = ResizeMode::Crop;
        transformed.preprocess.transforms.push_back(transform);
        require_neat_error([&] { (void)plan_preprocess(transformed, caps); }, kPipelineShape,
                           "configure Crop and antialiased sampling through preprocess.resize");
      }

      // Ordinary fixed options are real image intent, even without an
      // explicit kind/resize/normalize enable flag.
      {
        Model::Options opt;
        opt.preprocess.rescale_factor = 1.f / 255.f;
        opt.preprocess.resize.interpolation = ResizeInterpolation::BilinearAntialiased;
        const auto planned = plan_preprocess(opt, caps);
        require(planned.resolved_plan.enabled &&
                    planned.resolved_plan.resolved_kind == InputKind::Image &&
                    planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc &&
                    planned.resolved_plan.effective.resize.enable == AutoFlag::On &&
                    planned.resolved_plan.effective.rescale_factor == opt.preprocess.rescale_factor,
                "fixed options disappeared during input planning");
        for (int fault = 0; fault < 4; ++fault) {
          auto bad = opt;
          if (fault == 0)
            bad.preprocess.enable = AutoFlag::Off;
          if (fault == 1)
            bad.preprocess.kind = InputKind::Tensor;
          if (fault == 2)
            bad.preprocess.transforms.push_back(Transform{});
          if (fault == 3)
            bad.preprocess.resize.enable = AutoFlag::Off;
          require_neat_error([&] { (void)plan_preprocess(bad, caps); }, kPipelineShape,
                             fault == 3 ? "resize.enable=Off" : "fixed image preprocessing");
        }
        // Quant/Tess families cannot carry source image arithmetic. With
        // resize disabled this used to pass without applying the new factor.
        for (int tensor_route = 0; tensor_route < 3; ++tensor_route) {
          Model::Options bad;
          bad.preprocess.rescale_factor = 1.f;
          bad.preprocess.resize.enable = AutoFlag::Off;
          bad.preprocess.resize.scaling_type = "NO_SCALING";
          if (tensor_route != 1)
            bad.preprocess.quantize.enable = AutoFlag::On;
          if (tensor_route != 0)
            bad.preprocess.tessellate.enable = AutoFlag::On;
          require_neat_error([&] { (void)plan_preprocess(bad, caps); }, kPipelineShape,
                             "Preproc image route");
        }
        opt.preprocess.normalize.enable = AutoFlag::On;
        opt.preprocess.normalize.stddev = {1.f, -0.25f, 0.5f};
        const auto signed_divisor = plan_preprocess(opt, caps);
        require(signed_divisor.resolved_plan.effective.normalize.stddev[1] == -0.25f,
                "source divisor sign was changed");
      }

      // Letterbox placement is resize intent of a letterbox only. Center keeps
      // the established default; TopLeft survives planning and transforms.
      {
        static_assert(static_cast<int>(LetterboxPlacement::Center) == 0);
        static_assert(static_cast<int>(LetterboxPlacement::TopLeft) == 1);
        Model::Options defaults;
        require(defaults.preprocess.resize.placement == LetterboxPlacement::Center,
                "letterbox placement default changed");
        Model::Options top_left;
        top_left.preprocess.kind = InputKind::Image;
        top_left.preprocess.resize.enable = AutoFlag::On;
        top_left.preprocess.resize.mode = ResizeMode::Letterbox;
        top_left.preprocess.resize.pad_value = 116;
        top_left.preprocess.resize.placement = LetterboxPlacement::TopLeft;
        const auto planned = plan_preprocess(top_left, caps);
        require(planned.resolved_plan.effective.resize.placement == LetterboxPlacement::TopLeft &&
                    planned.resolved_plan.effective.resize.mode == ResizeMode::Letterbox &&
                    planned.resolved_plan.effective.resize.pad_value == 116 &&
                    planned.resolved_plan.effective.resize.enable == AutoFlag::On &&
                    planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                "TopLeft letterbox was not retained by planning");
        Model::Options preset = top_left;
        preset.preprocess.resize.mode = ResizeMode::Stretch;
        preset.preprocess.preset = NormalizePreset::COCO_YOLO;
        require(plan_preprocess(preset, caps).resolved_plan.effective.resize.placement ==
                    LetterboxPlacement::TopLeft,
                "the COCO_YOLO letterbox preset must keep an explicit placement");
        Model::Options transformed;
        Transform letterbox;
        letterbox.type = TransformType::Resize;
        letterbox.resize = top_left.preprocess.resize;
        transformed.preprocess.transforms.push_back(letterbox);
        require(plan_preprocess(transformed, caps).resolved_plan.effective.resize.placement ==
                    LetterboxPlacement::TopLeft,
                "a Resize transform must carry its letterbox placement");
        for (int fault = 0; fault < 6; ++fault) {
          auto bad = top_left;
          const char* needle = "requires ResizeMode.Letterbox";
          if (fault == 0) {
            bad.preprocess.resize.mode = ResizeMode::Stretch;
          } else if (fault == 1) {
            bad.preprocess.resize.mode = ResizeMode::Crop;
          } else if (fault == 2) {
            bad.preprocess.resize.placement = static_cast<LetterboxPlacement>(7);
            needle = "placement is invalid";
          } else if (fault == 3) {
            bad.preprocess.resize.enable = AutoFlag::Off;
            needle = "enabled letterbox resize";
          } else if (fault == 4) {
            bad.preprocess.resize.enable = AutoFlag::Auto;
            needle = "enabled letterbox resize";
          } else {
            bad.preprocess.transforms = transformed.preprocess.transforms;
            bad.preprocess.transforms.front().resize.mode = ResizeMode::Stretch;
          }
          require_neat_error([&] { (void)plan_preprocess(bad, caps); },
                             fault == 2 ? kOptionOutOfRange : kPipelineShape, needle);
        }
        auto mixed = transformed;
        mixed.preprocess.resize.placement = LetterboxPlacement::TopLeft;
        mixed.preprocess.transforms.front().resize.placement = LetterboxPlacement::Center;
        const auto mixed_plan = plan_preprocess(mixed, caps);
        require(mixed_plan.resolved_plan.effective.resize.placement == LetterboxPlacement::Center &&
                    has_warning(mixed_plan, "using transforms"),
                "transforms must own placement and warn about the ignored simple field");
      }

      // transforms + simple flags => warn + transforms override.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.resize.enable = AutoFlag::On;

        Transform t;
        t.type = TransformType::Resize;
        t.resize.enable = AutoFlag::On;
        t.resize.width = 320;
        t.resize.height = 320;
        t.resize.mode = ResizeMode::Stretch;
        opt.preprocess.transforms.push_back(t);

        const PreprocessPlannerResult out = plan_preprocess(opt, caps);
        require(out.resolved_plan.transforms_override,
                "planner: transforms override flag should be true");
        require(has_warning(out, "using transforms"),
                "planner: expected transforms precedence warning");
        require(out.resolved_plan.effective.resize.width == 320,
                "planner: transform resize width should override simple flags");
        require(out.resolved_plan.effective.resize.height == 320,
                "planner: transform resize height should override simple flags");
      }

      // preprocess.enable=Off + transforms => warn + apply transforms.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.enable = AutoFlag::Off;

        Transform t;
        t.type = TransformType::Normalize;
        t.normalize.enable = AutoFlag::On;
        t.normalize.has_explicit_stats = true;
        t.normalize.mean = {0.0f, 0.0f, 0.0f};
        t.normalize.stddev = {255.0f, 255.0f, 255.0f};
        opt.preprocess.transforms.push_back(t);

        const PreprocessPlannerResult out = plan_preprocess(opt, caps);
        require(out.resolved_plan.enabled, "planner: transforms should keep preprocess enabled");
        require(has_warning(out, "enable=Off with non-empty transforms"),
                "planner: expected enable-off transform warning");
        require(out.resolved_plan.effective.normalize.enable == AutoFlag::On,
                "planner: normalize should stay enabled from transforms");
      }

      // COCO_YOLO preset expansion defaults.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.preset = NormalizePreset::COCO_YOLO;
        const PreprocessPlannerResult out = plan_preprocess(opt, caps);
        require(out.resolved_plan.effective.resize.enable == AutoFlag::On,
                "planner: COCO_YOLO should enable resize");
        require(out.resolved_plan.effective.resize.mode == ResizeMode::Letterbox,
                "planner: COCO_YOLO should set letterbox");
        require(out.resolved_plan.effective.resize.pad_value == 114,
                "planner: COCO_YOLO pad value must be 114");
        require(out.resolved_plan.effective.normalize.enable == AutoFlag::On,
                "planner: COCO_YOLO should enable normalize");
        require(out.resolved_plan.effective.normalize.stddev[0] == 1.0f &&
                    out.resolved_plan.effective.normalize.stddev[1] == 1.0f &&
                    out.resolved_plan.effective.normalize.stddev[2] == 1.0f,
                "planner: COCO_YOLO stddev must default to 1");
      }

      // The EfficientSAM3 encoder recipe in the BoxDecode reference: statistics alone leave
      // normalization Auto, which resolves off without a preset; enable=On applies them.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.normalize.mean = {0.5f, 0.5f, 0.5f};
        opt.preprocess.normalize.stddev = {0.5f, 0.5f, 0.5f};
        require(plan_preprocess(opt, caps).resolved_plan.effective.normalize.enable != AutoFlag::On,
                "planner: statistics without normalize.enable must not enable normalize");
        opt.preprocess.normalize.enable = AutoFlag::On;
        const auto out = plan_preprocess(opt, caps);
        const auto& normalize = out.resolved_plan.effective.normalize;
        require(normalize.enable == AutoFlag::On &&
                    normalize.mean == std::array{0.5f, 0.5f, 0.5f} &&
                    normalize.stddev == std::array{0.5f, 0.5f, 0.5f},
                "planner: EfficientSAM3 normalize.enable=On must apply mean and stddev 0.5");
      }

      // Tensor auto-family should lower tensor ingress to QuantTess when available.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;

        PreprocessCapabilities auto_caps = caps;
        auto_caps.tensor_auto_family = PreprocessGraphFamily::QuantTess;

        const PreprocessPlannerResult out = plan_preprocess(opt, auto_caps);
        require(out.resolved_plan.enabled,
                "planner: tensor auto-family should keep preprocess enabled");
        require(out.resolved_plan.graph_family == PreprocessGraphFamily::QuantTess,
                "planner: tensor auto-family should resolve to QuantTess");
        require(out.pipeline_type == simaai::neat::internal::PipelineType::QuantTess,
                "planner: tensor auto-family should set QuantTess pipeline type");
        require(out.resolved_plan.effective.quantize.enable == AutoFlag::On,
                "planner: tensor auto-family should enable quantize");
        require(out.resolved_plan.effective.tessellate.enable == AutoFlag::On,
                "planner: tensor auto-family should enable tessellate");
        require(out.modelpack_media_type == "application/vnd.simaai.tensor",
                "planner: tensor auto-family should preserve tensor ingress media type");
      }

      // Capability gating: neither an absent family nor a missing op can fall back.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        opt.preprocess.quantize.enable = AutoFlag::On;
        opt.preprocess.tessellate.enable = AutoFlag::Off;

        std::string failures;
        const auto check = [&](const PreprocessCapabilities& candidate, const std::string& reason) {
          try {
            require_neat_error([&] { (void)plan_preprocess(opt, candidate); }, kPipelineShape,
                               "[misconfig.pipeline_shape] " + reason, reason);
          } catch (const std::exception& e) {
            failures += "\n" + std::string(e.what());
          }
        };
        PreprocessCapabilities missing_quant = caps;
        missing_quant.quant = all_ops_family(false);
        check(missing_quant, "preprocess planner: requested graph family 'Quant' is unavailable "
                             "in this model pack (no fallback allowed). "
                             "Available families: Preproc, Tess, QuantTess");

        opt.preprocess.color_convert.enable = AutoFlag::On;
        PreprocessCapabilities limited = caps;
        limited.quant.supports_color_convert = false;
        check(limited, "preprocess planner: graph family 'Quant' does not support requested op "
                       "'color_convert' for this model (no fallback allowed). "
                       "Supported ops for this family: resize, layout_convert, normalize, "
                       "quantize, tessellate");
        require(failures.empty(), "planner capability errors:" + failures);
      }

      // Meta contract fields should include conversion + normalize context.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        const PreprocessPlannerResult out = plan_preprocess(opt, caps);

        auto has_required = [&](const char* field) {
          for (const auto& entry : out.resolved_plan.meta_contract.required_fields) {
            if (entry == field)
              return true;
          }
          return false;
        };

        require(has_required("preproc_color_in"),
                "planner: meta contract should require preproc_color_in");
        require(has_required("preproc_color_out"),
                "planner: meta contract should require preproc_color_out");
        require(has_required("preproc_axis_perm"),
                "planner: meta contract should require preproc_axis_perm");
        require(has_required("preproc_normalize"),
                "planner: meta contract should require preproc_normalize");
      }

      // Quant+Tess route should select QuantTess when requested and available.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        opt.preprocess.quantize.enable = AutoFlag::On;
        opt.preprocess.tessellate.enable = AutoFlag::On;

        const PreprocessPlannerResult out = plan_preprocess(opt, caps);
        require(out.resolved_plan.graph_family == PreprocessGraphFamily::QuantTess,
                "planner: quant+tess should lower to QuantTess");
        require(out.pipeline_type == simaai::neat::internal::PipelineType::QuantTess,
                "planner: pipeline type should be QuantTess");
      }

      // Explicit normalize off with ImageNet preset should emit requirement warning.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.preset = NormalizePreset::ImageNet;
        opt.preprocess.normalize.enable = AutoFlag::Off;
        opt.preprocess.resize.enable = AutoFlag::On;
        opt.preprocess.resize.width = 224;
        opt.preprocess.resize.height = 224;

        const PreprocessPlannerResult out = plan_preprocess(opt, caps);
        require(has_warning(out, "code=PREPROC_REQ_WARN_MODEL_DEFAULT"),
                "planner: expected warning code for normalize off");
        require(has_warning(out, "op=normalize"),
                "planner: expected normalize op warning when preset expects normalize");
      }

      // Explicit quantize off with tensor auto-family should keep quantize disabled.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        opt.preprocess.quantize.enable = AutoFlag::Off;
        opt.preprocess.tessellate.enable = AutoFlag::Off;
        opt.preprocess.resize.enable = AutoFlag::On;
        opt.preprocess.resize.width = 320;
        opt.preprocess.resize.height = 320;

        PreprocessCapabilities quant_default_caps = caps;
        quant_default_caps.tensor_auto_family = PreprocessGraphFamily::QuantTess;

        const PreprocessPlannerResult out = plan_preprocess(opt, quant_default_caps);
        require(out.resolved_plan.effective.quantize.enable == AutoFlag::Off,
                "planner: explicit quantize Off should override tensor auto-family");
        require(out.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                "planner: explicit quantize/tess Off should fall back to Preproc");
      }

      // Tensor auto-family should resolve individual Quant and Tess families too.
      {
        Model::Options quant_opt;
        quant_opt.preprocess.kind = InputKind::Tensor;
        PreprocessCapabilities quant_caps = caps;
        quant_caps.tensor_auto_family = PreprocessGraphFamily::Quant;

        const PreprocessPlannerResult quant_out = plan_preprocess(quant_opt, quant_caps);
        require(quant_out.resolved_plan.graph_family == PreprocessGraphFamily::Quant,
                "planner: tensor auto-family Quant should resolve to Quant");

        Model::Options tess_opt;
        tess_opt.preprocess.kind = InputKind::Tensor;
        PreprocessCapabilities tess_caps = caps;
        tess_caps.tensor_auto_family = PreprocessGraphFamily::Tess;

        const PreprocessPlannerResult tess_out = plan_preprocess(tess_opt, tess_caps);
        require(tess_out.resolved_plan.graph_family == PreprocessGraphFamily::Tess,
                "planner: tensor auto-family Tess should resolve to Tess");
      }

      // Explicit normalize off with no preset expectation should not emit requirement warning.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.resize.enable = AutoFlag::On;
        opt.preprocess.resize.width = 224;
        opt.preprocess.resize.height = 224;
        opt.preprocess.normalize.enable = AutoFlag::Off;

        const PreprocessPlannerResult out = plan_preprocess(opt, caps);
        require(!has_warning(out, "op=normalize"),
                "planner: should not warn normalize off without model/preset expectation");
      }
    }));
