#include "model/Model.h"
#include "model/internal/InputPlanner.h"
#include "test_main.h"
#include "test_utils.h"

#include <array>
#include <functional>
#include <utility>
#include <string>
#include <vector>

namespace {

using simaai::neat::AutoFlag;
using simaai::neat::InputKind;
using simaai::neat::LetterboxPlacement;
using simaai::neat::Model;
using simaai::neat::NormalizePreset;
using simaai::neat::PreprocessColorFormat;
using simaai::neat::PreprocessGraphFamily;
using simaai::neat::ResizeInterpolation;
using simaai::neat::ResizeMode;
using simaai::neat::internal::GraphFamilyCapabilities;
using simaai::neat::internal::plan_preprocess;
using simaai::neat::internal::PreprocessCapabilities;
using simaai::neat::internal::PreprocessPlannerResult;

GraphFamilyCapabilities all_ops_family(bool available) {
  GraphFamilyCapabilities fam;
  fam.available = available;
  fam.supports_resize = true;
  fam.supports_color_convert = true;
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

} // namespace

RUN_TEST(
    "unit_input_planner_semantics_test", ([] {
      PreprocessCapabilities caps = all_caps();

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
        require_throws_contains([&] { (void)plan_preprocess(legacy, caps); }, "conflicts",
                                "conflicting nondefault legacy/typed samplers were accepted");
        legacy.preprocess.resize.interpolation = static_cast<ResizeInterpolation>(999);
        require_throws_contains([&] { (void)plan_preprocess(legacy, caps); },
                                "interpolation is invalid",
                                "invalid typed sampler silently fell back");
        for (int fault = 0; fault < 3; ++fault) {
          Model::Options typed;
          typed.preprocess.resize.interpolation = ResizeInterpolation::Nearest;
          if (fault == 0)
            typed.preprocess.kind = InputKind::Tensor;
          if (fault == 1)
            typed.preprocess.enable = AutoFlag::Off;
          if (fault == 2)
            typed.preprocess.resize.enable = AutoFlag::Off;
          require_throws_contains([&] { (void)plan_preprocess(typed, caps); },
                                  fault == 2 ? "resize.enable=Off" : "fixed image preprocessing",
                                  "typed sampler was silently routed away");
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
        for (int fault = 0; fault < 6; ++fault) {
          auto bad = opt;
          if (fault == 0)
            bad.preprocess.resize.mode = ResizeMode::Stretch;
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
          require_throws_contains([&] { (void)plan_preprocess(bad, caps); },
                                  fault < 3    ? "shorter_side"
                                  : fault == 3 ? "resize.enable=Off"
                                               : "fixed image preprocessing",
                                  "incompatible Crop policy was silently accepted");
        }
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
        for (int fault = 0; fault < 3; ++fault) {
          auto bad = opt;
          if (fault == 0)
            bad.preprocess.enable = AutoFlag::Off;
          if (fault == 1)
            bad.preprocess.kind = InputKind::Tensor;
          if (fault == 2)
            bad.preprocess.resize.enable = AutoFlag::Off;
          require_throws_contains([&] { (void)plan_preprocess(bad, caps); },
                                  fault == 2 ? "resize.enable=Off" : "fixed image preprocessing",
                                  "contradictory fixed intent was silently ignored");
        }
        opt.preprocess.normalize.enable = AutoFlag::On;
        opt.preprocess.normalize.stddev = {1.f, -0.25f, 0.5f};
        const auto signed_divisor = plan_preprocess(opt, caps);
        require(signed_divisor.resolved_plan.effective.normalize.stddev[1] == -0.25f,
                "source divisor sign was changed");
      }

      // Letterbox placement defaults to Center and preserves explicit TopLeft intent.
      {
        static_assert(static_cast<int>(LetterboxPlacement::Center) == 0);
        static_assert(static_cast<int>(LetterboxPlacement::TopLeft) == 1);
        Model::Options defaults;
        require(defaults.preprocess.resize.placement == LetterboxPlacement::Center,
                "letterbox placement default changed");
        Model::Options top_left;
        top_left.preprocess.kind = InputKind::Image;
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
        for (int fault = 0; fault < 4; ++fault) {
          auto bad = top_left;
          const char* needle = "requires ResizeMode.Letterbox";
          if (fault == 0) {
            bad.preprocess.resize.mode = ResizeMode::Stretch;
          } else if (fault == 1) {
            bad.preprocess.resize.mode = ResizeMode::Crop;
          } else if (fault == 2) {
            bad.preprocess.resize.placement = static_cast<LetterboxPlacement>(7);
            needle = "placement is invalid";
          } else {
            bad.preprocess.resize.enable = AutoFlag::Off;
            needle = "enabled letterbox resize";
          }
          require_throws_contains([&] { (void)plan_preprocess(bad, caps); }, needle,
                                  "invalid letterbox placement was silently ignored");
        }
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
        require(out.modelpack_media_type == "application/vnd.simaai.tensor",
                "planner: tensor auto-family should preserve tensor ingress media type");

        opt.preprocess.resize.enable = AutoFlag::Off;
        opt.preprocess.color_convert.enable = AutoFlag::Off;
        opt.preprocess.normalize.enable = AutoFlag::Off;
        require(plan_preprocess(opt, auto_caps).resolved_plan.graph_family ==
                    PreprocessGraphFamily::QuantTess,
                "plain Off flags must allow MPK-required tensor adapters");
      }

      // Explicit tensor input must reject image requests before selecting a family.
      {
        const auto check_conflict = [&](const char* field, auto configure) {
          Model::Options opt;
          opt.preprocess.kind = InputKind::Tensor;
          configure(opt.preprocess);
          for (const auto family :
               {PreprocessGraphFamily::Disabled, PreprocessGraphFamily::Quant,
                PreprocessGraphFamily::Tess, PreprocessGraphFamily::QuantTess}) {
            PreprocessCapabilities test_caps = caps;
            test_caps.tensor_auto_family = family;
            require_throws_contains([&] { (void)plan_preprocess(opt, test_caps); },
                                    std::string(field) + " requires image input",
                                    "tensor input must reject explicit image preprocessing");
          }
        };
        check_conflict("preprocess.color_convert", [](auto& p) {
          p.color_convert.input_format = PreprocessColorFormat::BGR;
          p.color_convert.output_format = PreprocessColorFormat::RGB;
        });
        check_conflict("preprocess.color_convert",
                       [](auto& p) { p.color_convert.enable = AutoFlag::On; });
        check_conflict("preprocess.resize", [](auto& p) { p.resize.mode = ResizeMode::Stretch; });
        check_conflict("preprocess.normalize",
                       [](auto& p) { p.normalize.has_explicit_stats = true; });
        check_conflict("preprocess.preset", [](auto& p) { p.preset = NormalizePreset::COCO_YOLO; });
      }

      // Direct image settings infer image input and request preprocessing.
      {
        Model::Options opt;
        opt.preprocess.resize.mode = ResizeMode::Stretch;
        opt.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
        opt.preprocess.normalize.has_explicit_stats = true;
        const auto plan = plan_preprocess(opt, caps).resolved_plan;
        require(plan.resolved_kind == InputKind::Image &&
                    plan.graph_family == PreprocessGraphFamily::Preproc &&
                    plan.effective.resize.enable == AutoFlag::On &&
                    plan.effective.color_convert.enable == AutoFlag::On &&
                    plan.effective.normalize.enable == AutoFlag::On,
                "direct image settings must request their operations with Auto flags");
      }

      // Capability gating: missing requested graph family => hard error.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;
        PreprocessCapabilities missing_quant = caps;
        missing_quant.tensor_auto_family = PreprocessGraphFamily::Quant;
        missing_quant.quant = all_ops_family(false);
        require_throws_contains([&]() { (void)plan_preprocess(opt, missing_quant); }, "unavailable",
                                "planner: quant family unavailability should throw");
      }

      // Capability gating: op unsupported by selected family => hard error.
      {
        Model::Options opt;
        opt.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;

        PreprocessCapabilities limited = caps;
        limited.preproc.supports_color_convert = false;
        require_throws_contains([&]() { (void)plan_preprocess(opt, limited); }, "color_convert",
                                "planner: unsupported op should throw");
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
