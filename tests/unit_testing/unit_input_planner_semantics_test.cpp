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

void check_image_route_declares_fit(const PreprocessCapabilities& caps) {
  using Configure = std::function<void(Model::Options&)>;
  const std::pair<const char*, Configure> routes[] = {
      {"preset", [](Model::Options& o) { o.preprocess.preset = NormalizePreset::ImageNet; }},
      {"statistics", [](Model::Options& o) { o.preprocess.normalize.has_explicit_stats = true; }},
      {"color format",
       [](Model::Options& o) {
         o.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
       }},
      {"rescale", [](Model::Options& o) { o.preprocess.rescale_factor = 1.f / 255.f; }}};
  for (const auto& [label, configure] : routes) {
    Model::Options opt;
    opt.preprocess.kind = InputKind::Auto;
    configure(opt);
    const auto out = plan_preprocess(opt, caps);
    const auto& resize = out.resolved_plan.effective.resize;
    const std::string msg = std::string("planner: an image route must declare its fit: ") + label;
    require(out.image_preprocess_requested, msg);
    require(resize.enable == AutoFlag::On && resize.pad_value == 0, msg);
    require(resize.mode == ResizeMode::Letterbox && resize.placement == LetterboxPlacement::Center,
            msg);
  }
}

void check_routes_left_alone(const PreprocessCapabilities& caps) {
  const Model::Options defaults;
  auto pack_owned = caps;
  pack_owned.tensor_auto_family = PreprocessGraphFamily::Preproc;
  for (const auto& c : {caps, pack_owned}) {
    const auto out = plan_preprocess(defaults, c);
    require(!out.image_preprocess_requested, "planner: default options request no image route");
    require(out.resolved_plan.effective.resize.enable == AutoFlag::Off,
            "planner: default options must leave resize Off");
  }

  Model::Options opt;
  opt.preprocess.kind = InputKind::Image;
  opt.preprocess.enable = AutoFlag::Off;
  const auto& resize = plan_preprocess(opt, caps).resolved_plan.effective.resize;
  require(resize.enable == AutoFlag::Off && resize.pad_value == 114,
          "planner: a disabled preprocess plan must keep resize Off");
}

void check_families_without_resize(const PreprocessCapabilities& caps) {
  PreprocessCapabilities no_resize_caps = caps;
  no_resize_caps.quant.supports_resize = false;
  no_resize_caps.tess.supports_resize = false;
  no_resize_caps.quanttess.supports_resize = false;
  Model::Options opt;
  opt.preprocess.kind = InputKind::Image;
  opt.preprocess.quantize.enable = AutoFlag::On;
  (void)plan_preprocess(opt, no_resize_caps);
  opt.preprocess.quantize.enable = AutoFlag::Auto;
  opt.preprocess.tessellate.enable = AutoFlag::On;
  (void)plan_preprocess(opt, no_resize_caps);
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
        const Model::Options defaults;
        require(!defaults.preprocess.resize.interpolation &&
                    simaai::neat::internal::resolve_resize_scaling_type(
                        defaults.preprocess.resize) == "BILINEAR",
                "omitted interpolation must still use Bilinear");
        for (const auto& [sampler, token] : samplers) {
          Model::Options typed;
          typed.preprocess.resize.interpolation = sampler;
          const auto planned = plan_preprocess(typed, caps);
          require(simaai::neat::internal::resolve_resize_scaling_type(
                      planned.resolved_plan.effective.resize) == token &&
                      planned.resolved_plan.resolved_kind == InputKind::Image &&
                      planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                  "typed sampler was ignored or lowered differently");
        }
        Model::Options invalid;
        invalid.preprocess.resize.interpolation = static_cast<ResizeInterpolation>(999);
        require_throws_contains([&] { (void)plan_preprocess(invalid, caps); },
                                "interpolation is invalid",
                                "invalid typed sampler silently fell back");
        for (int fault = 0; fault < 2; ++fault) {
          Model::Options typed;
          typed.preprocess.resize.interpolation = ResizeInterpolation::Nearest;
          if (fault == 0)
            typed.preprocess.kind = InputKind::Tensor;
          if (fault == 1)
            typed.preprocess.enable = AutoFlag::Off;
          require_throws_contains([&] { (void)plan_preprocess(typed, caps); },
                                  "fixed image preprocessing",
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
                      planned.resolved_plan.effective.resize.mode == ResizeMode::Crop &&
                      planned.resolved_plan.effective.resize.shorter_side == shorter,
                  "Crop was ignored or replaced output contract authority");
        }
        for (int fault = 0; fault < 5; ++fault) {
          auto bad = opt;
          if (fault == 0)
            bad.preprocess.resize.mode = ResizeMode::Stretch;
          if (fault == 1)
            bad.preprocess.resize.shorter_side = 0;
          if (fault == 2)
            bad.preprocess.resize.shorter_side = 4097;
          if (fault == 3)
            bad.preprocess.kind = InputKind::Tensor;
          if (fault == 4)
            bad.preprocess.enable = AutoFlag::Off;
          require_throws_contains([&] { (void)plan_preprocess(bad, caps); },
                                  fault < 3 ? "shorter_side" : "fixed image preprocessing",
                                  "incompatible Crop policy was silently accepted");
        }
      }

      // Fixed preprocessing settings imply image input.
      {
        Model::Options opt;
        opt.preprocess.rescale_factor = 1.f / 255.f;
        opt.preprocess.resize.interpolation = ResizeInterpolation::BilinearAntialiased;
        const auto planned = plan_preprocess(opt, caps);
        require(planned.resolved_plan.enabled &&
                    planned.resolved_plan.resolved_kind == InputKind::Image &&
                    planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc &&
                    planned.resolved_plan.effective.rescale_factor == opt.preprocess.rescale_factor,
                "fixed options disappeared during input planning");
        for (int fault = 0; fault < 2; ++fault) {
          auto bad = opt;
          if (fault == 0)
            bad.preprocess.enable = AutoFlag::Off;
          if (fault == 1)
            bad.preprocess.kind = InputKind::Tensor;
          require_throws_contains([&] { (void)plan_preprocess(bad, caps); },
                                  "fixed image preprocessing",
                                  "contradictory fixed intent was silently ignored");
        }
        opt.preprocess.normalize.has_explicit_stats = true;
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
                    planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                "TopLeft letterbox was not retained by planning");
        Model::Options preset = top_left;
        preset.preprocess.resize.mode = ResizeMode::Stretch;
        preset.preprocess.preset = NormalizePreset::COCO_YOLO;
        require(plan_preprocess(preset, caps).resolved_plan.effective.resize.placement ==
                    LetterboxPlacement::TopLeft,
                "the COCO_YOLO letterbox preset must keep an explicit placement");
        for (int fault = 0; fault < 3; ++fault) {
          auto bad = top_left;
          const char* needle = "requires ResizeMode.Letterbox";
          if (fault == 0) {
            bad.preprocess.resize.mode = ResizeMode::Stretch;
          } else if (fault == 1) {
            bad.preprocess.resize.mode = ResizeMode::Crop;
          } else {
            bad.preprocess.resize.placement = static_cast<LetterboxPlacement>(7);
            needle = "placement is invalid";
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
        require(out.resolved_plan.effective.resize.mode == ResizeMode::Letterbox,
                "planner: COCO_YOLO should set letterbox");
        require(out.resolved_plan.effective.resize.pad_value == 114,
                "planner: COCO_YOLO pad value must be 114");
        require(out.normalize, "planner: COCO_YOLO should enable normalize");
        require(out.resolved_plan.effective.normalize.stddev[0] == 1.0f &&
                    out.resolved_plan.effective.normalize.stddev[1] == 1.0f &&
                    out.resolved_plan.effective.normalize.stddev[2] == 1.0f,
                "planner: COCO_YOLO stddev must default to 1");
      }

      // Every option set that adds the Model-managed image Preproc declares its fit.
      check_image_route_declares_fit(caps);
      check_routes_left_alone(caps);
      check_families_without_resize(caps);

      // The EfficientSAM3 encoder recipe applies statistics only when marked explicit.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.normalize.mean = {0.5f, 0.5f, 0.5f};
        opt.preprocess.normalize.stddev = {0.5f, 0.5f, 0.5f};
        require(!plan_preprocess(opt, caps).normalize,
                "planner: statistics without has_explicit_stats must not enable normalization");
        opt.preprocess.normalize.has_explicit_stats = true;
        const auto out = plan_preprocess(opt, caps);
        const auto& normalize = out.resolved_plan.effective.normalize;
        require(out.normalize && normalize.mean == std::array{0.5f, 0.5f, 0.5f} &&
                    normalize.stddev == std::array{0.5f, 0.5f, 0.5f},
                "planner: EfficientSAM3 explicit statistics must apply mean and stddev 0.5");
      }

      // Tensor auto-family should lower tensor ingress to QuantTess when available.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;

        PreprocessCapabilities auto_caps = caps;
        auto_caps.tensor_auto_family = PreprocessGraphFamily::QuantTess;

        for (const auto kind : {InputKind::Auto, InputKind::Tensor}) {
          opt.preprocess.kind = kind;
          const auto baseline = plan_preprocess(opt, auto_caps).resolved_plan.graph_family;
          for (const auto* spelling : {"BILINEAR", "bilinear", "BiLiNeAr"}) {
            opt.preprocess.resize.scaling_type = spelling;
            const auto plan = plan_preprocess(opt, auto_caps);
            require(plan.resolved_plan.effective.resize.enable == AutoFlag::Off &&
                        plan.resolved_plan.graph_family == baseline,
                    "legacy Bilinear spelling must preserve the default route");
          }
          opt.preprocess.resize = {};
        }
        opt.preprocess.layout_convert.perm = {0, 1, 2};
        require_throws_contains([&] { (void)plan_preprocess(opt, auto_caps); }, "keep Tensor",
                                "tensor layout error must give a tensor remedy");
        opt.preprocess.layout_convert.perm.clear();
        const PreprocessPlannerResult out = plan_preprocess(opt, auto_caps);
        require(out.resolved_plan.enabled,
                "planner: tensor auto-family should keep preprocess enabled");
        require(out.resolved_plan.graph_family == PreprocessGraphFamily::QuantTess,
                "planner: tensor auto-family should resolve to QuantTess");
        require(out.pipeline_type == simaai::neat::internal::PipelineType::QuantTess,
                "planner: tensor auto-family should set QuantTess pipeline type");
        require(out.modelpack_media_type == "application/vnd.simaai.tensor",
                "planner: tensor auto-family should preserve tensor ingress media type");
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
        check_conflict("preprocess.resize", [](auto& p) { p.resize.mode = ResizeMode::Stretch; });
        check_conflict("preprocess.normalize",
                       [](auto& p) { p.normalize.has_explicit_stats = true; });
        check_conflict("preprocess.preset", [](auto& p) { p.preset = NormalizePreset::COCO_YOLO; });
      }

      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.resize.enable = AutoFlag::On;
        for (const auto preset : {NormalizePreset::None, NormalizePreset::ImageNet}) {
          opt.preprocess.preset = preset;
          const auto plan = plan_preprocess(opt, caps);
          const auto& resize = plan.resolved_plan.effective.resize;
          require(resize.enable == AutoFlag::On &&
                      plan.normalize == (preset == NormalizePreset::ImageNet) &&
                      resize.mode == ResizeMode::Letterbox && resize.pad_value == 114,
                  "explicit default letterbox must work independently of normalization");
        }
      }

      // Direct image settings infer image input and request preprocessing.
      {
        Model::Options opt;
        opt.preprocess.resize.mode = ResizeMode::Stretch;
        opt.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
        opt.preprocess.normalize.has_explicit_stats = true;
        const auto out = plan_preprocess(opt, caps);
        const auto& plan = out.resolved_plan;
        require(plan.resolved_kind == InputKind::Image &&
                    plan.graph_family == PreprocessGraphFamily::Preproc &&
                    plan.effective.resize.mode == ResizeMode::Stretch &&
                    out.modelpack_format == "BGR" && out.normalize,
                "direct image settings must select the configured preprocessing route");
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
    }));
