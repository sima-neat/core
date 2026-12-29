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
using simaai::neat::PreprocessColorFormat;
using simaai::neat::PreprocessGraphFamily;
using simaai::neat::ResizeInterpolation;
using simaai::neat::ResizeMode;
using simaai::neat::Transform;
using simaai::neat::TransformType;
using simaai::neat::internal::GraphFamilyCapabilities;
using simaai::neat::internal::plan_preprocess;
using simaai::neat::internal::PreprocessCapabilities;
using simaai::neat::internal::PreprocessPlannerResult;

// The ingress of the route selected before input planning.
constexpr bool kImageIngress = true;
constexpr bool kTensorIngress = false;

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

// Options that leave resize untouched on a route whose first stage is the image Preproc.
void check_image_route_declares_fit(const PreprocessCapabilities& caps) {
  using Configure = std::function<void(Model::Options&)>;
  const std::pair<const char*, Configure> routes[] = {
      {"image kind", [](Model::Options& o) { o.preprocess.kind = InputKind::Image; }},
      {"pack-owned image stage", [](Model::Options&) {}},
      {"preset", [](Model::Options& o) { o.preprocess.preset = NormalizePreset::ImageNet; }},
      {"statistics", [](Model::Options& o) { o.preprocess.normalize.has_explicit_stats = true; }},
      {"normalize off",
       [](Model::Options& o) {
         o.preprocess.kind = InputKind::Image;
         o.preprocess.normalize.enable = AutoFlag::Off;
       }},
      {"color format",
       [](Model::Options& o) {
         o.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
       }},
      {"rescale", [](Model::Options& o) { o.preprocess.rescale_factor = 1.f / 255.f; }}};
  for (const auto& [label, configure] : routes) {
    Model::Options opt;
    configure(opt);
    const auto out = plan_preprocess(opt, caps, kImageIngress);
    const auto& resize = out.resolved_plan.effective.resize;
    const std::string msg = std::string("planner: an image route must declare its fit: ") + label;
    require(out.resize_fit_inferred && !out.requires_model_sized_frames, msg);
    require(out.resolved_plan.enabled &&
                out.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
            msg);
    require(resize.enable == AutoFlag::On && resize.pad_value == 0, msg);
    require(resize.mode == ResizeMode::Letterbox && resize.placement == LetterboxPlacement::Center,
            msg);
  }
}

// A requested resize keeps its own settings; 114 is its default padding.
void check_requested_resize_is_not_inferred(const PreprocessCapabilities& caps) {
  using Configure = std::function<void(simaai::neat::ResizeSpec&)>;
  const std::pair<int, Configure> requests[] = {
      {114, [](auto& r) { r.enable = AutoFlag::On; }},
      {114, [](auto& r) { r.mode = ResizeMode::Stretch; }},
      {50, [](auto& r) { r.pad_value = 50; }},
      {0, [](auto& r) { r.pad_value = 0; }}};
  for (const auto& [pad, configure] : requests) {
    Model::Options opt;
    opt.preprocess.kind = InputKind::Image;
    configure(opt.preprocess.resize);
    const auto out = plan_preprocess(opt, caps, kImageIngress);
    const auto& resize = out.resolved_plan.effective.resize;
    require(!out.resize_fit_inferred && !out.requires_model_sized_frames &&
                resize.enable == AutoFlag::On && resize.pad_value == pad,
            "planner: a requested resize must keep its settings");
  }
}

// Only an explicit Off restricts frames to the model input size; a resize that merely resolved
// Off (disabled plan, tensor route) does not.
void check_explicit_resize_off_is_distinct(const PreprocessCapabilities& caps) {
  Model::Options opt;
  opt.preprocess.kind = InputKind::Image;
  opt.preprocess.resize.enable = AutoFlag::Off;
  for (const auto enable : {AutoFlag::Auto, AutoFlag::Off}) {
    opt.preprocess.enable = enable;
    const auto out = plan_preprocess(opt, caps, kImageIngress);
    require(out.requires_model_sized_frames && !out.resize_fit_inferred &&
                out.resolved_plan.effective.resize.enable == AutoFlag::Off,
            "planner: explicit resize Off on an image route requires model-sized frames");
  }

  Model::Options transforms;
  transforms.preprocess.kind = InputKind::Image;
  Transform off;
  off.type = TransformType::Resize;
  off.resize.enable = AutoFlag::Off;
  transforms.preprocess.transforms.push_back(off);
  require(plan_preprocess(transforms, caps, kImageIngress).requires_model_sized_frames,
          "planner: a Resize transform switched Off requires model-sized frames");

  Model::Options disabled;
  disabled.preprocess.kind = InputKind::Image;
  disabled.preprocess.enable = AutoFlag::Off;
  const auto resolved_off = plan_preprocess(disabled, caps, kImageIngress);
  require(!resolved_off.requires_model_sized_frames && !resolved_off.resize_fit_inferred &&
              resolved_off.resolved_plan.effective.resize.enable == AutoFlag::Off &&
              resolved_off.resolved_plan.effective.resize.pad_value == 114,
          "planner: resize Auto in a disabled plan resolves Off and restricts nothing");

  auto tensor_caps = caps;
  tensor_caps.tensor_auto_family = PreprocessGraphFamily::QuantTess;
  for (const auto requested : {AutoFlag::Auto, AutoFlag::Off}) {
    Model::Options tensor;
    tensor.preprocess.resize.enable = requested;
    const auto out = plan_preprocess(tensor, tensor_caps, kTensorIngress);
    require(!out.requires_model_sized_frames && !out.resize_fit_inferred &&
                out.resolved_plan.effective.resize.enable == AutoFlag::Off,
            "planner: a tensor route neither infers a fit nor restricts frame sizes");
  }
}

void invalid_preprocess_options(const PreprocessCapabilities& caps) {
  using namespace simaai::neat;
  const auto check = [&](const char* code, const char* reason, auto change) {
    Model::Options opt;
    change(opt.preprocess);
    require_neat_error([&] { (void)plan_preprocess(opt, caps, kImageIngress); }, code, reason,
                       reason);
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
          const auto planned = plan_preprocess(typed, caps, kImageIngress);
          require(planned.resolved_plan.effective.resize.scaling_type == token &&
                      planned.resolved_plan.effective.resize.enable == AutoFlag::On &&
                      planned.resolved_plan.resolved_kind == InputKind::Image &&
                      planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                  "typed sampler was ignored or lowered differently");
          typed.preprocess.resize.scaling_type = token;
          require(plan_preprocess(typed, caps, kImageIngress)
                          .resolved_plan.effective.resize.scaling_type == token,
                  "matching legacy/typed samplers conflict");
        }
        legacy.preprocess.resize.scaling_type = "NEAREST_NEIGHBOUR";
        legacy.preprocess.resize.interpolation = ResizeInterpolation::Nearest;
        require(plan_preprocess(legacy, caps, kImageIngress)
                        .resolved_plan.effective.resize.scaling_type == "NEAREST",
                "legacy nearest alias did not agree with typed Nearest");
        legacy.preprocess.resize.interpolation.reset();
        legacy.preprocess.resize.enable = AutoFlag::On;
        require(plan_preprocess(legacy, caps, kImageIngress)
                        .resolved_plan.effective.resize.scaling_type == "NEAREST_NEIGHBOUR",
                "legacy-only string behavior changed");
        legacy.preprocess.resize.interpolation = ResizeInterpolation::Bicubic;
        require_neat_error([&] { (void)plan_preprocess(legacy, caps, kImageIngress); },
                           simaai::neat::error_codes::kPipelineShape,
                           "preprocess.resize.interpolation conflicts with legacy scaling_type");
        legacy.preprocess.resize.interpolation = static_cast<ResizeInterpolation>(999);
        require_neat_error([&] { (void)plan_preprocess(legacy, caps, kImageIngress); },
                           simaai::neat::error_codes::kOptionOutOfRange,
                           "preprocess.resize.interpolation is invalid");
        Model::Options transformed;
        Transform resize_transform;
        resize_transform.type = TransformType::Resize;
        resize_transform.resize.interpolation = ResizeInterpolation::Nearest;
        transformed.preprocess.transforms.push_back(resize_transform);
        const auto transformed_plan = plan_preprocess(transformed, caps, kImageIngress);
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
          require_neat_error([&] { (void)plan_preprocess(typed, caps, kImageIngress); },
                             kPipelineShape,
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
          const auto planned = plan_preprocess(opt, caps, kImageIngress);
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
          require_neat_error([&] { (void)plan_preprocess(bad, caps, kImageIngress); },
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
        require_neat_error([&] { (void)plan_preprocess(transformed, caps, kImageIngress); },
                           kPipelineShape,
                           "configure Crop and antialiased sampling through preprocess.resize");
      }

      // Ordinary fixed options are real image intent, even without an
      // explicit kind/resize/normalize enable flag.
      {
        Model::Options opt;
        opt.preprocess.rescale_factor = 1.f / 255.f;
        opt.preprocess.resize.interpolation = ResizeInterpolation::BilinearAntialiased;
        const auto planned = plan_preprocess(opt, caps, kImageIngress);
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
          require_neat_error([&] { (void)plan_preprocess(bad, caps, kImageIngress); },
                             kPipelineShape,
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
          require_neat_error([&] { (void)plan_preprocess(bad, caps, kImageIngress); },
                             kPipelineShape, "Preproc image route");
        }
        opt.preprocess.normalize.enable = AutoFlag::On;
        opt.preprocess.normalize.stddev = {1.f, -0.25f, 0.5f};
        const auto signed_divisor = plan_preprocess(opt, caps, kImageIngress);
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
        const auto planned = plan_preprocess(top_left, caps, kImageIngress);
        require(planned.resolved_plan.effective.resize.placement == LetterboxPlacement::TopLeft &&
                    planned.resolved_plan.effective.resize.mode == ResizeMode::Letterbox &&
                    planned.resolved_plan.effective.resize.pad_value == 116 &&
                    planned.resolved_plan.effective.resize.enable == AutoFlag::On &&
                    planned.resolved_plan.graph_family == PreprocessGraphFamily::Preproc,
                "TopLeft letterbox was not retained by planning");
        Model::Options preset = top_left;
        preset.preprocess.resize.mode = ResizeMode::Stretch;
        preset.preprocess.preset = NormalizePreset::COCO_YOLO;
        require(
            plan_preprocess(preset, caps, kImageIngress).resolved_plan.effective.resize.placement ==
                LetterboxPlacement::TopLeft,
            "the COCO_YOLO letterbox preset must keep an explicit placement");
        Model::Options transformed;
        Transform letterbox;
        letterbox.type = TransformType::Resize;
        letterbox.resize = top_left.preprocess.resize;
        transformed.preprocess.transforms.push_back(letterbox);
        require(plan_preprocess(transformed, caps, kImageIngress)
                        .resolved_plan.effective.resize.placement == LetterboxPlacement::TopLeft,
                "a Resize transform must carry its letterbox placement");
        top_left.preprocess.resize.enable = AutoFlag::Auto;
        require(
            plan_preprocess(top_left, caps, kImageIngress).resolved_plan.effective.resize.enable ==
                AutoFlag::On,
            "TopLeft requests a letterbox resize");
        for (int fault = 0; fault < 5; ++fault) {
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
          } else {
            bad.preprocess.transforms = transformed.preprocess.transforms;
            bad.preprocess.transforms.front().resize.mode = ResizeMode::Stretch;
          }
          require_neat_error([&] { (void)plan_preprocess(bad, caps, kImageIngress); },
                             fault == 2 ? kOptionOutOfRange : kPipelineShape, needle);
        }
        auto mixed = transformed;
        mixed.preprocess.resize.placement = LetterboxPlacement::TopLeft;
        mixed.preprocess.transforms.front().resize.placement = LetterboxPlacement::Center;
        const auto mixed_plan = plan_preprocess(mixed, caps, kImageIngress);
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

        const PreprocessPlannerResult out = plan_preprocess(opt, caps, kImageIngress);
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

        const PreprocessPlannerResult out = plan_preprocess(opt, caps, kImageIngress);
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
        const PreprocessPlannerResult out = plan_preprocess(opt, caps, kImageIngress);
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

      check_image_route_declares_fit(caps);
      check_requested_resize_is_not_inferred(caps);
      check_explicit_resize_off_is_distinct(caps);

      // The EfficientSAM3 encoder recipe in the BoxDecode reference: on image ingress,
      // normalize Auto applies the authored statistics, as enable=On does.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.normalize.mean = {0.5f, 0.5f, 0.5f};
        opt.preprocess.normalize.stddev = {0.5f, 0.5f, 0.5f};
        for (const auto enable : {AutoFlag::Auto, AutoFlag::On}) {
          opt.preprocess.normalize.enable = enable;
          const auto out = plan_preprocess(opt, caps, kImageIngress);
          const auto& normalize = out.resolved_plan.effective.normalize;
          require(normalize.enable == AutoFlag::On &&
                      normalize.mean == std::array{0.5f, 0.5f, 0.5f} &&
                      normalize.stddev == std::array{0.5f, 0.5f, 0.5f} && out.normalize &&
                      out.mean == std::vector<float>{0.5f, 0.5f, 0.5f} &&
                      out.stddev == std::vector<float>{0.5f, 0.5f, 0.5f},
                  "planner: EfficientSAM3 normalization must apply mean and stddev 0.5");
        }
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
            require_neat_error([&] { (void)plan_preprocess(opt, test_caps, kTensorIngress); },
                               kPipelineShape, std::string(field) + " requires image input");
          }
        };
        check_conflict("preprocess.color_convert", [](auto& p) {
          p.color_convert.input_format = PreprocessColorFormat::BGR;
          p.color_convert.output_format = PreprocessColorFormat::RGB;
        });
        check_conflict("preprocess.resize", [](auto& p) { p.resize.enable = AutoFlag::On; });
        check_conflict("preprocess.normalize",
                       [](auto& p) { p.normalize.has_explicit_stats = true; });
        check_conflict("preprocess.layout_convert",
                       [](auto& p) { p.layout_convert.perm = {0, 1, 2}; });
        check_conflict("preprocess.preset", [](auto& p) { p.preset = NormalizePreset::COCO_YOLO; });
      }

      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.resize.enable = AutoFlag::On;
        for (const auto preset : {NormalizePreset::None, NormalizePreset::ImageNet}) {
          opt.preprocess.preset = preset;
          const auto plan = plan_preprocess(opt, caps, kImageIngress);
          const auto& resize = plan.resolved_plan.effective.resize;
          require(resize.enable == AutoFlag::On && plan.normalize &&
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
        const auto out = plan_preprocess(opt, caps, kImageIngress);
        const auto& plan = out.resolved_plan;
        require(plan.resolved_kind == InputKind::Image &&
                    plan.graph_family == PreprocessGraphFamily::Preproc &&
                    plan.effective.resize.mode == ResizeMode::Stretch &&
                    out.modelpack_format == "BGR" && out.normalize,
                "direct image settings must select the configured preprocessing route");
      }

      // Legacy mode and padding hints cannot turn a Tensor request into image processing.
      {
        auto tensor_caps = caps;
        tensor_caps.tensor_auto_family = PreprocessGraphFamily::QuantTess;
        for (const auto kind : {InputKind::Tensor, InputKind::Auto}) {
          Model::Options opt;
          opt.preprocess.kind = kind;
          for (const auto* spelling : {"BILINEAR", "bilinear", "BiLiNeAr"}) {
            opt.preprocess.resize.scaling_type = spelling;
            const auto plan = plan_preprocess(opt, tensor_caps, kTensorIngress);
            require(!plan.image_preprocess_requested && !plan.ignored_tensor_resize,
                    "Bilinear spelling must not change the route or warn");
          }
          for (bool stretch : {false, true}) {
            opt.preprocess.resize = {};
            if (stretch)
              opt.preprocess.resize.mode = ResizeMode::Stretch;
            else
              opt.preprocess.resize.pad_value = 0;
            const bool tensor = kind == InputKind::Tensor;
            const auto plan = plan_preprocess(opt, tensor_caps, !tensor);
            require(
                plan.ignored_tensor_resize == tensor && plan.image_preprocess_requested != tensor &&
                    plan.resolved_plan.effective.resize.enable ==
                        (tensor ? AutoFlag::Off : AutoFlag::On) &&
                    plan.resolved_plan.graph_family == (tensor ? PreprocessGraphFamily::QuantTess
                                                               : PreprocessGraphFamily::Preproc),
                "only Auto should infer image input from legacy resize hints");
          }
        }
      }

      // Disabling image operations must not silently change the input contract. The untouched
      // resize is the route's own fit unless the whole plan is disabled.
      {
        const auto check_image = [&](auto configure, bool normalize) {
          Model::Options opt;
          configure(opt.preprocess);
          const auto plan = plan_preprocess(opt, caps, kImageIngress);
          const auto& effective = plan.resolved_plan.effective;
          require(plan.image_preprocess_requested &&
                      plan.resolved_plan.resolved_kind == InputKind::Image &&
                      effective.color_convert.enable == AutoFlag::Off &&
                      plan.resize_fit_inferred == (opt.preprocess.enable != AutoFlag::Off) &&
                      plan.normalize == normalize,
                  "disabled operations must preserve image input and stay disabled");
        };
        check_image(
            [](auto& p) {
              p.normalize.enable = AutoFlag::Off;
              p.preset = NormalizePreset::ImageNet;
            },
            false);
        check_image(
            [](auto& p) {
              p.normalize.enable = AutoFlag::Off;
              p.normalize.has_explicit_stats = true;
            },
            false);
        check_image(
            [](auto& p) {
              p.color_convert.enable = AutoFlag::Off;
              p.color_convert.input_format = PreprocessColorFormat::NV12;
            },
            true);
        check_image(
            [](auto& p) {
              p.enable = AutoFlag::Off;
              p.preset = NormalizePreset::COCO_YOLO;
            },
            false);
        check_image(
            [](auto& p) {
              p.enable = AutoFlag::Off;
              p.color_convert.input_format = PreprocessColorFormat::NV12;
            },
            false);
      }

      // Tensor auto-family should lower tensor ingress to QuantTess when available.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Tensor;

        PreprocessCapabilities auto_caps = caps;
        auto_caps.tensor_auto_family = PreprocessGraphFamily::QuantTess;

        const PreprocessPlannerResult out = plan_preprocess(opt, auto_caps, kTensorIngress);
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
            require_neat_error([&] { (void)plan_preprocess(opt, candidate, kTensorIngress); },
                               kPipelineShape, "[misconfig.pipeline_shape] " + reason, reason);
          } catch (const std::exception& e) {
            failures += "\n" + std::string(e.what());
          }
        };
        PreprocessCapabilities missing_quant = caps;
        missing_quant.quant = all_ops_family(false);
        check(missing_quant, "preprocess planner: requested graph family 'Quant' is unavailable "
                             "in this model pack (no fallback allowed). "
                             "Available families: Preproc, Tess, QuantTess");

        opt.preprocess.kind = InputKind::Image;
        opt.preprocess.quantize.enable = AutoFlag::Auto;
        opt.preprocess.color_convert.enable = AutoFlag::On;
        PreprocessCapabilities limited = caps;
        limited.preproc.supports_color_convert = false;
        require_neat_error([&] { (void)plan_preprocess(opt, limited, kImageIngress); },
                           kPipelineShape, "does not support requested op 'color_convert'");
        require(failures.empty(), "planner capability errors:" + failures);
      }

      // Meta contract fields should include conversion + normalize context.
      {
        Model::Options opt;
        opt.preprocess.kind = InputKind::Image;
        const PreprocessPlannerResult out = plan_preprocess(opt, caps, kImageIngress);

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

        const PreprocessPlannerResult out = plan_preprocess(opt, caps, kTensorIngress);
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

        const PreprocessPlannerResult out = plan_preprocess(opt, caps, kImageIngress);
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
        PreprocessCapabilities quant_default_caps = caps;
        quant_default_caps.tensor_auto_family = PreprocessGraphFamily::QuantTess;

        const PreprocessPlannerResult out =
            plan_preprocess(opt, quant_default_caps, kTensorIngress);
        require(out.resolved_plan.effective.quantize.enable == AutoFlag::Off,
                "planner: explicit quantize Off should override tensor auto-family");
        require(out.resolved_plan.graph_family == PreprocessGraphFamily::Disabled,
                "planner: disabling both tensor operations must not add image work");
      }

      // Tensor auto-family should resolve individual Quant and Tess families too.
      {
        Model::Options quant_opt;
        quant_opt.preprocess.kind = InputKind::Tensor;
        PreprocessCapabilities quant_caps = caps;
        quant_caps.tensor_auto_family = PreprocessGraphFamily::Quant;

        const PreprocessPlannerResult quant_out =
            plan_preprocess(quant_opt, quant_caps, kTensorIngress);
        require(quant_out.resolved_plan.graph_family == PreprocessGraphFamily::Quant,
                "planner: tensor auto-family Quant should resolve to Quant");

        Model::Options tess_opt;
        tess_opt.preprocess.kind = InputKind::Tensor;
        PreprocessCapabilities tess_caps = caps;
        tess_caps.tensor_auto_family = PreprocessGraphFamily::Tess;

        const PreprocessPlannerResult tess_out =
            plan_preprocess(tess_opt, tess_caps, kTensorIngress);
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

        const PreprocessPlannerResult out = plan_preprocess(opt, caps, kImageIngress);
        require(!has_warning(out, "op=normalize"),
                "planner: should not warn normalize off without model/preset expectation");
      }

      // normalize Auto resolves On (mean 0, stddev 1) only for image ingress, without
      // touching explicit settings, presets, tensor routes or disabled preprocessing.
      {
        const auto normalize_of = [](const PreprocessPlannerResult& out) {
          return out.resolved_plan.effective.normalize;
        };
        const auto identity = [&](const PreprocessPlannerResult& out) {
          const auto n = normalize_of(out);
          return n.enable == AutoFlag::On && n.mean == std::array{0.0f, 0.0f, 0.0f} &&
                 n.stddev == std::array{1.0f, 1.0f, 1.0f} && out.normalize &&
                 out.mean == std::vector<float>{0.0f, 0.0f, 0.0f} &&
                 out.stddev == std::vector<float>{1.0f, 1.0f, 1.0f};
        };

        const Model::Options defaults;
        const auto image = plan_preprocess(defaults, caps, kImageIngress);
        require(identity(image) && image.resolved_plan.enabled &&
                    image.resolved_plan.resolved_kind == InputKind::Image &&
                    image.resolved_plan.graph_family == PreprocessGraphFamily::Preproc &&
                    image.normalize_auto_without_config &&
                    image.resolved_plan.requested.normalize.enable == AutoFlag::Auto &&
                    !image.resolved_plan.explicit_knobs.normalize &&
                    !image.resolved_plan.explicit_knobs.normalize_stats &&
                    !image.resolved_plan.effective.rescale_factor,
                "planner: image ingress must resolve normalize Auto On with mean 0, stddev 1");
        require(!has_warning(image, "normalize"),
                "planner: the image default must not be a warning");

        const auto tensor = plan_preprocess(defaults, caps, kTensorIngress);
        require(normalize_of(tensor).enable == AutoFlag::Off && !tensor.resolved_plan.enabled &&
                    !tensor.normalize && !tensor.normalize_auto_without_config,
                "planner: a tensor route without hints must keep normalize Off");

        Model::Options explicit_tensor;
        explicit_tensor.preprocess.kind = InputKind::Tensor;
        require(normalize_of(plan_preprocess(explicit_tensor, caps, kImageIngress)).enable ==
                    AutoFlag::Off,
                "planner: explicit tensor input must keep normalize Off");

        Model::Options disabled;
        disabled.preprocess.kind = InputKind::Image;
        disabled.preprocess.enable = AutoFlag::Off;
        const auto disabled_out = plan_preprocess(disabled, caps, kImageIngress);
        require(!disabled_out.resolved_plan.enabled &&
                    normalize_of(disabled_out).enable == AutoFlag::Off,
                "planner: disabled preprocessing must keep normalize Off");

        Model::Options off;
        off.preprocess.kind = InputKind::Image;
        off.preprocess.normalize.enable = AutoFlag::Off;
        const auto off_out = plan_preprocess(off, caps, kImageIngress);
        require(normalize_of(off_out).enable == AutoFlag::Off && !off_out.normalize &&
                    !off_out.normalize_auto_without_config,
                "planner: explicit Off must keep raw pixels");

        Model::Options imagenet;
        imagenet.preprocess.preset = NormalizePreset::ImageNet;
        const auto imagenet_out = plan_preprocess(imagenet, caps, kImageIngress);
        require(normalize_of(imagenet_out).enable == AutoFlag::On &&
                    normalize_of(imagenet_out).mean == std::array{0.485f, 0.456f, 0.406f} &&
                    !imagenet_out.normalize_auto_without_config,
                "planner: a preset must keep its statistics");

        Model::Options authored;
        authored.preprocess.normalize.mean = {0.1f, 0.2f, 0.3f};
        authored.preprocess.normalize.stddev = {0.4f, 0.5f, 0.6f};
        authored.preprocess.normalize.has_explicit_stats = true;
        const auto authored_out = plan_preprocess(authored, caps, kImageIngress);
        require(normalize_of(authored_out).stddev == std::array{0.4f, 0.5f, 0.6f} &&
                    !authored_out.normalize_auto_without_config,
                "planner: explicit statistics must not be replaced by the default");

        // The default validates the divisors it uses.
        for (const bool fixed : {false, true}) {
          Model::Options bad;
          bad.preprocess.normalize.stddev = {1.0f, 0.0f, 1.0f};
          if (fixed)
            bad.preprocess.quantization_step = 0.5f;
          require_throws_contains([&] { (void)plan_preprocess(bad, caps, kImageIngress); },
                                  fixed ? "nonzero finite divisors" : "stddev values must be > 0",
                                  "planner: an invalid divisor must be refused");
        }

        // Fixed arithmetic has no implied /255: only the default supplies a missing factor.
        Model::Options fixed;
        fixed.preprocess.quantization_step = 0.5f;
        const auto fixed_out = plan_preprocess(fixed, caps, kImageIngress);
        require(identity(fixed_out) &&
                    fixed_out.resolved_plan.effective.rescale_factor == 1.0f / 255.0f &&
                    !fixed_out.resolved_plan.requested.rescale_factor,
                "planner: the fixed image default must supply rescale_factor 1/255");
        fixed.preprocess.rescale_factor = 1.0f;
        require(
            plan_preprocess(fixed, caps, kImageIngress).resolved_plan.effective.rescale_factor ==
                1.0f,
            "planner: an authored rescale_factor must be kept");
        fixed.preprocess.rescale_factor.reset();
        fixed.preprocess.normalize.enable = AutoFlag::On;
        require(!plan_preprocess(fixed, caps, kImageIngress).resolved_plan.effective.rescale_factor,
                "planner: explicit fixed recipes must not gain a rescale_factor");

        // On image input the Preproc family quantizes and tessellates only what its route fuses.
        PreprocessCapabilities unfused = caps;
        unfused.preproc.supports_quantize = false;
        unfused.preproc.supports_tessellate = false;
        for (const bool tess : {false, true}) {
          Model::Options request;
          request.preprocess.kind = InputKind::Image;
          (tess ? request.preprocess.tessellate.enable : request.preprocess.quantize.enable) =
              AutoFlag::On;
          require_throws_contains(
              [&] { (void)plan_preprocess(request, unfused, kImageIngress); },
              tess ? "requested op 'tessellate'" : "requested op 'quantize'",
              "planner: an image request the route does not fuse must be refused");
          const auto fused = plan_preprocess(request, caps, kImageIngress);
          require(fused.resolved_plan.graph_family == PreprocessGraphFamily::Preproc &&
                      identity(fused),
                  "planner: a fused image request must plan the normalized Preproc family");
        }

        // Quantize or tessellate intent selects a tensor family, never the image default.
        const std::pair<std::pair<AutoFlag, AutoFlag>, PreprocessGraphFamily> tensor_intents[] = {
            {{AutoFlag::On, AutoFlag::Auto}, PreprocessGraphFamily::Quant},
            {{AutoFlag::Auto, AutoFlag::On}, PreprocessGraphFamily::Tess},
            {{AutoFlag::On, AutoFlag::On}, PreprocessGraphFamily::QuantTess}};
        for (const auto& [flags, family] : tensor_intents) {
          Model::Options intent;
          intent.preprocess.quantize.enable = flags.first;
          intent.preprocess.tessellate.enable = flags.second;
          const auto out = plan_preprocess(intent, caps, kImageIngress);
          require(out.resolved_plan.resolved_kind == InputKind::Tensor &&
                      out.resolved_plan.graph_family == family &&
                      normalize_of(out).enable == AutoFlag::Off && !out.normalize,
                  "planner: quantize/tessellate intent must not enable normalization");
        }
      }
    }));
