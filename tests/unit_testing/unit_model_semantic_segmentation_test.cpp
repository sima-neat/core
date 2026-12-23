// Model::Options::semantic_segmentation admission. The class-map decode replaces a dequantize
// or cast postprocess; every other route must fail at construction rather than silently return
// scores. Self-contained: synthetic route plans plus the checked-in strict seed archive.
#include "model/Model.h"
#include "model/internal/InputPlanner.h"
#include "model/internal/ModelInternal.h"
#include "model/internal/RoutePlanner.h"
#include "model_archive_fixture_utils.h"
#include "test_main.h"
#include "test_utils.h"

#include <array>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace simaai::neat;
using Kind = pipeline_internal::sima::RouteGraphKernelKind;
using Region = internal::RouteRegionKind;

internal::SessionRoutePlan route(const std::vector<std::pair<Region, Kind>>& regions) {
  internal::SessionRoutePlan plan;
  for (const auto& [region_kind, op_kind] : regions) {
    internal::RouteRegion region;
    region.kind = region_kind;
    region.op_kind = op_kind;
    plan.post_regions.push_back(region);
  }
  plan.include_post_stage = !plan.post_regions.empty();
  return plan;
}

Model::Options enabled() {
  Model::Options options;
  options.semantic_segmentation.enable = true;
  return options;
}

void expect_rejected(const std::function<void()>& fn, const std::string& needle,
                     const std::string& what) {
  try {
    fn();
  } catch (const std::invalid_argument& error) {
    require_contains(error.what(), "Model::Options::semantic_segmentation: ", what + " prefix");
    require_contains(error.what(), needle, what);
    return;
  }
  throw std::runtime_error(what + ": expected std::invalid_argument");
}

void frame_geometry() {
  auto options = enabled();
  auto& seg = options.semantic_segmentation;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.preset = NormalizePreset::ImageNet;
  options.preprocess.resize.mode = ResizeMode::Stretch;
  internal::PreprocessCapabilities caps;
  caps.preproc = {true, true, true, true, true, true, true};
  auto planned = [&] {
    // The planned route starts with Preproc, so this is an image ingress.
    auto plan = internal::plan_preprocess(options, caps, /*image_ingress=*/true);
    auto& route = plan.session_route_plan;
    route.include_pre_stage = true;
    route.pre_regions.emplace_back().op_kind = Kind::Preproc;
    plan.resolved_plan.mla_contract.width = plan.resolved_plan.mla_contract.height = 512;
    return plan;
  };
  auto plan = planned();
  const auto window = [&](int width, int height) {
    seg.output_width = width;
    seg.output_height = height;
    return internal::semantic_segmentation_window(seg, plan);
  };
  const auto check = [&](int w, int h, int full_w, int full_h, int first) {
    const auto view = window(w, h);
    require(view && view->width == w && view->height == h && view->full_width == full_w &&
                view->full_height == full_h && view->first_element == first,
            "wrong Letterbox view for " + std::to_string(w) + "x" + std::to_string(h));
  };

  const auto placed = [&](int w, int h, std::array<int, 4> rect) {
    const auto view = window(w, h);
    require(view && std::array{view->placed_x, view->placed_y, view->placed_width,
                               view->placed_height} == rect,
            "wrong canvas rectangle for " + std::to_string(w) + "x" + std::to_string(h));
  };

  // ImageNet runs Preproc but doesn't enable the Stretch override.
  check(1280, 720, 1280, 1280, 280 * 1280);
  placed(1280, 720, {0, 112, 512, 288});
  check(720, 1280, 1280, 1280, 280);
  placed(720, 1280, {112, 0, 288, 512});
  // Rounding the extent and the offset separately would decode 622 rows and put the last
  // frame row 0.77 pixels into the padding; choosing them together keeps it within 0.27.
  check(624, 400, 624, 623, 111 * 624);
  for (const bool corners : {false, true}) {
    seg.align_corners = corners;
    check(640, 427, 640, 639, 106 * 640);
  }
  require(!window(0, 0) && !window(512, 512) && !window(1024, 1024) && !window(640, 639),
          "canvas or full fits must decode directly");
  // 224x223 fits 512x510 at row 1, yet the nearest decode is 224x223 from row 0: no window.
  require(!window(224, 223), "a padded fit that rounds to the frame must decode directly");
  plan.resolved_plan.mla_contract = {};
  auto& ingress = plan.session_route_plan.ingress_contracts.emplace_back();
  ingress.valid = true;
  ingress.width = 512;
  ingress.height = 384;
  check(1280, 720, 1280, 960, 120 * 1280);

  options.preprocess.resize.enable = AutoFlag::On;
  plan = planned();
  require(!window(640, 427), "enabled Stretch must not crop");
  options.preprocess.preset = NormalizePreset::COCO_YOLO;
  plan = planned();
  check(640, 427, 640, 639, 106 * 640);
  Transform resize;
  resize.type = TransformType::Resize;
  resize.resize.enable = AutoFlag::On;
  resize.resize.placement = LetterboxPlacement::TopLeft;
  options.preprocess.transforms = {resize};
  plan = planned();
  check(640, 639, 640, 640, 0);
  placed(640, 639, {0, 0, 512, 511});
  expect_rejected([&] { window(4096, 1); }, "fit", "zero rounded extent");
  auto& spec = plan.resolved_plan.effective.resize;
  spec.placement = LetterboxPlacement::Center;
  spec.width = 512;
  spec.height = 384;
  check(1280, 720, 1280, 960, 120 * 1280);
  expect_rejected([&] { window(1 << 23, 1 << 24); }, "extent", "oversized virtual raster");
  spec.height = 512;
  spec.mode = ResizeMode::Crop;
  require(!window(640, 640), "Crop with no lost pixels must decode directly");
  expect_rejected([&] { window(640, 427); }, "Crop discards", "lossy Crop");
  spec.shorter_side = 600;
  expect_rejected([&] { window(640, 640); }, "Crop discards", "shorter_side Crop");
  spec.shorter_side.reset();
  spec.stretch_width = spec.stretch_height = 512;
  require(!window(640, 427), "a stretch to the canvas must decode directly");
  spec.stretch_width = spec.stretch_height = 600;
  expect_rejected([&] { window(640, 640); }, "Crop discards", "stretch Crop");
  spec.stretch_width = spec.stretch_height = 0;
  spec.mode = ResizeMode::Stretch;
  spec.scaling_type = "no_scaling";
  require(!window(512, 512), "NO_SCALING permits canvas output");
  expect_rejected([&] { window(640, 427); }, "NO_SCALING", "no resampling");
  spec.width = plan.resolved_plan.mla_contract.width = 0;
  expect_rejected([&] { window(640, 427); }, "unresolved", "missing canvas");
  plan.session_route_plan.include_pre_stage = false;
  require(!window(640, 427), "excluded Preproc must not affect decode");
  plan.session_route_plan.include_pre_stage = true;
  plan.session_route_plan.pre_regions.front().op_kind = Kind::Quant;
  require(!window(640, 427), "quantization does not resize");
  seg.enable = false;
  plan = planned();
  require(!window(640, 427), "disabled decode must not window");
}

void route_rules() {
  const auto dequantize = route({{Region::Linear, Kind::Dequantize}});
  internal::validate_semantic_segmentation(enabled(), dequantize, false);
  internal::validate_semantic_segmentation(enabled(), route({{Region::Linear, Kind::Cast}}), false);
  internal::validate_semantic_segmentation(
      enabled(), route({{Region::Linear, Kind::Dequantize}, {Region::Linear, Kind::Cast}}), false);
  auto sized = enabled();
  sized.semantic_segmentation.output_width = 1280;
  sized.semantic_segmentation.output_height = 720;
  internal::validate_semantic_segmentation(sized, dequantize, false);

  expect_rejected(
      [] {
        internal::validate_semantic_segmentation(
            enabled(), route({{Region::FanoutMap, Kind::DetessDequant}}), false);
      },
      "must only dequantize or cast its class scores, but it runs 'detessdequant'",
      "a detection postprocess is not a dtype-only tail");
  expect_rejected(
      [] {
        internal::validate_semantic_segmentation(enabled(), route({{Region::Linear, Kind::Detess}}),
                                                 false);
      },
      "it runs 'detess'", "a tiled MLA output needs a detessellating postprocess");
  expect_rejected(
      [] {
        internal::validate_semantic_segmentation(
            enabled(), route({{Region::FanoutMap, Kind::Dequantize}}), false);
      },
      "it runs 'dequantize'", "a fan-out dequantize feeds several outputs, not one class map");
  expect_rejected([] { internal::validate_semantic_segmentation(enabled(), route({}), false); },
                  "has no dequantize or cast postprocess", "a model without a postprocess");
  expect_rejected([&] { internal::validate_semantic_segmentation(enabled(), dequantize, true); },
                  "inference_terminal stops the model before its postprocess",
                  "an MLA-only terminal policy");
  expect_rejected(
      [&] {
        auto options = enabled();
        options.decode_type = BoxDecodeType::YoloV8;
        internal::validate_semantic_segmentation(options, dequantize, false);
      },
      "cannot be combined with a BoxDecode decode_type", "BoxDecode and the class-map decode");
  for (const auto& [width, height] :
       std::vector<std::pair<int, int>>{{640, 0}, {0, 480}, {-1, -1}}) {
    expect_rejected(
        [&] {
          auto options = enabled();
          options.semantic_segmentation.output_width = width;
          options.semantic_segmentation.output_height = height;
          internal::validate_semantic_segmentation(options, dequantize, false);
        },
        "(got " + std::to_string(width) + "x" + std::to_string(height) + ")",
        "an incomplete output size");
  }
}

// The constructor applies the same rules: a detection model's archive is rejected, an MLA-only
// terminal policy is rejected before its route is considered, and the option off changes nothing.
void model_construction() {
  const auto fixture = sima_test::make_strict_model_archive_fixture("semantic_segmentation", {},
                                                                    true, "yolo_v9c_seg", true);
  Model::Options plain;
  plain.preprocess.kind = InputKind::Tensor;
  Model model(fixture.tar_path, plain);
  require(model.info().selection.selected_post_kind != "resize_argmax",
          "semantic_segmentation off must keep the model's own postprocess");

  auto options = plain;
  options.semantic_segmentation.enable = true;
  expect_rejected([&] { Model rejected(fixture.tar_path, options); }, "",
                  "a YOLOv9-seg archive has no dense class-score postprocess");
  options.inference_terminal.mla_only = true;
  expect_rejected([&] { Model rejected(fixture.tar_path, options); },
                  "inference_terminal stops the model before its postprocess",
                  "semantic_segmentation with an MLA-only terminal policy");
}
} // namespace

RUN_TEST("unit_model_semantic_segmentation_test", ([] {
           route_rules();
           frame_geometry();
           model_construction();
         }));
