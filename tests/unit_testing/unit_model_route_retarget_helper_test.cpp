#include "model/Model.h"
#include "model/internal/ModelInternal.h"
#include "model/internal/ModelRouteRetarget.h"
#include "model_archive_fixture_utils.h"
#include "nodes/groups/ModelGroups.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "nodes/sima/Preproc.h"
#include "pipeline/internal/contract/CompiledNodeContract.h"
#include "pipeline/internal/sima/PreprocFrameAdapter.h"
#include "pipeline/BoxDecodeType.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"
#include "test_main.h"

#include <algorithm>
#include <filesystem>

namespace {

sima_test::ModelArchiveFixture make_quanttess_detessdequant_fixture(const std::string& tag) {
  return sima_test::make_strict_model_archive_fixture(tag,
                                                      {
                                                          {"etc/pipeline_sequence.json",
                                                           R"json({
  "pipelines": [{
    "sequence": [
      {
        "sequence_id": 1,
        "name": "quanttess_0",
        "pluginId": "processcvu",
        "configPath": "0_quanttess.json",
        "processor": "CVU",
        "kernel": "quanttess",
        "input": "decoder"
      },
      {
        "sequence_id": 2,
        "name": "mla_0",
        "pluginId": "processmla",
        "configPath": "0_process_mla.json",
        "processor": "MLA",
        "kernel": "infer",
        "input": "quanttess_0"
      },
      {
        "sequence_id": 3,
        "name": "detessdequant_0",
        "pluginId": "processcvu",
        "configPath": "0_postproc.json",
        "processor": "CVU",
        "kernel": "detessdequant",
        "input": "mla_0"
      }
    ]
  }]
})json"},
                                                          {"etc/0_quanttess.json",
                                                           R"json({
  "node_name": "quanttess_0",
  "input_width": 640,
  "input_height": 640,
  "input_depth": 3
})json"},
                                                          {"etc/0_process_mla.json",
                                                           R"json({
  "node_name": "mla_0",
  "input_buffers": [{"name": "quanttess_0"}],
  "input_format": ["EV81_INT8"],
  "data_type": ["EV81_INT8"],
  "input_width": [640],
  "input_height": [640],
  "input_depth": [3],
  "output_width": [80],
  "output_height": [80],
  "output_depth": [6]
})json"},
                                                          {"etc/0_postproc.json",
                                                           R"json({
  "node_name": "detessdequant_0",
  "num_in_tensor": 1,
  "out_data_type": "FP32",
  "input_width": [80],
  "input_height": [80],
  "input_depth": [6]
})json"},
                                                      },
                                                      true, "yolo_v9c_seg",
                                                      /*include_topology_artifacts=*/true);
}

class ManualPostProbeNode final : public simaai::neat::Node,
                                  public simaai::neat::internal::ModelLineageProvider {
public:
  explicit ManualPostProbeNode(
      std::shared_ptr<const simaai::neat::internal::ModelLineageBinding> binding)
      : binding_(std::move(binding)) {}

  std::string kind() const override {
    return "ManualPostProbe";
  }

  std::string backend_fragment(int /*node_index*/) const override {
    return "";
  }

  std::vector<std::string> element_names(int /*node_index*/) const override {
    return {"manual_post_probe"};
  }

  simaai::neat::NodeCapsBehavior caps_behavior() const override {
    return simaai::neat::NodeCapsBehavior::Static;
  }

  const simaai::neat::internal::ModelLineageBinding* model_lineage_binding() const override {
    return binding_.get();
  }

private:
  std::shared_ptr<const simaai::neat::internal::ModelLineageBinding> binding_;
};

} // namespace

RUN_TEST(
    "unit_model_route_retarget_helper_test", ([] {
      using namespace simaai::neat;

      const auto fixture = make_quanttess_detessdequant_fixture("model_route_retarget_boxdecode");

      Model model(fixture.tar_path);

      require(internal::ModelAccess::resolved_post_kind(model) ==
                  internal::PostRouteStageKind::DetessDequant,
              "fixture should start on detessdequant route");

      const auto base_binding = internal::make_model_lineage_binding(
          model, internal::ModelLineageStageRole::ManualPost,
          internal::RequestedPostRouteKind::BoxDecode, "SimaBoxDecode");
      auto probe_binding = std::make_shared<internal::ModelLineageBinding>(*base_binding);
      probe_binding->base_options.decode_type = BoxDecodeType::YoloV8Seg;

      bool changed = false;
      std::string err;
      auto effective = internal::build_effective_model_for_requested_post(
          *base_binding, BoxDecodeType::YoloV8Seg, &changed, &err);
      require(effective != nullptr, "retarget helper should produce an effective model");
      require(err.empty(), "retarget helper should not emit an error");
      require(changed, "retarget helper should report a changed model");
      require(internal::ModelAccess::resolved_post_kind(*effective) ==
                  internal::PostRouteStageKind::BoxDecode,
              "retargeted model should resolve to boxdecode");
      const auto effective_options = internal::ModelAccess::options(*effective);
      require(effective_options.inference_terminal.mla_only,
              "model-bound boxdecode should terminate the model fragment at the last MLA");
      require(!effective_options.inference_terminal.last_stage_index.has_value() &&
                  !effective_options.inference_terminal.last_stage_name.has_value() &&
                  !effective_options.inference_terminal.last_plugin_id.has_value() &&
                  !effective_options.inference_terminal.last_processor.has_value(),
              "model-bound boxdecode should have one exact terminal authority");

      const auto compiled =
          internal::ModelAccess::build_boxdecode_stage_contract(*effective, false);
      require(compiled.payload.decode_type == BoxDecodeType::YoloV8Seg,
              "explicit retarget should use the MPK-derived segmentation BoxDecode contract");

      auto asserted_boxdecode = nodes::SimaBoxDecode(
          *effective, BoxDecodeType::YoloV8Seg, 0.25, 0.45, 100, "retarget_boxdecode", std::nullopt,
          std::nullopt, 1920, 1080, 640, 640, ResizeMode::Stretch);
      const auto* asserted_before = dynamic_cast<const SimaBoxDecode*>(asserted_boxdecode.get());
      require(asserted_before != nullptr, "manual post must remain a BoxDecode Node");
      const auto retargeted = asserted_before->retargeted_for_model_internal(*effective);
      const auto* asserted_after = dynamic_cast<const SimaBoxDecode*>(retargeted.get());
      require(asserted_after != nullptr, "retarget must preserve the BoxDecode Node");
      // These are Node options, not serialized GStreamer properties. Compare
      // both Nodes to the request so two equally wrong values cannot pass.
      for (const auto* node : {asserted_before, asserted_after}) {
        require(node->original_width_internal() == 1920 && node->original_height_internal() == 1080,
                "retarget must preserve explicit original image dimensions");
        require(node->model_width_internal() == 640 && node->model_height_internal() == 640,
                "retarget must preserve explicit model dimensions");
        require(node->resize_mode_override_internal() == ResizeMode::Stretch,
                "retarget must preserve the explicit stretch assertion");
        require(node->detection_threshold_internal() == 0.25 &&
                    node->nms_iou_threshold_internal() == 0.45 && node->top_k_internal() == 100,
                "retarget must preserve detection options");
        const auto meta = node->preprocess_meta_requirement();
        require(!meta || std::find(meta->required_fields.begin(), meta->required_fields.end(),
                                   "preproc_resize_mode") == meta->required_fields.end(),
                "explicit resize provenance must not require per-frame resize metadata");
      }

      // Cover the route that exposed the product bug: the Model already selected BoxDecode,
      // so no post-kind retarget was needed, but its infer fragment still rendered the MPK
      // dequant/detess tail.  Materialization must still rebuild it with the exact last-MLA
      // terminal rather than returning the untrimmed model.
      Model::Options already_boxdecode_options;
      already_boxdecode_options.decode_type = BoxDecodeType::YoloV8Seg;
      Model already_boxdecode(fixture.tar_path, already_boxdecode_options);
      require(internal::ModelAccess::resolved_post_kind(already_boxdecode) ==
                  internal::PostRouteStageKind::BoxDecode,
              "explicit decode type should preselect the boxdecode route");
      const auto already_binding = internal::make_model_lineage_binding(
          already_boxdecode, internal::ModelLineageStageRole::ManualPost,
          internal::RequestedPostRouteKind::BoxDecode, "SimaBoxDecode");
      changed = false;
      err.clear();
      auto already_effective = internal::build_effective_model_for_requested_post(
          *already_binding, BoxDecodeType::YoloV8Seg, &changed, &err);
      require(already_effective != nullptr && err.empty(),
              "already-selected boxdecode route should materialize cleanly");
      require(changed, "already-selected boxdecode route should still acquire the MLA terminal");
      require(internal::ModelAccess::options(*already_effective).inference_terminal.mla_only,
              "already-selected boxdecode route should stop before the MPK post tail");

      // A manual post request reconstructs model preprocessing. Preserve the
      // camera interpretation supplied outside Model::Options on that route.
      Model::Options raw_options;
      raw_options.preprocess.kind = InputKind::Image;
      raw_options.preprocess.enable = AutoFlag::On;
      raw_options.preprocess.color_convert.input_format = PreprocessColorFormat::YUYV;
      raw_options.preprocess.input_max_width = 1280;
      raw_options.preprocess.input_max_height = 720;
      raw_options.decode_type = BoxDecodeType::YoloV8Seg;
      Model raw_model(fixture.tar_path, raw_options);
      ImageColorOptions raw_color;
      raw_color.matrix = ImageColorMatrix::Bt709;
      raw_color.range = ImageYuvRange::Limited;
      PreprocOptions authored_options(raw_model);
      authored_options.input_color = raw_color;
      auto authored = nodes::Preproc(authored_options);
      const auto raw_binding = internal::make_model_lineage_binding(
          raw_model, internal::ModelLineageStageRole::ManualPost,
          internal::RequestedPostRouteKind::BoxDecode, "SimaBoxDecode");
      const auto rebuilt_nodes = session_build_materialize_model_bound_nodes(
          {authored, std::make_shared<ManualPostProbeNode>(raw_binding)}, true);
      const auto rebuilt_pre =
          std::find_if(rebuilt_nodes.begin(), rebuilt_nodes.end(),
                       [](const auto& node) { return dynamic_cast<const Preproc*>(node.get()); });
      require(rebuilt_pre != rebuilt_nodes.end() && rebuilt_pre->get() != authored.get(),
              "regression must exercise actual preprocessing replacement");
      const auto* pre = static_cast<const Preproc*>(rebuilt_pre->get());
      const auto& color = pre->options().input_color;
      require(color && color->matrix == ImageColorMatrix::Bt709 &&
                  color->range == ImageYuvRange::Limited &&
                  color->input_siting == raw_color.input_siting,
              "model retarget lost negotiated YUYV interpretation");
      // A seeded YUYV Input in front of the Preproc takes the format-checked path and keeps the
      // authored color too.
      InputOptions yuyv_input;
      yuyv_input.payload_type = PayloadType::Image;
      yuyv_input.format = "YUY2";
      yuyv_input.width = 640;
      yuyv_input.height = 480;
      const auto seeded_nodes = session_build_materialize_model_bound_nodes(
          {nodes::Input(yuyv_input), authored, std::make_shared<ManualPostProbeNode>(raw_binding)},
          true, &yuyv_input);
      const auto seeded_pre =
          std::find_if(seeded_nodes.begin(), seeded_nodes.end(),
                       [](const auto& node) { return dynamic_cast<const Preproc*>(node.get()); });
      require(seeded_pre != seeded_nodes.end() && seeded_pre->get() != authored.get() &&
                  static_cast<const Preproc*>(seeded_pre->get())->options().input_color &&
                  static_cast<const Preproc*>(seeded_pre->get())->options().input_color->range ==
                      ImageYuvRange::Limited,
              "seeded YUYV Input must pass the format check and keep the authored color");
      CompiledNodeContract raw_compiled;
      require(pre->compile_node_contract({}, &raw_compiled, &err), err);
      require(raw_compiled.processcvu && raw_compiled.processcvu->payload.input_color &&
                  raw_compiled.processcvu->payload.input_color->range == ImageYuvRange::Limited,
              "retargeted executable contract must carry the authored color");
      // Without input_color the contract carries none, so preparation rejects YUYV input.
      CompiledNodeContract uncolored;
      require(Preproc(PreprocOptions(raw_model)).compile_node_contract({}, &uncolored, &err) &&
                  uncolored.processcvu && !uncolored.processcvu->payload.input_color,
              "YUYV Preproc without input_color must not acquire a color");
      const auto unchecked =
          pipeline_internal::sima::kernel_lowering::PreprocFrameAdapter::check_policy(
              uncolored.processcvu->payload);
      const auto* rejected = std::get_if<simaai::scheduler::client::Error>(&unchecked);
      require(rejected &&
                  rejected->message.find("YUYV requires explicit input color") != std::string::npos,
              "YUYV Preproc without input_color must fail preparation");

      std::vector<std::shared_ptr<Node>> nodes;
      nodes.push_back(std::make_shared<ManualPostProbeNode>(probe_binding));

      bool threw_conflict = false;
      try {
        std::vector<std::shared_ptr<Node>> conflicting = nodes;
        conflicting.push_back(std::make_shared<ManualPostProbeNode>(probe_binding));
        (void)session_build_materialize_model_bound_nodes(conflicting, true);
      } catch (const std::exception&) {
        threw_conflict = true;
      }
      require(threw_conflict, "multiple manual post nodes on one model lineage should be rejected");
    }));
