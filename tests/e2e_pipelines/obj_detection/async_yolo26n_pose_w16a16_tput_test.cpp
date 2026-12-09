/**
 * Canonical Model -> Preprocess -> Infer -> BoxDecode pose integration smoke.
 * The MPK is the only source of model contracts. Unlike the retired fixture,
 * this test never loads archive plugin JSON or assembles ProcessCVU pipelines.
 * Numerical decoder oracles live in Kernels; this test checks public payload
 * alignment, repeated async delivery and nonempty image-driven pose output,
 * and that YOLO26n pose w16a16 sustains its throughput with frames in flight.
 */
#include "gst/GstInit.h"
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/groups/ModelGroups.h"
#include "nodes/io/Input.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "pipeline/DetectionTypes.h"
#include "pipeline/Graph.h"
#include "e2e_pipelines/e2e_utils.h"
#include "e2e_pipelines/obj_detection/yolov8_test_utils.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

namespace {
// The Model Browser lists about 235 FPS for yolo26n_pose w16a16 on Modalix; 200 leaves margin.
constexpr int kTimedOutputs = 500;
constexpr int kInFlight = 4;
constexpr double kMinFps = 200.0;
// A visible keypoint may sit just outside its box, for example a raised hand, so allow this
// fraction of the box size on each side. On people.jpg the worst visible keypoint lies 0.06 box
// sizes outside; keypoints swapped x/y, paired with the next box or left in letterbox space lie
// 2.2 or more outside.
constexpr float kKeypointBoxMargin = 0.25f;

// Every visible keypoint of a detection must lie in that detection's own box, grown by the
// margin. This catches keypoints mapped back with the wrong letterbox offset or scale, swapped
// x and y, or paired with another person's box, none of which change shapes or visibility.
void check_keypoints_in_boxes(const simaai::neat::PoseDecodeTensors& pose) {
  const auto box_bytes = pose.boxes.copy_payload_bytes();
  const auto point_bytes = pose.keypoints.copy_payload_bytes();
  std::vector<float> boxes(box_bytes.size() / sizeof(float));
  std::vector<float> points(point_bytes.size() / sizeof(float));
  std::memcpy(boxes.data(), box_bytes.data(), box_bytes.size());
  std::memcpy(points.data(), point_bytes.data(), point_bytes.size());
  const std::size_t count = boxes.size() / 6;
  std::size_t checked = 0;
  for (std::size_t n = 0; n < count; ++n) {
    const float* box = &boxes[n * 6];
    const float mx = kKeypointBoxMargin * (box[2] - box[0]);
    const float my = kKeypointBoxMargin * (box[3] - box[1]);
    for (std::size_t k = 0; k < 17; ++k) {
      const float* point = &points[(n * 17 + k) * 3];
      if (point[2] <= 0.5f)
        continue;
      ++checked;
      const bool inside = point[0] >= box[0] - mx && point[0] <= box[2] + mx &&
                          point[1] >= box[1] - my && point[1] <= box[3] + my;
      if (!inside)
        throw std::runtime_error("visible keypoint " + std::to_string(k) + " of detection " +
                                 std::to_string(n) + " at (" + std::to_string(point[0]) + "," +
                                 std::to_string(point[1]) + ") lies outside its box (" +
                                 std::to_string(box[0]) + "," + std::to_string(box[1]) + ")-(" +
                                 std::to_string(box[2]) + "," + std::to_string(box[3]) + ")");
    }
  }
  require(checked > 0, "people image must produce visible keypoints to check against boxes");
  std::cout << "YOLO26N_POSE detections=" << count << " visible_keypoints_in_box=" << checked
            << '\n';
}
} // namespace

int main(int argc, char** argv) {
  try {
    namespace fs = std::filesystem;
    using namespace simaai::neat;
    const fs::path root = argc > 1 ? argv[1] : fs::current_path();
    // CI prepares the Model Browser yolo26n_pose w16a16 MPK (tools/ci/partition_devkit_e2e.py).
    const char* configured = std::getenv("SIMA_YOLO26N_POSE_TAR");
    const fs::path archive = configured && *configured ? fs::path(configured) : fs::path();
    std::error_code ec;
    if (archive.empty() || !fs::is_regular_file(archive, ec) || fs::file_size(archive, ec) == 0)
      return fail_test("YOLO26n pose MPK is missing or empty: '" + archive.string() +
                       "'. Set SIMA_YOLO26N_POSE_TAR to the yolo26n_pose_w16a16_mpk.tar.gz from "
                       "'sima-cli models download --id yolo26n_pose --variant w16a16', or run "
                       "scripts/ci/prepare_model_browser_fixture.py --id yolo26n_pose --variant "
                       "w16a16 --output <dir>");
    const auto image = sima_yolov8_test::load_people_image_or_skip(root);
    Model::Options options;
    options.preprocess.kind = InputKind::Image;
    options.preprocess.enable = AutoFlag::On;
    // YOLO packages expect pixels scaled to [0, 1]. Without the preset normalization stays off and
    // the model reports hundreds of score-1.0 people on the snow and trees of people.jpg.
    options.preprocess.preset = NormalizePreset::COCO_YOLO;
    options.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
    options.decode_type = BoxDecodeType::YoloV26Pose;
    options.score_threshold = 0.25f;
    options.nms_iou_threshold = 0.5f;
    options.top_k = 100;
    Model model(archive.string(), options);
    Graph graph;
    graph.add(nodes::Input());
    graph.add(nodes::groups::Preprocess(model));
    graph.add(nodes::groups::Infer(model));
    graph.add(nodes::SimaBoxDecode(model, BoxDecodeType::YoloV26Pose, 0.25, 0.5, 100));
    graph.add(nodes::Output());
    // Separate in-flight DMA allocations avoid same-buffer ownership contention.
    gst_init_once();
    std::vector<TensorList> inputs;
    for (int i = 0; i < kInFlight; ++i)
      inputs.push_back(
          TensorList{Tensor::from_cv_mat(image, ImageSpec::PixelFormat::BGR, TensorMemory::DSP)});
    RunOptions run_options;
    run_options.queue_depth = kInFlight;
    auto run = graph.build(inputs.front(), run_options);
    const auto validate = [&](const TensorList& output) {
      const auto decoded = decode_pose(output, image.cols, image.rows, 100, true);
      require(decoded.size() == 1, "pose route must publish one wire tensor");
      const auto& pose = decoded.front();
      require(pose.boxes.shape.size() == 2 && pose.boxes.shape[0] > 0 && pose.boxes.shape[1] == 6,
              "people image must produce nonempty pose boxes");
      require(pose.keypoints.shape == std::vector<int64_t>{pose.boxes.shape[0], 17, 3},
              "pose boxes and keypoints must remain aligned");
      const auto bytes = pose.keypoints.copy_payload_bytes();
      std::vector<float> values(bytes.size() / sizeof(float));
      std::memcpy(values.data(), bytes.data(), bytes.size());
      bool visible = false;
      for (std::size_t i = 0; i < values.size(); i += 3) {
        require(std::isfinite(values[i]) && std::isfinite(values[i + 1]) &&
                    std::isfinite(values[i + 2]),
                "pose output must be finite");
        require(values[i + 2] >= 0 && values[i + 2] <= 1, "pose visibility must be a probability");
        visible |= values[i + 2] > 0.5f;
      }
      require(visible, "people image must produce visible keypoints, not untouched zero output");
    };
    require(run.push(inputs.front()), "pose metadata input was rejected");
    const auto sample = run.pull(30000);
    require(sample && sample->format == kDetectionFormatBboxPose &&
                sample->payload_tag == kDetectionFormatBboxPose,
            "sample format and payload tag must identify the published pose wire");
    const auto tensors = tensors_from_sample(*sample);
    require(tensors.size() == 1 && read_detection_format(tensors.front()) == sample->format,
            "tensor and frame must advertise the same pose wire");
    validate(tensors);
    check_keypoints_in_boxes(decode_pose(tensors, image.cols, image.rows, 100, true).front());
    for (int i = 0; i < 8; ++i)
      validate(run.run(inputs[i % kInFlight], 30000));
    // Keep kInFlight frames queued: one push after each pull, so the pipeline never drains.
    const auto start = std::chrono::steady_clock::now();
    int pushed = 0;
    for (; pushed < kInFlight; ++pushed)
      require(run.push(inputs[pushed % kInFlight]), "async pose input was rejected");
    for (int pulled = 0; pulled < kTimedOutputs; ++pulled) {
      validate(run.pull_tensors(30000));
      if (pushed < kTimedOutputs) {
        require(run.push(inputs[pushed % kInFlight]), "async pose input was rejected");
        ++pushed;
      }
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double fps = seconds > 0 ? kTimedOutputs / seconds : 0;
    std::cout << "YOLO26N_POSE outputs=" << kTimedOutputs << " fps=" << fps << '\n';
    require(fps >= kMinFps, "YOLO26n pose w16a16 must sustain at least 200 FPS");
    return 0;
  } catch (const SkipTest& error) {
    return skip_long_test(error.what());
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
