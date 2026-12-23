// The C++ programs of docs/develop-apps/development-workflow/match-by-capture-time.mdx, run with
// small tensors: the page's code blocks are the parts between the "docs" marks. Their Python
// twins are in python/tests/test_match_by_capture_time.py.

#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr std::int64_t kStart = 1'000'000'000;

std::int64_t at_ms(std::int64_t ms) {
  return kStart + ms * 1'000'000;
}

// docs: stamped
// The item, captured at `captured_ns` of the steady clock (CLOCK_MONOTONIC).
Tensor stamped(const Tensor& tensor, std::int64_t captured_ns, std::int64_t frame_id = -1) {
  Stamp stamp;
  stamp.frame_id = frame_id;
  stamp.source_time = {captured_ns, ClockId::Monotonic};
  return tensor.with_stamp(stamp);
}
// docs: end

Tensor filled(float value, std::vector<std::int64_t> shape) {
  std::size_t count = 1;
  for (const std::int64_t extent : shape) {
    count *= static_cast<std::size_t>(extent);
  }
  return Tensor::from_vector(std::vector<float>(count, value), std::move(shape), TensorMemory::CPU);
}

float value_of(const Tensor& tensor) {
  const auto map = tensor.storage->map(MapMode::Read);
  return *reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(map.data) +
                                         tensor.byte_offset);
}

void detections_and_points() {
  const Tensor boxes = filled(1, {100, 6});
  const Tensor points = filled(2, {1024, 3});
  const std::int64_t boxes_captured_ns = at_ms(100);
  const std::int64_t points_captured_ns = at_ms(112);

  // docs: first
  InputOptions boxes_input; // an Input of a match declares its shape
  boxes_input.shape = {100, 6};
  boxes_input.dtype = TensorDType::Float32;
  InputOptions points_input;
  points_input.shape = {1024, 3};
  points_input.dtype = TensorDType::Float32;

  const auto scene = nodes::Output("scene", {.match_within = 20ms});
  Graph app;
  app.connect(nodes::Input("objects", boxes_input), scene);
  app.connect(nodes::Input("cloud", points_input), scene);
  Run run = app.build();

  run.push("cloud", {stamped(points, points_captured_ns)});
  run.push("objects", {stamped(boxes, boxes_captured_ns)});

  const Result<TensorList> result = run.pull("scene", 1000ms);
  if (result) {
    const Tensor& objects = result["objects"];
    const Tensor& cloud = result["cloud"];
    const std::int64_t apart_ns =
        cloud.stamp().source_time.ns - objects.stamp().source_time.ns; // at most 20 ms
    std::cout << "the points are " << apart_ns / 1e6 << " ms younger\n";
  } else {
    std::cerr << result.error().message << "\n"; // which branch the pull waited for
  }
  // docs: end
  require(result.ok(), result.error().message);
  require(value_of(result["objects"]) == 1 && value_of(result["cloud"]) == 2, "by name");
  require(result["cloud"].stamp().source_time.ns == at_ms(112), "each has its own time");
  run.close();
}

void a_position_used_again() {
  InputOptions boxes_input;
  boxes_input.shape = {100, 6};
  boxes_input.dtype = TensorDType::Float32;
  const InputOptions points_input = boxes_input;
  InputOptions position_input = boxes_input;
  position_input.shape = {7};

  // docs: reuse
  const auto scene =
      nodes::Output("scene", {.match_within = 20ms, .reuse_last = {{"position", 500ms}}});
  Graph app;
  app.connect(nodes::Input("objects", boxes_input), scene);
  app.connect(nodes::Input("cloud", points_input), scene);
  app.connect(nodes::Input("position", position_input), scene);
  // docs: end
  Run run = app.build();
  require(run.push("position", {stamped(filled(7, {7}), at_ms(0))}), "push");
  for (const std::int64_t ms : {100, 200}) {
    require(run.push("objects", {stamped(filled(1, {100, 6}), at_ms(ms))}), "push");
    require(run.push("cloud", {stamped(filled(2, {100, 6}), at_ms(ms + 5))}), "push");
    const Result<TensorList> result = run.pull("scene", 5000ms);
    require(result.ok(), result.error().message);
    require(value_of(result["position"]) == 7, "the last position is used again");
  }
  run.close();
}

void the_newest_stereo_pair() {
  InputOptions image_input;
  image_input.shape = {4, 4, 1};
  image_input.dtype = TensorDType::Float32;

  // docs: newest
  OutputOptions newest = OutputOptions::Latest();
  newest.match_within = 5ms;
  const auto stereo = nodes::Output("stereo", newest);

  Graph app;
  app.connect(nodes::Input("left", image_input), stereo);
  app.connect(nodes::Input("right", image_input), stereo);
  Run run = app.build();
  // docs: end
  for (std::int64_t k = 1; k <= 3; ++k) {
    require(run.push("left", {stamped(filled(1, {4, 4, 1}), at_ms(33 * k), k)}), "push");
    require(run.push("right", {stamped(filled(2, {4, 4, 1}), at_ms(33 * k + 1), k)}), "push");
  }
  std::int64_t frame = 0;
  while (frame != 3) {
    const Result<TensorList> pair = run.pull("stereo", 5000ms);
    require(pair.ok(), pair.error().message);
    require(pair["left"].stamp().frame_id == pair["right"].stamp().frame_id, "one pair");
    require(pair["left"].stamp().frame_id > frame, "never an older pair");
    frame = pair["left"].stamp().frame_id;
  }
  run.close();
}

// Builds `app` and pulls a scene with points captured now; or its build's error is that there is no
// such camera.
void camera_is_there_or_not(Graph& app) {
  try {
    Run run = app.build();
    Result<TensorList> scene = run.pull("scene", 0ms);
    for (int k = 0; k < 200 && !scene; ++k) {
      const auto now = std::chrono::steady_clock::now().time_since_epoch();
      require(
          run.push("cloud", {stamped(filled(2, {1024, 3}), std::chrono::nanoseconds(now).count())}),
          "push");
      scene = run.pull("scene", 50ms);
    }
    require(scene.ok(), scene.error().message);
    require(scene["frames"].is_nv12(), "the camera's frame");
  } catch (const NeatError& error) {
    require(error.report().error_code == error_codes::kCameraNotFound, error.what());
  }
}

// The camera, the detections of each frame and the pushed points: of "cam0", first with a
// detector behind it (when this program is given a YOLOv8 package), then its frames alone.
// A board without that camera answers the build with the camera's own error.
void a_camera_and_its_model(const char* package) {
  InputOptions points_input;
  points_input.shape = {1024, 3};
  points_input.dtype = TensorDType::Float32;
  if (package) {
    Model::Options options;
    options.preprocess.kind = InputKind::Image;
    options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
    options.decode_type = BoxDecodeType::YoloV8;
    options.score_threshold = 0.5F;
    options.top_k = 100;
    const Model detector(package, options);

    // docs: camera
    CameraInputOptions camera_options;
    camera_options.camera_name = "cam0";
    const auto camera = nodes::CameraInput(camera_options);

    const auto frames = nodes::Output("frames"); // names the branch
    const auto objects = nodes::Output("objects");
    const auto scene = nodes::Output("scene", {.match_within = 50ms});

    Graph app;
    app.connect(camera, frames).connect(frames, scene);
    app.connect(camera, detector).connect(detector, objects).connect(objects, scene);
    app.connect(nodes::Input("cloud", points_input), scene);
    // docs: end
    camera_is_there_or_not(app);
  }
  CameraInputOptions camera_options;
  camera_options.camera_name = "cam0";
  const auto frames = nodes::Output("frames");
  const auto scene = nodes::Output("scene", {.match_within = 20ms});
  Graph app;
  app.connect(nodes::CameraInput(camera_options), frames).connect(frames, scene);
  app.connect(nodes::Input("cloud", points_input), scene);
  camera_is_there_or_not(app);
}

Tensor image(double value) {
  return Tensor::from_cv_mat(cv::Mat(480, 640, CV_8UC3, cv::Scalar::all(value)),
                             ImageSpec::PixelFormat::BGR, TensorMemory::DSP);
}

Model detector_of(const char* package) {
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.color_convert.input_format = PreprocessColorFormat::BGR;
  options.decode_type = BoxDecodeType::YoloV8;
  options.score_threshold = 0.5F;
  options.top_k = 100;
  return Model(package, options);
}

void pushed_frames_and_their_model(const char* package) {
  const Model detector = detector_of(package);
  const Tensor frame = image(7);
  const std::int64_t captured_ns = at_ms(100);

  // docs: pushed
  InputOptions image_input; // every frame has this size
  image_input.payload_type = PayloadType::Image;
  image_input.format = FormatTag::BGR;
  image_input.width = 640;
  image_input.height = 480;
  image_input.depth = 3;

  const auto image = nodes::Input("image", image_input);
  const auto objects = nodes::Output("objects");
  const auto scene = nodes::Output("scene", {.match_within = 0ms});

  Graph app;
  app.connect(image, scene);
  app.connect(image, detector).connect(detector, objects).connect(objects, scene);
  Run run = app.build();

  run.push("image", {stamped(frame, captured_ns)});
  const Result<TensorList> result = run.pull("scene", 1000ms);
  // docs: end
  require(result.ok(), result.error().message);
  require(result["image"].copy_payload_bytes().front() == 7, "the frame");
  require(result["objects"].stamp().source_time.ns == captured_ns, "its result");
  run.close();
}

// The complete example of docs/develop-apps/development-workflow/graph.mdx.
void branching_and_merging(const char* package) {
  const Model model = detector_of(package);
  const Tensor image_tensor = image(7);

  // docs: branching
  simaai::neat::InputOptions image_options;
  image_options.payload_type = simaai::neat::PayloadType::Image;
  image_options.format = simaai::neat::FormatTag::BGR;
  image_options.width = 640;
  image_options.height = 480;
  image_options.depth = 3;
  auto image_input = simaai::neat::nodes::Input("image_input", image_options);

  simaai::neat::Graph image_input_graph("image_input_graph");
  image_input_graph.connect(image_input, simaai::neat::nodes::Output("model_image"));
  image_input_graph.connect(image_input, simaai::neat::nodes::Output("original_image"));

  simaai::neat::Graph model_inference_graph("model_inference_graph");
  model_inference_graph.add(simaai::neat::nodes::Input("model_image"));
  model_inference_graph.add(model);
  model_inference_graph.add(simaai::neat::nodes::Output("bbox"));

  simaai::neat::OutputOptions render_options;
  render_options.match_within = std::chrono::milliseconds(0);
  auto render_inputs = simaai::neat::nodes::Output("render_inputs", render_options);

  simaai::neat::Graph render_graph("render_graph");
  render_graph.connect(simaai::neat::nodes::Input("original_image"), render_inputs);
  render_graph.connect(simaai::neat::nodes::Input("bbox"), render_inputs);

  simaai::neat::Graph app("app");
  app.connect(image_input_graph, model_inference_graph);
  app.connect(image_input_graph, render_graph);
  app.connect(model_inference_graph, render_graph);

  auto run = app.build();

  simaai::neat::Stamp stamp;
  stamp.frame_id = 0;
  stamp.source_time = {
      std::chrono::nanoseconds(std::chrono::steady_clock::now().time_since_epoch()).count(),
      simaai::neat::ClockId::Monotonic};
  run.push("image_input", {image_tensor.with_stamp(stamp)});

  auto inputs = run.pull("render_inputs", std::chrono::milliseconds(-1)); // -1: no time limit
  if (inputs) {
    const auto& original_image = inputs["original_image"];
    const auto& bbox = inputs["bbox"];
    // docs: end
    require(original_image.stamp().frame_id == 0 && bbox.stamp().frame_id == 0, "one frame's");
  }
  require(inputs.ok(), inputs.error().message);
  run.close();
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_match_examples_test", ([] {
                   require(sima_test::on_dataflow(), "run with --backend=dataflow");
                   detections_and_points();
                   a_position_used_again();
                   the_newest_stereo_pair();
                   const char* const package = std::getenv("SIMA_YOLO_TAR");
                   a_camera_and_its_model(package);
                   if (package) {
                     pushed_frames_and_their_model(package);
                     branching_and_merging(package);
                   }
                 }));
