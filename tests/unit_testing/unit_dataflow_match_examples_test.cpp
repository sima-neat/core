// The C++ programs of docs/develop-apps/development-workflow/match-by-capture-time.mdx, run with
// small tensors: the page's code blocks are the parts between the "docs" marks. Their Python
// twins are in python/tests/test_match_by_capture_time.py.

#include "nodes/common/Output.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/Result.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <cstdint>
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

// A camera as a branch: composed here, and refused by build() for now.
void a_camera_is_not_carried_yet() {
  CameraInputOptions camera;
  camera.camera_name = "cam0";
  InputOptions points_input;
  points_input.shape = {1024, 3};
  points_input.dtype = TensorDType::Float32;
  const auto scene = nodes::Output("scene", {.match_within = 20ms});
  const auto frames = nodes::Output("frames");
  Graph app;
  app.connect(nodes::CameraInput(camera), frames);
  app.connect(frames, scene);
  app.connect(nodes::Input("cloud", points_input), scene);
  require_neat_error(
      [&] { (void)app.build(); }, "misconfig.pipeline_shape",
      "branch \"frames\" of Output \"scene\" is not carried by the Dataflow backend");
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_match_examples_test", ([] {
                   require(sima_test::on_dataflow(), "run with --backend=dataflow");
                   detections_and_points();
                   a_position_used_again();
                   the_newest_stereo_pair();
                   a_camera_is_not_carried_yet();
                 }));
