// The results of a Model behind a pushed Input as branches of a match by capture time, on the
// public API of the Dataflow backend. A YOLOv8 package and the devices it runs on: an end-to-end
// test, which fails without one.
//
//   each frame        beside its own result, limit 0: BGR, RGB and NV12 frames, the Model's tensor
//   nothing lost      200 frames as fast as push() takes them, and with a cloud pushed in turn
//   Models            two behind one Input, their own Outputs beside the match; no match at all
//   latency           an Output of the frames and one behind the Model count it from the push
//   attributes        Sample::attributes of the frame on its results, in a match and beside it
//   results           OutputMemory::Owned; no writing into a branch
//   a Combine         ByFrame and ByPts: of one Input whose numbers repeat and go back, and of two
//                     Inputs pushed in another order, with Models; under a full Output
//   ends              close_input() after the last results; stop() under a waiting push
//   refused           a frame of another size; an Input that declares another format

#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/Result.h"
#include "asset_utils.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

constexpr auto kSoon = 20000ms; // for an item that is on its way
constexpr int kWidth = 640;
constexpr int kHeight = 480;
constexpr std::int64_t kPeriodNs = 33'000'000;

std::string package;

Model detector(PreprocessColorFormat format) {
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.color_convert.input_format = format;
  options.decode_type = BoxDecodeType::YoloV8;
  options.score_threshold = 0.5F;
  options.top_k = 100;
  return Model(package, options);
}

InputOptions frames_input(FormatTag format) {
  InputOptions input;
  input.payload_type = PayloadType::Image;
  input.format = format;
  input.width = kWidth;
  input.height = kHeight;
  input.depth = format == FormatTag::NV12 ? 1 : 3;
  return input;
}

RunOptions options(int queue_depth = 4) {
  RunOptions run;
  run.queue_depth = queue_depth;
  run.overflow_policy = OverflowPolicy::Block;
  return run;
}

Tensor stamped(const Tensor& tensor, std::int64_t k, std::int64_t offset_ns = 0) {
  Stamp stamp;
  stamp.frame_id = k;
  stamp.source_time = {1'000'000'000 + k * kPeriodNs + offset_ns, ClockId::Monotonic};
  return tensor.with_stamp(stamp);
}

std::uint8_t value_of(std::int64_t k) {
  return static_cast<std::uint8_t>(k % 251);
}

// Frame k: every byte has its value.
Tensor frame(std::int64_t k, ImageSpec::PixelFormat format = ImageSpec::PixelFormat::BGR,
             int width = kWidth, int height = kHeight) {
  const double value = value_of(k);
  const bool planes = format == ImageSpec::PixelFormat::NV12;
  const cv::Mat image(planes ? height * 3 / 2 : height, width, planes ? CV_8UC1 : CV_8UC3,
                      cv::Scalar::all(value));
  if (!planes) {
    return stamped(Tensor::from_cv_mat(image, format, TensorMemory::DSP), k);
  }
  Tensor tensor = Tensor::from_vector(
      std::vector<std::uint8_t>(image.begin<std::uint8_t>(), image.end<std::uint8_t>()),
      {height * 3 / 2, width}, TensorMemory::DSP);
  tensor.shape = {height, width};
  tensor.strides_bytes = {width, 1};
  tensor.layout = TensorLayout::HW;
  tensor.semantic.image = ImageSpec{format, ""};
  for (const PlaneRole role : {PlaneRole::Y, PlaneRole::UV}) {
    Plane plane;
    plane.role = role;
    plane.shape = {role == PlaneRole::Y ? height : height / 2, width};
    plane.strides_bytes = {width, 1};
    plane.byte_offset = role == PlaneRole::Y ? 0 : std::int64_t{height} * width;
    tensor.planes.push_back(plane);
  }
  return stamped(tensor, k);
}

Tensor points(std::int64_t k) {
  return stamped(
      Tensor::from_vector(std::vector<float>(12, static_cast<float>(k)), {4, 3}, TensorMemory::CPU),
      k, 10'000'000);
}

InputOptions points_input() {
  InputOptions input;
  input.shape = {4, 3};
  input.dtype = TensorDType::Float32;
  return input;
}

void push(Run& run, const std::string& input, const Tensor& tensor) {
  require(run.push(input, {tensor}), "push(\"" + input + "\"): " + run.last_error());
}

// An Input that goes to Output "scene" itself and through its Model.
Graph scene_of(const std::shared_ptr<Node>& input, const Model& model, OutputOptions scene,
               const std::shared_ptr<Node>& cloud = nullptr) {
  const auto objects = nodes::Output("objects");
  const auto output = nodes::Output("scene", std::move(scene));
  Graph app;
  app.connect(input, output).connect(input, model).connect(model, objects).connect(objects, output);
  if (cloud) {
    app.connect(cloud, output);
  }
  return app;
}

// Item k of every branch of `result`, and the bytes of the frame as they were pushed.
void require_item(const Result<TensorList>& result, std::int64_t k, const std::string& what) {
  require(result.ok(), what + " " + std::to_string(k) + ": " + result.error().message);
  for (const Tensor& tensor : *result) {
    require(tensor.stamp().frame_id == k, what + ": expected item " + std::to_string(k) + ", got " +
                                              std::to_string(tensor.stamp().frame_id));
  }
}

bool not_writable(const Tensor& tensor) {
  try {
    return tensor.map(MapMode::Write).data == nullptr;
  } catch (const std::runtime_error& error) {
    return std::string(error.what()) == "Tensor::map: tensor is read-only";
  }
}

void require_frame(const Tensor& tensor, std::int64_t k, const std::vector<std::int64_t>& shape,
                   const std::string& what) {
  require(tensor.shape == shape, what + ": the frame's own shape");
  const std::vector<std::uint8_t> bytes = tensor.copy_payload_bytes();
  require(!bytes.empty() && bytes.front() == value_of(k) && bytes.back() == value_of(k),
          what + ": the pushed bytes");
}

// `count` items pushed by `push_one` on a thread of their own, then close_input().
class Pushes {
public:
  Pushes(Run& run, std::int64_t count, std::function<void(std::int64_t)> push_one)
      : thread_([this, &run, count, push_one = std::move(push_one)] {
          try {
            for (std::int64_t k = 0; k < count; ++k) {
              push_one(k);
            }
            run.close_input();
          } catch (const std::exception& error) {
            failed_ = error.what();
          }
        }) {}
  ~Pushes() {
    if (thread_.joinable()) {
      thread_.join();
    }
  }
  void done() {
    thread_.join();
    require(failed_.empty(), "pushing: " + failed_);
  }

private:
  std::string failed_;
  std::thread thread_;
};

void each_frame_beside_its_result() {
  struct Row {
    const char* name;
    FormatTag tag;
    ImageSpec::PixelFormat pixels;
    PreprocessColorFormat color;
  };
  for (const Row& row :
       {Row{"BGR", FormatTag::BGR, ImageSpec::PixelFormat::BGR, PreprocessColorFormat::BGR},
        Row{"RGB", FormatTag::RGB, ImageSpec::PixelFormat::RGB, PreprocessColorFormat::RGB},
        Row{"NV12", FormatTag::NV12, ImageSpec::PixelFormat::NV12, PreprocessColorFormat::NV12}}) {
    const Model model = detector(row.color);
    for (const OutputMemory memory : {OutputMemory::ZeroCopy, OutputMemory::Owned}) {
      RunOptions run_options = options();
      run_options.output_memory = memory;
      Run run =
          scene_of(nodes::Input("frames", frames_input(row.tag)), model, {.match_within = 0ms})
              .build(run_options);
      std::vector<Result<TensorList>> kept;
      for (std::int64_t k = 0; k < 6; ++k) {
        push(run, "frames", frame(k, row.pixels));
        kept.push_back(run.pull("scene", kSoon));
        require_item(kept.back(), k, row.name);
        const Tensor& objects = kept.back()["objects"];
        require(objects.stamp().source_time == kept.back()["frames"].stamp().source_time,
                "the result has the capture time of its frame");
        require(not_writable(kept.back()["frames"]), "a branch is not written: others read it");
      }
      if (memory == OutputMemory::Owned) {
        run.close(); // copies outlive the Run
      }
      const std::vector<std::int64_t> shape = row.tag == FormatTag::NV12
                                                  ? std::vector<std::int64_t>{kHeight, kWidth}
                                                  : std::vector<std::int64_t>{kHeight, kWidth, 3};
      for (std::size_t k = 0; k < kept.size(); ++k) {
        require_frame(kept[k]["frames"], static_cast<std::int64_t>(k), shape, row.name);
      }
    }
  }
}

// The Model's own input tensor, pushed: no preprocessing in front of the MLA.
void a_tensor_input() {
  Model::Options model_options;
  model_options.preprocess.kind = InputKind::Tensor;
  model_options.preprocess.enable = AutoFlag::Off;
  model_options.inference_terminal.mla_only = true;
  const Model model(package, model_options);
  const Graph inference = model.inference();
  InputOptions input = model.input_appsrc_options(true);
  input.payload_type = PayloadType::Tensor;
  input.format = FormatTag::INT8;
  input.dtype = TensorDType::Int8;
  input.shape = model.input_specs().front().shape;
  std::size_t count = 1;
  for (const std::int64_t extent : input.shape) {
    count *= static_cast<std::size_t>(extent);
  }
  const auto source = nodes::Input("frames", input);
  const auto objects = nodes::Output("objects");
  const auto scene = nodes::Output("scene", {.match_within = 0ms});
  Graph app;
  app.connect(source, scene);
  app.connect(source, inference).connect(inference, objects);
  app.connect(objects, scene);
  Run run = app.build(options());
  for (std::int64_t k = 0; k < 6; ++k) {
    push(run, "frames",
         stamped(Tensor::from_vector(
                     std::vector<std::int8_t>(count, static_cast<std::int8_t>(value_of(k))),
                     input.shape, TensorMemory::MLA),
                 k));
    const Result<TensorList> result = run.pull("scene", kSoon);
    require_item(result, k, "a tensor");
    require_frame(result["frames"], k, input.shape, "a tensor");
  }
  run.close();
}

constexpr std::int64_t kMany = 200;

void nothing_lost() {
  const Model model = detector(PreprocessColorFormat::BGR);
  const auto input = [] { return nodes::Input("frames", frames_input(FormatTag::BGR)); };
  for (const int depth : {1, 4, 32}) {
    const std::string what = "queue_depth " + std::to_string(depth);
    Run run = scene_of(input(), model, {.match_within = 0ms}).build(options(depth));
    Pushes pushes(run, kMany, [&run](std::int64_t k) { push(run, "frames", frame(k)); });
    for (std::int64_t k = 0; k < kMany; ++k) {
      require_item(run.pull("scene", kSoon), k, what);
    }
    const Result<TensorList> end = run.pull("scene", kSoon);
    require(end.status() == PullStatus::Closed, what + ": the end after the last result");
    require_contains(end.error().message, "\"frames\" was closed", "the end names the branch");
    pushes.done();
    run.close();
  }
  // What another thread or the same one pushes at the same rate is as far ahead of the results.
  for (const int depth : {4, 32}) {
    const std::string what = "with a cloud, queue_depth " + std::to_string(depth);
    Run run =
        scene_of(input(), model, {.match_within = 16ms}, nodes::Input("cloud", points_input()))
            .build(options(depth));
    Pushes pushes(run, kMany, [&run](std::int64_t k) {
      push(run, "frames", frame(k));
      push(run, "cloud", points(k));
    });
    for (std::int64_t k = 0; k < kMany; ++k) {
      require_item(run.pull("scene", kSoon), k, what);
    }
    require(run.pull("scene", kSoon).status() == PullStatus::Closed, what + ": the end");
    pushes.done();
    run.close();
  }
}

// Two Models behind one Input, one of them with an Output of its own, and the frames' own Output;
// with the match, with a Combine, and the same without either.
void several_models() {
  const Model first = detector(PreprocessColorFormat::BGR);
  const Model second = detector(PreprocessColorFormat::BGR);
  for (const OutputOptions& options_of_scene :
       {OutputOptions{.match_within = 0ms}, OutputOptions{.combine_policy = CombinePolicy::ByFrame},
        OutputOptions{}}) {
    const bool matched =
        options_of_scene.match_within || options_of_scene.combine_policy != CombinePolicy::None;
    const auto input = nodes::Input("frames", frames_input(FormatTag::BGR));
    const auto objects = nodes::Output("objects");
    const auto people = nodes::Output("people");
    const auto scene = nodes::Output("scene", options_of_scene);
    Graph app;
    app.connect(input, nodes::Output("raw"));
    app.connect(input, first).connect(input, second).connect(first, nodes::Output("own"));
    app.connect(first, objects).connect(second, people);
    std::vector<std::string> outputs{"raw", "own", "objects", "people"};
    if (matched) {
      app.connect(input, scene).connect(objects, scene).connect(people, scene);
      outputs = {"raw", "own", "scene"};
    }
    Run run = app.build(options());
    for (std::int64_t k = 0; k < 12; ++k) {
      push(run, "frames", frame(k));
      for (const std::string& output : outputs) {
        const Result<TensorList> result = run.pull(output, kSoon);
        require_item(result, k, output);
        require(result->size() == (output == "scene" ? 3U : 1U), output + ": its tensors");
        if (output == "raw") {
          require_frame(result->front(), k, {kHeight, kWidth, 3}, output);
        }
      }
    }
    run.close_input();
    for (const std::string& output : outputs) {
      require(run.pull(output, kSoon).status() == PullStatus::Closed, output + ": the end");
    }
    run.close();
  }
}

// A frame's attributes come out with the frame, with its Model's results and with both in a match.
void attributes() {
  const Model model = detector(PreprocessColorFormat::BGR);
  const auto input = nodes::Input("frames", frames_input(FormatTag::BGR));
  const auto objects = nodes::Output("objects");
  const auto scene = nodes::Output("scene", {.match_within = 0ms});
  Graph app;
  app.connect(input, scene).connect(input, model).connect(model, objects).connect(objects, scene);
  app.connect(model, nodes::Output("own"));
  Run run = app.build(options());
  for (std::int64_t k = 0; k < 12; ++k) {
    Sample sample;
    sample.kind = SampleKind::Tensor;
    sample.tensor = frame(k);
    sample.frame_id = 100 + k;
    sample.pts_ns = k * kPeriodNs;
    if (k % 3 != 0) {
      sample.attributes = {{"frame", std::to_string(k)}};
    }
    require(run.push("frames", sample), "push: " + run.last_error());
    for (const char* const output : {"own", "scene"}) {
      Sample out;
      PullError error;
      require(run.pull(output, static_cast<int>(kSoon.count()), out, &error) == PullStatus::Ok,
              std::string(output) + ": " + error.message);
      const bool matched = out.kind == SampleKind::Bundle;
      require(matched == (std::string(output) == "scene"), "a match is a Bundle");
      require(!matched || out.attributes.empty(), "a match merges no attributes");
      for (const Sample& item : matched ? out.fields : std::vector<Sample>{out}) {
        require(item.attributes == sample.attributes, std::string(output) + ": the frame's own");
        require(item.frame_id == 100 + k, std::string(output) + ": the frame's frame_id");
      }
    }
  }
  run.close();
}

// Item `k`, whose number is `number`: its attribute says which it is.
Sample numbered(std::int64_t k, std::int64_t number,
                ImageSpec::PixelFormat format = ImageSpec::PixelFormat::BGR) {
  Sample sample;
  sample.kind = SampleKind::Tensor;
  sample.tensor = frame(k, format).with_stamp({});
  sample.frame_id = number;
  sample.pts_ns = number;
  sample.attributes = {{"k", std::to_string(k)}};
  return sample;
}

// The next bundle is of item `k`: the pushed frame in a field `raw`, and in every field its number
// and its attributes.
void require_bundle(Run& run, std::int64_t k, std::int64_t number, const std::string& raw) {
  Sample out;
  PullError error;
  const std::string what = "bundle " + std::to_string(k);
  require(run.pull("scene", static_cast<int>(kSoon.count()), out, &error) == PullStatus::Ok,
          what + ": " + error.message);
  require(out.kind == SampleKind::Bundle && out.fields.size() >= 2U, what + ": its fields");
  for (const Sample& field : out.fields) {
    require(field.frame_id == number && field.pts_ns == number, what + ": the number");
    require(field.attributes == SampleAttributes{{"k", std::to_string(k)}},
            what + ": " + field.port_name + " is of item " + field.attributes.at("k"));
    if (field.port_name == raw) {
      require(field.kind == SampleKind::Tensor, what + ": the form in which it was pushed");
      require_frame(*field.tensor, k, {kHeight, kWidth, 3}, what);
    }
  }
}

// One Input: every frame has its own result, whatever the numbers and however full the Run is.
void a_combine_of_one_input() {
  const Model model = detector(PreprocessColorFormat::BGR);
  const auto number = [](std::int64_t k) { return k % 5 / 2; }; // 0 0 1 1 2 0 0 ...
  for (const CombinePolicy policy : {CombinePolicy::ByFrame, CombinePolicy::ByPts}) {
    for (const int depth : {1, 4}) {
      OutputOptions scene = OutputOptions::EveryFrame(depth);
      scene.combine_policy = policy;
      RunOptions run_options = options(depth);
      run_options.overflow_policy =
          depth == 1 ? OverflowPolicy::Block : OverflowPolicy::DropIncoming;
      Run run = scene_of(nodes::Input("frames", frames_input(FormatTag::BGR)), model, scene)
                    .build(run_options);
      MeasureScope measured = run.start_measurement();
      require_neat_error([&] { (void)run.push("frames", numbered(0, -1)); },
                         error_codes::kInputShape,
                         policy == CombinePolicy::ByFrame ? "missing frame_id" : "missing pts_ns");
      std::int64_t pushed = 0;
      while (run.try_push("frames", numbered(pushed, number(pushed)))) { // until it is full
        ++pushed;
      }
      require(pushed > depth, "some wait in the Run");
      Pushes pushes(run, 60 - pushed, [&, first = pushed](std::int64_t k) {
        require(run.push("frames", numbered(first + k, number(first + k))), run.last_error());
      });
      for (std::int64_t k = 0; k < 60; ++k) {
        require_bundle(run, k, number(k), "frames");
      }
      require(run.pull("scene", kSoon).status() == PullStatus::Closed, "the end");
      pushes.done();
      const MeasureLatencyStats latency = measured.stop().end_to_end;
      require(latency.count == 60U && latency.avg_ms > 0.0, "every bundle counts from its push");
    }
  }
}

// Two Inputs, each with a Model, or one of them: the frames meet by their number.
void a_combine_of_two_inputs() {
  const Model first = detector(PreprocessColorFormat::BGR);
  const Model second = detector(PreprocessColorFormat::NV12);
  for (const bool both : {true, false}) {
    const auto left = nodes::Input("left", frames_input(FormatTag::BGR));
    const auto right = nodes::Input("right", frames_input(FormatTag::NV12));
    const auto objects = nodes::Output("objects");
    const auto people = nodes::Output("people");
    OutputOptions options_of_scene = OutputOptions::EveryFrame(1);
    options_of_scene.combine_policy = CombinePolicy::ByFrame;
    const auto scene = nodes::Output("scene", options_of_scene);
    Graph app;
    if (both) {
      app.connect(left, first).connect(first, objects).connect(objects, scene);
    }
    app.connect(left, scene);
    app.connect(right, second).connect(second, people).connect(people, scene);
    Run run = app.build(options(2));
    const auto push_right = [&](std::int64_t k, bool block) {
      const Sample sample = numbered(k, k, ImageSpec::PixelFormat::NV12);
      return block ? run.push("right", sample) : run.try_push("right", sample);
    };
    constexpr std::int64_t kFrames = 60;
    for (std::int64_t k = 0; k < kFrames; ++k) {
      require(run.push("left", numbered(k, k)), "left waits for right: " + run.last_error());
    }
    for (const std::int64_t k : {2, 0, 1}) {
      require(push_right(k, true), run.last_error());
    }
    std::int64_t pushed = 3;
    while (push_right(pushed, false)) { // until it is full
      ++pushed;
    }
    require(pushed < kFrames, "a full Output refuses a push");
    Pushes pushes(run, kFrames - pushed, [&, from = pushed](std::int64_t k) {
      require(push_right(from + k, true), run.last_error());
    });
    for (std::int64_t k = 0; k < kFrames; ++k) {
      const std::int64_t whole = k < 3 ? (k + 2) % 3 : k;
      require_bundle(run, whole, whole, "left");
    }
    require(run.pull("scene", kSoon).status() == PullStatus::Closed, "the end");
    pushes.done();
  }
}

// Frames without a capture time: each Output counts from the push to its pull.
void latency() {
  const auto input = nodes::Input("frames", frames_input(FormatTag::BGR));
  const Model model = detector(PreprocessColorFormat::BGR);
  Graph app;
  app.connect(input, nodes::Output("raw"));
  app.connect(input, model).connect(model, nodes::Output("objects"));
  Run run = app.build(options());
  constexpr std::size_t kFrames = 4;
  MeasureScope measured = run.start_measurement();
  const auto start = std::chrono::steady_clock::now();
  for (std::size_t k = 0; k < kFrames; ++k) {
    push(run, "frames", frame(static_cast<std::int64_t>(k)).with_stamp({}));
  }
  for (const char* const output : {"raw", "objects"}) {
    for (std::size_t k = 0; k < kFrames; ++k) {
      const Result<TensorList> result = run.pull(output, kSoon);
      require(result.ok(), std::string(output) + ": " + result.error().message);
    }
  }
  const std::chrono::duration<double, std::milli> all = std::chrono::steady_clock::now() - start;
  const MeasureLatencyStats counted = measured.stop().end_to_end;
  require(counted.count == 2U * kFrames, "every pull counts, " + std::to_string(counted.count));
  require(counted.avg_ms > 0.0 && counted.max_ms < all.count(), "from the push to the pull");
  run.close();
}

// Nobody pulls: the match is full, the Model waits, and a push waits for room. stop() ends it all.
void a_stop(CombinePolicy policy) {
  OutputOptions scene = OutputOptions::EveryFrame(1);
  scene.combine_policy = policy;
  if (policy == CombinePolicy::None) {
    scene.match_within = 0ms;
  }
  Run run = scene_of(nodes::Input("frames", frames_input(FormatTag::BGR)),
                     detector(PreprocessColorFormat::BGR), scene)
                .build(options(1));
  std::atomic<std::int64_t> pushed{0};
  std::thread pushing([&] {
    try {
      while (run.push("frames", {frame(pushed)})) {
        ++pushed;
      }
    } catch (const std::exception&) { // the Run stopped
    }
  });
  for (std::int64_t seen = -1; seen != pushed;) { // until a push waits
    seen = pushed;
    std::this_thread::sleep_for(1s);
  }
  require(pushed > 0, "some were taken");
  run.stop();
  pushing.join();
  require(run.pull("scene", 0ms).status() != PullStatus::Timeout, "stopped");
}

void another_size() {
  Run run = scene_of(nodes::Input("frames", frames_input(FormatTag::BGR)),
                     detector(PreprocessColorFormat::BGR), {.match_within = 0ms})
                .build(options());
  require_neat_error(
      [&] { (void)run.push("frames", {frame(0, ImageSpec::PixelFormat::BGR, 320, 240)}); },
      error_codes::kInputShape,
      "Run::push(\"frames\"): a frame of 320x240 where the Input declares 640x480");
  push(run, "frames", frame(1));
  require_item(run.pull("scene", kSoon), 1, "after the refusal");
  run.close();
}

// The declared format is not the one the Model reads: the build says so, with a Model alone behind
// the Input as beside other branches.
void another_format() {
  const Model model = detector(PreprocessColorFormat::RGB);
  InputOptions unsized;
  unsized.payload_type = PayloadType::Image;
  unsized.format = FormatTag::BGR;
  for (const InputOptions& declared : {frames_input(FormatTag::BGR), unsized}) {
    Graph app;
    app.connect(nodes::Input("frames", declared), model).connect(model, nodes::Output("objects"));
    require_neat_error(
        [&] { (void)app.build(options()); }, error_codes::kInputShape,
        "Graph::build: BGR frames where the model reads RGB frames: declare and push "
        "RGB frames, or set the Model's preprocess.color_convert.input_format to "
        "BGR (Dataflow backend)");
  }
  require_neat_error(
      [&] {
        (void)scene_of(nodes::Input("frames", frames_input(FormatTag::BGR)), model,
                       {.match_within = 0ms})
            .build(options());
      },
      error_codes::kInputShape, "BGR frames where the model reads RGB frames");
}

} // namespace

RUN_BACKEND_TEST("unit_dataflow_pushed_model_match_test", ([] {
                   require(sima_test::on_dataflow(), "run with --backend=dataflow");
                   package = sima_test::resolve_yolov8s_tar();
                   require(!package.empty(), "it needs a YOLOv8 package");
                   each_frame_beside_its_result();
                   a_tensor_input();
                   several_models();
                   attributes();
                   a_combine_of_one_input();
                   a_combine_of_two_inputs();
                   latency();
                   another_size();
                   another_format();
                   a_stop(CombinePolicy::None);
                   a_stop(CombinePolicy::ByFrame);
                   nothing_lost();
                 }));
