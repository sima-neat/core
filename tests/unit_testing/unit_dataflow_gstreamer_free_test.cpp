// A process on the Dataflow backend never starts GStreamer and makes no GStreamer object.
// After each scenario below the process's GStreamer footprint
// (support/gstreamer_footprint.h: gst_is_initialized(), and every GLib type whose name starts with
// "Gst") is empty; the first scenario that leaves one fails, named with what it left.
//
// Scenarios, each a customer's calls on the public API:
//   prewarm         prewarm_runtime(), prewarm_runtime_async()
//   cpu tensors     Tensor::from_vector in CPU memory, clone, cpu(), read and write maps
//   host graph      Input -> Output with CPU tensors: a seeded build, a push of a TensorList and of
//                   a Sample, try_push, the pull of a Sample and of a TensorList, Graph::run; a
//                   cv::Mat region of a larger Mat as a Run's seed and through Run::run
//   refusals        an InputOptions::caps_override (read without GStreamer: one that is not fixed
//                   refused by Graph::add, another at the build), an RTSP source and a camera's
//                   whole chain (RtspDecodedInput: decoded, and converted with videoconvert), each
//                   in the one not-carried form; with a decoder in the build the decoded chain's
//                   build with an interval returns with the camera pending (a pull answers Timeout,
//                   the Run closes promptly); Graph::run (the tensor callback form) of a source
//                   graph that is not a camera's, refused in its own not-carried form, and of the
//                   camera's chain with the default (reconnect off), taken to the build (the camera
//                   is lost at once and Graph::run returns)
//   video sender    Graph::describe_backend of a VideoSender, alone and connected behind an Input
//   kernels         the contracts of a standalone SimaBoxDecode and SimaArgMax compiled from an
//                   ingress Sample (six YOLOv8 heads in CPU memory; one FP32 tensor), the carriers
//                   of each head described without GStreamer; a Graph Input -> SimaBoxDecode ->
//                   Output with that seed, refused in the one not-carried form at its build, and
//                   Graph::validate saying what it did not check; a Graph Input -> SimaArgMax ->
//                   Output with FP32 scores, which runs (refused where the build has no kernels)
//   stage decode    where SIMA_YOLO_TAR names a YOLOv8 package: stages::BoxDecode of INT8 heads the
//                   program made, by itself (no Run of the Model before it)
//   device tensors  where the build has device memory: Tensor::from_vector in EV74 and in MLA
//                   memory, dsp(), mla(true), to(), their storage the runtime's
//                   (StorageKind::DeviceHandle) with the bytes; cpu(), clone(), write and read maps
//   device graph    Input in EV74 and in DMS0 memory -> Output: a device tensor pushed (its
//                   DMA-BUF backs the slot), a CPU tensor pushed (copied, with the compatibility
//                   copy allowed); the pulled tensors are DeviceHandle storage with the bytes
//   an image Node   Input -> ColorConvert -> Output: describe_backend, a build with a frame, a push
//                   and a pull of the NV12 image (refused where the EV74 lacks its kernel)
//   camera          --camera=<rtsp url> (a camera that serves): RtspDecodedInput -> Output, ten
//                   frames pulled in each form, ten taken by Graph::run's tensor callback (the
//                   callback then returns false), and with --camera-model=<YOLOv8 package> the
//                   camera into the model's preprocess, inference and postprocess
//   models          each --model=<package> [--opts=<file|->] (the qualification harness's option
//                   files): the Model, Model::build(seed) + Runner push and pull, Model::run,
//                   Model::benchmark, Model::execution_plan, and a Graph of the Model's
//                   preprocess, inference and postprocess; inputs in EV74 memory, as the harness
//                   pushes them (a 1280x720 frame of the view's format, or tensors of the model's
//                   input specs). A form of a view whose route shape Dataflow does not carry is
//                   refused in the one not-carried form; the refusal is a scenario like the others.
//                   For an image view, a 1280x720 cv::Mat region of a larger Mat through
//                   Runner::run, Runner::push, Model::run and as Model::build's seed: the outputs
//                   of the region's clone
// Registered with --backend=dataflow, and once with no argument: a program that selects nothing
// runs on Dataflow, the default. The model scenarios run where packages are given (a
// board); without device memory (a host build) the device scenarios are skipped and say so.

#include "model/Model.h"
#include "neat/runtime.h"
#include "nodes/common/FileInput.h"
#include "nodes/io/HttpSource.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/VideoSender.h"
#include "nodes/io/RTSPInput.h"
#include "nodes/sima/ImageTransform.h"
#include "nodes/sima/SimaArgMax.h"
#include "nodes/sima/SimaBoxDecode.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/StageRun.h"
#include "pipeline/TensorCore.h"
#include "pipeline/internal/TensorMath.h"
#include "pipeline/internal/contract/CompiledNodeContractQuery.h"
#include "pipeline/internal/contract/ContractCompiler.h"
#include "qualification/qualification_common.h"
#include "support/backend_selection.h"
#include "support/gstreamer_footprint.h"
#include "support/legacy_input_memory_policy.h"
#include "test_main.h"
#include "test_utils.h"

#include <opencv2/core.hpp>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;
namespace q = simaai::neat::qualification;

// The scenario `name` ran; the process must still hold nothing of GStreamer.
void untouched(const std::string& name) {
  const sima_test::GStreamerFootprint gst = sima_test::gstreamer_footprint();
  require(gst.empty(), "after " + name + ": GStreamer is " + gst.text());
  std::cout << "[untouched] " << name << "\n";
}

std::vector<std::uint8_t> bytes_of(const Tensor& t) {
  return t.copy_dense_bytes_tight();
}

std::vector<std::uint8_t> pattern(std::size_t n, std::uint8_t salt) {
  std::vector<std::uint8_t> v(n);
  for (std::size_t i = 0; i < n; ++i) {
    v[i] = static_cast<std::uint8_t>(salt + i * 13U);
  }
  return v;
}

// An RGB frame (h, w, 3) of `memory`, its bytes from `salt`.
Tensor rgb(int w, int h, std::uint8_t salt, TensorMemory memory) {
  Tensor t =
      Tensor::from_vector(pattern(static_cast<std::size_t>(w) * h * 3U, salt), {h, w, 3}, memory);
  t.layout = TensorLayout::HWC;
  t.axis_semantics = {TensorAxisSemantic::H, TensorAxisSemantic::W, TensorAxisSemantic::C};
  t.semantic.image = ImageSpec{ImageSpec::PixelFormat::RGB, ""};
  return t;
}

Tensor pull_one(Run& run, const std::string& what) {
  Result<TensorList> out = run.pull(std::chrono::milliseconds(5000));
  require(out.ok() && !out.value().empty(), what + ": a pulled tensor");
  return out.value().front();
}

InputOptions image_input(InputMemoryPolicy memory) {
  InputOptions in;
  in.payload_type = PayloadType::Image;
  in.format = FormatTag::RGB;
  in.memory_policy = memory;
  return in;
}

Graph input_output(const InputOptions& in = {}) {
  Graph g;
  g.add(nodes::Input(in));
  g.add(nodes::Output());
  return g;
}

void prewarm() {
  prewarm_runtime();
  prewarm_runtime_async().get();
  untouched("prewarm");
}

void cpu_tensors() {
  Tensor t = rgb(16, 8, 0x11, TensorMemory::CPU);
  const Tensor copy = t.clone();
  require(bytes_of(copy) == bytes_of(t) && bytes_of(t.cpu()) == bytes_of(t), "CPU tensor bytes");
  {
    Mapping map = t.map(MapMode::Write);
    require(map.data != nullptr, "a CPU write map");
    static_cast<std::uint8_t*>(map.data)[0] = 0x5A;
  }
  require(bytes_of(t).front() == 0x5A, "the write is read back");
  untouched("cpu tensors");
}

void host_graph() {
  const Tensor seed = rgb(32, 24, 0x21, TensorMemory::CPU);
  {
    Run run = input_output(image_input(InputMemoryPolicy::Auto)).build(TensorList{seed});
    for (int i = 0; i < 4; ++i) {
      const Tensor t = rgb(32, 24, static_cast<std::uint8_t>(0x30 + i), TensorMemory::CPU);
      Sample sample;
      sample.kind = SampleKind::Tensor;
      sample.tensor = t;
      require(i % 2 == 0 ? run.push(TensorList{t}) : run.push(sample), "a host push");
      require(bytes_of(pull_one(run, "host graph")) == bytes_of(t), "host graph bytes");
    }
    require(run.try_push(TensorList{seed}), "try_push");
    Sample s;
    PullError e;
    require(run.pull(5000, s, &e) == PullStatus::Ok && !s.tensors.empty(), "a Sample pull");
    run.close();
  }
  Graph g = input_output(image_input(InputMemoryPolicy::Auto));
  const TensorList out = g.run(TensorList{seed});
  require(!out.empty() && bytes_of(out.front()) == bytes_of(seed), "Graph::run");
  untouched("host graph");
  // A cv::Mat region of a larger Mat (not continuous), the seed of a Run and pushed by Run::run:
  // copied, its bytes exact, nothing of GStreamer made.
  cv::Mat parent(40, 56, CV_8UC3);
  for (int y = 0; y < parent.rows; ++y) {
    for (int x = 0; x < parent.cols; ++x) {
      parent.at<cv::Vec3b>(y, x) =
          cv::Vec3b(static_cast<std::uint8_t>(x + y), static_cast<std::uint8_t>(x * 5),
                    static_cast<std::uint8_t>(y * 3 + 2));
    }
  }
  const cv::Mat roi = parent(cv::Rect(7, 5, 32, 24));
  const cv::Mat dense = roi.clone();
  const std::vector<std::uint8_t> expected(dense.data, dense.data + dense.total() * 3U);
  InputOptions bgr = image_input(InputMemoryPolicy::Auto);
  bgr.format = FormatTag::BGR;
  Run run = input_output(bgr).build(std::vector<cv::Mat>{roi});
  for (int i = 0; i < 2; ++i) {
    const TensorList ran = run.run(std::vector<cv::Mat>{roi}, 5000);
    require(ran.size() == 1U && bytes_of(ran.front()) == expected, "Run::run of a cv::Mat region");
  }
  run.close();
  untouched("a cv::Mat region");
}

// A build Dataflow refuses in the one not-carried form; GStreamer is not asked first.
void refused(Graph&& g, const std::string& subject) {
  bool threw = false;
  try {
    (void)g.build(TensorList{rgb(32, 24, 0x41, TensorMemory::CPU)});
  } catch (const NeatError& e) {
    threw = true;
    require_contains(e.what(), "is not carried by the Dataflow backend", subject);
    require_contains(e.what(), subject, "the refusal names it");
  }
  require(threw, subject + ": refused");
}

void refusals() {
  InputOptions caps = image_input(InputMemoryPolicy::Auto);
  for (const char* const invalid : {"video/x-raw,format=(string", "ANY", "bogus_value",
                                    "video/x-raw,format=(string){RGB,BGR}"}) {
    caps.caps_override = invalid;
    std::string said;
    try {
      (void)input_output(caps);
    } catch (const NeatError& e) {
      said = e.what();
    }
    require_contains(said, std::string("Invalid InputOptions.caps_override: ") + invalid,
                     "caps that are not fixed, judged without GStreamer");
  }
  caps.caps_override = "video/x-raw,format=(string)GRAY8";
  refused(input_output(caps), "option InputOptions::caps_override");
  Graph rtsp;
  rtsp.add(nodes::RTSPInput("rtsp://127.0.0.1:18554/cam"));
  rtsp.add(nodes::Output());
  bool threw = false;
  try {
    (void)rtsp.build(RunOptions{});
  } catch (const NeatError& e) {
    threw = true;
    require_contains(e.what(), "is not carried by the Dataflow backend", "an RTSP source");
  }
  require(threw, "an RTSP source: refused");
  // A camera's whole chain (RtspDecodedInput's nodes), its options read and its refusals decided
  // with nothing of GStreamer: the caps fields and the decoder's options are plain values.
  nodes::groups::RtspDecodedInputOptions camera;
  camera.url = "rtsp://127.0.0.1:1/cam";
  camera.source_fps = 30;
  camera.reconnect_interval_sec = 5; // reconnect on: the camera that does not answer is pending
  for (const bool convert : {false, true}) {
    camera.use_videoconvert = convert;
    Graph decoded;
    decoded.add(nodes::groups::RtspDecodedInput(camera));
    decoded.add(nodes::Output());
    // Refused (videoconvert, or no decoder in this build), or, with the decoder, the build returns
    // with the lone camera pending (reconnect on, the interval set, and
    // a lone camera that does not answer no longer fails the build): its pulls answer Timeout and
    // closing the Run stops its opener at once, all without GStreamer.
    std::optional<Run> run;
    try {
      run.emplace(decoded.build(RunOptions{}));
    } catch (const NeatError& e) {
      require_contains(e.what(), "is not carried by the Dataflow backend", "a camera's chain");
    }
    if (!run) {
      continue;
    }
    require(!convert, "a camera's chain with videoconvert: refused");
    Sample sample;
    PullError error;
    const PullStatus status = run->pull(200, sample, &error);
    require(status == PullStatus::Timeout,
            "a camera's chain, camera pending: a pull answers Timeout, not " +
                std::to_string(static_cast<int>(status)) + " " + error.message);
    const auto closing = std::chrono::steady_clock::now();
    run->close();
    run.reset();
    const double close_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - closing).count();
    require(close_s < 2.0, "a camera's chain, camera pending: closed in " +
                               std::to_string(close_s) + " s (bound 2 s)");
  }
  // Graph::run of a source graph that is neither a camera's nor a file's, refused before anything
  // is built, and of a file's bytes, refused by the build.
  for (const auto& [source, fact] :
       {std::pair{
            nodes::HttpSource({.location = "http://127.0.0.1:1/video"}),
            "Graph::run: this source graph is not carried by the Dataflow backend: it has no "
            "public Input: its frames come from its source node, and its tensor callback takes "
            "each output"},
        std::pair{nodes::FileInput("/nonexistent/c.mp4"),
                  "Graph::run: node FileInput '/nonexistent/c.mp4' is not carried by the Dataflow "
                  "backend: this backend reads the H.264 video of MP4 and MOV files"}}) {
    Graph graph;
    graph.add(source);
    graph.add(nodes::Output());
    graph.set_tensor_callback([](const Tensor&) { return false; });
    threw = false;
    try {
      graph.run();
    } catch (const NeatError& e) {
      threw = true;
      require_contains(e.what(), fact, "Graph::run of a source");
    }
    require(threw, "Graph::run of a source: refused");
  }
  // Graph::run of a camera's chain: taken to the build, never the source-graph refusal. In a build
  // without the decoder the build refuses the decoder. With it, the build returns; with the default
  // (interval 0: reconnect off) the camera is lost at once (one Disconnected),
  // the Run's Output answers Closed io.rtsp_connection_failed, and Graph::run returns, as
  // GStreamer's does for a closed stream (with reconnect on it would wait for the camera's frames
  // for ever: each pull answers Timeout and is retried).
  camera.use_videoconvert = false;
  camera.reconnect_interval_sec = 0;
  Graph camera_graph;
  camera_graph.add(nodes::groups::RtspDecodedInput(camera));
  camera_graph.add(nodes::Output());
  camera_graph.set_tensor_callback([](const Tensor&) { return false; });
  bool returned = false;
  try {
    camera_graph.run();
    returned = true;
  } catch (const NeatError& e) {
    const std::string what = e.what();
    require(what.find("its tensor callback takes each output") == std::string::npos &&
                what.find("is not carried by the Dataflow backend") != std::string::npos,
            "Graph::run of a camera's chain: " + what);
  }
  std::cout << "[INFO] Graph::run of a camera's chain, reconnect off: "
            << (returned ? "returned (camera lost, Run closed)" : "refused (no decoder)") << "\n";
  untouched("refusals");
}

// The text of a Graph with a hardware encoder: what the encoder can take is not asked of GStreamer.
void video_sender() {
  const Graph sender =
      nodes::groups::VideoSender(nodes::groups::VideoSenderOptions::FromRaw(SimaEncodeOptions{}));
  InputOptions nv12 = image_input(InputMemoryPolicy::Auto);
  nv12.format = FormatTag::NV12;
  nv12.width = 1280;
  nv12.height = 720;
  Graph line;
  line.add(nodes::Input(nv12));
  line.add(sender);
  require_contains(line.describe_backend(), "neatencoder", "a sender behind an Input");
  Graph source;
  source.add(nodes::Input(nv12));
  Graph connected;
  connected.connect(source, sender);
  require(!connected.describe_backend().empty(), "a connected sender");
  untouched("video sender");
}

// ---- standalone kernels ---------------------------------------------------------------------

// A YOLOv8 head (HWC FP32) in CPU memory of its own, as an application hands a decode its heads.
Tensor head(int index, std::int64_t h, std::int64_t w, std::int64_t c, const std::string& name) {
  Tensor t = Tensor::from_vector(std::vector<float>(static_cast<std::size_t>(h * w * c), 0.25f),
                                 {h, w, c}, TensorMemory::CPU);
  t.layout = TensorLayout::HWC;
  t.route.logical_index = index;
  t.route.route_slot = index;
  t.route.name = name;
  t.route.backend_name = name;
  t.route.segment_name = name;
  return t;
}

TensorList yolov8_heads() {
  return {head(0, 80, 80, 64, "reg_head_0"), head(1, 40, 40, 64, "reg_head_1"),
          head(2, 20, 20, 64, "reg_head_2"), head(3, 80, 80, 80, "cls_head_0"),
          head(4, 40, 40, 80, "cls_head_1"), head(5, 20, 20, 80, "cls_head_2")};
}

// Whether this build of the Dataflow backend has device memory: a device tensor is made, or the
// build says it has none.
bool device_memory() {
  try {
    (void)Tensor::from_vector(pattern(64, 1), {64}, TensorMemory::DSP);
    return true;
  } catch (const NeatError& e) {
    if (std::string(e.what()).find("configured without the Runner's memory package") !=
        std::string::npos) {
      return false;
    }
    throw;
  }
}

std::shared_ptr<Node> decode(const std::string& name) {
  return nodes::SimaBoxDecode(BoxDecodeType::YoloV8, 0.25, 0.45, 100, name, 1280, 720, 640, 640,
                              BoxDecodeTypeOption::Auto, BoxDecodeSourceStorage::DenseHwc);
}

void kernels() {
  const TensorList heads = yolov8_heads();
  {
    // The contract compile Graph::validate and a build run (the planner reads it): a decode with
    // no stage in front of it takes its heads' carriers from the ingress Sample.
    ContractCompileInput input;
    input.ingress.ingress_sample = sample_from_tensors(heads);
    pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
    const auto compiled = compile_node_contracts({decode("free_decode")}, input, &diagnostics);
    std::string errors;
    for (const auto& error : diagnostics.errors) {
      errors += "\n  " + error;
    }
    require(diagnostics.errors.empty(), "a standalone SimaBoxDecode's contract compiles" + errors);
    require(compiled.stages.size() == 1U, "one decode stage");
    const auto* runtime = compiled_runtime_contract_from_stage(&compiled.stages[0]);
    require(runtime && runtime->logical_inputs.size() == heads.size() &&
                runtime->physical_inputs.size() == heads.size(),
            "six heads, each its own carrier");
    for (std::size_t i = 0; i < heads.size(); ++i) {
      const auto& logical = runtime->logical_inputs[i];
      const auto& physical = runtime->physical_inputs[i];
      require(logical.physical_index == static_cast<int>(i) && logical.byte_offset == 0 &&
                  physical.size_bytes == heads[i].dense_bytes_tight(),
              "head " + std::to_string(i) + " addresses its own carrier at offset zero");
    }
  }
  {
    Tensor scores = Tensor::from_vector(std::vector<float>(10U * 8U * 8U, 0.5f), {1, 10, 8, 8},
                                        TensorMemory::CPU);
    ContractCompileInput input;
    input.ingress.ingress_sample = sample_from_tensors(TensorList{scores});
    pipeline_internal::sima::ManifestBuildDiagnostics diagnostics;
    (void)compile_node_contracts({nodes::SimaArgMax()}, input, &diagnostics);
    for (const auto& error : diagnostics.errors) {
      require(error.find("ingress carriers") == std::string::npos,
              "a standalone SimaArgMax's ingress carriers resolve: " + error);
    }
  }
  untouched("kernel contracts from an ingress Sample");
  Graph g;
  g.add(nodes::Input());
  g.add(decode("graph_decode"));
  g.add(nodes::Output());
  const GraphReport decode_report = g.validate();
  require_contains(decode_report.repro_note,
                   "declares no shape, which SimaBoxDecode is checked with",
                   "Graph::validate says that the decode is not checked without its heads");
  bool threw = false;
  try {
    (void)g.build(heads, RunOptions{});
  } catch (const NeatError& e) {
    threw = true;
    require_contains(e.what(),
                     device_memory() ? "required resize-mode metadata is missing"
                                     : "is not carried by the Dataflow backend",
                     "a standalone decode of heads that say nothing of their image");
  }
  require(threw, "Input -> SimaBoxDecode -> Output: refused");
  untouched("a standalone decode Graph");
  // A standalone ArgMax, as an application adds it behind an Input of FP32 scores: it runs where
  // the build has the kernels, and is refused with how to run the program on GStreamer where not.
  const TensorList scores{
      Tensor::from_vector(std::vector<float>{-5, 10, -5, 20, -7, -7}, {2, 3}, TensorMemory::CPU)};
  InputOptions tensor_input;
  tensor_input.payload_type = PayloadType::Tensor;
  Graph argmax;
  argmax.add(nodes::Input(tensor_input));
  argmax.add(nodes::SimaArgMax());
  argmax.add(nodes::Output());
  const auto refused_argmax = [](const NeatError& e, const std::string& where) {
    std::cout << "[refusal] " << where << ": " << e.what() << "\n";
    require_contains(e.what(), "is not carried by the Dataflow backend", where);
    require_contains(e.what(), "set_backend(simaai::neat::RunBackend::GStreamer)",
                     where + ": the refusal says how to run on GStreamer");
  };
  const GraphReport argmax_report = argmax.validate();
  require(argmax_report.error_code.empty(),
          "Graph::validate of a standalone ArgMax: " + argmax_report.error_code + ": " +
              argmax_report.repro_note);
  untouched("Graph::validate");
  if (device_memory()) {
    Run run = argmax.build(scores, RunOptions{});
    require(run.push(scores), "a standalone ArgMax: the push");
    const Tensor top = pull_one(run, "a standalone ArgMax");
    const std::vector<std::int32_t> want{1, 0};
    std::vector<std::uint8_t> bytes(want.size() * sizeof(std::int32_t));
    std::memcpy(bytes.data(), want.data(), bytes.size());
    require(top.dtype == TensorDType::Int32 && bytes_of(top) == bytes,
            "a standalone ArgMax: the index of each row's largest score");
  } else {
    threw = false;
    try {
      (void)argmax.build(scores, RunOptions{});
    } catch (const NeatError& e) {
      threw = true;
      refused_argmax(e, "a standalone ArgMax");
    }
    require(threw, "Input -> SimaArgMax -> Output: refused without the kernels");
  }
  untouched("a standalone ArgMax Graph");
}

// The box decode of a Model called as a stage: heads of low scores, so no box is expected.
void stage_decode() {
  const char* const package = std::getenv("SIMA_YOLO_TAR");
  if (!package || !*package) {
    std::cout << "[skipped] a stage decode: SIMA_YOLO_TAR names no package\n";
    return;
  }
  Model::Options options;
  options.decode_type = BoxDecodeType::YoloV8;
  const Model model(package, options);
  PreprocessRuntimeMeta facts; // 1280x720 letterboxed into 640x640
  facts.original_width = 1280;
  facts.original_height = 720;
  facts.resized_width = facts.resized_height = facts.scaled_width = 640;
  facts.scaled_height = 360;
  facts.pad_top = facts.pad_bottom = 140;
  facts.resize_mode = "letterbox";
  facts.affine_m00 = facts.affine_m11 = facts.affine_scale_x = facts.affine_scale_y = 2.0;
  facts.affine_m12 = facts.affine_offset_y = -280.0;
  TensorList heads;
  for (int i = 0; i < 6; ++i) {
    const std::int64_t side = std::int64_t{80} >> (i % 3);
    const std::int64_t channels = i < 3 ? 64 : 80;
    Tensor t = Tensor::from_vector(
        std::vector<std::int8_t>(static_cast<std::size_t>(side * side * channels),
                                 std::int8_t{-128}),
        {side, side, channels}, TensorMemory::CPU);
    t.route.logical_index = t.route.route_slot = i;
    t.semantic.preprocess = facts;
    heads.push_back(std::move(t));
  }
  stages::BoxDecodeOptions decode(BoxDecodeType::YoloV8);
  decode.detection_threshold = 0.5;
  decode.nms_iou_threshold = 0.5;
  decode.top_k = 100;
  const BoxDecodeResultList boxes =
      stages::BoxDecodeResults(Sample{sample_from_tensors(heads)}, model, decode);
  require(boxes.size() == 1U && boxes.front().boxes.empty(), "a stage decode of empty heads");
  untouched("a stage decode");
}

// A device tensor of the runtime's memory placed on `device` with `bytes`. A pulled one's storage
// is placed (the tensor itself is labelled CPU, as a GStreamer Run labels a pulled DMA-BUF tensor).
void device_tensor(const Tensor& t, DeviceType device, const std::vector<std::uint8_t>& bytes,
                   const std::string& what, bool pulled = false) {
  require(t.storage && t.storage->kind == StorageKind::DeviceHandle,
          what + ": the runtime's device memory");
  require(t.storage->device.type == device && (pulled || t.device.type == device),
          what + ": placed");
  require(bytes_of(t) == bytes, what + ": its bytes");
}

void device_tensors() {
  const std::vector<std::uint8_t> v = pattern(4096, 0x51);
  const Tensor cpu = Tensor::from_vector(v, {4096}, TensorMemory::CPU);
  device_tensor(Tensor::from_vector(v, {4096}, TensorMemory::DSP), DeviceType::DSP, v,
                "from_vector EV74");
  device_tensor(Tensor::from_vector(v, {4096}, TensorMemory::MLA), DeviceType::MLA, v,
                "from_vector MLA");
  const Tensor ev74 = cpu.dsp();
  device_tensor(ev74, DeviceType::DSP, v, "dsp()");
  device_tensor(cpu.mla(true), DeviceType::MLA, v, "mla(true)");
  device_tensor(cpu.to(Device{DeviceType::MLA, 0}), DeviceType::MLA, v, "to(MLA)");
  require(bytes_of(ev74.clone()) == v, "clone()");
  require(ev74.cpu().device.type == DeviceType::CPU && bytes_of(ev74.cpu()) == v, "cpu()");
  {
    Tensor w = cpu.dsp();
    {
      Mapping map = w.map(MapMode::Write);
      require(map.data != nullptr && map.size_bytes >= v.size(), "a device write map");
      std::memset(map.data, 0x7E, v.size());
    }
    require(bytes_of(w) == std::vector<std::uint8_t>(v.size(), 0x7E), "the write is read back");
  }
  // A transfer per frame takes memory a released tensor gave back: many in a row hold.
  for (int i = 0; i < 64; ++i) {
    const std::vector<std::uint8_t> f = pattern(256 * 1024, static_cast<std::uint8_t>(i));
    require(bytes_of(Tensor::from_vector(f, {256 * 1024}, TensorMemory::DSP)) == f,
            "a transfer per frame");
  }
  untouched("device tensors");
}

void device_graph(InputMemoryPolicy memory, DeviceType device) {
  ::setenv("SIMA_ALLOW_INPUTSTREAM_CPU_TO_EV74_COPY", "1", 1);
  const TensorMemory placement = device == DeviceType::MLA ? TensorMemory::MLA : TensorMemory::DSP;
  const Tensor seed = rgb(64, 48, 0x60, placement);
  Run run = input_output(image_input(memory)).build(TensorList{seed});
  for (int i = 0; i < 4; ++i) {
    const Tensor t = rgb(64, 48, static_cast<std::uint8_t>(0x61 + i), placement);
    require(run.push(TensorList{t}), "a device tensor into a device input");
    device_tensor(pull_one(run, "device graph"), device, bytes_of(t), "pulled", true);
  }
  const Tensor cpu = rgb(64, 48, 0x70, TensorMemory::CPU);
  require(run.push(TensorList{cpu}), "a CPU tensor into a device input");
  device_tensor(pull_one(run, "device graph, CPU"), device, bytes_of(cpu), "pulled copy", true);
  run.close();
  ::unsetenv("SIMA_ALLOW_INPUTSTREAM_CPU_TO_EV74_COPY");
  untouched(std::string("device graph ") +
            (memory == sima_test::legacy_input_policy::Dms0 ? "(DMS0 memory)" : "(EV74 memory)"));
}

// ---- models ---------------------------------------------------------------------------------

struct ModelCase {
  std::string package;
  std::string opts = "-";
};

std::vector<ModelCase> model_cases(int argc, char** argv) {
  std::vector<ModelCase> out;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--model=", 0) == 0) {
      out.push_back({arg.substr(8)});
    } else if (arg.rfind("--opts=", 0) == 0 && !out.empty()) {
      out.back().opts = arg.substr(7);
    }
  }
  return out;
}

// What the qualification harness pushes (compare.cpp): a 1280x720 frame of the view's format, or
// tensors of the model's input specs, in EV74 memory.
TensorList model_inputs(const Model& model, const q::OptionSet& set, int salt) {
  TensorList in;
  if (set.image) {
    Tensor t = rgb(1280, 720, static_cast<std::uint8_t>(salt), TensorMemory::CPU);
    if (set.frame_format == "BGR") {
      t.semantic.image->format = ImageSpec::PixelFormat::BGR;
    }
    in.push_back(t.dsp());
    return in;
  }
  for (const TensorSpec& spec : model.input_specs()) {
    const TensorDType dtype = spec.dtypes.empty() ? TensorDType::UInt8 : spec.dtypes.front();
    const std::size_t elem = dtype == TensorDType::UInt8 || dtype == TensorDType::Int8      ? 1
                             : dtype == TensorDType::Float64                                ? 8
                             : dtype == TensorDType::Int32 || dtype == TensorDType::Float32 ? 4
                                                                                            : 2;
    std::vector<std::int64_t> shape;
    std::size_t count = 1;
    for (const std::int64_t d : spec.shape) {
      shape.push_back(d > 0 ? d : 1);
      count *= static_cast<std::size_t>(d > 0 ? d : 1);
    }
    // Small values in every dtype: bytes of 0..63 make no NaN or infinity of a float.
    std::vector<std::uint8_t> bytes(count * elem);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
      bytes[i] = static_cast<std::uint8_t>((i * 7U + static_cast<std::size_t>(salt)) & 0x3FU);
    }
    Tensor t =
        Tensor::from_vector(bytes, {static_cast<std::int64_t>(bytes.size())}, TensorMemory::CPU);
    t.dtype = dtype;
    t.shape = shape;
    std::vector<std::int64_t> strides(shape.size());
    std::int64_t step = static_cast<std::int64_t>(elem);
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
      strides[static_cast<std::size_t>(i)] = step;
      step *= shape[static_cast<std::size_t>(i)];
    }
    t.strides_bytes = strides;
    if (spec.image_format.has_value()) {
      t.semantic.image = ImageSpec{*spec.image_format, ""};
      if (shape.size() == 3U) {
        t.layout = TensorLayout::HWC;
      }
    }
    in.push_back(t.dsp());
  }
  return in;
}

// One form of a Model: it runs, or the Dataflow backend refuses it in the one not-carried form (a
// view whose route shape the backend does not carry, which the qualification harness expects as
// not_carried). Either way the process must still hold nothing of GStreamer.
void model_form(const std::string& what, const std::function<void()>& form) {
  try {
    form();
  } catch (const NeatError& e) {
    require_contains(e.what(), "is not carried by the Dataflow backend", what);
    std::cout << "[refused] " << what << " (not carried)\n";
  }
  untouched(what);
}

void image_node() {
  const Tensor pushed = rgb(64, 48, 0x21, TensorMemory::DSP);
  InputOptions in = image_input(InputMemoryPolicy::Auto);
  in.width = 64;
  in.height = 48;
  Graph g;
  g.add(nodes::Input(in));
  g.add(nodes::ColorConvert({.output_format = ImageFormat::NV12}));
  g.add(nodes::Output());
  model_form("an image Node", [&] {
    (void)g.describe_backend();
    Run run = g.build(TensorList{pushed});
    require(run.push(TensorList{pushed}), "a frame into an image Node");
    require(pull_one(run, "an image Node").planes.size() == 2U, "an NV12 image");
    run.close();
  });
}

// A 1280x720 BGR cv::Mat region of a larger Mat (not continuous) into a Model of an image view:
// Model::Runner::run, Runner::push + pull and Model::run after a continuous frame, and Model::build
// seeded with the region, each give the outputs the region's clone gives the same call. Where the
// clone's form is refused in the one not-carried form, so is the region's (model_form).
std::vector<std::vector<std::uint8_t>> payloads(const TensorList& out) {
  std::vector<std::vector<std::uint8_t>> bytes;
  for (const Tensor& t : out) {
    bytes.push_back(t.copy_payload_bytes());
  }
  return bytes;
}
void model_region(Model& model, const std::string& name) {
  cv::Mat parent(720 + 40, 1280 + 64, CV_8UC3, cv::Scalar(9, 9, 9));
  const cv::Mat image(720, 1280, CV_8UC3);
  for (int y = 0; y < image.rows; ++y) {
    for (int x = 0; x < image.cols; ++x) {
      parent.at<cv::Vec3b>(y + 24, x + 40) = cv::Vec3b(
          static_cast<std::uint8_t>((x * 3 + y) & 0xFF),
          static_cast<std::uint8_t>((x + y * 5) & 0xFF), static_cast<std::uint8_t>(x ^ y));
    }
  }
  const cv::Mat roi = parent(cv::Rect(40, 24, 1280, 720));
  const cv::Mat dense = roi.clone();
  const auto same = [&](const TensorList& a, const TensorList& b, const std::string& what) {
    require(!a.empty() && payloads(a) == payloads(b), name + ": " + what + ": the clone's outputs");
  };
  model_form(name + ": a cv::Mat region, Model::Runner", [&] {
    Model::Runner runner = model.build(std::vector<cv::Mat>{dense});
    const TensorList want = runner.run(std::vector<cv::Mat>{dense}, 20000);
    same(runner.run(std::vector<cv::Mat>{roi}, 20000), want, "Runner::run of a region");
    require(runner.push(std::vector<cv::Mat>{roi}), "Runner::push of a region");
    same(tensors_from_sample(runner.pull(20000), true), want, "Runner::push of a region");
    runner.close();
    const TensorList again = model.run(std::vector<cv::Mat>{dense}, 20000);
    same(model.run(std::vector<cv::Mat>{roi}, 20000), again, "Model::run of a region");
    Model::Runner seeded = model.build(std::vector<cv::Mat>{roi});
    same(seeded.run(std::vector<cv::Mat>{roi}, 20000), want, "a Runner seeded with a region");
    seeded.close();
  });
}

void model_case(const ModelCase& mc) {
  const q::OptionSet set = q::read_option_set(mc.opts);
  const std::string name = mc.package.substr(mc.package.find_last_of('/') + 1);
  Model model(mc.package, set.options);
  std::vector<TensorList> inputs;
  for (int k = 0; k < 4; ++k) {
    inputs.push_back(model_inputs(model, set, 0x10 * (k + 1)));
  }
  untouched(name + ": Model");
  model_form(name + ": Model::build + Runner", [&] {
    Model::Runner runner = model.build(inputs.front(), Model::RouteOptions{}, RunOptions{});
    for (int i = 0; i < 8; ++i) {
      require(runner.push(inputs[static_cast<std::size_t>(i) % inputs.size()]), "Runner push");
      require(!runner.pull(20000).empty(), "Runner pull");
    }
    runner.close();
  });
  model_form(name + ": Model::run", [&] {
    for (int i = 0; i < 4; ++i) {
      require(!model.run(inputs[static_cast<std::size_t>(i)], 20000).empty(), "Model::run");
    }
  });
  model_form(name + ": a Graph of the Model's fragments", [&] {
    GraphOptions go;
    go.processcvu = set.options.processcvu;
    go.processmla = set.options.processmla;
    go.advanced_execution = set.options.advanced_execution;
    go.resolve_advanced_execution();
    Graph g(go);
    g.add(nodes::Input());
    g.add(model.preprocess());
    g.add(model.inference());
    g.add(model.postprocess());
    g.add(nodes::Output());
    Run run = g.build(inputs.front(), RunOptions{});
    for (int i = 0; i < 8; ++i) {
      require(run.push(inputs[static_cast<std::size_t>(i) % inputs.size()]), "Graph push");
      Result<TensorList> out = run.pull(std::chrono::milliseconds(20000));
      require(out.ok() && !out.value().empty(), "Graph pull");
    }
    run.close();
  });
  model_form(name + ": Model::benchmark", [&] {
    BenchmarkOptions bo;
    bo.num_samples = 20;
    bo.min_duration_ms = 0;
    if (set.image) {
      bo.inputs = inputs.front();
    }
    (void)model.benchmark(bo);
  });
  if (set.image) {
    model_region(model, name);
  }
  model_form(name + ": Model::execution_plan",
             [&] { require(!model.execution_plan().to_json().empty(), "Model::execution_plan"); });
}

} // namespace

// A camera's Run (--camera=<rtsp url>: a camera that is serving): RtspDecodedInput -> Output, its
// frames pulled in both forms and the Run closed; with --camera-model=<YOLOv8 package>, the camera
// into the model's stages too.
void camera_run(const std::string& url, const std::string& model_path) {
  nodes::groups::RtspDecodedInputOptions camera;
  camera.url = url;
  camera.source_fps = 30;
  {
    Graph g;
    g.add(nodes::groups::RtspDecodedInput(camera));
    g.add(nodes::Output());
    Run run = g.build(RunOptions{});
    for (int i = 0; i < 10; ++i) {
      Sample s;
      require(run.pull(5000, s) == PullStatus::Ok && !s.tensors.empty(),
              "a camera's frame (Sample)");
      require(run.pull(std::chrono::milliseconds(5000)).status() == PullStatus::Ok,
              "a camera's frame (TensorList)");
    }
    run.close();
    untouched("a camera's Run");
  }
  {
    // Graph::run: the tensor callback takes ten frames, then returns false; run() returns.
    Graph g;
    g.add(nodes::groups::RtspDecodedInput(camera));
    g.add(nodes::Output());
    int calls = 0;
    g.set_tensor_callback([&calls](const Tensor& t) {
      require(t.map(MapMode::Read).data != nullptr, "a camera's frame (Graph::run)");
      return ++calls < 10;
    });
    g.run();
    require(calls == 10, "Graph::run: ten callbacks, got " + std::to_string(calls));
    untouched("a camera's Graph::run");
  }
  if (model_path.empty()) {
    std::cout << "[skipped] a camera into a model: no --camera-model=<package> given\n";
    return;
  }
  Model::Options o;
  o.preprocess.kind = InputKind::Image;
  o.preprocess.enable = AutoFlag::On;
  o.preprocess.normalize.enable = AutoFlag::On;
  o.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
  o.decode_type = BoxDecodeType::YoloV8;
  o.score_threshold = 0.49F;
  o.nms_iou_threshold = 0.5F;
  o.top_k = 100;
  const Model model(model_path, o);
  Graph g;
  g.add(nodes::groups::RtspDecodedInput(camera));
  g.add(model.preprocess());
  g.add(model.inference());
  g.add(model.postprocess());
  g.add(nodes::Output());
  Run run = g.build(RunOptions{});
  for (int i = 0; i < 10; ++i) {
    require(run.pull(std::chrono::milliseconds(5000)).status() == PullStatus::Ok,
            "a camera's frame through the model");
  }
  run.close();
  untouched("a camera's Run into a model");
}

int main(int argc, char** argv) {
  std::string camera_url;
  std::string camera_model;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg.rfind("--camera=", 0) == 0) {
      camera_url = arg.substr(9);
    } else if (arg.rfind("--camera-model=", 0) == 0) {
      camera_model = arg.substr(15);
    }
  }
  try {
    sima_test::select_backend(argc, argv);
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
  const std::vector<ModelCase> models = model_cases(argc, argv);
  return sima_test::run_test("unit_dataflow_gstreamer_free_test", [&] {
    require(sima_test::on_dataflow(),
            "a process on the Dataflow backend (selected, or the default)");
    untouched("start");
    prewarm();
    cpu_tensors();
    host_graph();
    refusals();
    video_sender();
    kernels();
    stage_decode();
    if (device_memory()) {
      untouched("the device memory probe");
      device_tensors();
      device_graph(sima_test::legacy_input_policy::Cma, DeviceType::DSP);
      device_graph(sima_test::legacy_input_policy::Dms0, DeviceType::MLA);
      image_node();
    } else {
      std::cout << "[skipped] device tensors and device graphs: this build has no device memory\n";
    }
    for (const ModelCase& mc : models) {
      model_case(mc);
    }
    if (models.empty()) {
      std::cout << "[skipped] models: no --model=<package> given\n";
    }
    if (camera_url.empty()) {
      std::cout << "[skipped] camera: no --camera=<rtsp url> given\n";
    } else {
      camera_run(camera_url, camera_model);
    }
    untouched("the end");
  });
}
