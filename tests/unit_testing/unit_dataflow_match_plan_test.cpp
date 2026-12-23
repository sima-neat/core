// What the Dataflow backend's graph compiler makes of Models behind cameras and of matches by
// capture time (DataflowRunConfig::matched): the frames a Model reads, a match's branches and their
// order, which matches and cameras share a Session, the Outputs, what is refused, and that a graph
// without a match has none. No Session is made and no camera is opened. The rows with a Model run
// with a YOLOv8 package (SIMA_YOLO_TAR), one with a package of a Model of several inputs
// (SIMA_TEST_INPUTS_MODEL_PACKAGE).

#include "neat/runtime.h"
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/runtime/DataflowGraphCompiler.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

std::shared_ptr<Node> input(const std::string& name) {
  InputOptions options;
  options.shape = {4};
  options.dtype = TensorDType::Float32;
  return nodes::Input(name, options);
}

runtime::DataflowRunConfig plan(const Graph& graph) {
  pipeline_internal::DataflowNotCarried why;
  std::optional<runtime::DataflowRunConfig> config =
      runtime::plan_dataflow_run(graph, RunOptions{}, {}, "Graph::build", &why);
  require(config.has_value(),
          "not planned: " + pipeline_internal::dataflow_not_carried_sentence(why));
  return std::move(*config);
}

std::string refusal(const Graph& graph) {
  pipeline_internal::DataflowNotCarried why;
  require(!runtime::plan_dataflow_run(graph, RunOptions{}, {}, "Graph::build", &why), "refused");
  return pipeline_internal::dataflow_not_carried_sentence(why);
}

// "scene(objects cloud*)->[scene]": a match, its branches (* reused, @0 the frames of its
// component's first camera, %0 its Model's results, :0 those of the first Model behind an Input)
// and its Outputs.
std::string text(const runtime::DataflowRunConfig& config,
                 const runtime::DataflowMatchConfig& match) {
  std::string out = match.name + "(";
  for (const auto& branch : match.branches) {
    out += (out.back() == '(' ? "" : " ") + branch.name + (branch.reuse ? "*" : "");
    if (branch.from == runtime::DataflowMatchConfig::From::InputModel) {
      out += ":" + std::to_string(branch.model);
    } else if (branch.from != runtime::DataflowMatchConfig::From::Input) {
      out += (branch.from == runtime::DataflowMatchConfig::From::Frames ? "@" : "%") +
             std::to_string(branch.source);
    }
  }
  out += ")->";
  for (const std::size_t o : match.outputs) {
    out += runtime::dataflow_names_text(config.outputs[o].names);
  }
  return out;
}

void require_text(const std::string& actual, const std::string& expected) {
  require(actual == expected, "expected " + expected + ", got " + actual);
}

void rows() {
  const auto left = input("left");
  const auto right = input("right");
  const auto cloud = input("cloud");
  const OutputOptions match{.match_within = 20ms, .reuse_last = {}};
  const auto scene =
      nodes::Output("scene", {.match_within = 20ms, .reuse_last = {{"cloud", 100ms}}});
  const auto other = nodes::Output("other", match);
  const auto apart = nodes::Output("apart", match);

  // Connected in this order, whatever the order the nodes were added in.
  Graph app;
  app.connect(right, nodes::Output("raw"));
  app.connect(cloud, scene).connect(left, scene);
  app.connect(right, other).connect(left, other);
  app.connect(input("a"), apart).connect(input("b"), apart);
  app.connect(apart, nodes::Output("first")).connect(apart, nodes::Output("second"));
  const runtime::DataflowRunConfig config = plan(app);
  require(config.matched.size() == 2U, "two Sessions: the matches that share an Input, the others");
  const auto& shared = config.matched[0];
  require(shared.matches.size() == 2U && shared.inputs.size() == 3U, "left, right and cloud");
  require_text(text(config, shared.matches[0]), "scene(cloud* left)->[scene]");
  require_text(text(config, shared.matches[1]), "other(right left)->[other]");
  require_text(text(config, config.matched[1].matches.at(0)), "apart(a b)->[first][second]");
  for (const auto& in : config.inputs) {
    const std::string& name = in.names.front();
    require(in.match_links == (name == "left" ? 2U : 1U), "the links into matches of " + name);
    require(in.outputs.size() == (name == "right" ? 1U : 0U), "the Outputs of its own of " + name);
  }

  // A third match that shares an Input with each of two others makes the three one Session.
  Graph joined;
  const auto a = input("a");
  joined.connect(left, scene).connect(cloud, scene);
  joined.connect(a, apart).connect(input("b"), apart);
  joined.connect(left, other).connect(a, other);
  require(plan(joined).matched.size() == 1U && plan(joined).matched[0].matches.size() == 3U,
          "one Session of three matches");

  // The order is that of the connections to the Output, not of what is in front of them.
  Graph named;
  const auto first = nodes::Output("first");
  const auto second = nodes::Output("second");
  named.connect(left, first).connect(right, second);
  named.connect(second, other).connect(first, other);
  require_text(text(plan(named), plan(named).matched.at(0).matches.at(0)),
               "other(second first)->[other]");

  // The Output's own queue options hold for its matches.
  OutputOptions latest = OutputOptions::Latest();
  latest.match_within = 20ms;
  Graph newest;
  const auto last = nodes::Output("last", latest);
  newest.connect(left, last).connect(right, last);
  const runtime::DataflowOutputConfig out = plan(newest).outputs.at(0);
  require(out.terminal_drop && out.terminal_depth == 1, "Latest: one result waits, the newest");

  Graph plain;
  plain.connect(input("in"), nodes::Output("out"));
  require(plan(plain).matched.empty(), "no match, no match's Session");
}

std::shared_ptr<Node> camera(const std::string& name) {
  CameraInputOptions options;
  options.camera_name = name;
  return nodes::CameraInput(options);
}

std::shared_ptr<Node> usb_camera(const std::string& name, const std::string& format = "NV12") {
  CameraInputOptions options;
  options.transport = CameraTransport::USB;
  options.camera_name = name;
  options.width = 640;
  options.height = 480;
  options.format = format;
  return nodes::CameraInput(options);
}

Graph ip_camera() {
  nodes::groups::RtspDecodedInputOptions options;
  options.url = "rtsp://127.0.0.1:1/camera";
  return nodes::groups::RtspDecodedInput(options);
}

void camera_rows() {
  const OutputOptions match{.match_within = 20ms, .reuse_last = {}};
  const auto scene = nodes::Output("scene", match);
  const auto other = nodes::Output("other", match);
  {
    // A camera of each kind and an Input in one match: one Session, whatever is beside the match.
    const auto mipi = nodes::Output("mipi");
    const auto usb = nodes::Output("usb");
    const auto ip = nodes::Output("ip");
    const auto front = camera("cam0");
    Graph app;
    app.connect(input("cloud"), scene).connect(front, nodes::Output("front"));
    app.connect(front, mipi).connect(mipi, scene);
    app.connect(usb_camera("usb-0"), usb).connect(usb, scene);
    app.connect(ip_camera(), ip).connect(ip, scene);
    const runtime::DataflowRunConfig config = plan(app);
    require(config.cameras.size() == 1U && config.matched.size() == 1U, "one Session");
    require(config.cameras[0]->chains.size() == 3U && config.cameras[0]->matched == 0U,
            "of the three cameras");
    require_text(text(config, config.matched[0].matches.at(0)),
                 "scene(cloud mipi@0 usb@1 ip@2)->[scene]");
    require(config.cameras[0]->outputs.size() == 1U, "and the camera's own Output");
    require_text(runtime::dataflow_names_text(config.outputs[config.cameras[0]->outputs[0]].names),
                 "[front]");
  }
  {
    // Two matches that share a camera are one Session; a camera of neither has its own.
    const auto left = nodes::Output("left");
    const auto right = nodes::Output("right");
    Graph app;
    app.connect(camera("alone"), nodes::Output("own"));
    app.connect(camera("cam0"), left).connect(camera("cam1"), right);
    app.connect(left, scene).connect(right, scene);
    app.connect(right, other).connect(input("cloud"), other);
    const runtime::DataflowRunConfig config = plan(app);
    require(config.cameras.size() == 2U && config.matched.size() == 1U, "two Sessions");
    require(!config.cameras[0]->matched && config.cameras[0]->chains.size() == 1U, "one alone");
    require_text(text(config, config.matched[0].matches.at(0)), "scene(left@0 right@1)->[scene]");
    require_text(text(config, config.matched[0].matches.at(1)), "other(right@1 cloud)->[other]");
  }
  {
    // Two matches with nothing in common, one of cameras and one of Inputs.
    const auto left = nodes::Output("left");
    const auto right = nodes::Output("right");
    Graph app;
    app.connect(input("a"), other).connect(input("b"), other);
    app.connect(camera("cam0"), left).connect(camera("cam1"), right);
    app.connect(left, scene).connect(right, scene);
    const runtime::DataflowRunConfig config = plan(app);
    require(config.cameras.size() == 1U && config.cameras[0]->matched == 1U &&
                config.matched.size() == 2U && config.matched[0].cameras.empty(),
            "a Session each");
  }

  // What a match takes of a camera.
  {
    nodes::groups::RtspEncodedInputOptions options;
    options.url = "rtsp://127.0.0.1:1/camera";
    const auto units = nodes::Output("units");
    Graph app;
    app.connect(nodes::groups::RtspEncodedInput(options), units).connect(units, scene);
    app.connect(input("cloud"), scene);
    require_text(
        refusal(app),
        "branch \"units\" of Output \"scene\" is not carried by the Dataflow backend: it is "
        "the camera's encoded stream, and a match on this backend takes a camera's "
        "decoded frames: put a decoder (SimaDecode) in front of \"scene\"");
  }
  {
    // Two cameras joined into one consumer: a merge, whose cameras and results no match takes.
    Graph joined("joined");
    joined.add(nodes::Input("frame"));
    joined.add(nodes::Output("frames"));
    Graph first;
    first.add(camera("cam0"));
    Graph second;
    second.add(camera("cam1"));
    const auto left = nodes::Output("left");
    Graph beside;
    beside.connect(first, joined).connect(second, joined);
    beside.connect(first, left).connect(left, scene).connect(input("cloud"), scene);
    require_text(refusal(beside),
                 "branch \"left\" of Output \"scene\" is not carried by the Dataflow backend: its "
                 "camera also feeds a merge (GraphLinkPolicy::RealtimeLatestByStream), and on this "
                 "backend a camera is in a merge or in matches: use a second Graph for the merge");
    Graph behind;
    behind.connect(first, joined).connect(second, joined);
    behind.connect(joined, scene).connect(input("cloud"), scene);
    require_text(refusal(behind),
                 "branch \"frames\" of Output \"scene\" is not carried by the Dataflow backend: it "
                 "joins several cameras (GraphLinkPolicy::RealtimeLatestByStream), and a branch of "
                 "a match is one source: connect each camera to \"scene\" by itself");
  }
}

// The route of `model` behind `source`, planned for one frame of that camera as its Run plans it.
std::string planned(const std::shared_ptr<Node>& source, const Model& model,
                    const runtime::DataflowDecodedFrame& frame) {
  Graph app;
  app.connect(source, model).connect(model, nodes::Output("objects"));
  const runtime::DataflowRunConfig config = plan(app);
  pipeline_internal::DataflowNotCarried why;
  const auto manifest = runtime::dataflow_model_manifest(
      config.cameras.at(0)->chains.at(0).model_route, {}, &why, &frame);
  const auto route =
      manifest ? runtime::plan_dataflow_route_stages(*manifest, {}, {}, {}, &why, &frame) : nullptr;
  require(route != nullptr, "planned: " + pipeline_internal::dataflow_not_carried_sentence(why));
  std::string text = route->text + "; " + route->output.caps + "; " + route->frame_format + " to " +
                     route->output.preprocess.value().color_out + "; planes";
  const auto& kernel = std::get<runtime::DataflowModelStage::Kernel>(route->stages.at(0).kind);
  for (const auto& plane : kernel.packed_inputs) {
    text += " " + std::to_string(plane.bytes) + " at " + std::to_string(plane.offset);
  }
  return text;
}

// The frames a Model reads behind a camera: those it names, and the camera's own when it names
// none.
void camera_format_rows(const std::string& package) {
  using Frame = runtime::DataflowDecodedFrame;
  Model::Options image;
  image.preprocess.kind = InputKind::Image;
  Model::Options preset;
  preset.preprocess.preset = NormalizePreset::COCO_YOLO;
  Model::Options both = preset;
  both.preprocess.kind = InputKind::Image;
  for (Model::Options options : {image, preset, both}) {
    const Model unset(package, options);
    options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
    const Model nv12(package, options);
    for (const auto& [source, frame] :
         {std::pair(camera("cam0"), Frame{640, 480, 768, 0, 368640, 552960}),
          {usb_camera("usb-0", "NV16"), {640, 480, 640, 0, 307200, 614400, Frame::Format::NV16}},
          {usb_camera("usb-0", "YUYV"), {640, 480, 1280, 0, 0, 614400, Frame::Format::YUYV}}}) {
      require_text(planned(source, unset, frame), planned(source, nv12, frame));
    }
  }

  const auto refused = [](const std::shared_ptr<Node>& source, const Model& model,
                          const std::string& formats, const std::string& hint) {
    Graph app;
    app.connect(source, model).connect(model, nodes::Output("objects"));
    std::string text;
    try {
      (void)plan(app);
    } catch (const NeatError& e) {
      text = e.report().error_code + ": " + e.what();
    }
    require_contains(text, "misconfig.media_format", formats);
    require_contains(text, formats, formats);
    require_contains(text, hint, formats);
  };
  // A format that the program names stays, wherever it names it.
  Model::Options rgb = image;
  rgb.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
  Model::Options transform = image;
  Transform convert;
  convert.type = TransformType::ColorConvert;
  convert.color_convert.input_format = PreprocessColorFormat::RGB;
  transform.preprocess.transforms = {convert};
  for (const Model::Options& options : {rgb, transform}) {
    refused(camera("cam0"), Model(package, options),
            "Expected format: RGB (the Model's input format)\nReceived format: NV12",
            "Leave preprocess.color_convert.input_format unset");
  }
  for (const char* format : {"NV12", "NV16", "YUYV"}) {
    refused(usb_camera("usb-0", format), Model(package),
            std::string("Expected format: a ready tensor (the Model prepares no images)\n"
                        "Received format: ") +
                format,
            "Set preprocess.kind = InputKind::Image");
  }
}

// Each camera with a Model of its own: its frames and its results are branches of one match.
void model_rows(const std::string& package) {
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
  const Model left(package, options);
  const Model right(package, options);
  const auto scene = nodes::Output("scene", {.match_within = 20ms, .reuse_last = {}});
  const auto pair = nodes::Output("pair", {.match_within = 20ms, .reuse_last = {}});
  Graph app;
  for (const auto& [name, model] : {std::pair("left", &left), std::pair("right", &right)}) {
    const std::string side = name;
    const auto frames = nodes::Output(side + " frames");
    const auto objects = nodes::Output(side + " objects");
    const auto source = camera(side);
    app.connect(source, frames).connect(frames, scene);
    app.connect(source, *model).connect(*model, objects).connect(objects, pair);
  }
  app.connect(input("cloud"), scene);
  const runtime::DataflowRunConfig config = plan(app);
  require(config.matched.size() == 1U && config.cameras.size() == 1U, "one Session");
  require_text(text(config, config.matched[0].matches.at(0)),
               "scene(left frames@0 right frames@1 cloud)->[scene]");
  require_text(text(config, config.matched[0].matches.at(1)),
               "pair(left objects%0 right objects%1)->[pair]");
}

Model detector(const std::string& package, PreprocessColorFormat format) {
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  options.preprocess.color_convert.input_format = format;
  return Model(package, options);
}

std::shared_ptr<Node> frames(FormatTag format = FormatTag::BGR, int width = 640, int height = 480) {
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = format;
  options.width = width;
  options.height = height;
  options.depth = format == FormatTag::NV12 ? 1 : 3;
  return nodes::Input("frames", options);
}

// Models behind pushed Inputs: their results are branches as the frames are, in one Session.
void pushed_model_rows(const std::string& package) {
  const Model model = detector(package, PreprocessColorFormat::BGR);
  const Model second = detector(package, PreprocessColorFormat::BGR);
  const Model nv12 = detector(package, PreprocessColorFormat::NV12);
  const Model unset = detector(package, PreprocessColorFormat::Auto);
  const OutputOptions match{.match_within = 0ms, .reuse_last = {}};
  const auto scene = nodes::Output("scene", match);
  const auto objects = nodes::Output("objects");
  const auto people = nodes::Output("people");
  {
    const auto source = frames();
    Graph app;
    app.connect(source, scene).connect(source, model).connect(model, objects);
    app.connect(objects, scene).connect(input("cloud"), scene);
    app.connect(source, second).connect(second, people).connect(people, scene);
    app.connect(model, nodes::Output("own")).connect(source, nodes::Output("raw"));
    const runtime::DataflowRunConfig config = plan(app);
    require(config.matched.size() == 1U && config.matched[0].inputs.size() == 2U, "one Session");
    require_text(text(config, config.matched[0].matches.at(0)),
                 "scene(frames objects:0 cloud people:1)->[scene]");
    const auto& in = config.inputs[config.inputs[0].names.front() == "frames" ? 0U : 1U];
    require(in.models.size() == 2U && in.match_links == 3U, "a link into the match, two to Models");
    require(in.outputs.size() == 1U && in.models[0].outputs.size() == 1U &&
                in.models[1].outputs.empty(),
            "the Outputs beside the match");
  }
  {
    // Beside a camera: the camera's Session has it all.
    const auto source = frames();
    const auto left = nodes::Output("left");
    Graph app;
    app.connect(source, model).connect(model, objects).connect(objects, scene);
    app.connect(camera("cam0"), left).connect(left, scene);
    const runtime::DataflowRunConfig config = plan(app);
    require(config.cameras.size() == 1U && config.cameras[0]->matched == 0U, "one Session");
    require_text(text(config, config.matched[0].matches.at(0)), "scene(objects:0 left@0)->[scene]");
  }
  {
    // Without a match: a Session of the same kind. One Model alone keeps its own.
    const auto source = frames();
    Graph app;
    app.connect(source, nodes::Output("raw")).connect(source, model).connect(model, objects);
    const runtime::DataflowRunConfig config = plan(app);
    require(config.matched.size() == 1U && config.matched[0].matches.empty(), "no match in it");
    Graph alone;
    alone.connect(frames(), model).connect(model, objects);
    require(plan(alone).matched.empty(), "Input, Model, Output: as before");
  }

  // What is refused.
  const auto beside = [&](const std::shared_ptr<Node>& source, const Model& behind) {
    Graph app;
    app.connect(source, scene).connect(source, behind).connect(behind, objects);
    app.connect(objects, scene);
    return app;
  };
  const std::string frames_are = "Input [frames] is not carried by the Dataflow backend: ";
  const std::string one_size =
      "it declares no one frame size, and the frames that a Model and other branches share have "
      "one: set InputOptions::width and height, and resize the frames before the push";
  require_text(refusal(beside(nodes::Input("frames"), model)),
               "Input \"frames\" is not carried by the Dataflow backend: it declares no shape, and "
               "an Input of a match is bound when the graph is built: declare it with "
               "nodes::Input(\"frames\", options) or Graph::input(name, shape, dtype, max_shape)");
  for (const auto& [format, behind] :
       {std::pair(FormatTag::BGR, &model), {FormatTag::NV12, &nv12}}) {
    InputOptions bounded;
    bounded.payload_type = PayloadType::Image;
    bounded.format = format;
    bounded.max_width = 640;
    bounded.max_height = 480;
    bounded.max_depth = format == FormatTag::NV12 ? 1 : 3;
    require_text(refusal(beside(nodes::Input("frames", bounded), *behind)), frames_are + one_size);
  }
  require_text(refusal(beside(frames(FormatTag::NV12, 641, 480), nv12)),
               frames_are + "it declares NV12 frames of a size its Model does not take as they "
                            "are: declare an even width and height, within the Model's largest "
                            "frame");
  // The declared format of the frames is the Model's.
  const Model rgb = detector(package, PreprocessColorFormat::RGB);
  InputOptions shaped;
  shaped.shape = {480, 640, 3};
  shaped.dtype = TensorDType::UInt8;
  InputOptions shaped_bgr = shaped;
  shaped_bgr.format = FormatTag::BGR;
  for (const auto& [source, behind, fact] :
       {std::tuple(frames(FormatTag::BGR), &rgb, "BGR frames where the model reads RGB frames: "),
        std::tuple(frames(FormatTag::RGB), &model, "RGB frames where the model reads BGR frames: "),
        std::tuple(frames(FormatTag::GRAY8), &model,
                   "GRAY8 frames where the model reads BGR frames: "),
        std::tuple(frames(FormatTag::NV12), &model,
                   "NV12 frames where the model reads BGR frames: "),
        std::tuple(frames(FormatTag::NV12), &unset,
                   "NV12 frames where the model reads RGB frames: "),
        std::tuple(frames(FormatTag::BGR), &nv12, "BGR frames where the model reads NV12 frames: "),
        std::tuple(nodes::Input("frames", shaped_bgr), &rgb,
                   "BGR frames where the model reads RGB frames: ")}) {
    require_contains(refusal(beside(source, *behind)),
                     frames_are + "what it declares does not fit its Model: " + fact, fact);
  }
  {
    const auto source = nodes::Input("frames", shaped); // it says no format
    Graph app = beside(source, model);
    app.connect(source, rgb).connect(rgb, people);
    require_contains(refusal(app),
                     "it reads what is pushed into Input [frames] in another form than the Model "
                     "beside it, and the Models behind one Input on this backend read one form: "
                     "give it an Input of its own, and push each item into both",
                     "a BGR and an RGB Model");
  }
  {
    // A declared shape that is no frame.
    InputOptions flat;
    flat.shape = {640, 3};
    flat.dtype = TensorDType::UInt8;
    require_contains(refusal(beside(nodes::Input("frames", flat), model)),
                     "the Input's declared shape is not a UInt8 frame [height, width, channels]",
                     "a shape of rank 2");
  }
  // Two sources in front of one Model: its results are of neither.
  for (const auto& [first, second_source, named] :
       {std::tuple(nodes::Input("left"), nodes::Input("right"),
                   "node Input 'left' and node Input 'right'"),
        std::tuple(camera("cam0"), camera("cam1"), "node CameraInput")}) {
    const auto both = nodes::Output("both");
    Graph app;
    app.connect(first, both).connect(second_source, both).connect(both, model);
    app.connect(model, objects).connect(objects, scene).connect(input("cloud"), scene);
    const std::string text = refusal(app);
    require_contains(text, "branch \"objects\" of Output \"scene\" is not carried", "two sources");
    require_contains(text, named, "two sources: which");
    require_contains(text, "and a branch of a match is one source: put a Model behind each",
                     "two sources: what to do");
  }
  {
    const auto source = frames();
    Graph app = beside(source, model);
    app.connect(model, nodes::Output("own", OutputOptions::Latest()));
    require_contains(refusal(app), "option OutputOptions::drop behind a model", "a Model's Output");
  }
  {
    const auto source = frames();
    Graph app = beside(source, model);
    app.connect(model, second).connect(second, people);
    require_contains(refusal(app),
                     "it is behind node Input 'frames', and on this backend an Input feeds "
                     "Outputs, matches and Models, each one line of stages whose results go to "
                     "Outputs and matches",
                     "a Model behind a Model");
  }
  {
    Graph app;
    app.connect(frames(), scene).connect(input("cloud"), scene);
    app.connect(scene, model).connect(model, objects);
    require_contains(refusal(app), "on this backend a match goes to Outputs only",
                     "a match in front of a Model");
  }
}

// A Model of several inputs is alone behind its Input.
void several_inputs_rows(const std::string& package) {
  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  const Model model(package, options);
  const Graph preprocess = model.preprocess();
  const Graph inference = model.inference();
  const auto source = input("frames");
  const auto objects = nodes::Output("objects");
  const auto scene = nodes::Output("scene", {.match_within = 0ms, .reuse_last = {}});
  Graph app;
  app.connect(source, scene).connect(source, preprocess).connect(preprocess, inference);
  app.connect(inference, objects).connect(objects, scene);
  require_contains(refusal(app),
                   " inputs beside a match or another branch of its Input, and on this backend "
                   "such a Model is alone behind its Input: pull its results, and push them with "
                   "the stamp of their frame",
                   "a Model of several inputs");
}

} // namespace

RUN_TEST("unit_dataflow_match_plan_test", ([] {
           set_backend(RunBackend::Dataflow);
           rows();
           camera_rows();
           if (const char* package = std::getenv("SIMA_YOLO_TAR")) {
             camera_format_rows(package);
             model_rows(package);
             pushed_model_rows(package);
           } else {
             std::cout << "[SKIP] a Model behind a camera or an Input: no SIMA_YOLO_TAR\n";
           }
           if (const char* package = std::getenv("SIMA_TEST_INPUTS_MODEL_PACKAGE")) {
             several_inputs_rows(package);
           }
         }));
