// What the Dataflow backend's graph compiler makes of Models behind cameras and of matches by
// capture time (DataflowRunConfig::matched): the frames a Model reads, a match's branches and their
// order, which matches and cameras share a Session, the Outputs, what is refused, and that a graph
// without a match has none. No Session is made and no camera is opened. The rows with a Model run
// with a YOLOv8 package (SIMA_YOLO_TAR), one with a package of a Model of several inputs
// (SIMA_TEST_INPUTS_MODEL_PACKAGE); those of images into such a Model with a package made here.

#include "graphs/Fragments.h"
#include "neat/runtime.h"
#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/groups/RtspDecodedInput.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "nodes/sima/ImageTransform.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/SimaArgMax.h"
#include "nodes/sima/SimaPillarScatter.h"
#include "nodes/sima/SimaVoxelize.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "pipeline/runtime/DataflowGraphCompiler.h"
#include "pipeline/runtime/DataflowMatchRun.h"
#include "pipeline/runtime/DataflowMediaSource.h"
#include "pipeline/runtime/DataflowModelRoute.h"
#include "support/graph_validate.h"
#include "packed_inputs_fixture.h"
#include "test_main.h"
#include "test_utils.h"
#include "tracker_model_fixture.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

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
  (void)sima_test::validated(graph, "", "a planned graph");
  return std::move(*config);
}

std::string refusal(const Graph& graph) {
  pipeline_internal::DataflowNotCarried why;
  require(!runtime::plan_dataflow_run(graph, RunOptions{}, {}, "Graph::build", &why), "refused");
  (void)sima_test::validated(graph, why.code ? why.code : error_codes::kPipelineShape, why.fact);
  return pipeline_internal::dataflow_not_carried_sentence(why);
}

std::string mistake(const Graph& graph);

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
  options.buffer_name = name; // two cameras of one buffer_name do not merge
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

// A Combine in front of processing Nodes, one line: its branches in the order in which it names
// them, planned at the build when every Input declares its tensor, else with the first whole frame.
void combine_node_rows() {
  SimaVoxelizeOptions options;
  options.voxel_size = {1.F, 1.F, 4.F};
  options.point_cloud_range = {0.F, 0.F, -2.F, 8.F, 8.F, 2.F};
  options.max_pillars = 4;
  options.max_points_per_pillar = 2;
  options.target = SimaKernelTarget::CPU;
  const auto points = [](std::vector<std::int64_t> shape, std::vector<std::int64_t> most = {}) {
    InputOptions of;
    of.payload_type = PayloadType::Tensor;
    of.dtype = shape.empty() ? of.dtype : TensorDType::Float32;
    of.shape = std::move(shape);
    of.max_shape = std::move(most);
    return of;
  };
  InputOptions count;
  count.payload_type = PayloadType::Tensor;
  count.dtype = TensorDType::Int32;
  count.shape = {1};
  const auto add_line = [&](Graph& app, const std::string& name, const InputOptions& cloud) {
    Graph join = graphs::Combine({name + "points", name + "count"}, name + "in");
    Graph first(name + "count"), second(name + "points"), node(name + "voxels");
    first.add(nodes::Input(name + "count", count));
    second.add(nodes::Input(name + "points", cloud));
    node.add(nodes::Input(name + "in")).add(nodes::Queue()).add(nodes::SimaVoxelize(options));
    node.add(nodes::Output(name + "out"));
    app.connect(first, join);
    app.connect(second, join);
    app.connect(join, node);
  };
  for (const InputOptions& cloud : {points({16, 4}), points({-1, 4}, {16, 4}), points({})}) {
    const bool declared = !cloud.shape.empty();
    Graph app;
    add_line(app, "", cloud);
    const runtime::DataflowRunConfig config = plan(app);
    require(config.matched.size() == 1U && config.matched[0].matches.size() == 1U, "one Session");
    const runtime::DataflowMatchConfig& match = config.matched[0].matches[0];
    require_text(text(config, match), "in(points count)->[out]");
    require(match.node && (match.model != nullptr) == declared, "planned when all is declared");
    for (const runtime::DataflowInputConfig& in : config.inputs) {
      const std::string& name = in.names.front();
      require(in.matched_by_node && in.matched_on_a65 && in.matched_on_ev74 == !declared,
              "which core reads " + name);
      require(name == "count" || !declared || in.input.shape == std::vector<std::int64_t>{16, 4},
              "a declared bound is the size");
    }
  }
  // Two lines and an Output behind one Combine: a match each, of the same branches, in one Session.
  // The Output has the branches as they were connected, a Node as the Combine names them.
  {
    const auto join = graphs::Combine({"points", "count"}, "in");
    const auto line = [&](const std::string& out) {
      Graph node(out);
      node.add(nodes::Input("in")).add(nodes::SimaVoxelize(options)).add(nodes::Output(out));
      return node;
    };
    Graph first("count"), second("points"), whole("whole"), app;
    first.add(nodes::Input("count", count));
    second.add(nodes::Input("points", points({16, 4})));
    whole.add(nodes::Input("in")).add(nodes::Output("whole"));
    app.connect(first, join);
    app.connect(second, join);
    app.connect(join, line("one"));
    app.connect(join, whole);
    app.connect(join, line("two"));
    const runtime::DataflowRunConfig config = plan(app);
    require(config.matched.size() == 1U && config.matched[0].matches.size() == 3U, "one Session");
    const auto& matches = config.matched[0].matches;
    require_text(text(config, matches[0]), "in(count points)->[whole]");
    require_text(text(config, matches[1]), "in(points count)->[one]");
    require_text(text(config, matches[2]), "in(points count)->[two]");
    require(!matches[0].node && matches[1].model && matches[2].model, "planned at the build");
    require(config.inputs[0].match_links == 3U && config.inputs[1].match_links == 3U, "links");
  }
  // Two such lines of Inputs of their own are two Sessions.
  Graph app;
  add_line(app, "a_", points({16, 4}));
  add_line(app, "b_", points({}));
  require(plan(app).matched.size() == 2U, "two lines");
}

// A match by capture time in front of processing Nodes, one line and nothing beside it. What a
// refusal says to do is planned as well.
void time_node_rows() {
  const auto declared = [](const std::string& name, std::vector<std::int64_t> shape,
                           TensorDType dtype) {
    InputOptions of;
    of.payload_type = PayloadType::Tensor;
    of.shape = std::move(shape);
    of.dtype = dtype;
    return nodes::Input(name, of);
  };
  const auto scatter = [] {
    SimaPillarScatterOptions of;
    of.rows = 4;
    of.columns = 6;
    return nodes::SimaPillarScatter(of);
  };
  const OutputOptions within{.match_within = 20ms, .reuse_last = {}};
  const auto pairs_of = [&](const std::map<std::string, std::chrono::milliseconds>& reuse) {
    return nodes::Output("pairs", {.match_within = 20ms, .reuse_last = reuse});
  };
  // `features` and two Inputs into `pairs`.
  const auto features = declared("features", {5, 16}, TensorDType::Int8);
  const auto connect = [&](Graph& app, const std::shared_ptr<Node>& first,
                           const std::shared_ptr<Node>& pairs) {
    app.connect(first, pairs)
        .connect(declared("xy", {5, 2}, TensorDType::Int32), pairs)
        .connect(declared("count", {1}, TensorDType::Int32), pairs);
  };
  const auto match_of = [](const runtime::DataflowRunConfig& config) -> const auto& {
    require(config.matched.size() == 1U && config.matched[0].matches.size() == 1U, "one match");
    return config.matched[0].matches[0];
  };

  // The k-th branch that is connected is the Node's k-th input. First in the match is the one that
  // gives a result its identity: the first that is not in reuse_last.
  for (const auto& [reuse, expected, items] :
       {std::tuple(std::map<std::string, std::chrono::milliseconds>{},
                   "pairs(features xy count)->[out]", std::vector<std::size_t>{0, 1, 2}),
        std::tuple(std::map<std::string, std::chrono::milliseconds>{{"xy", 1h}},
                   "pairs(features xy* count)->[out]", std::vector<std::size_t>{0, 1, 2}),
        std::tuple(std::map<std::string, std::chrono::milliseconds>{{"features", 1h}, {"xy", 1h}},
                   "pairs(count features* xy*)->[out]", std::vector<std::size_t>{2, 0, 1})}) {
    const auto pairs = pairs_of(reuse);
    const auto node = scatter();
    const auto search = nodes::SimaArgMax({});
    Graph app;
    connect(app, features, pairs);
    app.connect(pairs, node).connect(node, search).connect(search, nodes::Output("out"));
    const runtime::DataflowRunConfig config = plan(app);
    const runtime::DataflowMatchConfig& match = match_of(config);
    require_text(text(config, match), expected);
    require(match.node && match.model && match.model->stages.size() == 2U && !match.in_turn(),
            "a Node of three inputs and one behind it, matched by time");
    for (std::size_t k = 0; k < items.size(); ++k) {
      require(match.branches[k].item == items[k], std::string("the Node's inputs, ") + expected);
    }
  }

  // Places that a camera's line of Nodes finds: planned at once when the camera's size is stated,
  // else (an IP camera's) once it is connected. The pushed features are then bound to the memory of
  // both cores.
  for (const bool stated : {false, true}) {
    const auto xy = nodes::Output("xy");
    const auto pairs = pairs_of({{"features", 1h}, {"count", 1h}});
    const auto node = scatter();
    std::shared_ptr<Node> last = nodes::ColorConvert({.output_format = ImageFormat::RGB});
    Graph app;
    app.connect(features, pairs);
    if (stated) {
      app.connect(camera("cam0"), last);
    } else {
      app.connect(ip_camera(), last);
    }
    for (const std::shared_ptr<Node>& next :
         {nodes::Resize({.width = 2, .height = 5}), nodes::SimaArgMax({}), xy, pairs}) {
      app.connect(last, next);
      last = next;
    }
    app.connect(declared("count", {1}, TensorDType::Int32), pairs);
    app.connect(pairs, node).connect(node, nodes::Output("out"));
    const runtime::DataflowRunConfig config = plan(app);
    require_text(text(config, match_of(config)), "pairs(xy%0 features* count*)->[out]");
    require((match_of(config).model != nullptr) == stated,
            stated ? "planned at once" : "planned once connected");
    require(config.inputs[0].matched_on_ev74 == !stated, "which cores read the features");
  }

  // The program of the documentation: a camera's Model gives the features, on the EV74.
  {
    Model::Options options;
    options.preprocess.kind = InputKind::Image;
    options.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
    const Model columns(
        sima_test::image_model_package("columns", {{"image", {1, 640, 640, 3}}}, {{1, 512, 1, 16}}),
        options);
    const Graph prepare = columns.preprocess();
    const Graph infer = columns.inference();
    const auto of_model = nodes::Output("features");
    const auto pairs = pairs_of({{"count", std::chrono::milliseconds::max()}});
    const auto grid =
        nodes::SimaPillarScatter({.rows = 480, .columns = 160, .target = SimaKernelTarget::DSP});
    Graph app;
    app.connect(camera("cam0"), prepare).connect(prepare, infer);
    app.connect(infer, of_model).connect(of_model, pairs);
    app.connect(declared("cells", {512, 2}, TensorDType::Int32), pairs);
    app.connect(declared("count", {1}, TensorDType::Int32), pairs);
    app.connect(pairs, grid).connect(grid, nodes::Output("grid"));
    const runtime::DataflowRunConfig config = plan(app);
    const runtime::DataflowMatchConfig& match = match_of(config);
    require_text(text(config, match), "pairs(features%0 cells count*)->[grid]");
    require(match.model && match.model->ev74_input, "planned at the build, on the EV74");
  }

  // What the refusals say.
  const auto refused = [](const std::string& text, const std::string& fact,
                          const std::string& hint) {
    require_contains(text, fact, hint);
    require_contains(text, hint, fact);
  };
  const auto pairs = nodes::Output("pairs", within);
  const std::string its =
      "Output \"pairs\" matches by capture time, and its matches go on into node ";
  for (const bool output : {true, false}) { // an Output beside the line, or a second line
    const auto one = scatter();
    const auto two = scatter();
    Graph app;
    connect(app, features, pairs);
    app.connect(pairs, one).connect(one, nodes::Output("out"));
    if (output) {
      app.connect(pairs, nodes::Output("beside"));
    } else {
      app.connect(pairs, two).connect(two, nodes::Output("beside"));
    }
    const std::string text = mistake(app);
    refused(text, its,
            "end in Output \"pairs\", and push what you pull from it into a Graph for "
            "each of them");
    require_contains(text, "and into something else beside it", "what is refused");
  }
  { // what it says: the match ends in its Output, and a Graph takes what is pulled
    Graph app, next;
    const auto node = scatter();
    connect(app, features, pairs);
    next.connect(nodes::Input("in"), node).connect(node, nodes::Output("out"));
    require_text(text(plan(app), match_of(plan(app))), "pairs(features xy count)->[pairs]");
    (void)plan(next);
  }
  {
    const auto frames = nodes::Output("frames");
    const auto node = scatter();
    Graph app;
    app.connect(camera("cam0"), frames);
    connect(app, frames, pairs);
    app.connect(pairs, node).connect(node, nodes::Output("out"));
    refused(refusal(app), "it is a camera's frames, and node ",
            "end in Output \"pairs\", and push what you pull from it into a Graph with that Node");
  }
  {
    const auto node = scatter();
    Graph app;
    connect(app, nodes::Input("features"), pairs);
    app.connect(pairs, node).connect(node, nodes::Output("out"));
    refused(refusal(app),
            "Input \"features\" is not carried by the Dataflow backend: it declares "
            "no tensor, and node ",
            "set InputOptions::shape and dtype");
  }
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
    require(plan(app).inputs.at(0).models.size() == 1U, "a Model's Output that drops");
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
    require_contains(refusal(app),
                     "Input \"frames\" is not carried by the Dataflow backend: it "
                     "declares no tensor, and node ",
                     "a match in front of a Model of one input");
  }
}

// A Combine goes on into a Model, by itself or behind a Node of the program's own.
void combine_into_model_rows() {
  const Model::Options options = [] {
    Model::Options out;
    out.preprocess.kind = InputKind::Tensor;
    out.processcvu.pre_run_target = "CPU";
    out.processcvu.post_run_target = "CPU";
    return out;
  }();
  using Shape = std::vector<std::int64_t>;
  const Shape canvas{1, 4, 6, 16};
  const Shape small{1, 4, 4, 2};
  const Model one(sima_test::image_model_package("canvas", {{"canvas", canvas}}, {{1, 4, 6, 2}}),
                  options);
  const Model two(
      sima_test::image_model_package("two", {{"left", canvas}, {"right", small}}, {{1, 4, 6, 2}}),
      options);
  const auto declared = [](const std::string& name, const Shape& shape, TensorDType dtype) {
    InputOptions of;
    of.payload_type = PayloadType::Tensor;
    of.shape = shape;
    of.dtype = dtype;
    return nodes::Input(name, of);
  };
  const auto scatter = [] {
    SimaPillarScatterOptions of;
    of.rows = 4;
    of.columns = 6;
    return nodes::SimaPillarScatter(of);
  };
  // The three tensors of a scatter, in front of `next`.
  const auto combined = [&](Graph& app, const auto& next, const OutputOptions& options_of_pair) {
    const auto pair = nodes::Output("pair", options_of_pair);
    app.connect(declared("features", {5, 16}, TensorDType::Int8), pair)
        .connect(declared("xy", {5, 2}, TensorDType::Int32), pair)
        .connect(declared("count", {1}, TensorDType::Int32), pair);
    app.connect(pair, next);
  };
  const auto behind = [](const runtime::DataflowRunConfig& config) -> const auto& {
    require(config.matched.size() == 1U && config.matched[0].matches.size() == 1U, "one match");
    require(config.matched[0].matches[0].model != nullptr, "planned at the build");
    return config.matched[0].matches[0];
  };
  for (const auto& [post, matched] :
       {std::pair(false, OutputOptions{.combine_policy = CombinePolicy::ByFrame}),
        std::pair(true, OutputOptions{.combine_policy = CombinePolicy::ByFrame}),
        std::pair(false, OutputOptions{.match_within = 20ms}),
        std::pair(true, OutputOptions{.match_within = 20ms})}) {
    const auto node = scatter();
    const Graph inference = one.inference();
    const Graph results = one.postprocess();
    Graph app;
    combined(app, node, matched);
    app.connect(node, inference);
    if (post) {
      app.connect(inference, results).connect(results, nodes::Output("out"));
    } else {
      app.connect(inference, nodes::Output("out"));
    }
    const runtime::DataflowRunConfig config = plan(app);
    const runtime::DataflowMatchConfig& match = behind(config);
    require_text(text(config, match), "pair(features xy count)->[out]");
    require(!match.of_model && match.model->inputs.size() == 3U &&
                match.model->stages.size() == (post ? 3U : 2U),
            "the Node, the MLA and what is behind it");
  }
  // The first tensors plan it where the Inputs do not declare theirs.
  {
    const auto pair = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    const auto node = scatter();
    const Graph inference = one.inference();
    Graph app;
    app.connect(nodes::Input("features"), pair).connect(nodes::Input("xy"), pair);
    app.connect(nodes::Input("count"), pair).connect(pair, node);
    app.connect(node, inference).connect(inference, nodes::Output("out"));
    require(!plan(app).matched.at(0).matches.at(0).model, "planned with the first frame");
  }
  // A Model of two inputs, straight behind the Combine: the k-th tensor is its k-th input.
  const auto straight = [&](const Model& model, const Shape& second) {
    const auto pair = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    const Graph pre = model.preprocess();
    const Graph inference = model.inference();
    Graph app;
    app.connect(declared("left", canvas, TensorDType::Float32), pair)
        .connect(declared("right", second, TensorDType::Float32), pair);
    app.connect(pair, pre).connect(pre, inference).connect(inference, nodes::Output("out"));
    return app;
  };
  {
    const runtime::DataflowRunConfig config = plan(straight(two, small));
    const runtime::DataflowMatchConfig& match = behind(config);
    require(match.of_model && match.model->inputs.size() == 2U, "the Model's own first stage");
  }
  require_contains(refusal(straight(two, {1, 4, 4, 1})), "it reads ", "a tensor it does not take");
  // A branch that is the results of a Model behind an Input; of the Input beside it itself too.
  for (const bool itself : {false, true}) {
    const Model wide(sima_test::image_model_package(
                         "wide", {{"left", canvas}, {"right", {1, 4, 6, 2}}}, {{1, 4, 6, 2}}),
                     options);
    const auto pair = nodes::Output("pair", {.combine_policy = CombinePolicy::ByFrame});
    const auto left = declared("left", canvas, TensorDType::Float32);
    const auto other = declared("other", canvas, TensorDType::Float32);
    const Graph first = one.graph();
    const Graph pre = wide.preprocess();
    const Graph inference = wide.inference();
    Graph app;
    app.connect(left, pair).connect(itself ? left : other, first).connect(first, pair);
    app.connect(pair, pre).connect(pre, inference).connect(inference, nodes::Output("out"));
    const runtime::DataflowRunConfig config = plan(app);
    const runtime::DataflowMatchConfig& match = behind(config);
    require(match.waits() == !itself && match.of_models() && match.model->inputs.size() == 2U,
            "the results of the Model behind the Input");
    const auto& in =
        *std::ranges::find_if(config.inputs, [](const auto& any) { return !any.models.empty(); });
    require(in.models.size() == 1U && in.match_links == (itself ? 2U : 1U), "its links");
  }
  // A package that packs the inputs into the MLA's one buffer: each tensor at its place there.
  {
    const auto package = sima_test::packed_inputs_fixture("packed_inputs");
    const Graph graph = Model(package.tar_path).graph();
    Graph app;
    app.connect(nodes::Input("image_uv"), graph).connect(nodes::Input("image_l"), graph);
    app.connect(graph, nodes::Output("classes"));
    const runtime::DataflowRunConfig config = plan(app);
    const std::vector<runtime::DataflowModelStage>& stages = behind(config).model->stages;
    const auto& kernel = std::get<runtime::DataflowModelStage::Kernel>(stages.at(0).kind);
    require(kernel.packed_outputs.size() == 2U && kernel.packed_outputs[0].offset == 0U &&
                kernel.packed_outputs[1].offset == 16U && stages[0].output_bytes == 32U &&
                stages.at(1).input_bytes == 32U,
            "two tensors of 16 bytes in one buffer of 32");
  }
  // One Input into both inputs of a Model without match_within: its item is the frame.
  {
    const Model same(sima_test::image_model_package("same", {{"left", canvas}, {"right", canvas}},
                                                    {{1, 4, 6, 2}}),
                     options);
    const auto one_input = nodes::Input("one");
    const Graph graph = same.graph();
    Graph app;
    for (const std::string& name : graph.inputs()) {
      const auto named = nodes::Output(name);
      app.connect(one_input, named).connect(named, graph);
    }
    app.connect(graph, nodes::Output("out"));
    const runtime::DataflowRunConfig config = plan(app);
    require(behind(config).in_turn() && !behind(config).waits() && config.inputs[0].timed_match,
            "one Input into both");
  }
  // A Model of one input: what the refusal says to do is planned (the Node above).
  require_contains(refusal(straight(one, small)),
                   "it takes one tensor, and Output \"pair\" gives 2: put a Node that reads all of "
                   "them in front of it",
                   "a Model of one input");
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

Model tensor_model(const std::string& package) {
  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  return Model(package, options);
}

Model::RouteOptions route(std::optional<std::chrono::milliseconds> within,
                          std::map<std::string, std::chrono::milliseconds> reuse = {}) {
  Model::RouteOptions out;
  out.match_within = within;
  out.reuse_last = std::move(reuse);
  return out;
}

// The application's mistake in `graph`: its code and its text.
std::string mistake(const Graph& graph) {
  try {
    (void)plan(graph);
  } catch (const NeatError& e) {
    (void)sima_test::validated(graph, e.report().error_code, e.what());
    return e.report().error_code + ": " + e.what();
  }
  return "planned";
}

// An Input that declares another tensor than the Model behind it reads: the build's error, which
// validate() gives without a build.
void declared_as_the_model_does_not_take(const std::string& package) {
  InputOptions small;
  small.shape = {4};
  small.dtype = TensorDType::Float32;
  const Graph model = tensor_model(package).graph();
  Graph app;
  app.connect(nodes::Input("in", small), model).connect(model, nodes::Output("objects"));
  std::string code;
  try {
    (void)app.build();
  } catch (const NeatError& e) {
    code = e.report().error_code;
    require_contains(e.what(), "the model's input is", "a declaration that does not fit");
  }
  require(code == error_codes::kInputShape, "a declaration that does not fit: " + code);
  (void)sima_test::validated(app, code, "a declaration that does not fit");
}

// A Model whose RouteOptions match its inputs: an Input per input, or fewer, each a branch.
void matched_model_rows(const std::string& package) {
  Model model = tensor_model(package);
  const Graph graph = model.graph(route(20ms));
  const std::vector<std::string> names = graph.inputs();
  const std::size_t n = names.size();
  require(n >= 2U, "the package is of a Model of several inputs");
  const auto objects = nodes::Output("objects");
  // The branches of the first `count` inputs, connected from the last one to the first.
  const auto behind = [&](const Graph& to, std::size_t count) {
    Graph app;
    for (std::size_t i = count; i-- > 0U;) {
      app.connect(nodes::Input(names[i]), to);
    }
    app.connect(to, objects);
    return app;
  };
  std::map<std::string, std::chrono::milliseconds> reuse;
  for (std::size_t i = 1; i < n; ++i) {
    reuse[names[i]] = 100ms;
  }
  for (const bool reused : {false, true}) {
    const Graph fragment = model.graph(route(20ms, reused ? reuse : decltype(reuse){}));
    const runtime::DataflowRunConfig config = plan(behind(fragment, n));
    require(config.matched.size() == 1U && config.matched[0].matches.size() == 1U, "one Session");
    const runtime::DataflowMatchConfig& match = config.matched[0].matches[0];
    require(match.model && match.model->inputs.size() == n && !match.name.empty(), "of the Model");
    // As connected; with the last ones reused, the one used once is first.
    std::string expected = match.name + "(";
    for (std::size_t k = 0; k < n; ++k) {
      const std::size_t i = reused ? (k == 0U ? 0U : n - k) : n - 1U - k;
      expected += (k == 0U ? "" : " ") + names[i] + (reused && i != 0U ? "*" : "");
      require(match.branches.at(k).item == i, "which of the Model's inputs a branch is");
    }
    require_text(text(config, match), expected + ")->[objects]");
    for (const runtime::DataflowInputConfig& in : config.inputs) {
      const auto i = std::find(names.begin(), names.end(), in.names.front()) - names.begin();
      require(in.input.shape == model.input_specs().at(i).shape &&
                  in.input.dtype == model.input_specs().at(i).dtypes.front() &&
                  in.matched_on_ev74 == match.model->ev74_input &&
                  in.matched_on_a65 != in.matched_on_ev74,
              "an Input without options has its input's tensor: " + in.names.front());
    }
  }
  {
    // Saved and loaded: the same graph.
    const auto file = std::filesystem::temp_directory_path() /
                      ("matched_model_" + std::to_string(::getpid()) + ".json");
    const auto saved = [&file](const Graph& app) {
      app.save(file.string());
      std::ostringstream out;
      out << std::ifstream(file).rdbuf();
      return out.str();
    };
    const std::string once = saved(behind(model.graph(route(20ms, {{names[0], 5ms}})), n));
    require_contains(once, "\"match_within_ms\":20,\"reuse_last_ms\":{\"" + names[0] + "\":5}",
                     "the options as saved");
    require(saved(Graph::load(file.string())) == once, "loaded and saved again: the same file");
    std::filesystem::remove(file);
  }
  {
    // An Input that is also a branch of an Output's match: one Session, two matches.
    const auto first = nodes::Input(names[0]);
    const auto scene = nodes::Output("scene", {.match_within = 20ms, .reuse_last = {}});
    Graph app;
    app.connect(first, graph).connect(first, scene).connect(input("cloud"), scene);
    for (std::size_t i = 1; i < n; ++i) {
      app.connect(nodes::Input(names[i]), graph);
    }
    app.connect(graph, objects);
    require(plan(app).matched.size() == 1U && plan(app).matched[0].matches.size() == 2U,
            "a Model and an Output that match one Input");
  }

  // What is refused, each with its code, its fact and its hint.
  const std::string m = plan(behind(graph, n)).matched[0].matches[0].name;
  const std::string subject = "model \"" + m + "\"";
  const auto refused = [&](const Graph& app, const char* code, const std::string& fact,
                           const std::string& hint = {}) {
    const std::string text = mistake(app);
    require_contains(text, std::string(code) + ": ", fact);
    require_contains(text, "Graph::build: " + fact, fact);
    require_contains(text, hint, fact);
  };
  constexpr const char* kShape = error_codes::kPipelineShape;
  constexpr const char* kOption = error_codes::kOptionOutOfRange;
  std::string listed;
  for (const std::string& name : names) {
    listed += (listed.empty() ? "\"" : ", \"") + name + "\"";
  }
  std::map<std::string, std::chrono::milliseconds> every = reuse;
  every[names[0]] = 100ms;
  // Without match_within the items of a frame are those of one frame_id, whatever was connected
  // first: a result is of the Model's first input.
  {
    const runtime::DataflowRunConfig config = plan(behind(model.graph(), n));
    require(config.matched.size() == 1U && config.matched[0].matches.size() == 1U, "one Session");
    const runtime::DataflowMatchConfig& match = config.matched[0].matches[0];
    require(match.model && match.waits() && match.policy == CombinePolicy::ByFrame, "by frame_id");
    std::string expected = match.name + "(";
    for (std::size_t i = 0; i < n; ++i) {
      expected += (i == 0U ? "" : " ") + names[i];
    }
    require_text(text(config, match), expected + ")->[objects]");
  }
  {
    const Graph by_frame = model.graph();
    Graph app;
    for (std::size_t i = 0; i < n; ++i) {
      const auto source = nodes::Input(names[i]);
      app.connect(source, by_frame);
      if (i == 0U) {
        app.connect(source, nodes::Output("beside"));
      }
    }
    app.connect(by_frame, objects);
    refused(app, kShape,
            "Input \"" + names[0] + "\" feeds something else beside " + subject +
                ", which would wait for the Model's other inputs",
            "give it an Input of its own, and push each item into both");
  }
  refused(behind(graph, n - 1U), kShape,
          "nothing reaches input \"" + names[n - 1U] + "\" of " + subject + "; its inputs are " +
              listed,
          "connect a branch to every input");
  refused(behind(model.graph(route({}, reuse)), n), kOption,
          subject + " sets reuse_last without match_within");
  refused(behind(model.graph(route(-1ms)), n), kOption, subject + ": match_within is -1 ms",
          "give 0 or more");
  refused(behind(model.graph(route(20ms, {{"click", 1ms}})), n), kOption,
          "reuse_last of " + subject + " names \"click\"; its inputs are ");
  refused(behind(model.graph(route(20ms, every)), n), kOption,
          "every branch of " + subject + " is in reuse_last, so nothing starts a result",
          "remove one");
  {
    const auto one = nodes::Input("one");
    Graph app;
    for (const std::string& name : names) {
      const auto named = nodes::Output(name);
      app.connect(one, named).connect(named, graph);
    }
    app.connect(graph, objects);
    // One tensor for all inputs, whose tensors are not alike.
    refused(app, error_codes::kInputShape, "Input \"one\" ", "give each input an Input of its own");
  }
  {
    const auto scene = nodes::Output("scene", {.match_within = 20ms, .reuse_last = {}});
    Graph app = behind(graph, n);
    app.connect(objects, scene).connect(input("cloud"), scene);
    refused(app, kShape,
            "the results of " + subject +
                ", which matches its inputs, go on into Output \"scene\" (another match)",
            "pull them, and push them with their stamp");
  }
  // In place of the Input of the first one: another source, a declaration, a link's policy.
  const auto with_first = [&](const Graph& first, const GraphLinkOptions& link = {}) {
    Graph app;
    app.connect(first, graph, link);
    for (std::size_t i = 1; i < n; ++i) {
      app.connect(nodes::Input(names[i]), graph);
    }
    app.connect(graph, objects);
    return app;
  };
  const auto declared = [&](const InputOptions& options) {
    Graph first;
    first.add(nodes::Input(names[0], options));
    return first;
  };
  GraphLinkOptions realtime;
  realtime.policy = GraphLinkPolicy::RealtimeLatestByStream;
  refused(with_first(declared({}), realtime), kOption,
          "the link of \"" + names[0] + "\" into input \"" + names[0] + "\" of " + subject +
              " has a GraphLinkPolicy, and a match keeps its own items",
          "connect it without options");
  InputOptions other;
  other.shape = {2, 7};
  other.dtype = TensorDType::Float32;
  refused(with_first(declared(other)), error_codes::kInputShape,
          "Input \"" + names[0] + "\" declares ", "remove the InputOptions");
  refused(with_first(declared(other)), error_codes::kInputShape,
          "Input \"" + names[0] + "\" declares ",
          "input \"" + names[0] + "\" of " + subject + " takes ");
  Graph frames;
  frames.connect(camera("cam0"), nodes::Output(names[0]));
  require_contains(mistake(with_first(frames)),
                   "input \"" + names[0] + "\" of " + subject +
                       " takes a ready tensor, and CameraInput",
                   "a camera's frames");
  require_neat_error([&] { (void)model.build(route(20ms)); }, kShape,
                     "Model::build: " + subject +
                         " sets match_within, but Model::build pushes all its inputs together",
                     "connect a branch to each input of Model::graph(route)");
  // A second Graph of the Model: connect() refuses it.
  std::string second;
  try {
    Graph app = behind(graph, n);
    app.connect(model.graph(route(20ms)), nodes::Output("more"));
  } catch (const std::exception& e) {
    second = e.what();
  }
  require_contains(second, "call Model::graph(route) once and connect that Graph to every branch",
                   "a second Graph of the Model");
}

InputOptions images(FormatTag format, int width, int height) {
  InputOptions options;
  options.payload_type = PayloadType::Image;
  options.format = format;
  options.width = width;
  options.height = height;
  return options;
}

// Images pushed into inputs of a Model that matches them: each input's own preproc in place of the
// step that reads its ready tensor.
void image_rows(const std::string& package) {
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  Model model(package, options);
  const Model tensors = tensor_model(package);
  const auto behind = [](const Model& of, const std::map<std::string, InputOptions>& declared,
                         std::optional<std::chrono::milliseconds> within = 20ms) {
    const Graph graph = of.graph(route(within));
    Graph app;
    for (const std::string& name : graph.inputs()) {
      const auto found = declared.find(name);
      app.connect(found == declared.end() ? nodes::Input(name) : nodes::Input(name, found->second),
                  graph);
    }
    app.connect(graph, nodes::Output("scores"));
    return app;
  };
  InputOptions ready;
  ready.shape = {1, 128, 128, 3};
  ready.dtype = TensorDType::Float32;
  const InputOptions nv12 = images(FormatTag::NV12, 1280, 720);
  const InputOptions rgb = images(FormatTag::RGB, 320, 240);
  const std::string tracker = "model \"tracker\"";
  using Pre = runtime::DataflowModelStage::Kernel;
  const auto pre = [](const runtime::DataflowRunConfig& config) -> const Pre& {
    return std::get<Pre>(config.matched.at(0).matches.at(0).model->stages.front().kind);
  };
  const runtime::DataflowRunConfig alone = plan(behind(tensors, {{"template", ready}}));
  for (const bool both : {true, false}) {
    const Graph app = behind(model, {{"search", nv12}, {"template", both ? rgb : ready}});
    const runtime::DataflowRunConfig config = plan(app);
    const runtime::DataflowMatchConfig& match = config.matched.at(0).matches.at(0);
    const Pre& stage = pre(config);
    require(stage.ev74, "the EV74 prepares the images");
    for (std::size_t k = 0; k < stage.packed_outputs.size(); ++k) {
      // The MLA reads what it reads of ready tensors, where it reads it.
      const auto& written = stage.packed_outputs[k];
      const auto& before = pre(alone).packed_outputs[k];
      require(written.offset == before.offset && written.tensor == before.tensor,
              "the same output");
      const auto& input = match.model->inputs.at(k);
      std::vector<runtime::DataflowModelStage::View> reads;
      std::ranges::copy_if(stage.packed_inputs, std::back_inserter(reads),
                           [k](const auto& view) { return view.item == k; });
      require(reads.size() == (k == 0U ? 2U : 1U), "the planes of " + input.name);
      require(k != 0U || reads[1].offset - input.offset == 1280U * 720U, "the chroma plane");
      const bool image = reads[0].tensor != pre(alone).packed_inputs[k].tensor;
      require(image == (k == 0U || (k == 1U && both)), "what is read of " + input.name);
    }
    for (const auto& branch : match.branches) {
      const runtime::DataflowInputConfig& in = config.inputs.at(branch.source);
      require(branch.images.empty() != in.matched_images && in.matched_on_ev74 &&
                  in.input.shape.empty() == in.matched_images,
              "what " + branch.name + " gives");
    }
    // Of one image size, the results say it.
    const auto& facts = match.model->output.preprocess;
    require(facts.has_value() != both && (both || facts->original_width == 1280), "the image size");
  }
  if (const char* one_input = std::getenv("SIMA_YOLO_TAR")) {
    // An Input that also feeds a Model of its own: a tensor of the size this one takes, or images.
    for (const bool image : {false, true}) {
      const Model own =
          image ? detector(one_input, PreprocessColorFormat::NV12) : tensor_model(one_input);
      const auto search = image ? nodes::Input("search", nv12) : nodes::Input("search");
      const Graph graph = (image ? model : tensors).graph(route(20ms));
      Graph app;
      app.connect(search, graph).connect(search, own).connect(search, nodes::Output("seen"));
      app.connect(nodes::Input("template", ready), graph).connect(nodes::Input("mask"), graph);
      app.connect(graph, nodes::Output("scores")).connect(own, nodes::Output("objects"));
      const runtime::DataflowRunConfig config = plan(app);
      const auto& in = config.inputs.at(config.matched.at(0).matches.at(0).branches.at(0).source);
      require(config.matched.size() == 1U && in.models.size() == 1U && in.match_links == 2U &&
                  in.outputs.size() == 1U && in.matched_images == image,
              "one Session for both Models and the Output");
    }
    const Graph graph = tensors.graph(route(20ms));
    const Model own = tensor_model(one_input);
    const auto small = nodes::Input("template");
    Graph app;
    app.connect(small, graph).connect(small, own).connect(nodes::Input("search"), graph);
    app.connect(nodes::Input("mask"), graph).connect(graph, nodes::Output("scores"));
    app.connect(own, nodes::Output("objects"));
    require_contains(refusal(app), "what it declares does not fit its Model", "two sizes");
  }

  const auto refused = [&](const std::string& text, const std::string& fact,
                           const std::string& hint) {
    require_contains(text, fact, fact);
    require_contains(text, "Hint: " + hint, fact);
  };
  const auto with = [&](const auto& set) {
    Model::Options changed = options;
    set(changed);
    return Model(package, changed);
  };
  refused(mistake(behind(tensors, {{"search", nv12}, {"template", ready}})),
          "Graph::build: input \"search\" of " + tracker +
              " takes a ready tensor, and "
              "\"search\" gives NV12 images.",
          "set preprocess.kind = InputKind::Image (and the statistics the model was trained with) "
          "to let the Model prepare them");
  InputOptions large = ready;
  large.shape = {1, 640, 640, 3};
  refused(mistake(behind(model, {{"search", large}, {"template", ready}})),
          "Graph::build: " + tracker + " is set to prepare images, and no image reaches it.",
          "connect a camera or an Input with format, width and height, or set preprocess.kind = "
          "InputKind::Tensor");
  for (const InputOptions& open : {InputOptions{}, images(FormatTag::NV12, 0, 0)}) {
    refused(mistake(behind(model, {{"search", nv12}, {"template", open}})),
            "Graph::build: Input \"template\" does not say whether it gives images or ready "
            "tensors, and input \"template\" of " +
                tracker + " takes either.",
            "declare format, width and height for images, or shape and dtype for a tensor");
  }
  const Model fixed = with([](Model::Options& set) {
    set.preprocess.color_convert.input_format = PreprocessColorFormat::NV12;
  });
  refused(mistake(behind(fixed, {{"search", nv12}, {"template", rgb}})),
          "Graph::build: input \"template\" of " + tracker +
              " is set to NV12 images, and "
              "\"template\" gives RGB.",
          "leave preprocess.color_convert.input_format unset: each input then takes its own");
  const Model sized = with([](Model::Options& set) {
    set.preprocess.resize.width = 640;
    set.preprocess.resize.height = 640;
  });
  refused(mistake(behind(sized, {{"search", nv12}, {"template", rgb}})),
          "Graph::build: preprocess.resize is 640x640, and image input \"template\" of " + tracker +
              " is 128x128.",
          "leave width and height unset: each input then has its own size");
  refused(mistake(behind(model, {{"search", nv12}, {"template", ready}, {"mask", rgb}})),
          "Graph::build: \"mask\" gives images, and input \"mask\" of " + tracker +
              " is "
              "Float32 [1,1,1,64].",
          "connect it to an image input: \"search\", \"template\"");
  refused(
      mistake(behind(model, {{"search", images(FormatTag::I420, 640, 480)}, {"template", ready}})),
      "Graph::build: input \"search\" of " + tracker +
          " cannot take the images of "
          "\"search\": ",
      "");
  const std::string several = tracker + " prepares images for several inputs.";
  const std::string connect = "connect a camera or an Input to each input of Model::graph(route) "
                              "and build that Graph";
  require_neat_error([&] { (void)model.build(); }, error_codes::kPipelineShape,
                     "Model::build: " + several, connect);
  require_neat_error([&] { (void)model.preprocess(); }, error_codes::kPipelineShape,
                     "Model::preprocess: " + several, connect);
  Graph together;
  together.add(model.graph());
  refused(mistake(together), "Graph::build: " + several, connect);
  // Prepared by a Preproc of the program's own: refused with what to do.
  const Graph graph = tensors.graph(route(20ms));
  Graph own;
  own.connect(nodes::Input("search", nv12), nodes::Preproc(PreprocOptions{}));
  const auto prepared = nodes::Output("search");
  Graph app;
  app.connect(own, prepared).connect(prepared, graph);
  app.connect(nodes::Input("template"), graph).connect(nodes::Input("mask"), graph);
  app.connect(graph, nodes::Output("scores"));
  require_contains(refusal(app),
                   "it comes from node Preproc, and the inputs that a Model matches take on this "
                   "backend a camera's frames and what is pushed into Inputs: connect the images "
                   "here, and let the Model "
                   "prepare them (Model::Options::preprocess)",
                   "a Preproc in front of the Model");
}

// Cameras into image inputs of a Model that matches them, beside pushed tensors.
void camera_image_rows(const std::string& package) {
  using Frame = runtime::DataflowDecodedFrame;
  Model::Options options;
  options.preprocess.kind = InputKind::Image;
  const Model model(package, options);
  InputOptions ready;
  ready.shape = {1, 128, 128, 3};
  ready.dtype = TensorDType::Float32;
  // `search` and `at_template` in front of the Model's inputs: a camera, or an Input, reused.
  const auto pushed = nodes::Input("template", ready);
  const auto behind = [&pushed](const Model& of, const std::shared_ptr<Node>& search,
                                const std::shared_ptr<Node>& at_template,
                                const OutputOptions& scores = {}) {
    Model::RouteOptions matched = route(20ms);
    matched.reuse_last["mask"] = std::chrono::milliseconds::max();
    if (at_template == pushed) {
      matched.reuse_last["template"] = std::chrono::milliseconds::max();
    }
    const Graph graph = of.graph(matched);
    const auto named = nodes::Output("search");
    Graph app;
    app.connect(search, named).connect(named, graph);
    if (at_template == pushed) {
      app.connect(pushed, graph);
    } else {
      const auto other = nodes::Output("template");
      app.connect(at_template, other).connect(other, graph);
    }
    app.connect(nodes::Input("mask"), graph).connect(graph, nodes::Output("scores", scores));
    return app;
  };
  using Pre = runtime::DataflowModelStage::Kernel;
  for (const auto& [source, frame, chroma] :
       {std::tuple(camera("cam0"), Frame{640, 480, 768, 0, 368640, 552960}, 368640U),
        {usb_camera("usb-0", "NV16"),
         {640, 480, 640, 0, 307200, 614400, Frame::Format::NV16},
         307200U},
        {usb_camera("usb-0", "YUYV"), {640, 480, 1280, 0, 0, 614400, Frame::Format::YUYV}, 0U}}) {
    const runtime::DataflowRunConfig config = plan(behind(model, source, pushed));
    require(config.matched.size() == 1U && config.cameras.size() == 1U &&
                config.cameras[0]->matched == 0U && config.cameras[0]->chains.size() == 1U,
            "one Session with the camera");
    const runtime::DataflowMatchConfig& match = config.matched[0].matches.at(0);
    require_text(text(config, match), "tracker(search@0 template* mask*)->[scores]");
    // Once the camera is connected: planned for its frames, read where the camera wrote them.
    pipeline_internal::DataflowNotCarried why;
    const auto connected = runtime::plan_dataflow_match_model(
        match, std::vector<Frame>{frame, {}, {}}, "Graph::build", &why);
    require(connected != nullptr, pipeline_internal::dataflow_not_carried_sentence(why));
    std::vector<std::size_t> planes; // where they lie in the camera's frame
    for (const auto& view : std::get<Pre>(connected->stages.front().kind).packed_inputs) {
      if (view.item == 0U) {
        planes.push_back(view.offset - connected->inputs.at(0).offset);
      }
    }
    require(planes ==
                (chroma ? std::vector<std::size_t>{0U, chroma} : std::vector<std::size_t>{0U}),
            "the planes of the camera's frame");
    const auto& facts = connected->output.preprocess;
    require(facts && facts->original_width == 640 && facts->original_height == 480,
            "the camera's size");
    require(connected->stages.size() == match.model->stages.size() &&
                connected->stages.front().output_bytes == match.model->stages.front().output_bytes,
            "the rest as it was planned");
  }
  const runtime::DataflowRunConfig stereo = plan(behind(model, camera("cam0"), camera("cam1")));
  require(stereo.cameras.size() == 1U && stereo.cameras[0]->chains.size() == 2U,
          "two cameras, one Session");
  require_text(text(stereo, stereo.matched.at(0).matches.at(0)),
               "tracker(search@0 template@1 mask*)->[scores]");
  {
    // Beside the Model: the camera's own Output, and what else an Input feeds.
    const auto cam = camera("cam0");
    const auto pair = nodes::Output("pair", {.match_within = 20ms, .reuse_last = {}});
    Graph app = behind(model, cam, pushed);
    app.connect(cam, nodes::Output("seen")).connect(pushed, nodes::Output("echo"));
    app.connect(pushed, pair).connect(input("x"), pair);
    const runtime::DataflowRunConfig config = plan(app);
    require(config.cameras.size() == 1U && config.cameras[0]->outputs.size() == 1U &&
                config.matched.size() == 1U && config.outputs.size() == 4U,
            "one Session, with the camera's own Output");
    Graph combined = behind(model, cam, pushed);
    const auto both =
        nodes::Output("both", OutputOptions{.combine_policy = CombinePolicy::ByFrame});
    combined.connect(pushed, both).connect(input("x"), both);
    require_contains(mistake(combined),
                     "Input \"template\" feeds something else beside the Combine \"both\"",
                     "a Combine of an Input that feeds the Model");
  }

  const auto refused = [](const std::string& text, const std::string& fact,
                          const std::string& hint) {
    require_contains(text, fact, fact);
    require_contains(text, "Hint: " + hint, fact);
  };
  refused(mistake(behind(tensor_model(package), camera("cam0"), pushed)),
          "Graph::build: input \"search\" of model \"tracker\" takes a ready tensor, and "
          "CameraInput",
          "set preprocess.kind = InputKind::Image");
  require(plan(behind(model, camera("cam0"), pushed, OutputOptions::Latest()))
              .outputs.at(0)
              .terminal_drop,
          "a program that wants only the newest result");
  Model::Options rgb = options;
  rgb.preprocess.color_convert.input_format = PreprocessColorFormat::RGB;
  refused(mistake(behind(Model(package, rgb), camera("cam0"), pushed)),
          "Graph::build: input \"search\" of model \"tracker\" is set to RGB images, and "
          "CameraInput",
          "leave preprocess.color_convert.input_format unset: each input then takes its own");
  const Graph graph = model.graph(route(20ms));
  Graph masked;
  const auto mask = nodes::Output("mask");
  masked.connect(nodes::Input("search", images(FormatTag::RGB, 320, 240)), graph);
  masked.connect(nodes::Input("template", ready), graph);
  masked.connect(camera("cam0"), mask).connect(mask, graph).connect(graph, nodes::Output("scores"));
  refused(mistake(masked), "input \"mask\" of model \"tracker\" is Float32 [1,1,1,64]",
          "connect it to an image input: \"search\", \"template\"");
}

// A Model of two images, `left` and `right`, and what is drawn from both: boxes, or tensors.
void two_image_rows() {
  using Frame = runtime::DataflowDecodedFrame;
  const std::vector<std::vector<std::int64_t>> heads = {{1, 80, 80, 64}, {1, 40, 40, 64},
                                                        {1, 20, 20, 64}, {1, 80, 80, 80},
                                                        {1, 40, 40, 80}, {1, 20, 20, 80}};
  const std::vector<std::int64_t> large = {1, 640, 640, 3};
  Model::Options tensors;
  tensors.preprocess.kind = InputKind::Image;
  Model::Options boxes = tensors;
  boxes.decode_type = BoxDecodeType::YoloV8;
  boxes.decode_type_option = BoxDecodeTypeOption::GroupedByRoleProbability;
  boxes.score_threshold = 0.5F;
  boxes.top_k = 100;
  const std::string alike =
      sima_test::image_model_package("alike", {{"left", large}, {"right", large}}, heads);
  const std::string unlike = sima_test::image_model_package(
      "unlike", {{"left", large}, {"right", {1, 320, 320, 3}}}, heads);
  const auto behind = [](const std::string& package, const Model::Options& options,
                         const std::shared_ptr<Node>& left, const std::shared_ptr<Node>& right) {
    const Graph graph = Model(package, options).graph(route(20ms));
    Graph app;
    for (const auto& [name, source] : {std::pair("left", left), std::pair("right", right)}) {
      const auto named = nodes::Output(name);
      app.connect(source, named).connect(named, graph);
    }
    app.connect(graph, nodes::Output("objects"));
    return app;
  };
  const auto pushed = [](int width, int height) {
    static int count = 0;
    return nodes::Input("image " + std::to_string(++count), images(FormatTag::NV12, width, height));
  };
  const auto refused = [](const std::string& text, const std::string& sizes,
                          const std::string& hint) {
    require_contains(text, "Graph::build: the boxes of model \"", sizes);
    require_contains(text, "\" can refer to one image size, and its images are " + sizes + ".",
                     sizes);
    require_contains(text, "Hint: " + hint, sizes);
  };
  const std::string yourself = "decode the boxes from the Model's tensors yourself";

  // Boxes of images of one size are in the pixels of either.
  const runtime::DataflowRunConfig same =
      plan(behind(alike, boxes, pushed(1280, 720), pushed(1280, 720)));
  const auto& output = same.matched.at(0).matches.at(0).model->output;
  require(output.wire && output.preprocess && output.preprocess->original_width == 1280,
          "the boxes of both images");
  refused(mistake(behind(alike, boxes, pushed(1920, 1080), pushed(1280, 720))),
          "1920x1080 (\"left\") and 1280x720 (\"right\")",
          "give both the same size, or " + yourself);
  refused(mistake(behind(unlike, boxes, pushed(1280, 720), pushed(1280, 720))),
          "resized to 640x640 (\"left\") and 320x320 (\"right\")", yourself);
  // The tensors are refused for no size.
  const auto drawn = plan(behind(unlike, tensors, pushed(1920, 1080), pushed(1280, 720)));
  require(!drawn.matched.at(0).matches.at(0).model->output.preprocess, "of no one image");

  // Cameras say their size when they are connected; the check is made then.
  const runtime::DataflowRunConfig stereo =
      plan(behind(alike, boxes, camera("cam0"), usb_camera("usb-0")));
  require(stereo.matched.size() == 1U && stereo.cameras.at(0)->chains.size() == 2U, "one Session");
  const runtime::DataflowMatchConfig& match = stereo.matched[0].matches.at(0);
  require_text(text(stereo, match), "alike(left@0 right@1)->[objects]");
  const Frame small{640, 480, 640, 0, 307200, 460800};
  const Frame wide{1280, 720, 1280, 0, 921600, 1382400};
  pipeline_internal::DataflowNotCarried why;
  const auto connect = [&](const Frame& left, const Frame& right) {
    return runtime::plan_dataflow_match_model(match, std::vector{left, right}, "Graph::build",
                                              &why);
  };
  require(connect(wide, wide) != nullptr, "two cameras of one size");
  std::string text_of;
  try {
    (void)connect(small, wide);
  } catch (const NeatError& e) {
    text_of = e.what();
  }
  refused(text_of, "640x480 (\"left\") and 1280x720 (\"right\")", "give both the same size");

  // Of ready tensors, the boxes are in the one image size that the build knows: a pushed tensor
  // that says where its own image lies is refused. The decode behind an image stage reads that
  // stage's word, and the tensors behind a Model without a decode are in no image.
  Model::Options ready = boxes;
  ready.preprocess.kind = InputKind::Tensor;
  ready.boxdecode_original_width = 1280;
  ready.boxdecode_original_height = 720;
  Tensor lies = Tensor::from_vector(std::vector<float>(4), {4}, TensorMemory::CPU);
  const Tensor silent = lies;
  lies.semantic.preprocess.emplace().original_width = 1920;
  const auto check = [](const runtime::DataflowInputConfig& in, const Tensor& tensor) {
    runtime::DataflowMatchRun::check_geometry(std::span(&tensor, 1U), in, "Run::push");
  };
  const auto fixed = plan(behind(alike, ready, nodes::Input("a"), nodes::Input("b")));
  require(fixed.inputs.size() == 2U, "two Inputs");
  for (const runtime::DataflowInputConfig& in : fixed.inputs) {
    check(in, silent);
    require_neat_error([&] { check(in, lies); }, error_codes::kInputShape,
                       "model \"alike\", whose inputs are matched, places all boxes in the one "
                       "image size it was built with",
                       "decode the boxes from the Model's tensors yourself");
  }
  Model::Options plain = tensors;
  plain.preprocess.kind = InputKind::Tensor;
  for (const auto& config :
       {plan(behind(alike, plain, nodes::Input("a"), nodes::Input("b"))), same}) {
    for (const runtime::DataflowInputConfig& in : config.inputs) {
      check(in, lies);
    }
  }

  // One camera into both.
  const auto one = camera("cam0");
  const runtime::DataflowRunConfig twice = plan(behind(unlike, tensors, one, one));
  require(twice.cameras.at(0)->chains.size() == 1U, "opened once");
  require_text(text(twice, twice.matched.at(0).matches.at(0)), "unlike(left@0 right@0)->[objects]");
}

} // namespace

RUN_TEST("unit_dataflow_match_plan_test", ([] {
           set_backend(RunBackend::Dataflow);
           rows();
           combine_node_rows();
           time_node_rows();
           combine_into_model_rows();
           camera_rows();
           if (const char* package = std::getenv("SIMA_YOLO_TAR")) {
             camera_format_rows(package);
             model_rows(package);
             pushed_model_rows(package);
             Graph app;
             app.connect(input("in"), tensor_model(package).graph(route(20ms)));
             require_contains(mistake(app), "sets match_within and has one input",
                              "a Model of one input");
             declared_as_the_model_does_not_take(package);
           } else {
             std::cout << "[SKIP] a Model behind a camera or an Input: no SIMA_YOLO_TAR\n";
           }
           if (const char* package = std::getenv("SIMA_TEST_INPUTS_MODEL_PACKAGE")) {
             several_inputs_rows(package);
             matched_model_rows(package);
           }
           const std::string tracker = sima_test::tracker_package();
           matched_model_rows(tracker);
           image_rows(tracker);
           camera_image_rows(tracker);
           two_image_rows();
         }));
