// What a Combine (CombinePolicy::ByFrame, ByPts) of pushed Inputs gives, into a processing Node:
// the Node reads the items of one frame as its inputs, in the order in which the Combine names
// them. The same graphs and frames on both backends; the run on GStreamer records what it pulls
// and the run on Dataflow compares (support/backend_selection.h). Not compared, and why: a result's
// stream_id, times and attributes. GStreamer takes stream_id and the times from the item that
// arrived last and drops the attributes; on Dataflow a result has the frame_id, the stream_id and
// the attributes of the Combine's first input and the oldest capture time (row stamps).
// And the same Nodes behind a match by capture time (OutputOptions::match_within), which GStreamer
// does not have: compared with the same program as two Graphs, one that ends in the match and one
// that takes what the program pulls from it.
// Built twice: for the kernels on the A65 and on the EV74. With --model, and nothing else then, a
// Model on the MLA is behind the Node: a package made of the program of the YOLOv8s one in
// SIMA_YOLO_TAR, whose input has as many bytes as the Node's canvas.

#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif
#include "graphs/Fragments.h"
#include "model/Model.h"
#include "neat/nodes.h"
#include "nodes/common/Queue.h"
#include "nodes/sima/SimaArgMax.h"
#include "pipeline/GraphMetrics.h"
#include "support/backend_selection.h"
#include "support/bevfusion_kernel_test_utils.h"
#include "test_main.h"
#include "test_utils.h"
#include "tracker_model_fixture.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace simaai::neat;
namespace bt = bevfusion_test;
namespace ref = bevfusion_test::reference;
using Nodes = std::vector<std::shared_ptr<Node>>;
using Names = std::vector<std::string>;

constexpr int kSoonMs = 60000;

const ref::VoxelizeCase& voxels() {
  static const ref::VoxelizeCase of = ref::voxelize_case(bt::suite_target());
  return of;
}
const ref::PillarScatterCase& pillars() {
  static const ref::PillarScatterCase of = ref::pillar_scatter_case(bt::suite_target());
  return of;
}

Tensor points_of(int frame) {
  const std::vector<float> values =
      ref::voxelize_shifted(voxels(), 0.25F * static_cast<float>(frame % 4), 0.F);
  return bt::tensor(values, {static_cast<std::int64_t>(values.size() / 4U), 4}, "points");
}
Tensor count_of(int frame) {
  return bt::count(voxels().point_count - frame % 4, "point_count");
}
Tensor features_of(int frame) {
  std::vector<std::int8_t> values = pillars().features;
  for (std::int8_t& value : values) {
    value = static_cast<std::int8_t>(value + frame % 4);
  }
  return bt::tensor(
      values,
      {static_cast<std::int64_t>(pillars().pillars), static_cast<std::int64_t>(pillars().channels)},
      "features");
}
Tensor coordinates() {
  return bt::tensor(pillars().coordinates, {static_cast<std::int64_t>(pillars().pillars), 2},
                    "coordinates");
}

// Scores whose largest along the last axis is at each coordinate.
Tensor scores() {
  const std::vector<std::int32_t>& places = pillars().coordinates;
  const std::size_t classes = 1U + static_cast<std::size_t>(*std::ranges::max_element(places));
  std::vector<float> values(places.size() * classes);
  for (std::size_t i = 0; i < places.size(); ++i) {
    values[i * classes + static_cast<std::size_t>(places[i])] = 1.F;
  }
  return bt::tensor(
      values,
      {static_cast<std::int64_t>(places.size() / 2U), 2, static_cast<std::int64_t>(classes)},
      "scores");
}

// One item of `input`, with a time, a stream and attributes of its own.
Sample item(const std::string& input, Tensor tensor, std::int64_t frame, std::int64_t pts) {
  Sample out;
  out.kind = SampleKind::TensorSet;
  out.tensors = {std::move(tensor)};
  out.frame_id = frame;
  out.pts_ns = pts;
  out.stream_id = input + " stream";
  out.attributes = {{"of", input}, {input, std::to_string(frame)}};
  return out;
}

RunOptions depth(int queue) {
  RunOptions options = bt::run_options();
  options.queue_depth = queue;
  return options;
}

// A Graph of `nodes` between Input `in` and Output `out`.
Graph line(const std::string& in, const Nodes& nodes, const std::string& out,
           OutputOptions output = OutputOptions::EveryFrame(8)) {
  Graph graph(out);
  graph.add(nodes::Input(in, bt::input_options()));
  for (const std::shared_ptr<Node>& node : nodes) {
    graph.add(node);
  }
  graph.add(nodes::Output(out, output));
  return graph;
}

// The Combine "in" of `inputs`, connected in the order of `connected`, in front of `nodes`.
Graph joined(const Names& inputs, const Names& connected, const Nodes& nodes,
             CombinePolicy policy = CombinePolicy::ByFrame,
             const InputOptions& options = bt::input_options()) {
  Graph app;
  Graph join = graphs::Combine(inputs, "in", policy);
  for (const std::string& name : connected) {
    Graph source(name);
    source.add(nodes::Input(name, options));
    app.connect(source, join);
  }
  app.connect(join, line("in", nodes, "out"));
  return app;
}
Graph voxelize(CombinePolicy policy = CombinePolicy::ByFrame,
               const InputOptions& options = bt::input_options()) {
  return joined({"points", "count"}, {"count", "points"}, {nodes::SimaVoxelize(voxels().options)},
                policy, options);
}
const Names kScatterInputs{"features", "xy", "count"};
Graph scatter(const Nodes& nodes = {nodes::SimaPillarScatter(pillars().options)}) {
  return joined(kScatterInputs, {"count", "features", "xy"}, nodes);
}

Graph plain() {
  return scatter();
}

void push(Run& run, const std::string& input, const Sample& sample) {
  bt::require(run.push(input, sample), "push into " + input + ": " + run.last_error());
}
void push_scatter(Run& run, int frame) {
  push(run, "features", item("features", features_of(frame), frame, 1000 + frame));
  push(run, "xy", item("xy", coordinates(), frame, 1000 + frame));
  push(run, "count", item("count", bt::count(pillars().count), frame, 1000 + frame));
}
void push_voxels(Run& run, int frame) {
  push(run, "points", item("points", points_of(frame), frame, 1000 + frame));
  push(run, "count", item("count", count_of(frame), frame, 1000 + frame));
}

Sample pull(Run& run, const std::string& at, const std::string& output = "out") {
  Sample out;
  PullError error;
  bt::require(run.pull(output, kSoonMs, out, &error) == PullStatus::Ok,
              at + ": [" + error.code + "] " + error.message + " " + run.last_error());
  return out;
}

void compare(sima_test::Reference& reference, const std::string& row, Run& run, int frames,
             const std::string& output = "out") {
  for (int i = 0; i < frames; ++i) {
    const std::string at = row + ", result " + std::to_string(i);
    const Sample result = pull(run, at, output);
    std::string text = "kind " + sima_test::text(result.kind) + " frame " +
                       std::to_string(result.frame_id) + " label " + result.stream_label;
    for (const Tensor& tensor : tensors_from_sample(result, false)) {
      // Of what was pushed, Dataflow keeps no route name: an Output beside a Node has its items.
      text += "; " + (result.kind == SampleKind::Bundle ? std::string() : tensor.route.name) + " " +
              sima_test::text(tensor.dtype) + sima_test::text(tensor.shape) + " quantized " +
              sima_test::text(tensor.semantic.quant.has_value()) + " " +
              sima_test::bytes_digest(tensor.copy_dense_bytes_tight());
    }
    reference.equal(at, text);
  }
}

void require_closed(Run& run, const std::string& at, const std::string& output = "out") {
  Sample none;
  PullError error;
  bt::require(run.pull(output, kSoonMs, none, &error) == PullStatus::Closed,
              at + ": closed, but " + error.message);
}

// ------------------------------------------------------------ on both backends ---

void by_frame(sima_test::Reference& reference) {
  // The Inputs state their tensors as an ordered set, or nothing.
  for (const bool stated : {true, false}) {
    InputOptions options;
    options.payload_type = PayloadType::Tensor;
    Run run =
        voxelize(CombinePolicy::ByFrame, stated ? bt::input_options() : options).build(depth(4));
    const std::string row = stated ? "by frame" : "by frame, plain Inputs";
    for (int frame = 5; frame < 8; ++frame) {
      push_voxels(run, frame);
      compare(reference, row + " " + std::to_string(frame), run, 1);
    }
    run.close();
  }
}

// Of equal pts, with frame numbers that differ: a result has the ones of the first input.
void by_pts(sima_test::Reference& reference) {
  Run run = voxelize(CombinePolicy::ByPts).build(depth(4));
  for (int frame = 0; frame < 2; ++frame) {
    push(run, "points", item("points", points_of(frame), 100 + frame, 5000 + frame));
    push(run, "count", item("count", count_of(frame), 100 + frame, 5000 + frame));
    compare(reference, "by pts " + std::to_string(frame), run, 1);
  }
  run.close();
}

// Three inputs, connected in another order than the Combine names them; then two Nodes in a row,
// in one Graph and in two, and a Queue in front.
void lines(sima_test::Reference& reference) {
  const auto turn = [&reference](const std::string& row, Graph app) {
    Run run = app.build(depth(4));
    for (int frame = 0; frame < 3; ++frame) {
      push_scatter(run, frame);
      compare(reference, row + " " + std::to_string(frame), run, 1);
    }
    run.close();
  };
  const auto scatter_node = nodes::SimaPillarScatter(pillars().options);
  turn("three inputs", scatter());
  turn("two Nodes", scatter({scatter_node, nodes::SimaArgMax({})}));
  Graph app;
  Graph join = graphs::Combine(kScatterInputs, "in");
  for (const std::string& name : kScatterInputs) {
    Graph source(name);
    source.add(nodes::Input(name, bt::input_options()));
    app.connect(source, join);
  }
  const Graph first = line("in", {scatter_node}, "canvas");
  app.connect(join, first);
  app.connect(first, line("canvas", {nodes::SimaArgMax({})}, "out"));
  turn("two Graphs", std::move(app));
}

// Beside each other behind one Combine: a Node, a line of two, and an Output. Each has every frame.
Graph fork() {
  Graph app;
  Graph join = graphs::Combine(kScatterInputs, "in");
  for (const std::string& name : kScatterInputs) {
    Graph source(name);
    source.add(nodes::Input(name, bt::input_options()));
    app.connect(source, join);
  }
  const auto scatter_node = [] { return nodes::SimaPillarScatter(pillars().options); };
  app.connect(join, line("in", {scatter_node()}, "out"));
  app.connect(join, line("in", {scatter_node(), nodes::SimaArgMax({})}, "second"));
  app.connect(join, line("in", {}, "whole"));
  return app;
}
void beside(sima_test::Reference& reference) {
  Run run = fork().build(depth(4));
  for (int frame = 0; frame < 3; ++frame) {
    push_scatter(run, frame);
    for (const std::string output : {"whole", "second", "out"}) {
      compare(reference, "beside " + output + " " + std::to_string(frame), run, 1, output);
    }
  }
  run.close();
}

// A Node's results into two Outputs by links that keep the newest item only: nobody pulls, and the
// pushes go on.
void realtime_outputs() {
  constexpr int kFrames = 24;
  Graph node("node");
  node.add(nodes::Input("in", bt::input_options()));
  node.add(nodes::SimaArgMax({}));
  GraphLinkOptions latest;
  latest.policy = GraphLinkPolicy::RealtimeLatestByStream;
  Graph app;
  for (const std::string name : {"out", "second"}) {
    Graph sink(name);
    sink.add(nodes::Output(name, OutputOptions::EveryFrame(4)));
    app.connect(node, sink, latest);
  }
  // Deep enough that on GStreamer what waits at the Outputs leaves the Node a buffer.
  Run run = app.build(TensorList{scores()}, depth(16));
  for (int frame = 0; frame < kFrames; ++frame) {
    push(run, "in", item("in", scores(), frame, 1000 + frame));
  }
  run.close_input();
  for (const std::string output : {"out", "second"}) {
    std::string seen;
    std::int64_t last = -1;
    int results = 0;
    for (; last != kFrames - 1; ++results) {
      const std::int64_t frame = pull(run, "realtime " + output + seen, output).frame_id;
      seen += " " + std::to_string(frame);
      bt::require(frame > last, "realtime " + output + ", results in order:" + seen);
      last = frame;
    }
    bt::require(results < kFrames, "realtime " + output + ": older results are dropped");
    require_closed(run, "realtime " + output, output);
  }
  run.close();
}

// A branch that is the results of a Node behind its Input, and one behind a Queue.
Graph behind_nodes() {
  const auto declared = [](const Tensor& of) {
    InputOptions options = bt::input_options();
    options.caps_override.clear();
    options.dtype = of.dtype;
    options.shape = of.shape;
    return options;
  };
  Graph app;
  Graph join = graphs::Combine(kScatterInputs, "in");
  Graph features("features"), xy("xy"), count("count");
  features.add(nodes::Input("features", declared(features_of(0))));
  features.add(nodes::Queue()).add(nodes::Output("features"));
  xy.add(nodes::Input("scores", declared(scores())));
  xy.add(nodes::SimaArgMax({})).add(nodes::Output("xy"));
  count.add(nodes::Input("count", declared(bt::count(pillars().count))));
  app.connect(count, join);
  app.connect(features, join);
  app.connect(xy, join);
  app.connect(join, line("in", {nodes::SimaPillarScatter(pillars().options)}, "out"));
  return app;
}
void push_behind_nodes(Run& run, int frame) {
  push(run, "scores", item("scores", scores(), frame, 1000 + frame));
  push(run, "count", item("count", bt::count(pillars().count), frame, 1000 + frame));
  push(run, "features", item("features", features_of(frame), frame, 1000 + frame));
}
// GStreamer runs no such Node behind another one's results in a Combine: there the coordinates are
// pushed, and the results are the same.
void behind_a_node(sima_test::Reference& reference) {
  const bool whole = sima_test::on_dataflow();
  Run run = (whole ? behind_nodes() : scatter()).build(depth(4));
  for (int frame = 0; frame < 4; ++frame) {
    (whole ? push_behind_nodes : push_scatter)(run, frame);
    compare(reference, "behind a Node " + std::to_string(frame), run, 1);
  }
  run.close();
}

// A frame without its partner gives no result, and holds none back.
void alone(sima_test::Reference& reference) {
  Run run = voxelize().build(depth(4));
  push(run, "points", item("points", points_of(0), 0, 1000));
  for (int frame = 1; frame < 3; ++frame) {
    push_voxels(run, frame);
    compare(reference, "beside a frame alone " + std::to_string(frame), run, 1);
  }
  run.close_input();
  require_closed(run, "a frame alone at the end");
  run.close();
}

// The Node's own words where the Combine does not give it what it takes: at the first whole frame
// (on GStreamer from the Run, on Dataflow from the push), or at the build when the Inputs declare
// their tensors.
void not_what_the_node_takes() {
  const std::string text = "SimaPillarScatter: expects 3 input tensors "
                           "(features, coordinates, count), got 2";
  const Nodes nodes{nodes::SimaPillarScatter(pillars().options)};
  Run run = joined({"features", "xy"}, {"features", "xy"}, nodes).build(depth(4));
  std::string said;
  try {
    push(run, "features", item("features", features_of(0), 0, 1000));
    push(run, "xy", item("xy", coordinates(), 0, 1000));
    Sample none;
    PullError error;
    bt::require(run.pull("out", kSoonMs, none, &error) == PullStatus::Error, "the Run fails");
    said = error.message + " " + run.last_error();
  } catch (const std::exception& e) {
    said = e.what();
  }
  require_contains(said, text, "two inputs for three");
  run.close();
}

// ---------------------------------------------------------------- on Dataflow ---

// Whose identity a result has, whichever item came last.
void stamps(const std::function<Graph()>& app = plain) {
  Run run = app().build(depth(4));
  for (const bool first_last : {false, true}) {
    const int frame = first_last ? 8 : 7;
    const Sample features = item("features", features_of(0), frame, 3000);
    if (!first_last) {
      push(run, "features", features);
    }
    push(run, "xy", item("xy", coordinates(), frame, 2000));
    push(run, "count", item("count", bt::count(pillars().count), frame, 4000));
    if (first_last) {
      push(run, "features", features);
    }
    const Sample result = pull(run, "a result");
    bt::require(result.frame_id == frame && result.pts_ns == 2000 &&
                    result.stream_id == "features stream" &&
                    result.attributes == features.attributes,
                "frame " + std::to_string(result.frame_id) + " pts " +
                    std::to_string(result.pts_ns) + " stream " + result.stream_id);
  }
  run.close();
}

// Inputs that all declare their tensors: the Node is planned at the build, which refuses what it
// does not take. A frame of another shape than the first one is refused at its push, and the Run
// goes on.
void shapes() {
  const auto declared = [](const Tensor& of) {
    InputOptions options;
    options.payload_type = PayloadType::Tensor;
    options.dtype = of.dtype;
    options.shape = of.shape;
    return options;
  };
  const auto app_of = [&declared](const Names& names, const TensorList& tensors,
                                  const std::shared_ptr<Node>& node) {
    Graph app;
    Graph join = graphs::Combine(names, "in");
    for (std::size_t k = 0; k < names.size(); ++k) {
      Graph source(names[k]);
      source.add(nodes::Input(names[k], declared(tensors[k])));
      app.connect(source, join);
    }
    app.connect(join, line("in", {node}, "out"));
    return app;
  };
  require_neat_error(
      [&] {
        (void)app_of({"features", "xy"}, {features_of(0), coordinates()},
                     nodes::SimaPillarScatter(pillars().options))
            .build(depth(4));
      },
      error_codes::kPipelineShape,
      "SimaPillarScatter: expects 3 input tensors (features, coordinates, count), got 2");
  for (const bool at_build : {true, false}) {
    Run run = at_build ? app_of({"points", "count"}, {points_of(0), count_of(0)},
                                nodes::SimaVoxelize(voxels().options))
                             .build(depth(4))
                       : voxelize().build(depth(4));
    push_voxels(run, 0);
    bt::require(pull(run, "frame 0").frame_id == 0, "frame 0");
    std::vector<float> fewer = voxels().points;
    fewer.resize(fewer.size() - 16U);
    const Tensor other =
        bt::tensor(fewer, {static_cast<std::int64_t>(fewer.size() / 4U), 4}, "points");
    require_neat_error(
        [&] { (void)run.push("points", item("points", other, 1, 1001)); }, error_codes::kInputShape,
        at_build ? "axis 0 of [11, 4] is not the declared size" : "Input [points] was bound to");
    push_voxels(run, 2);
    bt::require(pull(run, "frame 2").frame_id == 2, "frame 2, behind the refused one");
    run.close();
  }
  // Every branch gives the Node one tensor.
  Run run =
      joined({"both", "count"}, {"both", "count"}, {nodes::SimaPillarScatter(pillars().options)})
          .build(depth(4));
  Sample both = item("both", features_of(0), 0, 1000);
  both.tensors.push_back(coordinates());
  require_neat_error([&] { (void)run.push("both", both); }, error_codes::kInputShape,
                     "branch \"both\" is not carried by the Dataflow backend: it gives 2 tensors, "
                     "and a Node behind a match takes one of each branch");
  run.close();
}

// One input is behind: the frames of the others wait in the program's memory, and no push waits
// for it. With nobody at the Output, a frame waits in front of the Node, then its last push does.
void one_input_behind() {
  constexpr int kFrames = 64;
  Run run = scatter().build(depth(2));
  for (int frame = 0; frame < kFrames; ++frame) {
    bt::require(run.try_push("features", item("features", features_of(frame), frame, frame)) &&
                    run.try_push("xy", item("xy", coordinates(), frame, frame)),
                "a push that waits for no other input");
  }
  int whole = 0;
  const auto count = [](int frame) {
    return item("count", bt::count(pillars().count), frame, frame);
  };
  for (auto last = std::chrono::steady_clock::now();
       whole < kFrames && std::chrono::steady_clock::now() - last < std::chrono::seconds(1);) {
    if (run.try_push("count", count(whole))) {
      ++whole;
      last = std::chrono::steady_clock::now();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  std::cout << "[INFO] " << kFrames << " frames of two inputs waited; " << whole
            << " whole frames were taken with nobody at the Output\n";
  bt::require(whole >= 9 && whole < kFrames, "a full Output holds the frames back");
  std::thread rest([&] {
    try {
      for (int frame = whole; frame < kFrames; ++frame) {
        (void)run.push("count", count(frame));
      }
      run.close_input();
    } catch (const std::exception&) { // stopped below, where the pulls failed
    }
  });
  std::string wrong;
  try {
    for (int frame = 0; frame < kFrames; ++frame) {
      const Sample result = pull(run, "frame " + std::to_string(frame));
      if (result.frame_id != frame || result.attributes.at("features") != std::to_string(frame)) {
        wrong = "frame " + std::to_string(result.frame_id) + " for " + std::to_string(frame);
        break;
      }
    }
  } catch (const std::exception& e) {
    wrong = e.what();
  }
  if (!wrong.empty()) {
    run.stop();
  }
  rest.join();
  bt::require(wrong.empty(), "all frames, in order: " + wrong);
  require_closed(run, "all frames pulled");
  run.close();
}

// Of two lines behind one Combine, one's results are pulled slowly: the other waits for it once
// what is between them is full, and neither loses a frame.
void a_slow_line() {
  constexpr int kFrames = 48;
  Run run = fork().build(depth(2));
  std::thread frames([&run] {
    try {
      for (int frame = 0; frame < kFrames; ++frame) {
        push_scatter(run, frame);
      }
      run.close_input();
    } catch (const std::exception&) { // stopped below, where the pulls failed
    }
  });
  std::string wrong;
  int ahead = 0;
  int slow = 0;
  int whole = 0;
  const auto next = [&](const std::string& output, int& frame, int ms) {
    Sample result;
    PullError error;
    const PullStatus status = run.pull(output, ms, result, &error);
    if (status == PullStatus::Ok) {
      bt::require(result.frame_id == frame, output + ": frame " + std::to_string(result.frame_id) +
                                                " for " + std::to_string(frame));
      ++frame;
    }
    return status == PullStatus::Ok;
  };
  try {
    while (next("out", ahead, ahead == 0 ? kSoonMs : 1000)) {
    }
    std::cout << "[INFO] with nobody at the other two, one line gave " << ahead << " of " << kFrames
              << " frames\n";
    bt::require(ahead >= 8 && ahead < kFrames, "it waits for the others");
    while (slow < kFrames) {
      bt::require(next("second", slow, kSoonMs) && next("whole", whole, kSoonMs), "a slow line");
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      while (ahead < kFrames && next("out", ahead, 0)) {
      }
    }
    while (ahead < kFrames) {
      bt::require(next("out", ahead, kSoonMs), "the fast line");
    }
  } catch (const std::exception& e) {
    wrong = e.what();
    run.stop();
  }
  frames.join();
  bt::require(wrong.empty(), "every frame, in order: " + wrong + " " + run.last_error());
  for (const std::string output : {"out", "second", "whole"}) {
    require_closed(run, output + ", all frames pulled", output);
  }
  run.close();
}

// With nobody at the Output, a try_push that finds no room returns, whichever Input is behind the
// Queue or the Node, and every frame that was taken comes.
void no_room_behind_nodes() {
  Run run = behind_nodes().build(depth(2));
  int taken = 0;
  for (auto last = std::chrono::steady_clock::now();
       std::chrono::steady_clock::now() - last < std::chrono::seconds(1);) {
    bt::require(run.try_push("features", item("features", features_of(taken), taken, taken)) &&
                    run.try_push("count", item("count", bt::count(pillars().count), taken, taken)),
                "a push that waits for no other input");
    if (run.try_push("scores", item("scores", scores(), taken, taken))) {
      ++taken;
      last = std::chrono::steady_clock::now();
    } else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    bt::require(taken < 1000, "a full Output holds the frames back");
  }
  std::cout << "[INFO] " << taken << " frames were taken with nobody at the Output\n";
  run.close_input();
  for (int frame = 0; frame < taken; ++frame) {
    const Sample result = pull(run, "frame " + std::to_string(frame));
    bt::require(result.frame_id == frame &&
                    result.attributes.at("features") == std::to_string(frame) &&
                    result.stream_id == "features stream" && result.pts_ns == frame,
                "the identity of the first input's item");
  }
  require_closed(run, "all frames pulled");
  run.close();
}

// Inputs pushed by threads of their own; the Run is stopped after the first results, with frames in
// the Combine, in front of the Node and in it.
void stopped_at_work(const std::function<Graph()>& app = plain) {
  for (int turn = 0; turn < 3; ++turn) {
    Run run = app().build(depth(4));
    std::atomic<bool> stop{false};
    std::vector<std::thread> threads;
    for (const std::string& input : kScatterInputs) {
      threads.emplace_back([&run, &stop, input] {
        for (int frame = 0; !stop; ++frame) {
          const Tensor tensor = input == "features" ? features_of(frame)
                                : input == "xy"     ? coordinates()
                                                    : bt::count(pillars().count);
          try {
            if (!run.push(input, item(input, tensor, frame, frame))) {
              return;
            }
          } catch (const std::exception&) {
            return; // the Run is stopped
          }
        }
      });
    }
    std::string wrong;
    try {
      for (int frame = 0; frame <= 5 * turn; ++frame) {
        const Sample result = pull(run, "at work");
        bt::require(result.frame_id == frame, "in order");
      }
    } catch (const std::exception& e) {
      wrong = e.what();
    }
    run.stop();
    stop = true;
    for (std::thread& thread : threads) {
      thread.join();
    }
    run.close();
    bt::require(wrong.empty(), wrong);
  }
}

// Each of `kinds` has its row in a measurement, and the results are counted.
void measured(const std::function<Graph()>& app = plain, const Names& kinds = {"PillarScatter"}) {
  constexpr int kFrames = 6;
  Run run = app().build(depth(4));
  MeasureScope scope = run.start_measurement();
  for (int frame = 0; frame < kFrames; ++frame) {
    push_scatter(run, frame);
    (void)pull(run, "measured");
  }
  run.close();
  const MeasureReport report = scope.stop();
  std::vector<std::uint64_t> samples(kinds.size());
  for (const GraphNodeMetrics& row : report.node_metrics) {
    std::cout << "[INFO] " << row.node_id << " " << row.kind << " samples " << row.latency.samples
              << " avg_ms " << row.latency.avg_ms << "\n";
    for (std::size_t k = 0; k < kinds.size(); ++k) {
      if (row.kind.find(kinds[k]) != std::string::npos) {
        samples[k] += row.latency.samples;
        bt::require(row.latency.avg_ms > 0.0, "the time of " + kinds[k]);
      }
      for (const GraphElementMetrics& work : row.elements) { // Nodes that run together: one row
        samples[k] += work.name == kinds[k] ? work.latency.samples : 0U;
      }
    }
  }
  for (std::size_t k = 0; k < kinds.size(); ++k) {
    bt::require(samples[k] == kFrames,
                "the samples of " + kinds[k] + ": " + std::to_string(samples[k]));
  }
  bt::require(report.counters.inputs_pushed == 3U * kFrames &&
                  report.counters.outputs_ready == kFrames &&
                  report.counters.outputs_pulled == kFrames,
              "pushed " + std::to_string(report.counters.inputs_pushed) + ", ready " +
                  std::to_string(report.counters.outputs_ready) + ", pulled " +
                  std::to_string(report.counters.outputs_pulled));
}

// ------------------------------------------------ behind a match by capture time ---

constexpr std::int64_t kPeriodNs = 33'000'000;

Tensor timed(const Tensor& tensor, std::int64_t captured_ns, std::int64_t frame,
             const std::string& stream) {
  Stamp stamp;
  stamp.frame_id = frame;
  stamp.stream_name = stream;
  stamp.source_time = {captured_ns, ClockId::Monotonic};
  return tensor.with_stamp(stamp);
}
std::shared_ptr<Node> declared_input(const std::string& name, const Tensor& of) {
  InputOptions options;
  options.payload_type = PayloadType::Tensor;
  options.dtype = of.dtype;
  options.shape = of.shape;
  return nodes::Input(name, options);
}
OutputOptions pairs_options() {
  return {.match_within = std::chrono::milliseconds(20),
          .reuse_last = {{"xy", std::chrono::milliseconds::max()}}};
}
SimaPillarScatterOptions canvas_options() { // the canvas of canvas_model
  SimaPillarScatterOptions options = pillars().options;
  options.rows = 480;
  options.columns = 160;
  return options;
}
Nodes scatter_nodes() {
  return {nodes::SimaPillarScatter(pillars().options), nodes::SimaArgMax({})};
}

// The Nodes behind `from`; or the canvas that `model` reads, and that Model.
void line_behind(Graph& app, const std::shared_ptr<Node>& from, const Model* model) {
  const auto out = nodes::Output("out", OutputOptions::EveryFrame(8));
  if (!model) {
    const Nodes nodes = scatter_nodes();
    app.connect(from, nodes[0]).connect(nodes[0], nodes[1]).connect(nodes[1], out);
    return;
  }
  const auto canvas = nodes::SimaPillarScatter(canvas_options());
  const Graph inference = model->inference();
  const Graph results = model->postprocess();
  app.connect(from, canvas).connect(canvas, inference).connect(inference, results);
  app.connect(results, out);
}

// Features and counts of the same moment, and the last coordinates, in Output "pairs"; with
// `whole`, which goes on into the Nodes.
Graph pairs_graph(bool whole, const Model* model) {
  const auto pairs = nodes::Output("pairs", pairs_options());
  Graph app;
  app.connect(declared_input("features", features_of(0)), pairs);
  app.connect(declared_input("xy", coordinates()), pairs);
  app.connect(declared_input("count", bt::count(pillars().count)), pairs);
  if (whole) {
    line_behind(app, pairs, model);
  }
  return app;
}

// The program as one Graph, or as two: the second one takes the pairs that the first one gives.
class Pairs {
public:
  explicit Pairs(bool whole, const Model* model = nullptr, int queue = 4)
      : first(pairs_graph(whole, model).build(depth(queue))) {
    if (!whole) {
      Graph next;
      line_behind(next, nodes::Input("in", bt::input_options()), model);
      second.emplace(
          next.build({features_of(0), coordinates(), bt::count(pillars().count)}, depth(queue)));
    }
  }
  ~Pairs() {
    first.close();
    if (second) {
      second->close();
    }
  }
  void push(const std::string& input, const Tensor& tensor) {
    bt::require(first.push(input, {tensor}), "push into " + input + ": " + first.last_error());
  }
  TensorList pull(const std::string& at) {
    if (second) {
      Result<TensorList> pair = first.pull("pairs", std::chrono::milliseconds(kSoonMs));
      bt::require(pair.ok(), at + ", the pair: " + pair.error().message);
      std::ranges::transform(*pair, pair->begin(), [](const Tensor& item) { return item.dsp(); });
      bt::require(second->push("in", *pair), at + ": " + second->last_error());
    }
    const Result<TensorList> result =
        (second ? *second : first).pull("out", std::chrono::milliseconds(kSoonMs));
    bt::require(result.ok(), at + ": " + result.error().message);
    return *result;
  }
  Run first;
  std::optional<Run> second;
};

// When frame `frame` of `input` was captured: up to 8 ms off its period.
std::int64_t captured(const std::string& input, int frame) {
  const int jitter = input == "features" ? frame * 5 % 9 : frame * 7 % 9;
  return 1'000'000'000 + frame * kPeriodNs + jitter * std::int64_t{1'000'000};
}
constexpr int kTimed = 48;
constexpr int kWithoutCount = 17; // its features have no partner
constexpr int kMoved = 24;        // from here on with other coordinates

Tensor moved_coordinates() {
  std::vector<std::int32_t> moved = pillars().coordinates;
  std::swap(moved[0], moved[2]);
  std::swap(moved[1], moved[3]);
  return bt::tensor(moved, {static_cast<std::int64_t>(pillars().pillars), 2}, "coordinates");
}
void push_timed(Pairs& pairs, const std::string& input, int frame) {
  pairs.push(input, timed(input == "features" ? features_of(frame) : bt::count(1 + frame % 3),
                          captured(input, frame), frame, input + " stream"));
}
void push_coordinates(Pairs& pairs, bool moved) {
  pairs.push("xy", timed(moved ? moved_coordinates() : coordinates(),
                         moved ? captured("features", kMoved) - 9'000'000 : 0, moved ? 901 : 900,
                         "xy stream"));
}
std::string digest_of(const TensorList& tensors) {
  std::string text;
  for (const Tensor& tensor : tensors) {
    text += sima_test::text(tensor.dtype) + sima_test::text(tensor.shape) + " " +
            sima_test::bytes_digest(tensor.copy_dense_bytes_tight()) + ";";
  }
  return text;
}

// The results of one Graph are those of two, byte for byte, and have the frame_id and the stream of
// the first branch that is not reused, and the oldest capture time of the others.
void one_graph_or_two(const Model* model = nullptr) {
  const auto results = [model](bool whole, bool threads) {
    Pairs pairs(whole, model);
    push_coordinates(pairs, false);
    std::vector<std::string> out;
    std::atomic<int> pulled{0};
    std::atomic<bool> stop{false};
    std::vector<std::thread> pushes;
    std::array<std::string, 2> failed;
    if (threads) { // a sensor each, a few frames ahead of what is pulled
      push_coordinates(pairs, true);
      for (const std::size_t k : {0U, 1U}) {
        pushes.emplace_back([&, k] {
          const std::string input = k == 0U ? "features" : "count";
          try {
            for (int frame = 0; frame < kTimed; ++frame) {
              while (frame > pulled + 6 && !stop) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
              }
              if (stop) {
                return;
              }
              if (k == 0U || frame != kWithoutCount) {
                push_timed(pairs, input, frame);
              }
            }
          } catch (const std::exception& e) {
            failed.at(k) = e.what();
          }
        });
      }
    }
    std::string wrong;
    try {
      for (int frame = 0; frame < kTimed; ++frame) {
        if (!threads) {
          if (frame == kMoved - 4) { // well before the frames that are to use it
            push_coordinates(pairs, true);
          }
          for (const bool features : {frame % 2 == 0, frame % 2 != 0}) { // each is the later one
            if (features || frame != kWithoutCount) {
              push_timed(pairs, features ? "features" : "count", frame);
            }
          }
        }
        if (frame != kWithoutCount) {
          const TensorList result = pairs.pull("frame " + std::to_string(frame));
          const Stamp& stamp = result.front().stamp();
          bt::require(stamp.frame_id == frame,
                      "frame " + std::to_string(stamp.frame_id) + " for " + std::to_string(frame));
          bt::require(!whole || (stamp.stream_name == "features stream" &&
                                 stamp.source_time.clock == ClockId::Monotonic &&
                                 stamp.source_time.ns == std::min(captured("features", frame),
                                                                  captured("count", frame))),
                      "frame " + std::to_string(frame) + ": the identity, stream " +
                          stamp.stream_name + ", time " + std::to_string(stamp.source_time.ns));
          out.push_back(digest_of(result));
        }
        pulled = frame + 1;
      }
    } catch (const std::exception& e) {
      wrong = e.what();
      pairs.first.stop();
    }
    stop = true;
    for (std::thread& thread : pushes) {
      thread.join();
    }
    bt::require(wrong.empty() && failed[0].empty() && failed[1].empty(),
                wrong + " " + failed[0] + " " + failed[1]);
    return out;
  };
  const std::vector<std::string> two = results(false, false);
  bt::require(two.size() == kTimed - 1U && two[0] != two[1] && two[0] != two[kMoved - 1U],
              "results that differ from frame to frame");
  bt::require(results(true, false) == two, "one Graph gives what two give");
  bt::require(results(true, true) == two, "and with a thread for each sensor");
}

// The branch in reuse_last is the Node's first input: a result is of the next branch.
void reused_first() {
  const auto pairs =
      nodes::Output("pairs", {.match_within = std::chrono::milliseconds(0),
                              .reuse_last = {{"points", std::chrono::milliseconds::max()}}});
  const auto node = nodes::SimaVoxelize(voxels().options);
  Graph app;
  app.connect(declared_input("points", points_of(0)), pairs);
  app.connect(declared_input("count", count_of(0)), pairs);
  app.connect(pairs, node).connect(node, nodes::Output("out"));
  Run run = app.build(depth(4));
  bt::require(run.push("points", {timed(points_of(0), 1, 70, "points stream")}), "push points");
  Run by_hand = line("in", {node}, "out").build(depth(4));
  for (int frame = 0; frame < 3; ++frame) {
    bt::require(run.push("count", {timed(count_of(frame), 100 + frame, frame, "count stream")}) &&
                    by_hand.push("in", TensorList{points_of(0), count_of(frame)}),
                "push a count");
    const Result<TensorList> result = run.pull("out", std::chrono::milliseconds(kSoonMs));
    const Result<TensorList> expected = by_hand.pull("out", std::chrono::milliseconds(kSoonMs));
    bt::require(result.ok() && expected.ok(), result.error().message + expected.error().message);
    const Stamp& stamp = result->front().stamp();
    bt::require(stamp.frame_id == frame && stamp.stream_name == "count stream" &&
                    stamp.source_time.ns == 100 + frame &&
                    digest_of(*result) == digest_of(*expected),
                "a result is of the count, with the points used again");
  }
  by_hand.close();
  run.close();
}

// Coordinates that a Node behind an Input makes, matched by their Input's time.
void timed_behind_a_node() {
  const auto pairs = nodes::Output("pairs", {.match_within = std::chrono::milliseconds(20)});
  const auto search = nodes::SimaArgMax({});
  const auto xy = nodes::Output("xy");
  const Nodes nodes = scatter_nodes();
  Graph app;
  app.connect(declared_input("features", features_of(0)), pairs);
  app.connect(declared_input("scores", scores()), search).connect(search, xy).connect(xy, pairs);
  app.connect(declared_input("count", bt::count(pillars().count)), pairs);
  app.connect(pairs, nodes[0]).connect(nodes[0], nodes[1]).connect(nodes[1], nodes::Output("out"));
  Run run = app.build(depth(4));
  Run by_hand = line("in", nodes, "out").build(depth(4));
  for (int frame = 0; frame < 6; ++frame) {
    const std::int64_t at = 1 + frame * kPeriodNs;
    const Tensor count = bt::count(1 + frame % 3);
    bt::require(run.push("count", {timed(count, at + 3, frame, "count")}) &&
                    run.push("scores", {timed(scores(), at + 2, frame, "scores")}) &&
                    run.push("features", {timed(features_of(frame), at + 1, frame, "features")}) &&
                    by_hand.push("in", TensorList{features_of(frame), coordinates(), count}),
                "push a frame");
    const Result<TensorList> result = run.pull("out", std::chrono::milliseconds(kSoonMs));
    const Result<TensorList> expected = by_hand.pull("out", std::chrono::milliseconds(kSoonMs));
    bt::require(result.ok() && expected.ok(), result.error().message + expected.error().message);
    bt::require(result->front().stamp().frame_id == frame &&
                    digest_of(*result) == digest_of(*expected),
                "frame " + std::to_string(frame) + " with a Node's coordinates");
  }
  by_hand.close();
  run.close();
}

// Nobody pulls: the line, the match and then the links in front of it are full, and a try_push says
// so. A stop, a close or a pull ends that, with pushes that wait and without.
void a_full_line() {
  enum class Then { Stop, Close, Pull };
  for (const Then then : {Then::Stop, Then::Close, Then::Pull}) {
    for (const bool waiting : {false, true}) {
      Pairs pairs(true, nullptr, 2);
      Run& run = pairs.first;
      push_coordinates(pairs, false);
      const auto tensor = [](const std::string& input, int frame) {
        return timed(input == "features" ? features_of(frame) : bt::count(1 + frame % 3),
                     captured(input, frame), frame, input);
      };
      std::array<int, 2> taken{};
      const std::array<std::string, 2> inputs{"features", "count"};
      for (auto last = std::chrono::steady_clock::now();
           std::chrono::steady_clock::now() - last < std::chrono::milliseconds(300);) {
        for (const std::size_t k : {0U, 1U}) {
          if (taken[k] <= taken[1U - k] && run.try_push(inputs[k], {tensor(inputs[k], taken[k])})) {
            ++taken[k];
            last = std::chrono::steady_clock::now();
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        bt::require(taken[0] < 1000, "a full line holds the pushes back");
      }
      std::vector<std::thread> threads;
      if (waiting) {
        for (const std::size_t k : {0U, 1U}) {
          threads.emplace_back([&run, &inputs, &tensor, k, from = taken[k]] {
            try {
              for (int frame = from; frame < 200 && run.push(inputs[k], {tensor(inputs[k], frame)});
                   ++frame) {
              }
            } catch (const std::exception&) { // the Run is stopped
            }
          });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      std::string wrong;
      try {
        if (then == Then::Pull) {
          for (int frame = 0; frame < std::min(taken[0], taken[1]); ++frame) {
            const TensorList result = pairs.pull("after a full line");
            bt::require(result.front().stamp().frame_id == frame, "every frame, in order");
          }
        }
      } catch (const std::exception& e) {
        wrong = e.what();
      }
      if (then == Then::Close) {
        run.close();
      } else {
        run.stop();
      }
      for (std::thread& thread : threads) {
        thread.join();
      }
      bt::require(wrong.empty(), wrong);
    }
  }
}

// The end of the branches ends the line, once what was matched has come.
void a_branch_ends() {
  Pairs pairs(true);
  push_coordinates(pairs, false);
  for (int frame = 0; frame < 3; ++frame) {
    push_timed(pairs, "features", frame);
    push_timed(pairs, "count", frame);
  }
  pairs.first.close_input();
  for (int frame = 0; frame < 3; ++frame) {
    bt::require(pairs.pull("before the end").front().stamp().frame_id == frame, "in order");
  }
  const Result<TensorList> end = pairs.first.pull("out", std::chrono::milliseconds(kSoonMs));
  bt::require(end.status() == PullStatus::Closed, "the end: " + end.error().message);
  require_contains(end.error().message, " was closed", "that a branch ended it");
}

// What the kernel refuses is the pull's error, which names the Node.
void the_kernel_fails() {
  Pairs pairs(true);
  push_coordinates(pairs, false);
  push_timed(pairs, "features", 0);
  pairs.push("count", timed(bt::count(static_cast<std::int32_t>(pillars().pillars) + 90),
                            captured("count", 0), 0, "count"));
  const Result<TensorList> result = pairs.first.pull("out", std::chrono::milliseconds(kSoonMs));
  bt::require(result.status() == PullStatus::Error, "the kernel refuses the count");
  require_contains(result.error().message, ": node SimaPillarScatter: ", result.error().message);

  // The same kernel behind one Input, and behind a Combine by frame.
  const Tensor many = bt::count(static_cast<std::int32_t>(pillars().pillars) + 90);
  const auto names_the_node = [](Run& run, const std::string& at) {
    const Result<TensorList> failed = run.pull("out", std::chrono::milliseconds(kSoonMs));
    bt::require(failed.status() == PullStatus::Error, at + ": the kernel refuses the count");
    require_contains(failed.error().message, ": node SimaPillarScatter: ", at);
    require_contains(run.last_error(), ": node SimaPillarScatter: ", at + ": last_error()");
  };
  const Nodes chain{nodes::SimaPillarScatter(pillars().options), nodes::SimaArgMax({})};
  Run alone =
      line("in", chain, "out")
          .build(TensorList{features_of(0), coordinates(), bt::count(1)}, bt::run_options());
  bt::require(alone.push("in", TensorList{features_of(0), coordinates(), many}),
              "push: " + alone.last_error());
  names_the_node(alone, "behind an Input");

  Run joined = scatter(chain).build(bt::run_options());
  push(joined, "xy", item("xy", coordinates(), 1, 1));
  push(joined, "features", item("features", features_of(1), 1, 1));
  push(joined, "count", item("count", many, 1, 1));
  names_the_node(joined, "behind a Combine");
}

// From the push of a pair's later item to its result, as one Graph and as two.
void latency(const Model* model = nullptr) {
  for (const bool whole : {false, true}) {
    Pairs pairs(whole, model);
    push_coordinates(pairs, false);
    std::vector<double> us;
    for (int frame = 0; frame < 200; ++frame) {
      push_timed(pairs, "features", frame);
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      const auto start = std::chrono::steady_clock::now();
      push_timed(pairs, "count", frame);
      (void)pairs.pull("latency");
      us.push_back(
          std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
              .count());
    }
    std::ranges::sort(us);
    std::cout << "[INFO] from the later item's push to its result, "
              << (model ? "with a Model, " : "") << (whole ? "one Graph" : "two Graphs")
              << ": median " << us[us.size() / 2U] << " us, 90 % " << us[us.size() * 9U / 10U]
              << " us\n";
  }
}

// ------------------------------------------------ a Model behind the Node (--model) ---

// Its MLA program takes the canvas as the Node writes it, 1x480x160x16 INT8.
Model canvas_model(const std::string& package) {
  Model::Options options;
  options.preprocess.kind = InputKind::Tensor;
  if (bt::suite_target() == SimaKernelTarget::CPU) {
    options.processcvu.pre_run_target = "CPU";
    options.processcvu.post_run_target = "CPU";
  }
  return Model(sima_test::program_package("canvas", {"canvas", {1, 480, 160, 16}},
                                          sima_test::Program(package)),
               options);
}
Graph canvas_line(const std::string& out) {
  return line("in", {nodes::SimaPillarScatter(canvas_options())}, out);
}
// `app`, and the Model behind its `from`, whose results go to Output "out".
Graph with_model(Graph app, const Graph& from, const Model& model) {
  const Graph inference = model.inference();
  const Graph post = model.postprocess();
  Graph results("results");
  results.add(nodes::Input("results"));
  results.add(nodes::Output("out", OutputOptions::EveryFrame(8)));
  app.connect(from, inference);
  app.connect(inference, post);
  app.connect(post, results);
  return app;
}
Graph behind_combine(const Graph& behind) {
  Graph app;
  Graph join = graphs::Combine(kScatterInputs, "in");
  for (const std::string name : {"count", "features", "xy"}) {
    Graph source(name);
    source.add(nodes::Input(name, bt::input_options()));
    app.connect(source, join);
  }
  app.connect(join, behind);
  return app;
}

// The results of a frame are those of the same Model for the Node's canvas, pulled and pushed.
void model_behind(const Model& model) {
  const auto app = [&model] {
    const Graph canvas = canvas_line("canvas");
    return with_model(behind_combine(canvas), canvas, model);
  };
  constexpr int kFrames = 4;
  const auto digest = [](const Sample& result) {
    std::string all;
    for (const Tensor& tensor : tensors_from_sample(result, true)) {
      all += sima_test::bytes_digest(tensor.copy_dense_bytes_tight());
    }
    return all;
  };
  std::vector<std::string> expected;
  {
    Run canvases = behind_combine(canvas_line("out")).build(depth(4));
    Graph source("canvas");
    source.add(nodes::Input("canvas", bt::input_options()));
    Sample first;
    for (int frame = 0; frame < kFrames; ++frame) {
      push_scatter(canvases, frame);
      const TensorList canvas{tensors_from_sample(pull(canvases, "a canvas"), true).front().dsp()};
      Graph alone;
      Run run = with_model(std::move(alone), source, model).build(canvas, depth(4));
      bt::require(run.push("canvas", canvas), "push the canvas: " + run.last_error());
      expected.push_back(digest(pull(run, "of a canvas alone")));
      run.close();
    }
    canvases.close();
  }
  bt::require(expected[0] != expected[1], "results that differ from frame to frame");
  Run run = app().build(depth(4));
  for (int frame = 0; frame < kFrames; ++frame) {
    push_scatter(run, frame);
    const Sample result = pull(run, "behind the Node");
    bt::require(result.frame_id == frame && digest(result) == expected[frame],
                "frame " + std::to_string(frame) + ": the results of its canvas");
  }
  // What is in front of the Model or in it when the Inputs close still comes.
  for (int frame = kFrames; frame < 2 * kFrames; ++frame) {
    push_scatter(run, frame);
  }
  run.close_input();
  for (int frame = kFrames; frame < 2 * kFrames; ++frame) {
    bt::require(digest(pull(run, "after the close")) == expected[frame % kFrames],
                "frame " + std::to_string(frame) + " after the close");
  }
  require_closed(run, "all results pulled");
  run.close();
  if (sima_test::on_dataflow()) {
    stamps(app);
    stopped_at_work(app);
    measured(app, {"PillarScatter", "inference"});
    one_graph_or_two(&model);
    latency(&model);
  }
}

} // namespace

int main(int argc, char** argv) {
  std::cout << std::unitbuf;
  return sima_test::run_test("unit_dataflow_combine_node_test", [&] {
    sima_test::select_backend(argc, argv);
    if (std::find(argv + 1, argv + argc, std::string_view("--model")) != argv + argc) {
      const char* const package = std::getenv("SIMA_YOLO_TAR");
      bt::require(package && *package, "--model needs a YOLOv8s package in SIMA_YOLO_TAR");
      model_behind(canvas_model(package));
      return;
    }
    sima_test::Reference reference = sima_test::Reference::from_args(argc, argv);
    const std::string only = sima_test::arg_value(argc, argv, "row");
    const auto row = [&only](const char* name, const auto& body) {
      if (only.empty() || only == name) {
        body();
        std::cout << "[row] " << name << ": ok\n";
      }
    };
    row("by_frame", [&] { by_frame(reference); });
    row("by_pts", [&] { by_pts(reference); });
    row("lines", [&] { lines(reference); });
    row("beside", [&] { beside(reference); });
    row("realtime_outputs", realtime_outputs);
    row("behind_a_node", [&] { behind_a_node(reference); });
    row("alone", [&] { alone(reference); });
    row("not_what_the_node_takes", not_what_the_node_takes);
    if (sima_test::on_dataflow()) {
      row("stamps", [] { stamps(); });
      row("shapes", shapes);
      row("one_input_behind", one_input_behind);
      row("a_slow_line", a_slow_line);
      row("no_room_behind_nodes", no_room_behind_nodes);
      row("stopped_at_work", [] { stopped_at_work(); });
      row("measured", [] { measured(); });
      row("one_graph_or_two", [] { one_graph_or_two(); });
      row("reused_first", reused_first);
      row("timed_behind_a_node", timed_behind_a_node);
      row("a_full_line", a_full_line);
      row("a_branch_ends", a_branch_ends);
      if (!bt::on_ev74()) { // whose kernel would read that far
        row("the_kernel_fails", the_kernel_fails);
      }
      row("latency", [] { latency(); });
    }
    if (only.empty()) {
      reference.finish();
    }
  });
}
