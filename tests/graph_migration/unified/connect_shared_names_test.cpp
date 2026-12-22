// Graph::connect(a, b) joins every endpoint name that the two fragments share. Composition is
// common to both backends; the last row pushes and pulls through two joined names on the process's
// backend (tests/CMakeLists.txt registers a second process on GStreamer).

#include "graph_migration/common/phase3_graph_test_utils.h"
#include "graphs/Fragments.h"
#include "model/Model.h"
#include "model_archive_fixture_utils.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "pipeline/graph/internal/GraphTestHooks.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>
#include <unistd.h>

namespace {

using namespace simaai::neat;
using Names = std::vector<std::string>;
using NodePtr = std::shared_ptr<Node>;

// A fragment with one path per name. A producer's path is Input("raw_<name>") -> Output(<name>), a
// consumer's Input(<name>) -> Output("<name>_out"). `ends` are the Nodes that connect() joins.
struct Fragment {
  Graph graph;
  std::vector<NodePtr> ends;
};

Fragment producer(const Names& names) {
  Fragment out{Graph("producer"), {}};
  for (const auto& name : names) {
    out.ends.push_back(nodes::Output(name));
    out.graph.connect(nodes::Input("raw_" + name), out.ends.back());
  }
  return out;
}

Fragment consumer(const Names& names) {
  Fragment out{Graph("consumer"), {}};
  for (const auto& name : names) {
    out.ends.push_back(nodes::Input(name));
    out.graph.connect(out.ends.back(), nodes::Output(name + "_out"));
  }
  return out;
}

Graph output_collection(const Names& names) {
  Graph out("sinks");
  for (const auto& name : names) {
    out.add(nodes::Output(name));
  }
  return out;
}

// One suffix for every app, so that saved files of equal compositions are equal.
Graph make_app() {
  GraphOptions options;
  options.element_name_suffix = "_app";
  return Graph("app", options);
}

std::string saved_text(const Graph& graph) {
  const auto path = std::filesystem::temp_directory_path() /
                    ("connect_shared_names_" + std::to_string(::getpid()) + ".neat.json");
  graph.save(path.string());
  std::ifstream in(path);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  std::filesystem::remove(path);
  return text;
}

std::size_t count(const std::string& text, const std::string& needle) {
  std::size_t n = 0;
  for (auto at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1U)) {
    ++n;
  }
  return n;
}

void require_joined(const Graph& app, const Names& names, const std::string& row) {
  const std::string text = app.describe();
  std::size_t last = 0;
  for (const auto& name : names) {
    const auto at = text.find("(endpoint " + name + " -> " + name + ")");
    require(at != std::string::npos, row + ": '" + name + "' is not joined in\n" + text);
    require(at > last, row + ": the edges are not in the producer's order in\n" + text);
    last = at;
  }
}

void require_same(const Graph& app, const Graph& reference, const std::string& row) {
  require(app.describe() == reference.describe(), row + ": describe() differs:\n" + app.describe() +
                                                      "\nreference:\n" + reference.describe());
  require(saved_text(app) == saved_text(reference), row + ": the saved graph differs:\n" +
                                                        saved_text(app) + "\nreference:\n" +
                                                        saved_text(reference));
}

// The call throws with every text in `needles`, and leaves the app as it was.
void require_refused(Graph& app, const std::function<void()>& call, const Names& needles,
                     const std::string& row) {
  const std::string before = app.describe();
  std::string what;
  try {
    call();
  } catch (const std::exception& e) {
    what = e.what();
  }
  require(!what.empty(), row + ": expected an exception");
  for (const auto& needle : needles) {
    require(what.find(needle) != std::string::npos,
            row + ": expected '" + needle + "' in: " + what);
  }
  require(app.describe() == before, row + ": a refused connect() changed the graph to\n" +
                                        app.describe() + "\nfrom\n" + before);
}

// ---- rows

void every_shared_name_is_joined() {
  for (const Names& names : {Names{"objects", "image"}, Names{"objects", "image", "depth"}}) {
    const std::string row = std::to_string(names.size()) + " shared names";
    auto from = producer(names);
    // The consumer lists them in another order: a name decides, not a position.
    auto to = consumer(Names(names.rbegin(), names.rend()));

    Graph app = make_app();
    app.connect(from.graph, to.graph);
    require_joined(app, names, row);

    // The same edges as one connect() per name.
    Graph by_name = make_app();
    by_name.add(from.graph);
    for (const auto& end : from.ends) {
      by_name.connect(end, to.graph);
    }
    require_same(app, by_name, row);
  }
}

void names_of_one_side_stay_open() {
  auto from = producer({"objects", "image", "depth"});
  auto to = consumer({"lidar", "image", "objects"});
  Graph app = make_app();
  app.connect(from.graph, to.graph);
  require_joined(app, {"objects", "image"}, "partial overlap");
  require(app.inputs() == Names{"raw_objects", "raw_image", "raw_depth", "lidar"},
          "partial overlap: the consumer's own input stays public");
  require(app.outputs() == Names{"depth", "lidar_out", "image_out", "objects_out"},
          "partial overlap: the producer's own output stays public");
}

void one_shared_name_as_before() {
  auto from = producer({"objects", "image"});
  auto to = consumer({"image", "lidar"});
  Graph app = make_app();
  app.connect(from.graph, to.graph);
  require_joined(app, {"image"}, "one shared name");
  require(count(app.describe(), "(endpoint ") == 5U, "one shared name: exactly one new edge");

  Graph refused = make_app();
  auto other = consumer({"lidar", "radar"});
  require_refused(
      refused, [&] { refused.connect(from.graph, other.graph); },
      {"cannot infer endpoints", "source outputs: objects, image",
       "destination inputs: lidar, radar; fix by"},
      "no shared name");
}

void a_choice_is_refused() {
  const std::string text = "shared names that do not join one output to one input: ";
  auto twice = producer({"objects", "objects", "image"});
  auto to = consumer({"objects", "image"});
  Graph app = make_app();
  require_refused(
      app, [&] { app.connect(twice.graph, to.graph); },
      {"cannot infer endpoints", text + "objects;"}, "a name twice in the producer");

  auto from = producer({"objects", "image"});
  auto to_twice = consumer({"image", "objects", "image"});
  require_refused(
      app, [&] { app.connect(from.graph, to_twice.graph); },
      {"cannot infer endpoints", text + "image;"}, "a name twice in the consumer");

  // A name twice that the other side does not have decides nothing.
  auto spare = producer({"debug", "objects", "image", "debug"});
  app.connect(spare.graph, to.graph);
  require_joined(app, {"objects", "image"}, "a name twice on one side only");

  // Two Queues at the ends have no declared name: only their kind is the same.
  Graph queue_out("queue_out");
  queue_out.connect(nodes::Input("raw_image"), nodes::Output("image"));
  queue_out.connect(nodes::Input("raw_queue"), nodes::Queue());
  Graph queue_in("queue_in");
  queue_in.connect(nodes::Input("image"), nodes::Output("image_out"));
  queue_in.connect(nodes::Queue(), nodes::Output("queue_out"));
  Graph queues = make_app();
  require_refused(
      queues, [&] { queues.connect(queue_out, queue_in); },
      {"cannot infer endpoints", text + "queue;"}, "a name nobody declared");
}

void options_apply_to_every_edge() {
  GraphLinkOptions link;
  link.policy = GraphLinkPolicy::RealtimeLatestByStream;
  link.queue_depth = 3;
  link.stream_id = "front";
  link.max_inflight_per_stream = 2;
  auto from = producer({"objects", "image"});
  auto to = consumer({"objects", "image"});
  Graph app = make_app();
  app.connect(from.graph, to.graph, link);
  require_joined(app, {"objects", "image"}, "options");
  const std::string text = saved_text(app);
  for (const std::string field :
       {"\"link_policy\":\"realtime_latest_by_stream\"", "\"link_queue_depth\":3",
        "\"link_stream_id\":\"front\"", "\"link_max_inflight_per_stream\":2"}) {
    require(count(text, field) == 2U, "options: expected " + field + " on both edges in\n" + text);
  }

  Graph sinks_app = make_app();
  sinks_app.connect(from.graph, output_collection({"objects", "image"}), link);
  require(count(saved_text(sinks_app), "\"link_queue_depth\":3") == 2U,
          "options: expected them on both edges into an output collection");
}

void outputs_only() {
  auto from = producer({"objects", "image"});
  Graph app = make_app();
  app.connect(from.graph, output_collection({"image", "objects"}));
  require_joined(app, {"objects", "image"}, "outputs only");
  require(app.outputs() == Names{"image", "objects"}, "outputs only: the collection is public");

  Graph refused = make_app();
  require_refused(
      refused, [&] { refused.connect(from.graph, output_collection({"a", "b"})); },
      {"source Graph has multiple output endpoints", "explicit Branch fragment"},
      "outputs only, no shared name");
  require_refused(
      refused, [&] { refused.connect(from.graph, output_collection({"image", "image"})); },
      {"source Graph has multiple output endpoints", "do not join one output to one input: image"},
      "outputs only, a name twice");

  // One producer still feeds every Output, whatever the names are.
  Graph fan_out = make_app();
  fan_out.connect(producer({"image"}).graph, output_collection({"image", "preview"}));
  const std::string text = fan_out.describe();
  require(text.find("(endpoint image -> image)") != std::string::npos &&
              text.find("(endpoint image -> preview)") != std::string::npos,
          "one producer feeds every Output in\n" + text);
}

void node_overloads() {
  auto from = producer({"objects", "image"});
  auto to = consumer({"objects", "image"});
  Graph app = make_app();
  app.connect(from.graph, nodes::Output("image")); // a Node has one endpoint: one edge
  app.connect(nodes::Input("objects"), to.graph);
  const std::string text = app.describe();
  require(count(text, "(endpoint image -> image)") == 1U, "Graph into a Node:\n" + text);
  require(count(text, "(endpoint objects -> objects)") == 1U, "a Node into a Graph:\n" + text);
  require(count(text, "(endpoint ") == 6U, "Node overloads add one edge each:\n" + text);
}

// A package with the given inputs and outputs: one quantize stage per input, one MLA stage, one
// dequantize stage per output. Its MLA program is only a topology: it is composed, never run.
sima_test::ModelArchiveFixture model_package(const Names& inputs, const Names& outputs) {
  using nlohmann::json;
  const json shape = {1, 4, 4, 1};
  const json int8 = {{"scalar", "int8"}, {"shape", shape}};
  json plugins = json::array();
  const auto port = [&](const std::string& name, bool quantized) {
    return json{{"name", name},
                {"type", "buffer"},
                {"size", quantized ? 16 : 64},
                {"logical_shape", shape},
                {"logical_dtype", quantized ? "INT8" : "FP32"}};
  };
  const auto add_stage = [&](const std::string& name, const char* processor, json config,
                             const json& in, const json& out) {
    config["desired_batch_size"] = 1;
    config["actual_batch_size"] = 1;
    plugins.push_back({{"name", name},
                       {"sequence", plugins.size() + 1U},
                       {"processor", processor},
                       {"type", "sgpProcess"},
                       {"config_params", config},
                       {"input_nodes", in},
                       {"output_nodes", out}});
  };
  const auto kernel = [&](const char* name, json params) {
    params["channel_params"] = json::array({json::array({1.0, -128})});
    params["input_shapes"] = json::array({shape});
    params["output_shapes"] = json::array({shape});
    return json{{"kernel", name}, {"params", params}};
  };
  const json quantize =
      kernel("quantization_transform",
             {{"num_bits", 8}, {"rounding", "TONEAREST"}, {"output_data_type", "int8"}});
  const json dequantize = kernel("dequantization_transform", {{"input_data_type", "int8"}});

  json model_in = json::array();
  json mla_in = json::array();
  for (const auto& name : inputs) {
    model_in.push_back(port(name, false));
    mla_in.push_back(port("quantize_" + name, true));
    add_stage("quantize_" + name, "EV74", quantize, json::array({model_in.back()}),
              json::array({mla_in.back()}));
  }
  json mla_out = json::array();
  for (const auto& name : outputs) {
    mla_out.push_back(port("MLA_0/" + name, true));
  }
  add_stage("MLA_0", "MLA",
            {{"number_of_quads_to_user", 1},
             {"input_types", json(inputs.size(), int8)},
             {"output_types", json(outputs.size(), int8)}},
            mla_in, mla_out);
  plugins.back()["resources"] = {{"executable", "stage0.elf"}};
  json model_out = json::array();
  json published = json::array();
  for (std::size_t i = 0; i < outputs.size(); ++i) {
    model_out.push_back(port(outputs[i], false));
    published.push_back(port("pass_through_out_" + std::to_string(i), false));
    add_stage("dequantize_" + outputs[i], "EV74", dequantize, json::array({mla_out[i]}),
              json::array({model_out[i]}));
  }
  add_stage("PassThrough", "EV74", {{"kernel", "pass_through"}, {"params", json::object()}},
            model_out, published);

  const json mpk = {{"name", "connect_shared_names"}, {"model_path", "connect_shared_names.onnx"},
                    {"model_sdk_version", "2.0.0"},   {"sequence", 1},
                    {"input_nodes", model_in},        {"plugins", plugins}};
  // The archive's path is the tag: the GStreamer process of this test may run at the same time.
  const auto fixture = sima_test::make_model_archive_fixture(
      "connect_shared_names_" + inputs[0] + "_" + std::to_string(::getpid()),
      {{"etc/connect_shared_names_mpk.json", mpk.dump()}}, false);
  sima_test::write_mpk_topology_elfs(fixture.root_dir, mpk.dump());
  const std::string archive = "tar -czf " + sima_test::model_archive_shell_quote(fixture.tar_path) +
                              " -C " + sima_test::model_archive_shell_quote(fixture.root_dir) +
                              " .";
  require(std::system(archive.c_str()) == 0, "failed to archive the model package");
  return fixture;
}

void model_overloads() {
  const auto fixture = model_package({"left", "right"}, {"boxes", "scores"});
  const Model model(fixture.tar_path);
  require(model.graph().inputs() == Names{"left", "right"}, "the model has two named inputs");

  auto from = producer({"left", "right"});
  Graph app = make_app();
  app.connect(from.graph, model);
  require_joined(app, {"left", "right"}, "Graph into a Model of two inputs");
  require(app.inputs() == Names{"raw_left", "raw_right"},
          "Graph into a Model: only the producer's inputs are public");

  Graph by_name = make_app();
  by_name.add(from.graph);
  for (const auto& end : from.ends) {
    by_name.connect(end, model);
  }
  require(app.describe() == by_name.describe(),
          "Graph into a Model: one connect() differs from one per name:\n" + app.describe() +
              "\nreference:\n" + by_name.describe());

  // Both outputs are names of one vertex: two Outputs read them, but into the two inputs of one
  // Model they would be two edges between the same two vertices.
  Model::RouteOptions every_output;
  every_output.expose_all_outputs = true;
  const auto source_fixture = model_package({"frame"}, {"left", "right"});
  const Model source(source_fixture.tar_path);
  const Graph route = source.graph(every_output);
  require(route.outputs() == Names{"left", "right"}, "the route has two named outputs");
  Graph sinks = make_app();
  sinks.connect(route, output_collection({"right", "left"}));
  require_joined(sinks, {"left", "right"}, "a Model of two outputs");

  Graph parallel = make_app();
  require_refused(
      parallel, [&] { parallel.connect(route, model); },
      {"cannot infer endpoints", "do not join one output to one input: left, right;"},
      "two names between the same two vertices");
}

// A fragment around a Model has the Model's names beside its own Input and Output.
void models_inside_a_fragment() {
  const auto fixture = model_package({"frame"}, {"left", "right"});
  const Model model(fixture.tar_path);
  auto from = producer({"frame", "mask"});

  Graph wrapped("wrapped");
  wrapped.add(nodes::Input("frame"));
  wrapped.add(model);
  wrapped.add(nodes::Output("boxes"));
  Graph one = make_app();
  one.connect(from.graph, wrapped);
  // Vertices 0 to 3 are the producer's; 4 is the Input in front of the Model.
  require(count(one.describe(), "n1 -> n4 (endpoint frame -> frame)") == 1U &&
              count(one.describe(), "(endpoint frame -> frame)") == 1U,
          "a wrapped Model is fed through its Input, in\n" + one.describe());

  Graph beside("beside");
  beside.add(wrapped);
  beside.connect(nodes::Input("mask"), nodes::Output("mask_out"));
  Graph both = make_app();
  both.connect(from.graph, beside);
  require_joined(both, {"frame", "mask"}, "a wrapped Model beside a second path");

  Model::RouteOptions every_output;
  every_output.expose_all_outputs = true;
  const Graph route = model.graph(every_output);
  Graph detector("detector");
  detector.connect(route, nodes::Output("left"));
  detector.connect(route, nodes::Output("right"));
  auto to = consumer({"left", "right"});
  Graph outputs = make_app();
  outputs.connect(detector, to.graph);
  // Two edges inside the detector and two between the fragments.
  require(count(outputs.describe(), "(endpoint left -> left)") == 2U &&
              count(outputs.describe(), "(endpoint right -> right)") == 2U,
          "a Model with an Output per name: one edge for each, in\n" + outputs.describe());

  // An output that is read inside the fragment can be read again: "boxes" goes to the fragment's
  // own Output("preview") and to the consumer.
  const auto boxes_fixture = model_package({"image"}, {"boxes", "scores"});
  const Model boxes_model(boxes_fixture.tar_path);
  const Graph boxes_route = boxes_model.graph(every_output);
  auto boxes_to = consumer({"boxes", "scores"});
  Graph read_inside("read_inside");
  read_inside.connect(boxes_route, nodes::Output("preview"));
  Graph again = make_app();
  again.connect(read_inside, boxes_to.graph);
  require_joined(again, {"boxes", "scores"}, "an output that is read inside");
  require(count(again.describe(), "(endpoint boxes -> preview)") == 1U &&
              count(again.describe(), "(endpoint boxes -> boxes)") == 1U &&
              count(again.describe(), "(endpoint scores -> scores)") == 1U,
          "an output that is read inside: one edge per name, in\n" + again.describe());

  // Output("boxes") reads the Model's "boxes" and stands for it; only the Model has "scores".
  Graph named_inside("named_inside");
  named_inside.connect(boxes_route, nodes::Output("boxes"));
  Graph once = make_app();
  once.connect(named_inside, boxes_to.graph);
  // Vertices 0 to 2 are the Model's, 3 is Output("boxes"), 4 and 6 are the consumer's Inputs.
  const std::string text = once.describe();
  require(count(text, "n2 -> n3 (endpoint boxes -> boxes)") == 1U &&
              count(text, "n3 -> n4 (endpoint boxes -> boxes)") == 1U &&
              count(text, "(endpoint boxes -> boxes)") == 2U &&
              count(text, "n2 -> n6 (endpoint scores -> scores)") == 1U &&
              count(text, "(endpoint scores -> scores)") == 1U,
          "an Output of the Model's name: \"boxes\" comes from the Output, in\n" + text);

  // "image" is internal to the consumer: it is the Model's input, which Input("frame") feeds
  // inside. The producer's "image" stays open, and the Model's input is not fed twice.
  Graph fed_inside("fed_inside");
  fed_inside.add(nodes::Input("frame"));
  fed_inside.add(boxes_model);
  fed_inside.add(nodes::Output("result"));
  Graph fed_once = make_app();
  fed_once.connect(producer({"image", "frame"}).graph, fed_inside);
  // The producer has vertices 0 to 3; 4 is Input("frame").
  require(count(fed_once.describe(), "n3 -> n4 (endpoint frame -> frame)") == 1U &&
              count(fed_once.describe(), "(endpoint ") == 3U,
          "an input that is fed inside: only \"frame\" is joined, in\n" + fed_once.describe());
  require(fed_once.outputs().front() == "image",
          "an input that is fed inside: the producer's \"image\" stays public");
}

void a_failure_leaves_the_graph_unchanged() {
  auto from = producer({"objects", "image"});
  auto to = consumer({"objects", "image"});
  Graph app = make_app();
  app.connect(producer({"image"}).graph, to.graph);
  require_refused(
      app, [&] { app.connect(from.graph, to.graph); }, {"'image' is already connected"},
      "the second name is taken");
  require(app.inputs() == Names{"raw_image", "objects"},
          "the second name is taken: the first one must stay open");

  Graph injected = make_app();
  session_test::arm_composition_failure_for_test(
      session_test::CompositionFailurePoint::BeforeConnectionEdgeAppend, 1U);
  require_refused(
      injected, [&] { injected.connect(from.graph, to.graph); }, {"injected"},
      "a failure at the second edge");
  injected.connect(from.graph, to.graph);
  require_joined(injected, {"objects", "image"}, "after a failure");
}

void into_a_combine() {
  auto from = producer({"left", "right"});
  Graph app = make_app();
  app.connect(from.graph, graphs::Combine({"left", "right"}, "pair", CombinePolicy::ByFrame));
  require_joined(app, {"left", "right"}, "into a Combine");
  require(app.inputs() == Names{"raw_left", "raw_right"} && app.outputs() == Names{"pair"},
          "into a Combine: only the outer endpoints are public");
}

void save_load_and_run() {
  auto from = producer({"objects", "image"});
  auto to = consumer({"image", "objects"});
  Graph app = make_app();
  app.connect(from.graph, to.graph);
  const auto path = std::filesystem::temp_directory_path() /
                    ("connect_shared_names_run_" + std::to_string(::getpid()) + ".neat.json");
  app.save(path.string());
  Graph loaded = Graph::load(path.string());
  std::filesystem::remove(path);
  require(loaded.describe() == app.describe(), "loaded: describe() differs:\n" + loaded.describe());

  for (Graph* graph : {&app, &loaded}) {
    const std::string row = graph == &app ? "run" : "run of the loaded graph";
    Run run = graph->build();
    for (int i = 0; i < 3; ++i) {
      // Another size and another content per name: a swapped pair of edges cannot pass.
      const auto objects = static_cast<std::uint8_t>(0x10 + i);
      const auto image = static_cast<std::uint8_t>(0x80 + i);
      require(
          run.push("raw_objects", TensorList{graph_phase3_test::make_rgb_tensor(16, 8, objects)}) &&
              run.push("raw_image", TensorList{graph_phase3_test::make_rgb_tensor(32, 24, image)}),
          row + ": push failed: " + run.last_error());
      const auto check = [&](const std::string& name, std::size_t bytes, std::uint8_t value) {
        const auto result = run.pull(name, std::chrono::milliseconds(5000));
        require(result && result->size() == 1U,
                row + ": no item at '" + name + "': " + run.last_error());
        const auto map = result->front().map_read();
        require(map.size_bytes == bytes && static_cast<const std::uint8_t*>(map.data)[0] == value,
                row + ": '" + name + "' gave the other name's data");
      };
      check("objects_out", std::size_t{16} * 8U * 3U, objects);
      check("image_out", std::size_t{32} * 24U * 3U, image);
    }
    run.close();
  }
}

} // namespace

RUN_TEST("graph_migration_connect_shared_names_test", [] {
  every_shared_name_is_joined();
  names_of_one_side_stay_open();
  one_shared_name_as_before();
  a_choice_is_refused();
  options_apply_to_every_edge();
  outputs_only();
  node_overloads();
  model_overloads();
  models_inside_a_fragment();
  a_failure_leaves_the_graph_unchanged();
  into_a_combine();
  save_load_and_run();
});
