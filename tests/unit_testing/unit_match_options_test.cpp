// How a match by capture time is set up (OutputOptions::match_within, reuse_last): each mistake's
// error, code and text, at Graph::build; save and load. Registered on both backends: GStreamer
// refuses the match itself and images for several inputs of a Model, and leaves every other graph
// alone.

#include "model/Model.h"
#include "nodes/common/Output.h"
#include "nodes/groups/RtspEncodedInput.h"
#include "nodes/io/CameraInput.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/Graph.h"
#include "pipeline/NeatError.h"
#include "support/backend_selection.h"
#include "test_main.h"
#include "test_utils.h"
#include "tracker_model_fixture.h"

#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;
using namespace std::chrono_literals;

InputOptions vector_input() {
  InputOptions input;
  input.shape = {4};
  input.dtype = TensorDType::Float32;
  return input;
}

Graph scene_of(const std::vector<std::string>& branches, OutputOptions scene) {
  Graph app;
  const auto output = nodes::Output("scene", std::move(scene));
  for (const std::string& branch : branches) {
    app.connect(nodes::Input(branch, vector_input()), output);
  }
  return app;
}

void refused(Graph&& app, const char* code, const std::string& text, const std::string& hint = {}) {
  require_neat_error([&] { (void)app.build(RunOptions{}); }, code, "Graph::build: " + text, hint);
}

void mistakes() {
  const std::vector<std::string> pair{"objects", "cloud"};
  constexpr const char* kShape = error_codes::kPipelineShape;
  constexpr const char* kOption = error_codes::kOptionOutOfRange;
  const OutputOptions match{.match_within = 20ms};

  refused(scene_of({"objects"}, match), kShape,
          "Output \"scene\" sets match_within, but only \"objects\" reaches it.",
          "connect a second branch to \"scene\", or remove match_within");
  std::vector<std::string> nine;
  for (int k = 0; k < 9; ++k) {
    nine.push_back("in" + std::to_string(k));
  }
  refused(scene_of(nine, match), kShape,
          "Output \"scene\" matches 9 branches, and a match takes at most 8.");
  OutputOptions both = match;
  both.combine_policy = CombinePolicy::ByFrame;
  refused(scene_of(pair, both), kOption,
          "Output \"scene\" sets match_within and CombinePolicy::ByFrame.",
          "keep one: match_within matches by capture time, ByFrame by equal frame_id");
  refused(scene_of(pair, {.match_within = -5ms}), kOption,
          "Output \"scene\": match_within is -5 ms.", "give 0 or more");
  refused(scene_of(pair, {.match_within = 5ms, .reuse_last = {{"cloud", -1ms}}}), kOption,
          "Output \"scene\": reuse_last of \"cloud\" is -1 ms.", "give 0 or more");
  refused(scene_of(pair, {.reuse_last = {{"cloud", 5ms}}}), kOption,
          "Output \"scene\" sets reuse_last without match_within.");
  refused(scene_of({"objects", "cloud", "position"},
                   {.match_within = 5ms, .reuse_last = {{"positon", 5ms}}}),
          kOption,
          "reuse_last of Output \"scene\" names \"positon\"; its branches are \"objects\", "
          "\"cloud\", \"position\".");
  refused(scene_of(pair, {.match_within = 5ms, .reuse_last = {{"objects", 5ms}, {"cloud", 5ms}}}),
          kOption, "every branch of Output \"scene\" is in reuse_last, so nothing starts a result.",
          "remove one");

  const auto scene = nodes::Output("scene", match);
  {
    Graph a;
    a.connect(nodes::Input("a", vector_input()), nodes::Output("objects"));
    Graph b;
    b.connect(nodes::Input("b", vector_input()), nodes::Output("objects"));
    Graph app;
    app.connect(a, scene).connect(b, scene);
    refused(std::move(app), kShape, "two branches of Output \"scene\" are named \"objects\".",
            "give each its own nodes::Output(\"name\")");
  }
  {
    Graph app;
    app.connect(nodes::Input("objects", vector_input()), scene);
    app.connect(nodes::Input(vector_input()), scene);
    refused(std::move(app), kShape,
            "a branch of Output \"scene\" has no name (node Input 'mysrc').",
            "put nodes::Output(\"name\") behind it");
  }
  {
    GraphLinkOptions realtime;
    realtime.policy = GraphLinkPolicy::RealtimeLatestByStream;
    Graph left;
    left.add(nodes::Input("left", vector_input()));
    Graph out;
    out.add(scene);
    Graph app;
    app.connect(left, out, realtime).connect(nodes::Input("right", vector_input()), out);
    refused(std::move(app), kOption,
            "the link of \"left\" into Output \"scene\" has a GraphLinkPolicy, and a match keeps "
            "its own items.",
            "connect it without options");
  }
  Graph seeded = scene_of(pair, match);
  const Tensor seed = Tensor::from_vector(std::vector<float>(4), {4}, TensorMemory::CPU);
  require_neat_error(
      [&] { (void)seeded.build(TensorList{seed}, RunOptions{}); }, error_codes::kInputShape,
      "\"scene\" matches several branches, which one seed cannot give.", "build without a seed");

  // What this backend does not carry (a refused build opens no camera).
  {
    CameraInputOptions options;
    options.camera_name = "cam0";
    const auto camera = nodes::CameraInput(options);
    Graph bare;
    bare.connect(camera, scene).connect(nodes::Input("cloud", vector_input()), scene);
    refused(std::move(bare), kShape, "a branch of Output \"scene\" has no name (node CameraInput",
            "put nodes::Output(\"name\") behind it");
    // Its encoded stream is not carried; its decoded frames are (unit_dataflow_match_plan_test).
    nodes::groups::RtspEncodedInputOptions stream;
    stream.url = "rtsp://127.0.0.1:1/camera";
    const auto units = nodes::Output("units");
    Graph app;
    app.connect(nodes::groups::RtspEncodedInput(stream), units).connect(units, scene);
    app.connect(nodes::Input("cloud", vector_input()), scene);
    refused(
        std::move(app), kShape,
        "branch \"units\" of Output \"scene\" is not carried by the Dataflow backend: it is the "
        "camera's encoded stream");
  }
  {
    Graph app;
    app.connect(nodes::Input("objects", vector_input()), scene);
    app.connect(nodes::Input("cloud"), scene);
    refused(std::move(app), error_codes::kInputShape,
            "Input \"cloud\" is not carried by the Dataflow backend: it declares no shape, and an "
            "Input of a match is bound when the graph is built: declare it with "
            "nodes::Input(\"cloud\", options)");
  }
  {
    const auto outer = nodes::Output("outer", match);
    Graph chained;
    chained.connect(nodes::Input("a", vector_input()), scene);
    chained.connect(nodes::Input("b", vector_input()), scene);
    chained.connect(scene, outer).connect(nodes::Input("c", vector_input()), outer);
    refused(std::move(chained), kShape,
            "Output \"scene\" is not carried by the Dataflow backend: its matches go on into "
            "Output \"outer\" (another match)");
  }
}

std::filesystem::path file() {
  return std::filesystem::temp_directory_path() /
         ("unit_match_options_test_" + std::to_string(::getpid()) + ".json");
}

std::string saved(const Graph& graph) {
  const auto path = file();
  graph.save(path.string());
  std::ostringstream text;
  text << std::ifstream(path).rdbuf();
  return text.str();
}

void save_and_load() {
  const std::string plain = saved(scene_of({"objects"}, {}));
  require(plain.find("match_within") == std::string::npos &&
              plain.find("reuse_last") == std::string::npos,
          "a graph without a match saves neither field");
  OutputOptions scene;
  scene.match_within = 0ms;
  scene.reuse_last = {{"cloud \"2\"", std::chrono::milliseconds::max()},
                      {"position", std::chrono::milliseconds(5'000'000'000)}};
  const std::string text = saved(scene_of({"objects", "cloud"}, scene));
  require_contains(
      text, R"("match_within_ms":0,"reuse_last_ms":{"cloud \"2\"":null,"position":5000000000})",
      "the fields as saved");
  require(saved(Graph::load(file().string())) == text, "loaded and saved again: the same file");
  std::filesystem::remove(file());
}

// On GStreamer: the refusal, and nothing else changes.
void on_gstreamer() {
  refused(scene_of({"objects", "cloud"}, {.match_within = 20ms}), error_codes::kPipelineShape,
          "Output \"scene\" sets match_within, and matching by capture time runs on the Dataflow "
          "backend.",
          "remove set_backend(RunBackend::GStreamer) (Python: pyneat.set_backend)");
  refused(scene_of({"objects"}, {.reuse_last = {{"objects", 5ms}}}), error_codes::kOptionOutOfRange,
          "Output \"scene\" sets reuse_last without match_within.");
  Model::Options images;
  images.preprocess.kind = InputKind::Image;
  Graph app;
  app.add(Model(sima_test::tracker_package(), images).graph());
  app.save(file().string());
  Graph loaded = Graph::load(file().string());
  std::filesystem::remove(file());
  for (Graph* graph : {&app, &loaded}) {
    refused(std::move(*graph), error_codes::kPipelineShape,
            "model \"tracker\" prepares images for several inputs, which runs on the Dataflow "
            "backend.",
            "remove set_backend(RunBackend::GStreamer) (Python: pyneat.set_backend)");
  }
}

} // namespace

RUN_BACKEND_TEST("unit_match_options_test", ([] {
                   save_and_load();
                   sima_test::on_dataflow() ? mistakes() : on_gstreamer();
                 }));
