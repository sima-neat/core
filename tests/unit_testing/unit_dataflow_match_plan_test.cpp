// What the Dataflow backend's graph compiler makes of matches by capture time
// (DataflowRunConfig::matched): the branches and their order, which matches share a Session, the
// Outputs, and that a graph without a match has none. No Session is made.

#include "neat/runtime.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/runtime/DataflowGraphCompiler.h"
#include "test_main.h"
#include "test_utils.h"

#include <chrono>
#include <memory>
#include <optional>
#include <string>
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

// "scene(objects cloud*)->[scene]": a match, its branches (* reused) and its Outputs.
std::string text(const runtime::DataflowRunConfig& config,
                 const runtime::DataflowMatchConfig& match) {
  std::string out = match.name + "(";
  for (const auto& branch : match.branches) {
    out += (out.back() == '(' ? "" : " ") + branch.name + (branch.reuse ? "*" : "");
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

} // namespace

RUN_TEST("unit_dataflow_match_plan_test", ([] {
           set_backend(RunBackend::Dataflow);
           rows();
         }));
