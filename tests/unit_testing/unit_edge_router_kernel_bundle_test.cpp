// A joined (graphs::Combine) Bundle reaches a kernel segment as one tensor set, in the order the
// Combine declared its inputs. Graph build resolves where each declared input sits in the Bundle;
// other segments keep the Bundle in JoinBundle's order.
#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "builder/NodeContractProvider.h"
#include "graphs/Fragments.h"
#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "pipeline/Graph.h"
#include "pipeline/runtime/EdgeRouter.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "pipeline/runtime/PipelineSegmentRuntime.h"
#include "test_utils.h"

#include <cstddef>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using namespace simaai::neat;

class PluginNode final : public Node, public NodeContractProvider {
public:
  explicit PluginNode(std::string plugin_kind) : plugin_kind_(std::move(plugin_kind)) {}
  std::string kind() const override {
    return "PluginTest";
  }
  NodeCapsBehavior caps_behavior() const override {
    return NodeCapsBehavior::Static;
  }
  std::string backend_fragment(int) const override {
    return "identity";
  }
  std::vector<std::string> element_names(int) const override {
    return {};
  }
  NodeContractDefinition contract_definition() const override {
    NodeContractDefinition definition;
    definition.plugin_kind = plugin_kind_;
    return definition;
  }

private:
  std::string plugin_kind_;
};

Tensor tensor_of(std::size_t bytes) {
  Tensor tensor;
  tensor.storage = make_cpu_owned_storage(bytes);
  tensor.dtype = TensorDType::UInt8;
  tensor.shape = {static_cast<std::int64_t>(bytes)};
  tensor.strides_bytes = {1};
  return tensor;
}

Sample tensor_field(const Tensor& tensor, const std::string& name) {
  Sample field;
  field.kind = SampleKind::Tensor;
  field.tensor = tensor;
  field.stream_label = name;
  return field;
}

Sample tensor_set_field(const TensorList& tensors, const std::string& name) {
  Sample field;
  field.kind = SampleKind::TensorSet;
  field.tensors = tensors;
  field.stream_label = name;
  return field;
}

Sample bundle_of(std::vector<Sample> fields) {
  Sample bundle;
  bundle.kind = SampleKind::Bundle;
  bundle.frame_id = 11;
  bundle.fields = std::move(fields);
  return bundle;
}

runtime::PipelineSegmentPlan segment_of(std::vector<std::shared_ptr<Node>> nodes) {
  runtime::PipelineSegmentPlan segment;
  segment.nodes = std::move(nodes);
  return segment;
}

void kernel_segments_are_recognised_after_their_input() {
  const auto input = std::make_shared<Input>(std::string("in"));
  const auto kernel = std::make_shared<PluginNode>("kernel");
  const auto other = std::make_shared<PluginNode>("processcvu");
  require(runtime::segment_reads_one_kernel_tensor_set(segment_of({input, kernel})),
          "a segment whose first non-Input node is a kernel plugin reads one tensor set");
  require(!runtime::segment_reads_one_kernel_tensor_set(segment_of({input, other})),
          "a non-kernel plugin segment keeps its Bundle input");
  require(!runtime::segment_reads_one_kernel_tensor_set(segment_of({input, other, kernel})),
          "only the segment's first non-Input node decides");
  require(!runtime::segment_reads_one_kernel_tensor_set(segment_of({input})),
          "an Input-only segment keeps its Bundle input");
}

struct Routed {
  Sample built_from; // what the segment build received
  bool built = false;
  std::string stop; // the router's stop reason when it refused the sample
};

// Pushes one sample into a segment of `nodes`, as fed by a Combine whose fields graph build
// resolved to `combine` when set. The flag is derived from the nodes as graph start derives it.
Routed route(std::vector<std::shared_ptr<Node>> nodes, Sample sample,
             std::optional<runtime::CombineKernelInputs> combine = std::nullopt) {
  runtime::ExecutionGraphRuntime graph;
  auto pipe = std::make_unique<runtime::PipelineSegmentRuntime>();
  pipe->seg = segment_of(std::move(nodes));
  pipe->seg.combine_kernel_inputs = std::move(combine);
  pipe->transport.flattens_bundle_input = runtime::segment_reads_one_kernel_tensor_set(pipe->seg);
  graph.pipelines.push_back(std::move(pipe));
  runtime::EdgeRouter router(graph);
  Routed routed;
  runtime::EdgeRouterCallbacks callbacks;
  callbacks.stop_requested = [] { return false; };
  callbacks.request_stop = [&](const std::string& why) {
    if (routed.stop.empty()) {
      routed.stop = why;
    }
  };
  callbacks.ensure_pipeline_built = [&](std::size_t, const Sample& built_from, std::string* err) {
    routed.built_from = built_from;
    routed.built = true;
    *err = "stop after the build input is observed";
    return false;
  };
  runtime::DownstreamTarget target{runtime::DownstreamTarget::Kind::PipelineInput, 0};
  router.dispatch_to_target(target, std::move(sample), runtime::EdgeRouterOptions{}, callbacks);
  return routed;
}

Sample routed_into_segment(std::vector<std::shared_ptr<Node>> nodes, Sample sample) {
  return route(std::move(nodes), std::move(sample)).built_from;
}

std::vector<std::shared_ptr<Node>> kernel_nodes() {
  return {std::make_shared<Input>(std::string("in")), std::make_shared<PluginNode>("kernel")};
}

std::vector<std::shared_ptr<Node>> non_kernel_nodes() {
  return {std::make_shared<Input>(std::string("in")), std::make_shared<PluginNode>("processcvu")};
}

void a_kernel_segment_takes_the_fields_tensors_in_field_order() {
  const Tensor depth = tensor_of(4), context = tensor_of(8), plan = tensor_of(16);
  const Tensor extra = tensor_of(2);
  Sample depth_field = tensor_field(depth, "depth");
  depth_field.logical_output_index = 3;
  const Sample routed = routed_into_segment(
      kernel_nodes(), bundle_of({depth_field, tensor_set_field({context, extra}, "context"),
                                 tensor_field(plan, "plan")}));
  require(routed.kind == SampleKind::TensorSet && routed.fields.empty() &&
              routed.payload_type == PayloadType::Tensor && routed.frame_id == 11,
          "a joined Bundle reaches a kernel segment as one tensor set");
  require(routed.tensors.size() == 4 && routed.tensors[0].storage == depth.storage &&
              routed.tensors[1].storage == context.storage &&
              routed.tensors[2].storage == extra.storage &&
              routed.tensors[3].storage == plan.storage,
          "the tensor set follows the field order, a TensorSet field in place");
  require(routed.tensors[0].route.logical_index == 3,
          "a Tensor field keeps its route metadata in the tensor set");

  // A Bundle holding a Bundle, with no Combine positions: the nested tensors stay in place.
  const Sample nested = routed_into_segment(
      kernel_nodes(),
      bundle_of({bundle_of({tensor_field(depth, "depth"), tensor_field(context, "context")}),
                 tensor_field(plan, "plan")}));
  require(nested.kind == SampleKind::TensorSet && nested.tensors.size() == 3 &&
              nested.tensors[0].storage == depth.storage &&
              nested.tensors[1].storage == context.storage &&
              nested.tensors[2].storage == plan.storage,
          "a nested Bundle is flattened in place");
}

runtime::CombineKernelInputs kernel_inputs(std::vector<std::size_t> field_for_input,
                                           std::vector<std::string> names) {
  return runtime::CombineKernelInputs{std::move(field_for_input), std::move(names)};
}

// The Bundle keeps JoinBundle's field order; the kernel reads the declared order through the
// positions resolved at graph build, without looking fields up by name.
void a_combine_feeds_a_kernel_in_its_declared_order() {
  const Tensor depth = tensor_of(4), context = tensor_of(8), plan = tensor_of(16);
  const Tensor extra = tensor_of(2);
  // Emitted as (context, plan, depth); declared as (depth, context, plan).
  const Routed declared =
      route(kernel_nodes(),
            bundle_of({tensor_set_field({context, extra}, "context"), tensor_field(plan, "plan"),
                       tensor_field(depth, "depth")}),
            kernel_inputs({2, 0, 1}, {"depth", "context", "plan"}));
  require(declared.built && declared.built_from.kind == SampleKind::TensorSet &&
              declared.built_from.fields.empty() && declared.built_from.tensors.size() == 4 &&
              declared.built_from.tensors[0].storage == depth.storage &&
              declared.built_from.tensors[1].storage == context.storage &&
              declared.built_from.tensors[2].storage == extra.storage &&
              declared.built_from.tensors[3].storage == plan.storage,
          "a kernel receives a Combine's tensors in its declared order, not the field order, "
          "with a TensorSet field in place");

  // The positions, not the labels, decide: a relabelled field is still read from its position.
  Sample relabelled = tensor_field(depth, "renamed");
  const Routed by_position =
      route(kernel_nodes(), bundle_of({tensor_field(context, "context"), relabelled}),
            kernel_inputs({1, 0}, {"depth", "context"}));
  require(by_position.built && by_position.built_from.tensors.size() == 2 &&
              by_position.built_from.tensors[0].storage == depth.storage &&
              by_position.built_from.tensors[1].storage == context.storage,
          "the kernel reads each declared input from its resolved field position");

  const Routed not_kernel =
      route(non_kernel_nodes(),
            bundle_of({tensor_field(context, "context"), tensor_field(depth, "depth")}),
            kernel_inputs({1, 0}, {"depth", "context"}));
  require(not_kernel.built && not_kernel.built_from.kind == SampleKind::Bundle &&
              not_kernel.built_from.fields.size() == 2 &&
              not_kernel.built_from.fields[0].stream_label == "context",
          "a non-kernel consumer of a Combine keeps the Bundle in its field order");

  const auto refused = [&](Sample bundle, runtime::CombineKernelInputs inputs, const char* reason,
                           const char* what) {
    const Routed r = route(kernel_nodes(), std::move(bundle), std::move(inputs));
    require(!r.built && r.stop.find(reason) != std::string::npos,
            std::string(what) + " must be refused before the build, got: " + r.stop);
  };
  refused(bundle_of({tensor_field(depth, "depth")}), kernel_inputs({0, 1}, {"depth", "context"}),
          "expected 2 fields, got 1", "a partial Bundle");
  refused(bundle_of({tensor_field(plan, "plan"), bundle_of({tensor_field(depth, "depth")})}),
          kernel_inputs({1, 0}, {"camera", "plan"}), "input 'camera' is a Bundle",
          "a Bundle-valued field");
}

std::vector<std::string> port_names(const std::vector<graph::PortDesc>& ports) {
  std::vector<std::string> names;
  for (const auto& port : ports) {
    names.push_back(port.name);
  }
  return names;
}

// Graph build resolves where each declared input sits in JoinBundle's output, even when the
// compiler visits a producer first because it already feeds another consumer (here a preview),
// which reorders the fan-in. Only the kernel consumer gets the positions.
void graph_build_resolves_the_kernel_input_positions() {
  int reordered = 0;
  for (const bool preview_first : {true, false}) {
    for (const bool kernel_consumer : {true, false}) {
      Graph left("left");
      left.add(nodes::Input("left"));
      Graph right("right");
      right.add(nodes::Input("right"));
      Graph join = graphs::Combine({"left", "right"}, "combined", CombinePolicy::ByFrame);
      Graph preview;
      preview.add(nodes::Input("left"));
      preview.custom("identity");
      preview.add(nodes::Output("preview"));
      Graph consumer;
      consumer.add(nodes::Input("combined"));
      if (kernel_consumer) {
        consumer.add(std::make_shared<PluginNode>("kernel"));
      } else {
        consumer.custom("identity");
      }
      consumer.add(nodes::Output("out"));
      Graph app;
      if (preview_first) {
        app.connect(left, preview);
      }
      app.connect(right, join);
      app.connect(left, join);
      if (!preview_first) {
        app.connect(left, preview);
      }
      app.connect(join, consumer);
      const auto plan = runtime::compile_public_graph(app, RunOptions{}, std::nullopt);
      const std::string label = std::string(kernel_consumer ? "kernel" : "non-kernel") +
                                " consumer, preview " + (preview_first ? "first" : "last");
      int resolved = 0;
      for (const auto& segment : plan.pipeline_segments) {
        if (!segment.combine_kernel_inputs) {
          continue;
        }
        ++resolved;
        const auto& inputs = *segment.combine_kernel_inputs;
        require(inputs.names == std::vector<std::string>{"left", "right"},
                label + ": the declared order is recorded");
        std::vector<std::string> emitted;
        for (const std::size_t edge_index : segment.input_edges) {
          for (const auto& stage : plan.stage_nodes) {
            if (stage.node && stage.node_id == plan.edges[edge_index].from) {
              emitted = port_names(stage.node->input_ports());
            }
          }
        }
        require(emitted.size() == 2 && inputs.field_for_input.size() == 2,
                label + ": the kernel's JoinBundle is found");
        for (std::size_t i = 0; i < inputs.names.size(); ++i) {
          require(emitted[inputs.field_for_input[i]] == inputs.names[i],
                  label + ": each declared input points at its JoinBundle field");
        }
        reordered += inputs.field_for_input != std::vector<std::size_t>{0, 1} ? 1 : 0;
      }
      require(resolved == (kernel_consumer ? 1 : 0),
              label + ": only a kernel consumer of the Combine gets field positions");
    }
  }
  require(reordered > 0, "at least one wiring emits the fields out of declared order");
}

std::string compile_error(const Graph& app) {
  try {
    (void)runtime::compile_public_graph(app, RunOptions{}, std::nullopt);
  } catch (const std::exception& e) {
    return e.what();
  }
  return "no error";
}

Graph kernel_consumer_of(const std::string& input) {
  Graph consumer;
  consumer.add(nodes::Input(input));
  consumer.add(std::make_shared<PluginNode>("kernel"));
  consumer.add(nodes::Output("out"));
  return consumer;
}

// A kernel the Combine positions can't describe is refused when the graph is built, naming the
// kernel and the case. Several producers reach one kernel Input only through a realtime link.
void graph_build_refuses_an_unknown_kernel_input_order() {
  const auto refused = [](Graph& app, const std::string& reason, const std::string& what) {
    const std::string error = compile_error(app);
    require(error.find("graphs::Combine output can't feed a kernel Node: kernel '") !=
                    std::string::npos &&
                error.find(reason) != std::string::npos &&
                error.find("join all of its inputs in one graphs::Combine") != std::string::npos,
            "graph build refuses " + what + ", got: " + error);
  };
  const auto source = [](const std::string& name) {
    Graph g(name);
    g.add(nodes::Input(name));
    return g;
  };
  GraphLinkOptions latest;
  latest.policy = GraphLinkPolicy::RealtimeLatestByStream;
  {
    Graph a = source("a"), b = source("b"), c = source("c"), d = source("d");
    Graph first = graphs::Combine({"a", "b"}, "first", CombinePolicy::ByFrame);
    Graph second = graphs::Combine({"c", "d"}, "second", CombinePolicy::ByFrame);
    Graph consumer = kernel_consumer_of("first");
    Graph app;
    app.connect(a, first);
    app.connect(b, first);
    app.connect(c, second);
    app.connect(d, second);
    app.connect(first, consumer, latest);
    app.connect(second, consumer, latest);
    refused(app, "it is fed by more than one graphs::Combine", "a kernel fed by two Combines");
  }
  for (const bool kernel_has_input : {true, false}) {
    Graph a = source("a"), b = source("b"), c = source("c");
    Graph first = graphs::Combine({"a", "b"}, "first", CombinePolicy::ByFrame);
    Graph consumer = kernel_consumer_of("first");
    if (!kernel_has_input) {
      // Without an Input the producer joins the Combine's JoinBundle instead of a second edge.
      consumer = Graph("kernel");
      consumer.add(std::make_shared<PluginNode>("kernel"));
      consumer.add(nodes::Output("out"));
    }
    Graph app;
    app.connect(a, first);
    app.connect(b, first);
    app.connect(first, consumer, latest);
    app.connect(c, consumer, latest);
    refused(app, "it joins a graphs::Combine with another producer",
            std::string("a kernel fed by a Combine and another producer, kernel Input ") +
                (kernel_has_input ? "declared" : "omitted"));
  }
  {
    Graph a = source("a"), b = source("b"), c = source("c");
    Graph inner = graphs::Combine({"a", "b"}, "inner", CombinePolicy::ByFrame);
    Graph outer = graphs::Combine({"inner", "c"}, "outer", CombinePolicy::ByFrame);
    Graph consumer = kernel_consumer_of("outer");
    Graph app;
    app.connect(a, inner);
    app.connect(b, inner);
    app.connect(inner, outer);
    app.connect(c, outer);
    app.connect(outer, consumer);
    refused(app, "a graphs::Combine of a graphs::Combine is not supported",
            "a kernel fed by a Combine of a Combine");
  }
  {
    // An Output with a combine policy but no graphs::Combine Inputs declares no input order.
    const auto produced = [](const std::string& name) {
      Graph g(name);
      g.add(nodes::Input(name));
      g.custom("identity");
      g.add(nodes::Output(name));
      return g;
    };
    Graph a = produced("a"), b = produced("b");
    OutputOptions by_frame;
    by_frame.combine_policy = CombinePolicy::ByFrame;
    Graph join("joined");
    join.add(nodes::Output("joined", by_frame));
    Graph consumer = kernel_consumer_of("joined");
    Graph app;
    app.connect(a, join);
    app.connect(b, join);
    app.connect(join, consumer);
    refused(app, "its inputs were not joined by graphs::Combine, so their order is unknown",
            "a kernel fed by an Output join with no Combine inputs");
  }
}

void other_inputs_are_unchanged() {
  const Tensor depth = tensor_of(4), plan = tensor_of(16);
  const Sample not_kernel = routed_into_segment(
      non_kernel_nodes(), bundle_of({tensor_field(depth, "depth"), tensor_field(plan, "plan")}));
  require(not_kernel.kind == SampleKind::Bundle && not_kernel.fields.size() == 2 &&
              not_kernel.fields[0].stream_label == "depth",
          "a non-kernel segment keeps its Bundle input");

  const Sample empty = routed_into_segment(kernel_nodes(), bundle_of({}));
  require(empty.kind == SampleKind::Bundle && empty.fields.empty(),
          "an empty Bundle is left unchanged");

  Sample tensors;
  tensors.kind = SampleKind::TensorSet;
  tensors.tensors = TensorList{depth};
  const Sample set = routed_into_segment(kernel_nodes(), tensors);
  require(set.kind == SampleKind::TensorSet && set.tensors.size() == 1 &&
              set.tensors[0].storage == depth.storage,
          "a tensor-set input to a kernel segment is unchanged");
}

} // namespace

int main() {
  try {
    kernel_segments_are_recognised_after_their_input();
    a_kernel_segment_takes_the_fields_tensors_in_field_order();
    a_combine_feeds_a_kernel_in_its_declared_order();
    gst_init_once();
    graph_build_resolves_the_kernel_input_positions();
    graph_build_refuses_an_unknown_kernel_input_order();
    other_inputs_are_unchanged();
  } catch (const std::exception& e) {
    return fail_test(e.what());
  }
  std::cout << "[OK] unit_edge_router_kernel_bundle_test\n";
  return 0;
}
