// A joined (graphs::Combine) Bundle reaches a kernel segment as one tensor set, in the order the
// Combine declared its inputs. Other segments keep the Bundle.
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

// Pushes one sample into a segment of `nodes`, as fed by a Combine with `combine_order` when set.
// The flag is derived from the nodes as graph start derives it.
Routed route(std::vector<std::shared_ptr<Node>> nodes, Sample sample,
             std::optional<std::vector<std::string>> combine_order = std::nullopt) {
  runtime::ExecutionGraphRuntime graph;
  auto pipe = std::make_unique<runtime::PipelineSegmentRuntime>();
  pipe->seg = segment_of(std::move(nodes));
  pipe->seg.combine_input_order = std::move(combine_order);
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

  // A Combine of a Combine: the nested Bundle's tensors stay in place.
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

// The Bundle's field order is the compiler's fan-in order; the kernel reads the declared order.
void a_combine_feeds_a_kernel_in_its_declared_order() {
  const Tensor depth = tensor_of(4), context = tensor_of(8), plan = tensor_of(16);
  const Routed declared =
      route(kernel_nodes(),
            bundle_of({tensor_field(context, "context"), tensor_field(plan, "plan"),
                       tensor_field(depth, "depth")}),
            std::vector<std::string>{"depth", "context", "plan"});
  require(declared.built && declared.built_from.kind == SampleKind::TensorSet &&
              declared.built_from.tensors.size() == 3 &&
              declared.built_from.tensors[0].storage == depth.storage &&
              declared.built_from.tensors[1].storage == context.storage &&
              declared.built_from.tensors[2].storage == plan.storage,
          "a kernel receives a Combine's tensors in its declared order, not the field order");

  const Routed not_kernel =
      route(non_kernel_nodes(),
            bundle_of({tensor_field(context, "context"), tensor_field(depth, "depth")}),
            std::vector<std::string>{"depth", "context"});
  require(not_kernel.built && not_kernel.built_from.kind == SampleKind::Bundle &&
              not_kernel.built_from.fields[0].stream_label == "context",
          "a non-kernel consumer of a Combine keeps the Bundle in its field order");

  const auto refused = [&](Sample bundle, std::vector<std::string> order, const char* reason,
                           const char* what) {
    const Routed r = route(kernel_nodes(), std::move(bundle), std::move(order));
    require(!r.built && r.stop.find(reason) != std::string::npos,
            std::string(what) + " must be refused before the build, got: " + r.stop);
  };
  refused(bundle_of({tensor_field(depth, "depth")}), {}, "declared input order is unknown",
          "a Combine feed of unknown order");
  refused(bundle_of({tensor_field(depth, "depth"), tensor_field(plan, "plan")}),
          {"depth", "context"}, "no field for input 'context'", "a missing declared input");
  refused(bundle_of({tensor_field(depth, "depth")}), {"depth", "context"}, "expected 2 fields",
          "a partial Bundle");
  refused(bundle_of({bundle_of({tensor_field(depth, "depth")}), tensor_field(plan, "plan")}),
          {"camera", "plan"}, "no field for input 'camera'", "an unlabelled nested Combine");
  Sample nested = bundle_of({tensor_field(depth, "depth")});
  nested.stream_label = "camera";
  refused(bundle_of({nested, tensor_field(plan, "plan")}), {"camera", "plan"},
          "input 'camera' is itself a Combine", "a Combine of a Combine");
}

// The compiler records the declared order even when it visits a producer first because that
// producer already feeds another consumer (here a preview), which reorders the fan-in.
void the_plan_keeps_the_declared_combine_order() {
  for (const bool preview_first : {true, false}) {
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
    consumer.custom("identity");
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
    int fed = 0;
    for (const auto& segment : plan.pipeline_segments) {
      if (!segment.combine_input_order) {
        continue;
      }
      ++fed;
      require(*segment.combine_input_order == std::vector<std::string>{"left", "right"},
              std::string("the segment fed by the Combine records its declared order (preview ") +
                  (preview_first ? "first)" : "last)"));
    }
    require(fed == 1, "exactly the Combine's consumer records a declared order");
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
    the_plan_keeps_the_declared_combine_order();
    other_inputs_are_unchanged();
  } catch (const std::exception& e) {
    return fail_test(e.what());
  }
  std::cout << "[OK] unit_edge_router_kernel_bundle_test\n";
  return 0;
}
