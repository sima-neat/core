// A joined (graphs::Combine) Bundle reaches a kernel segment as one tensor set of its fields'
// tensors in Combine order. Other segments, and Bundles with a non-tensor field, are unchanged.
#ifndef SIMA_NEAT_INTERNAL
#define SIMA_NEAT_INTERNAL 1
#endif

#include "builder/NodeContractProvider.h"
#include "nodes/io/Input.h"
#include "pipeline/runtime/EdgeRouter.h"
#include "pipeline/runtime/PipelineSegmentRuntime.h"
#include "test_utils.h"

#include <cstddef>
#include <iostream>
#include <memory>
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

// Pushes one sample into a pipeline segment and returns what the segment build received.
Sample routed_into_segment(bool flattens_bundle_input, Sample sample) {
  runtime::ExecutionGraphRuntime graph;
  auto pipe = std::make_unique<runtime::PipelineSegmentRuntime>();
  pipe->transport.flattens_bundle_input = flattens_bundle_input;
  graph.pipelines.push_back(std::move(pipe));
  runtime::EdgeRouter router(graph);
  Sample received;
  runtime::EdgeRouterCallbacks callbacks;
  callbacks.stop_requested = [] { return false; };
  callbacks.request_stop = [](const std::string&) {};
  callbacks.ensure_pipeline_built = [&](std::size_t, const Sample& built_from, std::string* err) {
    received = built_from;
    *err = "stop after the build input is observed";
    return false;
  };
  runtime::DownstreamTarget target{runtime::DownstreamTarget::Kind::PipelineInput, 0};
  router.dispatch_to_target(target, std::move(sample), runtime::EdgeRouterOptions{}, callbacks);
  return received;
}

void a_kernel_segment_takes_the_fields_tensors_in_combine_order() {
  const Tensor depth = tensor_of(4), context = tensor_of(8), plan = tensor_of(16);
  const Tensor extra = tensor_of(2);
  const Sample routed = routed_into_segment(
      true, bundle_of({tensor_field(depth, "depth"), tensor_set_field({context, extra}, "context"),
                       tensor_field(plan, "plan")}));
  require(routed.kind == SampleKind::TensorSet && routed.fields.empty() &&
              routed.payload_type == PayloadType::Tensor && routed.frame_id == 11,
          "a joined Bundle reaches a kernel segment as one tensor set");
  require(routed.tensors.size() == 4 && routed.tensors[0].storage == depth.storage &&
              routed.tensors[1].storage == context.storage &&
              routed.tensors[2].storage == extra.storage &&
              routed.tensors[3].storage == plan.storage,
          "the tensor set follows the Combine field order, a TensorSet field in place");
}

void other_inputs_are_unchanged() {
  const Tensor depth = tensor_of(4), plan = tensor_of(16);
  const Sample not_kernel = routed_into_segment(
      false, bundle_of({tensor_field(depth, "depth"), tensor_field(plan, "plan")}));
  require(not_kernel.kind == SampleKind::Bundle && not_kernel.fields.size() == 2 &&
              not_kernel.fields[0].stream_label == "depth",
          "a non-kernel segment keeps its Bundle input");

  Sample label;
  label.kind = SampleKind::Unknown;
  label.stream_label = "label";
  const Sample mixed = routed_into_segment(true, bundle_of({tensor_field(depth, "depth"), label}));
  require(mixed.kind == SampleKind::Bundle && mixed.fields.size() == 2 && mixed.tensors.empty(),
          "a Bundle with a non-tensor field is left to the segment unchanged");

  const Sample empty_set = routed_into_segment(
      true, bundle_of({tensor_field(depth, "depth"), tensor_set_field({}, "")}));
  require(empty_set.kind == SampleKind::Bundle && empty_set.fields.size() == 2,
          "a Bundle with an empty tensor-set field is left unchanged");

  const Sample empty = routed_into_segment(true, bundle_of({}));
  require(empty.kind == SampleKind::Bundle && empty.fields.empty(),
          "an empty Bundle is left unchanged");

  Sample tensors;
  tensors.kind = SampleKind::TensorSet;
  tensors.tensors = TensorList{depth};
  const Sample set = routed_into_segment(true, tensors);
  require(set.kind == SampleKind::TensorSet && set.tensors.size() == 1 &&
              set.tensors[0].storage == depth.storage,
          "a tensor-set input to a kernel segment is unchanged");
}

} // namespace

int main() {
  try {
    kernel_segments_are_recognised_after_their_input();
    a_kernel_segment_takes_the_fields_tensors_in_combine_order();
    other_inputs_are_unchanged();
  } catch (const std::exception& e) {
    return fail_test(e.what());
  }
  std::cout << "[OK] unit_edge_router_kernel_bundle_test\n";
  return 0;
}
