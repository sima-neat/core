#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "builder/Node.h"
#include "builder/NodeContractProvider.h"
#include "builder/OutputSpec.h"
#include "graph/GraphTypes.h"
#include "internal/InputStream.h"
#include "nodes/common/Output.h"
#include "nodes/io/Input.h"
#include "nodes/io/UdpOutput.h"
#include "nodes/io/internal/JpegRtpUdpSink.h"
#include "nodes/sima/Preproc.h"
#include "nodes/sima/internal/ImageTransformPolicy.h"
#include "pipeline/Run.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/TensorSpec.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/internal/OrderedPublicInputContract.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace simaai::neat::graph {
class Graph;
struct CompiledGraph;
struct GraphRunOptions;
namespace nodes {
class StageNode;
}
InputOptions input_opts_from_spec(const OutputSpec& spec, bool complete);
} // namespace simaai::neat::graph

namespace simaai::neat {
class Graph;
namespace internal {
class InputSpecSpecializationContext;
}
} // namespace simaai::neat

namespace simaai::neat::runtime {

struct ModelRouteOptionsProvenance {
  bool present = false;
  std::string upstream_name;
  std::string name_suffix;
  std::string buffer_name;
  std::string processcvu_requested_run_target = "AUTO";
  ProcessCvuOptions processcvu;
  ProcessMlaOptions processmla;
  PreparedRunnerOptions prepared_runner;
  int async_queue_depth = 0;
  bool expose_all_outputs = false;
  OutputOptions output;
  std::optional<std::chrono::milliseconds> match_within;
  std::map<std::string, std::chrono::milliseconds> reuse_last;
};

struct Provenance {
  std::string user_label;
  std::string model_id;
  std::string model_source_path;
  std::string model_stage_role;
  std::string model_options_json;
  ModelRouteOptionsProvenance model_route;
  std::string mpk_plugin_id;
  std::size_t graph_start = 0;
  std::size_t graph_end = 0;
  graph::NodeId runtime_node = graph::kInvalidNode;
  std::size_t segment_id = static_cast<std::size_t>(-1);
};

struct FragmentBoundaryHints {
  std::vector<InputOptions> ingress_inputs;
  pipeline_internal::InputMemoryTarget ingress_allocation =
      pipeline_internal::InputMemoryTarget::Unspecified;
  std::vector<std::string> ingress_endpoint_names;
  std::vector<std::string> egress_endpoint_names;
  std::vector<TensorConstraint> ingress_specs; ///< Model::input_specs()
  std::string model_name; ///< the Model, as its package names it (for messages)
  pipeline_internal::InputRouteProcessorPtr input_route_processor;
  bool tensor_mode = false;
  bool bundled_fan_in = false;
  /// Of a Model of several inputs with image settings, per input: the Preproc of an image connected
  /// to it, null where it takes a ready tensor only. Empty: the Model prepares none.
  std::vector<std::shared_ptr<Node>> image_inputs;
  int image_width = 0; ///< preprocess.resize as set; 0: unset
  int image_height = 0;
};

struct FragmentPlan {
  std::size_t graph_start = 0;
  std::size_t graph_end = 0;
  std::optional<FragmentBoundaryHints> boundary_hints;
  Provenance provenance;
};

struct Endpoint {
  enum class Kind {
    PipelineInput,
    PipelineOutput,
    StageInput,
    StageOutput,
    GraphSink,
  };

  Kind kind = Kind::PipelineInput;
  graph::NodeId node = graph::kInvalidNode;
  graph::PortId port = graph::kInvalidPort;
  std::size_t segment = static_cast<std::size_t>(-1);
};

struct BoundaryPolicy {
  bool needs_input = false;
  bool needs_output = false;
  bool source_like = false;
  bool terminal_output = false;
  bool graph_internal_output = false;
  bool direct_graph_source = false;
  bool direct_graph_sink = false;
};

struct FusedRealtimeIngressBranch {
  std::size_t edge_index = static_cast<std::size_t>(-1);
  graph::NodeId source_node = graph::kInvalidNode;
  std::string stream_id;
  /// Optional named pad on a shared physical source, for example `src_3` on
  /// one multi-pad PCIe source.
  std::string shared_source_pad;
  /// Exact public options from the source-to-consumer realtime link.  Fused
  /// lowering must retain these because there is no graph-runtime scheduler
  /// left outside the monolithic GStreamer pipeline to enforce them.
  GraphLinkOptions link_options;
  std::vector<std::shared_ptr<Node>> nodes;
  /**
   * Optional graph-owned encoded output tapped before this branch's decoder.
   * The fused pipeline keeps the H.264 GstBuffer reference-counted and routes
   * it to the named graph sink without a process-global callback.
   */
  struct EncodedOutput {
    graph::NodeId sink_node = graph::kInvalidNode;
    OutputOptions options;
    std::string stream_id;
  };
  std::optional<EncodedOutput> encoded_output;
  /**
   * Optional H.264 or H.265 encoded-video sink branch tapped before the hardware decoder.
   * These nodes are rendered behind a tee branch in the fused source pipeline
   * (for example H264Packetize or H265Packetize -> UdpOutput). The normalized
   * RTSP source parser is shared by the encoded video and decoder paths. The
   * original public link options select lossless backpressure for Default or
   * latest replacement for RealtimeLatestByStream.
   */
  std::vector<std::shared_ptr<Node>> encoded_sink_nodes;
  GraphLinkOptions encoded_sink_link_options;
  /**
   * Node offset immediately after the original encoded source segment. The
   * tee must stay at this public fan-out boundary; decoder-fragment nodes that
   * happen to precede SimaDecode are private to the decoder branch.
   */
  std::optional<std::size_t> encoded_split_node_index;
  OutputSpec output_spec;
  bool output_complete = false;
};

struct FusedRealtimeIngress {
  /// A source rendered once and referenced by `shared_source_pad` from each
  /// branch. Empty for ordinary one-source-per-branch realtime ingress.
  std::vector<std::shared_ptr<Node>> shared_source_nodes;
  graph::NodeId shared_source_node = graph::kInvalidNode;
  std::vector<FusedRealtimeIngressBranch> branches;
};

enum class FusedEncodedOutputDispatchResult {
  Delivered,
  Stopping,
  Failed,
};

/**
 * Graph-scoped dispatcher for optional encoded outputs materialized inside a
 * fused realtime ingress pipeline. OutputOptions retain their public queue
 * contract: EveryFrame may backpressure the producing RTSP thread, while a
 * dropping Output remains non-blocking.
 */
using FusedEncodedOutputDispatch = std::function<FusedEncodedOutputDispatchResult(
    const FusedRealtimeIngressBranch::EncodedOutput&, Sample&&, const std::atomic_bool*,
    std::string*)>;
using FusedEncodedOutputCloseDispatch = std::function<void(std::size_t branch, const PullError&)>;

struct MaterializedNodeAttribution {
  enum class Role {
    SegmentNode,
    InjectedInput,
    InjectedOutput,
  };

  std::size_t materialized_index = 0;
  std::size_t segment_node_index = static_cast<std::size_t>(-1);
  graph::NodeId runtime_node = graph::kInvalidNode;
  Role role = Role::SegmentNode;
};

// Kernel input i, in graphs::Combine's declared order, is Bundle field field_for_input[i]. The
// Bundle itself keeps JoinBundle's order for other consumers.
struct CombineKernelInputs {
  std::vector<std::size_t> field_for_input;
  std::vector<std::string> names; // declared input names, for diagnostics
};

struct PipelineSegmentPlan {
  std::size_t id = 0;
  std::vector<graph::NodeId> node_ids;
  std::vector<std::shared_ptr<Node>> nodes;

  std::vector<std::size_t> input_edges;
  std::vector<std::size_t> output_edges;
  // Set when a ByFrame/ByPts graphs::Combine feeds a kernel segment, resolved at graph build.
  std::optional<CombineKernelInputs> combine_kernel_inputs;

  BoundaryPolicy boundary;
  pipeline_internal::InputMemoryTarget input_allocation =
      pipeline_internal::InputMemoryTarget::Unspecified;
  std::optional<pipeline_internal::OrderedPublicInputContract> public_input_contract;
  OutputSpec input_spec;
  bool input_complete = false;
  OutputSpec output_spec;
  bool output_complete = false;
  std::optional<FragmentBoundaryHints> boundary_hints;
  std::optional<FusedRealtimeIngress> fused_realtime_ingress;
  bool consumed_by_fused_realtime_ingress = false;

  GraphOptions route_options;
  RunOptions run_options;
  InputStreamOptions stream_options;
  std::vector<Provenance> provenance;
  std::vector<MaterializedNodeAttribution> materialized_node_attribution;
};

// Borrow the declared source contract for metadata-only public preflight. Unlike
// media completion, this never infers a source size from a downstream model.
inline const InputOptions& pipeline_segment_declared_ingress(const PipelineSegmentPlan& segment,
                                                             std::size_t index = 0) {
  const auto* input =
      segment.nodes.empty() ? nullptr : dynamic_cast<const Input*>(segment.nodes.front().get());
  if (input && (input->options().payload_type != PayloadType::Auto ||
                !input->options().caps_override.empty()))
    return input->options();
  if (segment.boundary_hints && index < segment.boundary_hints->ingress_inputs.size())
    return segment.boundary_hints->ingress_inputs[index];
  if (input && segment.input_edges.empty())
    return input->options();
  static const InputOptions unspecified;
  return unspecified;
}

struct PipelineIngress {
  PipelineIngress() = default;
  PipelineIngress(InputOptions opt, pipeline_internal::InputMemoryTarget target =
                                        pipeline_internal::InputMemoryTarget::Unspecified)
      : options(std::move(opt)),
        allocation(target == pipeline_internal::InputMemoryTarget::Unspecified
                       ? pipeline_internal::legacy_input_memory_target(options)
                       : target) {}

  InputOptions options;
  pipeline_internal::InputMemoryTarget allocation =
      pipeline_internal::InputMemoryTarget::Unspecified;
};

inline std::optional<PipelineIngress>
pipeline_segment_ingress_input(const PipelineSegmentPlan& segment, std::size_t index = 0) {
  using pipeline_internal::InputMemoryTarget;
  using pipeline_internal::legacy_input_memory_target;
  const auto* input =
      segment.nodes.empty() ? nullptr : dynamic_cast<const Input*>(segment.nodes.front().get());
  const InputOptions* source = input && segment.input_edges.empty() ? &input->options() : nullptr;
  const auto source_allocation =
      source ? legacy_input_memory_target(*source) : InputMemoryTarget::Unspecified;
  const auto complete_ingress = [&](InputOptions options, InputMemoryTarget fallback) {
    auto allocation = source_allocation;
    if (allocation == InputMemoryTarget::Unspecified)
      allocation = legacy_input_memory_target(options);
    if (allocation == InputMemoryTarget::Unspecified)
      allocation = fallback;
    return PipelineIngress{std::move(options), allocation};
  };
  if (input && (!resolve_input_media_type(input->options()).empty() ||
                !input->options().caps_override.empty())) {
    return complete_ingress(input->options(), segment.input_allocation);
  }
  const bool has_ingress_hints =
      segment.boundary_hints.has_value() && !segment.boundary_hints->ingress_inputs.empty();
  if (has_ingress_hints && index < segment.boundary_hints->ingress_inputs.size()) {
    return complete_ingress(segment.boundary_hints->ingress_inputs[index],
                            segment.boundary_hints->ingress_allocation);
  }
  if (segment.input_complete) {
    InputOptions options = graph::input_opts_from_spec(segment.input_spec, segment.input_complete);
    // The seed fixes the media but not the capacity: later pushes are bounded by the source
    // Input's max_*, or else by the max_input_* of a Resize that directly follows it.
    if (source) {
      const auto* resize = segment.nodes.size() > 1U
                               ? dynamic_cast<const Preproc*>(segment.nodes[1].get())
                               : nullptr;
      const auto* policy = resize ? internal::ImageTransformAccess::policy(*resize) : nullptr;
      const bool resize_bounds = policy && policy->dynamic_input();
      const auto bound = [](int declared, int resize_max) {
        return declared > 0 ? declared : resize_max;
      };
      const int max_width = bound(source->max_width, resize_bounds ? policy->max_input_width : 0);
      const int max_height =
          bound(source->max_height, resize_bounds ? policy->max_input_height : 0);
      if (max_width > 0)
        options.max_width = max_width;
      if (max_height > 0)
        options.max_height = max_height;
      if (source->max_depth > 0)
        options.max_depth = source->max_depth;
    }
    // Preserve the existing out-of-range metadata fallback without inventing a
    // policy for an input absent from the indexed contract.
    if (has_ingress_hints) {
      return PipelineIngress{std::move(options)};
    }
    return complete_ingress(std::move(options), segment.input_allocation);
  }
  if (source && !has_ingress_hints) {
    return complete_ingress(*source, segment.input_allocation);
  }
  return std::nullopt;
}

// An internal boundary transports whatever timeline it was handed, including no timestamp
// at all; only a public application-owned Input authors one. Stamping here would give each
// leg of a fan-out its own running time, which is what splits video from metadata.
inline PipelineIngress injected_boundary_ingress(const PipelineSegmentPlan& segment) {
  PipelineIngress ingress;
  if (segment.boundary_hints && !segment.boundary_hints->ingress_inputs.empty()) {
    ingress.options = segment.boundary_hints->ingress_inputs.front();
    ingress.allocation = segment.boundary_hints->ingress_allocation;
  } else {
    ingress.options = graph::input_opts_from_spec(segment.input_spec, segment.input_complete);
  }
  ingress.options.do_timestamp = false;
  return ingress;
}

// A segment that ends in a network sink (VideoSender: RTP payload -> UdpOutput, or MJPEG ->
// JpegRtpUdpSink) can keep what it is handed, so it copies compressed input instead of holding
// the producer's capture buffer and loan. Decoder and model segments keep zero-copy holder
// transport.
inline bool segment_copies_encoded_input(const PipelineSegmentPlan& segment) {
  return std::any_of(segment.nodes.begin(), segment.nodes.end(), [](const auto& node) {
    return dynamic_cast<const UdpOutput*>(node.get()) != nullptr ||
           dynamic_cast<const simaai::neat::internal::JpegRtpUdpSink*>(node.get()) != nullptr;
  });
}

// A kernel segment reads one dense tensor set, so a joined (graphs::Combine) Bundle reaches it as
// the fields' tensors in the Combine's declared order (combine_kernel_inputs).
inline bool segment_reads_one_kernel_tensor_set(const PipelineSegmentPlan& segment) {
  for (const auto& node : segment.nodes) {
    if (!node || node->kind() == "Input") {
      continue;
    }
    const auto* provider = dynamic_cast<const NodeContractProvider*>(node.get());
    return provider && provider->contract_definition().plugin_kind == "kernel";
  }
  return false;
}

inline graph::NodeId attributed_runtime_node_for_segment_node(const PipelineSegmentPlan& segment,
                                                              std::size_t segment_node_index) {
  if (segment_node_index < segment.provenance.size() &&
      segment.provenance[segment_node_index].runtime_node != graph::kInvalidNode) {
    return segment.provenance[segment_node_index].runtime_node;
  }
  if (segment_node_index < segment.node_ids.size()) {
    return segment.node_ids[segment_node_index];
  }
  if (segment.node_ids.size() == 1U) {
    return segment.node_ids.front();
  }
  return graph::kInvalidNode;
}

// Index in `segment.nodes` of the node rendered for `segment.node_ids[local]`. Fusion can prepend
// nodes owned by other segments, so provenance decides when positional pairing disagrees.
inline std::size_t rendered_node_index_for_segment_id(const PipelineSegmentPlan& segment,
                                                      std::size_t local) {
  if (local >= segment.node_ids.size() || segment.provenance.size() != segment.nodes.size() ||
      (local < segment.provenance.size() &&
       segment.provenance[local].runtime_node == segment.node_ids[local])) {
    return local;
  }
  for (std::size_t i = 0; i < segment.provenance.size(); ++i) {
    if (segment.provenance[i].runtime_node == segment.node_ids[local]) {
      return i;
    }
  }
  return local;
}

inline std::vector<MaterializedNodeAttribution>
make_materialized_node_attribution(const PipelineSegmentPlan& segment, bool injected_input,
                                   bool injected_output) {
  std::vector<MaterializedNodeAttribution> out;
  out.reserve(segment.nodes.size() + (injected_input ? 1U : 0U) + (injected_output ? 1U : 0U));

  if (injected_input) {
    MaterializedNodeAttribution attr;
    attr.materialized_index = out.size();
    attr.role = MaterializedNodeAttribution::Role::InjectedInput;
    out.push_back(attr);
  }

  for (std::size_t i = 0; i < segment.nodes.size(); ++i) {
    MaterializedNodeAttribution attr;
    attr.materialized_index = out.size();
    attr.segment_node_index = i;
    attr.runtime_node = attributed_runtime_node_for_segment_node(segment, i);
    attr.role = MaterializedNodeAttribution::Role::SegmentNode;
    out.push_back(attr);
  }

  if (injected_output) {
    MaterializedNodeAttribution attr;
    attr.materialized_index = out.size();
    attr.role = MaterializedNodeAttribution::Role::InjectedOutput;
    out.push_back(attr);
  }

  return out;
}

struct StageNodePlan {
  graph::NodeId node_id = graph::kInvalidNode;
  std::shared_ptr<graph::nodes::StageNode> node;
  Provenance provenance;
  bool consumed_by_fused_realtime_ingress = false;
};

struct EdgePlan {
  graph::NodeId from = graph::kInvalidNode;
  graph::PortId from_port = graph::kInvalidPort;
  graph::NodeId to = graph::kInvalidNode;
  graph::PortId to_port = graph::kInvalidPort;
  OutputSpec spec;
  bool spec_complete = false;
  GraphLinkOptions link_options;
  std::string stream_id;
  bool consumed_by_fused_realtime_ingress = false;
};

struct PublicGraphNodePlan {
  std::size_t id = 0;
  std::string kind;
  std::string label;
  std::string endpoint_name;
  bool input_endpoint = false;
  bool output_endpoint = false;
  graph::NodeId runtime_node = graph::kInvalidNode;
  std::shared_ptr<simaai::neat::Node> public_node;
};

struct PublicGraphEdgePlan {
  std::size_t id = 0;
  std::size_t from = 0;
  std::size_t to = 0;
  std::string kind;
  std::string from_endpoint;
  std::string to_endpoint;
  graph::NodeId runtime_from = graph::kInvalidNode;
  graph::NodeId runtime_to = graph::kInvalidNode;
  std::vector<std::size_t> runtime_edge_indices;
  GraphLinkOptions link_options;
  std::string stream_id;
};

struct ExecutionGraphPlan {
  std::vector<PipelineSegmentPlan> pipeline_segments;
  std::vector<StageNodePlan> stage_nodes;
  std::vector<EdgePlan> edges;
  std::vector<PublicGraphNodePlan> public_nodes;
  std::vector<PublicGraphEdgePlan> public_edges;
  std::vector<FragmentPlan> fragments;
  std::vector<std::string> port_names;
  std::vector<std::string> node_labels;

  std::optional<Endpoint> default_input;
  std::optional<Endpoint> default_output;
  std::vector<Endpoint> input_endpoints;
  std::vector<Endpoint> output_endpoints;
  std::unordered_map<std::string, Endpoint> named_inputs;
  std::unordered_map<std::string, Endpoint> named_outputs;
  std::uint64_t public_graph_id = 0;
  std::uint64_t public_graph_version = 0;
  bool linear_compat = false;
};

struct RuntimeCompileOptions {
  RunOptions run_options{};
  std::optional<Sample> seed;
  std::optional<OutputSpec> root_input_spec;
  bool linear_compat = false;
};

ExecutionGraphPlan compile_public_graph(const simaai::neat::Graph& graph, const RunOptions& opt,
                                        std::optional<Sample> seed);

// The error of two public Outputs, at vertices `first` and `second`, that share `name`.
[[noreturn]] void
throw_shared_output_name(const std::string& name,
                         std::span<const std::shared_ptr<simaai::neat::Node>> vertices,
                         std::size_t first, std::size_t second);

// Whether the plan is one GenAI step with only public Inputs in front of it and public Outputs
// behind it. Such a Run has no pipeline: it is the step's thread and the queues around it.
bool is_lone_genai_step(const ExecutionGraphPlan& plan);

// Built-in routing stages preserve tensor storage and shape.
bool stage_forwards_payload(const ExecutionGraphPlan& plan, graph::NodeId node);

// Reject statically known connected-source shapes that exceed a downstream ingress capacity.
void validate_static_connected_input_capacities(const ExecutionGraphPlan& plan);

ExecutionGraphPlan build_execution_plan_from_compiled(const graph::Graph& graph,
                                                      const graph::CompiledGraph& compiled,
                                                      const RuntimeCompileOptions& opt);

ExecutionGraphPlan compile_runtime_graph(const graph::Graph& graph,
                                         const RuntimeCompileOptions& opt);

// Whether a Run of `plan` is one pipeline segment and no graph Run: a linear Graph without named
// endpoints, or a synchronous (`sync`) one, which Run::run drives.
inline bool runs_as_one_segment(const ExecutionGraphPlan& plan, bool sync) {
  return plan.linear_compat && plan.pipeline_segments.size() == 1U && plan.stage_nodes.empty() &&
         plan.edges.empty() && (sync || (plan.named_inputs.empty() && plan.named_outputs.empty()));
}

ExecutionGraphPlan compile_graph_run_plan(const graph::Graph& graph,
                                          const graph::GraphRunOptions& opt);

namespace session_test {

void specialize_input_specs_for_test(ExecutionGraphPlan* plan,
                                     const internal::InputSpecSpecializationContext& context);

bool fused_realtime_source_segment_eligible_for_test(bool already_fused);

bool fused_realtime_destinations_share_port_for_test(
    const std::vector<std::pair<graph::NodeId, graph::PortId>>& destinations);

std::optional<std::vector<std::string>>
resolve_unique_fused_stream_ids_for_test(const std::vector<std::string>& configured_stream_ids);

} // namespace session_test

} // namespace simaai::neat::runtime
