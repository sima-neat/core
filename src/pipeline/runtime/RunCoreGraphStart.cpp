#include "RunCore.h"
#include "GraphTransportLifecycle.h"

#include "ExecutionGraphPlan.h"
#include "builder/OutputSpec.h"
#include "gst/GstInit.h"
#include "nodes/common/Output.h"
#include "nodes/common/Queue.h"
#include "nodes/io/Input.h"
#include "pipeline/ErrorCodes.h"
#include "pipeline/GraphReport.h"
#include "pipeline/NeatError.h"
#include "pipeline/PowerTelemetry.h"
#include "pipeline/internal/BuildTiming.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/GstDiagnosticsUtil.h"
#include "pipeline/internal/PipelineBuild.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/sima/SchedulerStageIntegration.h"
#include "pipeline/graph/internal/GraphBuildInternal.h"

#include <algorithm>
#include <set>
#include <tuple>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <unistd.h>

namespace simaai::neat::graph {

bool graph_debug_enabled();
bool graph_push_fail_debug_enabled();
bool graph_sched_debug_enabled();
void graph_debug_sample(const char* tag, const Sample& sample);
void log_first_decoded_once(const Sample& sample, std::size_t segment_id);

bool has_input_appsrc(std::span<const std::shared_ptr<simaai::neat::Node>> nodes);
bool has_output_appsink(std::span<const std::shared_ptr<simaai::neat::Node>> nodes);
bool has_internal_source(std::span<const std::shared_ptr<simaai::neat::Node>> nodes);
void maybe_force_copy_for_backpressure(Sample& sample, std::size_t qsize, const char* where,
                                       std::size_t seg_id, bool preserve_framework = false);
bool is_encoded_sample(const Sample& sample);
std::optional<Sample> sample_from_input_spec(const OutputSpec& spec, std::string* err);

} // namespace simaai::neat::graph

namespace simaai::neat::runtime {
namespace {

using simaai::neat::graph::kInvalidPort;
using simaai::neat::graph::NodeId;
using simaai::neat::graph::PortId;
using simaai::neat::graph::StageMsg;
using simaai::neat::graph::StageOutMsg;
using simaai::neat::pipeline_internal::env_bool;
using simaai::neat::pipeline_internal::env_int;

bool realtime_by_stream_policy(GraphLinkPolicy policy) {
  return policy == GraphLinkPolicy::RealtimeLatestByStream;
}

std::uint64_t elapsed_ns_since(std::chrono::steady_clock::time_point start) {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
          .count());
}

void atomic_add_max(std::atomic<std::uint64_t>& total, std::atomic<std::uint64_t>& max_value,
                    std::uint64_t ns) {
  total.fetch_add(ns, std::memory_order_relaxed);
  std::uint64_t cur = max_value.load(std::memory_order_relaxed);
  while (cur < ns && !max_value.compare_exchange_weak(cur, ns, std::memory_order_relaxed,
                                                      std::memory_order_relaxed)) {
  }
}

bool same_realtime_frame_credit(const pipeline_internal::RealtimeFrameCredit& lhs,
                                const pipeline_internal::RealtimeFrameCredit& rhs) {
  if (lhs.namespace_id != 0 || rhs.namespace_id != 0) {
    return lhs.namespace_id == rhs.namespace_id && lhs.stream_id == rhs.stream_id &&
           lhs.frame_id == rhs.frame_id;
  }
  if (lhs.frame_id >= 0 || rhs.frame_id >= 0) {
    return lhs.stream_id == rhs.stream_id && lhs.frame_id == rhs.frame_id;
  }
  if (lhs.input_seq >= 0 || rhs.input_seq >= 0) {
    return lhs.stream_id == rhs.stream_id && lhs.input_seq == rhs.input_seq;
  }
  if (lhs.orig_input_seq >= 0 || rhs.orig_input_seq >= 0) {
    return lhs.stream_id == rhs.stream_id && lhs.orig_input_seq == rhs.orig_input_seq;
  }
  return false;
}

bool contains_realtime_frame_credit(
    const std::vector<pipeline_internal::RealtimeFrameCredit>& credits,
    const pipeline_internal::RealtimeFrameCredit& needle) {
  return std::any_of(credits.begin(), credits.end(), [&](const auto& candidate) {
    return same_realtime_frame_credit(candidate, needle);
  });
}

void append_realtime_frame_credits(std::vector<pipeline_internal::RealtimeFrameCredit>* out,
                                   const std::vector<pipeline_internal::RealtimeFrameCredit>& in) {
  if (!out || in.empty()) {
    return;
  }
  for (const auto& credit : in) {
    if (!contains_realtime_frame_credit(*out, credit)) {
      out->push_back(credit);
    }
  }
}

void release_unforwarded_stage_input_credits(
    const std::vector<pipeline_internal::RealtimeFrameCredit>& input_credits,
    const std::vector<pipeline_internal::RealtimeFrameCredit>& forwarded_credits,
    const char* mode) {
  if (input_credits.empty()) {
    return;
  }
  std::vector<pipeline_internal::RealtimeFrameCredit> unforwarded;
  for (const auto& credit : input_credits) {
    if (!contains_realtime_frame_credit(forwarded_credits, credit) &&
        !contains_realtime_frame_credit(unforwarded, credit)) {
      unforwarded.push_back(credit);
    }
  }
  if (!unforwarded.empty()) {
    pipeline_internal::release_realtime_frame_credits_without_output(unforwarded, mode);
  }
}

std::uint64_t edge_port_key(NodeId id, PortId port) {
  return (static_cast<std::uint64_t>(id) << 32) | static_cast<std::uint64_t>(port);
}

bool is_simple_linear_plan(const ExecutionGraphPlan& plan) {
  return plan.linear_compat && plan.pipeline_segments.size() == 1U && plan.stage_nodes.empty() &&
         plan.edges.empty();
}

std::size_t runtime_node_count(const ExecutionGraphPlan& plan) {
  std::size_t count = plan.node_labels.size();
  const auto bump = [&count](NodeId id) {
    if (id != simaai::neat::graph::kInvalidNode) {
      count = std::max(count, static_cast<std::size_t>(id) + 1U);
    }
  };
  for (const auto& seg : plan.pipeline_segments) {
    for (NodeId id : seg.node_ids) {
      bump(id);
    }
  }
  for (const auto& stage : plan.stage_nodes) {
    bump(stage.node_id);
  }
  for (const auto& edge : plan.edges) {
    bump(edge.from);
    bump(edge.to);
  }
  return count;
}

GraphReport make_graph_start_report(const ExecutionGraphPlan& plan, const std::string& detail) {
  GraphReport rep;
  rep.error_code = error_codes::kPipelineShape;
  rep.nodes.reserve(plan.node_labels.size());
  for (std::size_t i = 0; i < plan.node_labels.size(); ++i) {
    if (plan.node_labels[i].empty()) {
      continue;
    }
    NodeReport node;
    node.index = static_cast<int>(i);
    node.user_label = plan.node_labels[i];
    rep.nodes.push_back(std::move(node));
  }

  const bool already_scoped = detail.rfind("RunCore::start(graph):", 0) == 0;
  std::ostringstream note;
  note << (already_scoped ? detail : "RunCore::start(graph): " + detail);
  note << "\nHint: this is a graph build/configuration error. ";
  if (detail.find("unambiguous default input") != std::string::npos) {
    note << "The graph has no single default input for seeded build(input). Add exactly one "
            "public Input endpoint, or use a named push path for multi-input graphs.";
  } else if (detail.find("default input") != std::string::npos) {
    note << "Check the graph's public Input endpoints and connected-fragment boundaries.";
  } else {
    note << "Check Graph::describe()/describe_backend(), public Input/Output endpoints, and "
            "fragment wiring.";
  }
  rep.repro_note = note.str();
  return rep;
}

[[noreturn]] void throw_graph_start_error(const ExecutionGraphPlan& plan,
                                          const std::string& detail) {
  GraphReport rep = make_graph_start_report(plan, detail.empty() ? "unknown failure" : detail);
  const std::string message = "[" + rep.error_code + "] " + rep.repro_note;
  throw NeatError(message, std::move(rep));
}

PortId intern_runtime_port(ExecutionGraphRuntime& execution, const std::string& name) {
  if (name.empty()) {
    throw std::invalid_argument("RunCore::start(graph): empty stage port name");
  }
  for (std::size_t i = 0; i < execution.plan.port_names.size(); ++i) {
    if (execution.plan.port_names[i] == name) {
      return static_cast<PortId>(i);
    }
  }
  const PortId id = static_cast<PortId>(execution.plan.port_names.size());
  execution.plan.port_names.push_back(name);
  return id;
}

void populate_node_labels(ExecutionGraphRuntime& execution) {
  const std::size_t count = runtime_node_count(execution.plan);
  execution.node_labels = execution.plan.node_labels;
  execution.node_labels.resize(count);
  for (NodeId id = 0; id < count; ++id) {
    std::string& label = execution.node_labels[id];
    if (label.empty()) {
      label = "node" + std::to_string(id);
    }
  }
}

EdgeRouterCallbacks make_edge_router_callbacks(const std::shared_ptr<RunCore>& core) {
  EdgeRouterCallbacks callbacks;
  callbacks.dispatch_to_stage_group = [core](std::size_t group_index, PortId port, Sample&& sample,
                                             std::size_t edge_index) {
    return core->graph_dispatch_to_stage_group(group_index, port, std::move(sample), edge_index,
                                               core->graph_options.router_options());
  };
  callbacks.ensure_pipeline_built = [core](std::size_t index, const Sample& sample,
                                           std::string* err) {
    return core->ensure_graph_pipeline_built(index, sample, err);
  };
  callbacks.sanitize_pipeline_input = [core](std::size_t index, Sample& sample) {
    core->graph_sanitize_pipeline_input(index, sample);
  };
  callbacks.prepare_sink_sample = [](GraphSinkQueue::Delivery delivery, Sample& sample,
                                     std::size_t qsize, std::size_t diag_id) {
    if (delivery != GraphSinkQueue::Delivery::Retain) {
      simaai::neat::graph::maybe_force_copy_for_backpressure(
          sample, qsize, "sink_queue", diag_id,
          delivery == GraphSinkQueue::Delivery::PreserveDmaBuf);
    }
  };
  callbacks.request_stop = [core](const std::string& err) { core->graph_request_stop(err); };
  callbacks.stop_requested = [core] { return core->graph_stop_requested(); };
  return callbacks;
}

bool route_stage_output(const std::shared_ptr<RunCore>& core, StageRuntime& st,
                        StageOutMsg&& out_msg) {
  if (!core || core->graph_stop_requested()) {
    return false;
  }

  PortId out_port = out_msg.out_port;
  if (out_port == kInvalidPort && st.output_ports.size() == 1) {
    out_port = st.output_ports[0];
  }

  auto& execution = core->graph_execution();
  EdgeRouter router(execution);
  const auto router_options = core->graph_options.router_options();
  const auto router_callbacks = make_edge_router_callbacks(core);
  EdgeRouterDispatchOptions dispatch_options;
  dispatch_options.sanitize_pipeline_input_before_enqueue = true;

  const auto* targets = router.targets(st.node_id, out_port);
  if (!targets) {
    return router.push_to_sink(st.node_id, std::move(out_msg.sample), invalid_edge_index(),
                               router_options, router_callbacks, st.node_id);
  }

  return router.dispatch_to_targets(*targets, std::move(out_msg.sample), router_options,
                                    router_callbacks, dispatch_options);
}

bool forwards_storage(const PipelineSegmentPlan& segment) {
  return !segment.input_edges.empty() && !segment.nodes.empty() &&
         std::all_of(segment.nodes.begin(), segment.nodes.end(), [](const auto& node) {
           return dynamic_cast<const Queue*>(node.get()) || dynamic_cast<const Output*>(node.get());
         });
}

// Queues and Output endpoints have no allocator. Follow their input edges to
// the producer so shared backing satisfies every attached output endpoint.
std::unordered_map<std::size_t, std::vector<std::string>>
compatible_output_producers(const ExecutionGraphPlan& plan) {
  std::unordered_map<NodeId, std::size_t> segment_by_node;
  for (std::size_t i = 0; i < plan.pipeline_segments.size(); ++i)
    for (const auto node : plan.pipeline_segments[i].node_ids)
      segment_by_node.emplace(node, i);
  using Pending = std::tuple<NodeId, PortId, std::string>;
  std::vector<Pending> pending;
  for (const auto& sink : plan.pipeline_segments) {
    if (forwards_storage(sink) &&
        graph_build_internal::terminal_output_placement(sink.nodes) == OutputPlacement::DSP)
      for (const auto index : sink.input_edges) {
        const auto& edge = plan.edges.at(index);
        pending.emplace_back(edge.from, edge.from_port, sink.nodes.back()->user_label());
      }
  }
  std::set<Pending> visited;
  std::unordered_map<std::size_t, std::vector<std::string>> required;
  while (!pending.empty()) {
    auto [node, port, name] = std::move(pending.back());
    pending.pop_back();
    if (!visited.emplace(node, port, name).second)
      continue;
    const bool bundle =
        std::any_of(plan.stage_nodes.begin(), plan.stage_nodes.end(), [&](const auto& stage) {
          return stage.node_id == node && stage.node && stage.node->kind() == "JoinBundle";
        });
    if (stage_forwards_payload(plan, node) || bundle) {
      for (const auto& edge : plan.edges)
        if (edge.to == node)
          pending.emplace_back(edge.from, edge.from_port, name);
      continue;
    }
    const auto producer = segment_by_node.find(node);
    if (producer == segment_by_node.end() ||
        plan.pipeline_segments[producer->second].boundary.direct_graph_source)
      session_build_throw_session_error_simple(
          error_codes::kPipelineShape,
          "Output '" + name + "': DSP placement requires a Core-allocated tensor output.",
          "Use tensor.dsp() to copy imported or application-stage output.");
    const auto& segment = plan.pipeline_segments[producer->second];
    if (forwards_storage(segment)) {
      for (const auto index : segment.input_edges) {
        const auto& edge = plan.edges.at(index);
        pending.emplace_back(edge.from, edge.from_port, name);
      }
      continue;
    }
    // Output labels identify sinks; only a named producer port selects a tensor.
    const auto selector = port != kInvalidPort && plan.port_names.at(port) != "out"
                              ? plan.port_names[port]
                              : std::string{};
    required[plan.pipeline_segments[producer->second].id].push_back(selector);
  }
  return required;
}

void materialize_pipeline_runtimes(const std::shared_ptr<RunCore>& core) {
  ExecutionGraphRuntime& execution = core->graph_execution();
  execution.pipelines.reserve(execution.plan.pipeline_segments.size());
  const auto compatible_producers = compatible_output_producers(execution.plan);
  for (const auto& seg : execution.plan.pipeline_segments) {
    if (seg.consumed_by_fused_realtime_ingress) {
      continue;
    }
    GraphOptions sess_opt = seg.route_options;
    if (sess_opt.element_name_suffix.empty()) {
      sess_opt.element_name_suffix = "_graph";
    }
    sess_opt.verbose = core->graph_options.verbose;
    sess_opt.verbose.progress = false;

    std::vector<std::shared_ptr<simaai::neat::Node>> nodes = seg.nodes;
    auto input_allocation = seg.stream_options.input_memory_target;
    const bool forwarded_placement =
        forwards_storage(seg) &&
        graph_build_internal::terminal_output_placement(seg.nodes) == OutputPlacement::DSP;
    if (forwarded_placement) {
      // Placement was assigned upstream. Keep the queue, but do not ask this
      // allocator-free fragment to plan storage again. The public sink retains
      // its original options in the graph plan.
      for (auto& node : nodes) {
        if (const auto* output = dynamic_cast<const Output*>(node.get())) {
          auto options = output->options();
          options.placement = OutputPlacement::Auto;
          node = nodes::Output(output->user_label(), options);
        }
      }
    }
    bool injected_input = false;
    bool injected_output = false;

    if (!seg.boundary.source_like && seg.input_edges.empty() &&
        simaai::neat::graph::has_internal_source(seg.nodes) &&
        !simaai::neat::graph::has_input_appsrc(seg.nodes)) {
      std::string node_names;
      for (NodeId nid : seg.node_ids) {
        if (!node_names.empty()) {
          node_names += ", ";
        }
        node_names += std::to_string(nid);
        if (nid < execution.node_labels.size()) {
          node_names += "('" + execution.node_labels[nid] + "')";
        }
      }
      throw std::runtime_error("RunCore::start(graph): pipeline segment " + std::to_string(seg.id) +
                               " has internal source but is not source_like."
                               " Refusing to inject Input into a source pipeline."
                               " Segment nodes: [" +
                               node_names + "].");
    }

    if (seg.boundary.needs_input && !seg.boundary.source_like &&
        !simaai::neat::graph::has_input_appsrc(seg.nodes)) {
      auto ingress = injected_boundary_ingress(seg);
      nodes.insert(nodes.begin(), simaai::neat::nodes::Input(std::move(ingress.options)));
      input_allocation = ingress.allocation;
      injected_input = true;
    }

    if (seg.boundary.needs_output && !simaai::neat::graph::has_output_appsink(seg.nodes)) {
      OutputOptions output;
      if (compatible_producers.contains(seg.id))
        output.placement = OutputPlacement::DSP;
      nodes.push_back(simaai::neat::nodes::Output(output));
      injected_output = true;
    }

    const simaai::neat::Input* src_node = nullptr;
    if (!seg.boundary.source_like) {
      for (const auto& node : nodes) {
        if (!node) {
          continue;
        }
        if (auto* input = dynamic_cast<const simaai::neat::Input*>(node.get())) {
          src_node = input;
          break;
        }
      }
    }

    auto runtime = std::make_unique<PipelineSegmentRuntime>();
    runtime->seg = seg;
    runtime->nodes = std::move(nodes);
    runtime->route_options = sess_opt;
    runtime->run_options = core->graph_options.pipeline;
    if (seg.boundary.graph_internal_output || forwarded_placement) {
      runtime->run_options.output_memory = simaai::neat::OutputMemory::ZeroCopy;
      if (core->graph_options.queue_public_input) {
        runtime->run_options.overflow_policy = OverflowPolicy::Block;
      }
    }
    if (const auto found = compatible_producers.find(seg.id); found != compatible_producers.end())
      runtime->seg.stream_options.compatible_output_names = found->second;
    runtime->seg.nodes = runtime->nodes;
    runtime->seg.stream_options.input_memory_target = input_allocation;
    runtime->seg.route_options = runtime->route_options;
    runtime->seg.run_options = runtime->run_options;
    runtime->seg.materialized_node_attribution =
        make_materialized_node_attribution(seg, injected_input, injected_output);
    runtime->transport.has_input =
        seg.boundary.needs_input ||
        (seg.boundary.direct_graph_source && core->graph_options.queue_public_input);
    runtime->transport.has_output = seg.boundary.needs_output;
    runtime->transport.flattens_bundle_input = segment_reads_one_kernel_tensor_set(runtime->seg);
    if (seg.boundary.direct_graph_source) {
      // A public Input-only fragment is a graph ingress endpoint, not executable
      // GStreamer work.  Keep the runtime node/endpoint mapping so Run::push()
      // can route through EdgeRouter, but mark it ready so seeded builds and
      // startup prebuild never materialize a one-node appsrc pipeline.
      runtime->transport.built.store(true, std::memory_order_release);
    }
    if (seg.boundary.direct_graph_sink && !seg.node_ids.empty()) {
      execution.direct_sink_nodes.insert(seg.node_ids.back());
    }
    if (runtime->transport.has_input && src_node) {
      const pipeline_internal::PipelineBuildContext build_ctx(sess_opt);
      runtime->transport.expected_buffer_names =
          build_ctx.resolve_expected_buffer_names(src_node->options().buffer_name);
    }
    if (runtime->transport.has_input) {
      std::size_t input_capacity = core->graph_options.edge_queue;
      bool realtime_input = false;
      for (const std::size_t edge_index : seg.input_edges) {
        if (edge_index >= execution.plan.edges.size()) {
          continue;
        }
        const auto& link = execution.plan.edges[edge_index].link_options;
        if (realtime_by_stream_policy(link.policy)) {
          realtime_input = true;
        }
      }
      if (realtime_input) {
        input_capacity = 1;
      }
      runtime->transport.input_queue =
          std::make_shared<simaai::neat::graph::runtime::BlockingQueue<RuntimePipelineQueueMsg>>(
              input_capacity);
    }

    const std::size_t index = execution.pipelines.size();
    for (NodeId nid : seg.node_ids) {
      execution.node_to_pipeline[nid] = index;
    }
    execution.pipelines.push_back(std::move(runtime));
  }
}

void materialize_stage_runtimes(const std::shared_ptr<RunCore>& core) {
  ExecutionGraphRuntime& execution = core->graph_execution();
  execution.stage_groups.reserve(execution.plan.stage_nodes.size());
  for (const auto& st : execution.plan.stage_nodes) {
    if (!st.node || st.consumed_by_fused_realtime_ingress) {
      continue;
    }

    StageNodeOptions opt_node = st.node->options();
    if (opt_node.instances < 1) {
      opt_node.instances = 1;
    }

    const std::size_t group_index = execution.stage_groups.size();
    execution.stage_groups.emplace_back();
    auto& group = execution.stage_groups.back();
    group.node_id = st.node_id;
    group.options = opt_node;
    group.instances.reserve(static_cast<std::size_t>(opt_node.instances));

    const std::size_t capacity =
        (opt_node.max_inflight > 0) ? opt_node.max_inflight : core->graph_options.edge_queue;

    for (int i = 0; i < opt_node.instances; ++i) {
      auto rt = std::make_unique<StageRuntime>(capacity);
      rt->node_id = st.node_id;
      rt->group_index = group_index;
      rt->exec = st.node->factory()();
      for (const auto& port : st.node->input_ports()) {
        const PortId pid = intern_runtime_port(execution, port.name);
        rt->input_ports.push_back(pid);
        rt->ports.in.emplace(port.name, pid);
      }
      for (const auto& port : st.node->output_ports()) {
        const PortId pid = intern_runtime_port(execution, port.name);
        rt->output_ports.push_back(pid);
        rt->ports.out.emplace(port.name, pid);
      }
      if (rt->exec) {
        auto weak_core = std::weak_ptr<RunCore>(core);
        StageRuntime* stage_runtime = rt.get();
        rt->emitter.stop_requested_fn = [weak_core] {
          auto locked = weak_core.lock();
          return !locked || locked->graph_stop_requested();
        };
        rt->emitter.emit_fn = [weak_core, stage_runtime](StageOutMsg msg) {
          auto locked = weak_core.lock();
          if (!locked || stage_runtime == nullptr) {
            return false;
          }
          return route_stage_output(locked, *stage_runtime, std::move(msg));
        };
        rt->exec->set_ports(rt->ports);
        rt->exec->set_emitter(&rt->emitter);
      }

      group.instances.push_back(execution.stages.size());
      execution.stages.push_back(std::move(rt));
    }

    execution.node_to_stage_group[st.node_id] = group_index;
  }
}

void build_adjacency_and_sinks(const std::shared_ptr<RunCore>& core) {
  ExecutionGraphRuntime& execution = core->graph_execution();
  std::vector<bool> has_out(runtime_node_count(execution.plan), false);
  std::unordered_map<std::string, std::size_t> realtime_link_by_target;
  std::unordered_set<NodeId> consumed_fused_nodes;
  std::unordered_map<NodeId, OutputOptions> fused_encoded_output_options;
  for (const auto& segment : execution.plan.pipeline_segments) {
    if (segment.consumed_by_fused_realtime_ingress) {
      consumed_fused_nodes.insert(segment.node_ids.begin(), segment.node_ids.end());
    }
    if (!segment.fused_realtime_ingress.has_value()) {
      continue;
    }
    for (const auto& branch : segment.fused_realtime_ingress->branches) {
      if (branch.encoded_output.has_value() &&
          branch.encoded_output->sink_node != graph::kInvalidNode) {
        fused_encoded_output_options.emplace(branch.encoded_output->sink_node,
                                             branch.encoded_output->options);
      }
    }
  }

  const auto terminal_output_for = [&](NodeId id) -> const Output* {
    for (const auto& segment : execution.plan.pipeline_segments) {
      if (segment.node_ids.empty() || segment.node_ids.back() != id || segment.nodes.empty()) {
        continue;
      }
      // A runtime node can own several rendered nodes after fragment flattening.
      // The sink belongs to the segment's terminal Output, not positional provenance.
      const auto* output = dynamic_cast<const simaai::neat::Output*>(segment.nodes.back().get());
      if (output) {
        return output;
      }
    }
    return nullptr;
  };
  for (const auto& stage : execution.plan.stage_nodes) {
    if (stage.consumed_by_fused_realtime_ingress) {
      consumed_fused_nodes.insert(stage.node_id);
    }
  }

  const auto downstream_target_for = [&](const EdgePlan& e,
                                         std::size_t eidx) -> std::optional<DownstreamTarget> {
    auto it_stage = execution.node_to_stage_group.find(e.to);
    if (it_stage != execution.node_to_stage_group.end()) {
      return DownstreamTarget{DownstreamTarget::Kind::StageGroup, it_stage->second, e.to_port,
                              eidx};
    }
    auto it_pipe = execution.node_to_pipeline.find(e.to);
    if (it_pipe == execution.node_to_pipeline.end()) {
      return std::nullopt;
    }
    if (execution.direct_sink_nodes.find(e.to) != execution.direct_sink_nodes.end()) {
      return DownstreamTarget{DownstreamTarget::Kind::GraphSink, static_cast<std::size_t>(e.to),
                              e.to_port, eidx};
    }
    return DownstreamTarget{DownstreamTarget::Kind::PipelineInput, it_pipe->second, e.to_port,
                            eidx};
  };

  const auto target_key = [](const DownstreamTarget& target) {
    return std::to_string(static_cast<int>(target.kind)) + ":" + std::to_string(target.index) +
           ":" + std::to_string(static_cast<std::size_t>(target.port));
  };

  for (std::size_t eidx = 0; eidx < execution.plan.edges.size(); ++eidx) {
    const auto& e = execution.plan.edges[eidx];
    if (e.consumed_by_fused_realtime_ingress) {
      continue;
    }
    if (e.from < has_out.size()) {
      has_out[e.from] = true;
    }
    std::vector<DownstreamTarget>& outs = execution.adjacency[edge_port_key(e.from, e.from_port)];

    auto downstream = downstream_target_for(e, eidx);
    if (!downstream.has_value()) {
      continue;
    }

    if (e.link_options.policy == GraphLinkPolicy::RealtimeLatestByStream) {
      const std::string key = target_key(*downstream);
      auto it = realtime_link_by_target.find(key);
      if (it == realtime_link_by_target.end()) {
        const std::size_t link_index = execution.realtime_links.size();
        realtime_link_by_target.emplace(key, link_index);
        execution.realtime_links.push_back(
            std::make_unique<RealtimeLatestLink>(*downstream, e.link_options, e.stream_id));
        it = realtime_link_by_target.find(key);
      } else if (it->second < execution.realtime_links.size() &&
                 execution.realtime_links[it->second]) {
        execution.realtime_links[it->second]->add_edge_stream_id(eidx, e.stream_id, e.link_options);
      }
      outs.push_back(DownstreamTarget{DownstreamTarget::Kind::RealtimeLatestLink, it->second,
                                      e.to_port, eidx});
      continue;
    }

    outs.push_back(*downstream);
  }

  using Delivery = GraphSinkQueue::Delivery;
  const auto& run_options = core->graph_options.pipeline;
  auto loan_options = session_build_make_stream_options(run_options, core->mode);
  const auto default_delivery =
      loan_options.preserve_framework_output
          ? Delivery::PreserveDmaBuf
          : (loan_options.copy_output ? Delivery::Owned : Delivery::Retain);
  for (NodeId id = 0; id < has_out.size(); ++id) {
    if (!has_out[id]) {
      const auto encoded = fused_encoded_output_options.find(id);
      // Source/decoder/fan-out/VideoSender nodes absorbed into fused ingress
      // are executed inside the target pipeline and are not graph sinks.  The
      // only consumed node that still owns a sink queue is an explicit encoded
      // Output, whose queue is fed by the graph-scoped fused dispatcher.
      if (consumed_fused_nodes.find(id) != consumed_fused_nodes.end() &&
          encoded == fused_encoded_output_options.end()) {
        continue;
      }
      std::size_t capacity = core->graph_options.edge_queue;
      const auto* output = terminal_output_for(id);
      const OutputOptions* output_options = encoded != fused_encoded_output_options.end()
                                                ? &encoded->second
                                                : (output ? &output->options() : nullptr);
      auto delivery = default_delivery;
      if (output_options) {
        capacity = output_options->max_buffers <= 0
                       ? 0U
                       : static_cast<std::size_t>(output_options->max_buffers);
        if (output_options->placement == OutputPlacement::DSP) {
          delivery = Delivery::Retain;
          // Owned siblings keep their delivery policy even when this sink enables the gate.
          if (loan_options.holder_loan_credits == 0) {
            loan_options =
                session_build_make_stream_options(run_options, core->mode, OutputPlacement::DSP,
                                                  output ? output->user_label() : std::string{});
          }
        }
      }
      execution.sinks[id] = std::make_shared<GraphSinkQueue>(capacity, output_options, delivery);
    }
  }
  loan_options.public_output_contract = true;
  session_build_finalize_public_zero_copy_holder_loan_credits(loan_options);
  core->pipeline.stream_opt = loan_options;
  if (loan_options.holder_loan_credits > 0) {
    core->holder_loan_gate =
        std::make_shared<pipeline_internal::HolderLoanGate>(loan_options.holder_loan_credits);
  }
}

// Frames a producer's internal outputs can hold up to their first realtime links, for one credited
// stream key per edge. 0: no realtime link; SIZE_MAX: a link admits without a limit.
std::size_t realtime_producer_retention(const ExecutionGraphRuntime& execution,
                                        const PipelineSegmentPlan& seg, std::size_t edge_queue) {
  const ExecutionGraphPlan& plan = execution.plan;
  std::size_t realtime = 0;
  std::size_t transit = 0;
  bool default_consumer = false;
  std::unordered_set<std::size_t> seen_edges;
  std::unordered_set<NodeId> seen_stages;
  std::vector<std::size_t> pending(seg.output_edges.begin(), seg.output_edges.end());
  while (!pending.empty()) {
    const std::size_t index = pending.back();
    pending.pop_back();
    if (!seen_edges.insert(index).second)
      continue;
    const EdgePlan& edge = plan.edges.at(index);
    if (realtime_by_stream_policy(edge.link_options.policy)) {
      const auto targets = execution.adjacency.find(edge_port_key(edge.from, edge.from_port));
      if (targets == execution.adjacency.end())
        continue;
      for (const auto& target : targets->second) {
        if (target.kind != DownstreamTarget::Kind::RealtimeLatestLink || target.edge_index != index)
          continue;
        const auto admitted =
            execution.realtime_links.at(target.index)->admitted_frames_per_stream();
        if (!admitted)
          return std::numeric_limits<std::size_t>::max(); // Unbounded admission: caller keeps the
                                                          // window.
        realtime += *admitted + 1;
      }
    } else if (const auto group = execution.node_to_stage_group.find(edge.to);
               group != execution.node_to_stage_group.end() &&
               stage_forwards_payload(plan, edge.to)) {
      if (!seen_stages.insert(edge.to).second)
        continue;
      const StageGroup& stage = execution.stage_groups.at(group->second);
      const std::size_t queue =
          stage.options.max_inflight > 0 ? stage.options.max_inflight : edge_queue;
      transit += stage.instances.size() * (queue + 1);
      for (std::size_t next = 0; next < plan.edges.size(); ++next)
        if (plan.edges[next].from == edge.to)
          pending.push_back(next);
    } else {
      default_consumer = true;
    }
  }
  return realtime == 0 ? 0 : 1 + realtime + transit + (default_consumer ? edge_queue : 0);
}

// Raises each producer's loan window to its retention when the kernel-runner pool holds that at
// full execution capacity; otherwise the tune's window stays.
void size_realtime_producer_loan_windows(const std::shared_ptr<RunCore>& core) {
  const std::size_t edge_queue = core->graph_options.edge_queue;
  if (edge_queue == 0)
    return; // Unbounded edges keep the tune's 256 window.
  ExecutionGraphRuntime& execution = core->graph_execution();
  if (execution.realtime_links.empty())
    return;
  constexpr std::size_t kMaxWindow = pipeline_internal::sima::kKernelRunnerMaxOutputCarriers -
                                     pipeline_internal::sima::kKernelRunnerMaxExecutionCapacity - 1;
  for (auto& pipe : execution.pipelines) {
    if (!pipe || !pipe->seg.boundary.graph_internal_output)
      continue;
    const std::size_t retention = realtime_producer_retention(execution, pipe->seg, edge_queue);
    if (retention != 0 && retention <= kMaxWindow)
      pipe->seg.stream_options.holder_loan_sample_window = static_cast<int>(retention);
  }
}

void initialize_completion_tracking(const std::shared_ptr<RunCore>& core) {
  auto& execution = core->graph_execution();
  std::vector<std::size_t> pipeline_producers(execution.pipelines.size(), 0U);
  std::vector<std::size_t> stage_producers(execution.stage_groups.size(), 0U);
  std::vector<std::size_t> realtime_producers(execution.realtime_links.size(), 0U);
  std::unordered_map<NodeId, std::size_t> sink_producers;

  const auto add_target_producer = [&](const DownstreamTarget& target) {
    switch (target.kind) {
    case DownstreamTarget::Kind::PipelineInput:
      if (target.index < pipeline_producers.size()) {
        ++pipeline_producers[target.index];
      }
      break;
    case DownstreamTarget::Kind::StageGroup:
      if (target.index < stage_producers.size()) {
        ++stage_producers[target.index];
      }
      break;
    case DownstreamTarget::Kind::GraphSink:
      ++sink_producers[static_cast<NodeId>(target.index)];
      break;
    case DownstreamTarget::Kind::RealtimeLatestLink:
      break;
    }
  };

  const auto add_public_ingress = [&](const Endpoint& endpoint) {
    const bool already_present =
        std::any_of(execution.public_ingress_endpoints.begin(),
                    execution.public_ingress_endpoints.end(), [&](const Endpoint& existing) {
                      return existing.kind == endpoint.kind && existing.node == endpoint.node &&
                             existing.port == endpoint.port && existing.segment == endpoint.segment;
                    });
    if (!already_present) {
      execution.public_ingress_endpoints.push_back(endpoint);
    }
  };
  execution.public_ingress_endpoints.clear();
  for (const auto& [name, endpoint] : execution.plan.named_inputs) {
    (void)name;
    add_public_ingress(endpoint);
  }
  if (execution.plan.default_input.has_value()) {
    add_public_ingress(*execution.plan.default_input);
  }

  for (const auto& endpoint : execution.public_ingress_endpoints) {
    const auto stage = execution.node_to_stage_group.find(endpoint.node);
    if (stage != execution.node_to_stage_group.end()) {
      add_target_producer(DownstreamTarget{DownstreamTarget::Kind::StageGroup, stage->second,
                                           endpoint.port, invalid_edge_index()});
      continue;
    }
    const auto pipeline = execution.node_to_pipeline.find(endpoint.node);
    if (pipeline == execution.node_to_pipeline.end() ||
        pipeline->second >= execution.pipelines.size() || !execution.pipelines[pipeline->second] ||
        !execution.pipelines[pipeline->second]->transport.input_queue) {
      continue;
    }
    add_target_producer(DownstreamTarget{DownstreamTarget::Kind::PipelineInput, pipeline->second,
                                         endpoint.port, invalid_edge_index()});
  }

  for (const auto& [key, targets] : execution.adjacency) {
    (void)key;
    for (const auto& target : targets) {
      if (target.kind == DownstreamTarget::Kind::RealtimeLatestLink) {
        if (target.index < realtime_producers.size()) {
          ++realtime_producers[target.index];
        }
        continue;
      }
      add_target_producer(target);
    }
  }

  // A realtime scheduler drains all of its upstream edges before it completes. Count that
  // scheduler as one producer of its downstream target, independent of its fan-in cardinality.
  for (std::size_t i = 0; i < execution.realtime_links.size(); ++i) {
    if (!execution.realtime_links[i]) {
      continue;
    }
    execution.realtime_links[i]->set_producer_count(realtime_producers[i]);
    add_target_producer(execution.realtime_links[i]->downstream());
  }

  for (std::size_t i = 0; i < execution.pipelines.size(); ++i) {
    if (execution.pipelines[i]) {
      execution.pipelines[i]->transport.producers_remaining.store(pipeline_producers[i],
                                                                  std::memory_order_release);
    }
  }
  for (std::size_t i = 0; i < execution.stage_groups.size(); ++i) {
    auto& group = execution.stage_groups[i];
    group.producers_remaining.store(stage_producers[i], std::memory_order_release);
    group.workers_remaining.store(group.instances.size(), std::memory_order_release);
  }
  for (auto& [node_id, sink] : execution.sinks) {
    if (!sink) {
      continue;
    }
    const auto count = sink_producers.find(node_id);
    // A sink without an explicit GraphSink edge is owned by its terminal runtime node (or by a
    // fused encoded source branch), so it still has exactly one producer.
    sink->set_producer_count(count == sink_producers.end() ? 1U : count->second);
  }
}

void prebuild_complete_pipeline_segments(const std::shared_ptr<RunCore>& core, bool has_seed) {
  ExecutionGraphRuntime& execution = core->graph_execution();
  const auto& default_input = execution.plan.default_input;
  for (std::size_t i = 0; i < execution.pipelines.size(); ++i) {
    auto& rt = *execution.pipelines[i];
    if (!rt.transport.has_input || !rt.seg.input_complete) {
      continue;
    }
    // For a seedless build, defer the default-input segment's pipeline build
    // to the first push. Otherwise we synthesize a CPU/SystemMemory sample
    // from the fragment-hint-derived input_spec and commit a buffer pool
    // against it — which then mismatches the user's real first push when
    // that push is, e.g., a device-backed Tensor (TensorMemory::DSP).
    // Seeded builds keep their prior behavior: prebuild runs eagerly, and
    // prebuild_seeded_default_input_segment is a no-op against it.
    if (!has_seed && default_input.has_value() && default_input->segment == i) {
      continue;
    }
    std::string spec_err;
    auto sample_opt = simaai::neat::graph::sample_from_input_spec(rt.seg.input_spec, &spec_err);
    if (!sample_opt.has_value()) {
      if (simaai::neat::graph::graph_debug_enabled() && !spec_err.empty()) {
        std::fprintf(stderr, "[GRAPH] prebuild_skip seg=%zu reason=%s\n",
                     static_cast<std::size_t>(rt.seg.id), spec_err.c_str());
      }
      continue;
    }
    std::string build_err;
    if (!core->ensure_graph_pipeline_built(i, *sample_opt, &build_err) &&
        simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr, "[GRAPH] prebuild_failed seg=%zu err=%s\n",
                   static_cast<std::size_t>(rt.seg.id),
                   build_err.empty() ? "<unknown>" : build_err.c_str());
    }
  }
}

void prebuild_seeded_default_input_segment(const std::shared_ptr<RunCore>& core,
                                           const std::optional<Sample>& seed,
                                           bool allow_startup_preflight) {
  if (!seed.has_value()) {
    return;
  }
  ExecutionGraphRuntime& execution = core->graph_execution();
  const auto& endpoint = execution.plan.default_input;
  if (!endpoint.has_value()) {
    throw std::runtime_error(
        "RunCore::start(graph): seeded build requires an unambiguous default input");
  }
  if (endpoint->segment == static_cast<std::size_t>(-1) ||
      endpoint->segment >= execution.pipelines.size()) {
    throw std::runtime_error(
        "RunCore::start(graph): seeded default input does not resolve to a pipeline segment");
  }
  std::string build_err;
  PullError current_failure;
  if (!core->ensure_graph_pipeline_built(
          endpoint->segment, *seed, &build_err, allow_startup_preflight,
          /*cancel_on_public_input_close=*/false, &current_failure)) {
    // Preserve only the typed failure produced by this segment build. The graph-global terminal
    // error can belong to a different segment prebuilt earlier and is intentionally not consulted.
    if (current_failure.report.has_value()) {
      GraphReport report = std::move(*current_failure.report);
      const std::string message = current_failure.message.empty()
                                      ? "[" + report.error_code + "] " + report.repro_note
                                      : std::move(current_failure.message);
      throw NeatError(message, std::move(report));
    }
    throw std::runtime_error(build_err.empty()
                                 ? "RunCore::start(graph): seeded default input build failed"
                                 : "RunCore::start(graph): " + build_err);
  }
}

void start_stage_workers(const std::shared_ptr<RunCore>& core) {
  ExecutionGraphRuntime& execution = core->graph_execution();
  for (std::size_t i = 0; i < execution.stages.size(); ++i) {
    auto& rt = *execution.stages[i];
    rt.worker = std::thread([core, i]() {
      auto& execution = core->graph_execution();
      auto& st = *execution.stages[i];
      struct DoneGuard {
        std::atomic<bool>& flag;
        ~DoneGuard() {
          flag.store(true);
        }
      } done_guard{st.worker_done};
      bool input_drained = false;
      while (!core->graph_stop_requested()) {
        RuntimeStageQueueMsg queued;
        const auto pop_start = std::chrono::steady_clock::now();
        if (!st.inbox.pop(queued, core->graph_options.pull_timeout_ms)) {
          st.telemetry.mailbox_pop_miss.fetch_add(1, std::memory_order_relaxed);
          atomic_add_max(st.telemetry.mailbox_pop_wait_ns, st.telemetry.mailbox_pop_wait_max_ns,
                         elapsed_ns_since(pop_start));
          if (st.inbox.closed()) {
            input_drained = true;
            break;
          }
          continue;
        }
        st.telemetry.mailbox_pop_calls.fetch_add(1, std::memory_order_relaxed);
        atomic_add_max(st.telemetry.mailbox_pop_wait_ns, st.telemetry.mailbox_pop_wait_max_ns,
                       elapsed_ns_since(pop_start));
        trace_graph_message_receive(execution, queued.edge_index, queued.sample);
        StageMsg msg{.in_port = queued.in_port, .sample = std::move(queued.sample)};
        if (msg.in_port == kInvalidPort && st.input_ports.size() == 1) {
          msg.in_port = st.input_ports[0];
        }
        if (simaai::neat::graph::graph_debug_enabled()) {
          simaai::neat::graph::graph_debug_sample("stage_on_input", msg.sample);
        }
        const auto input_realtime_credits =
            pipeline_internal::realtime_frame_credits_for_sample(msg.sample);
        std::vector<StageOutMsg> outputs;
        st.emitter.begin_input_credit_tracking();
        try {
          const auto exec_start = std::chrono::steady_clock::now();
          st.exec->on_input(std::move(msg), outputs);
          st.telemetry.on_input_calls.fetch_add(1, std::memory_order_relaxed);
          atomic_add_max(st.telemetry.on_input_ns, st.telemetry.on_input_max_ns,
                         elapsed_ns_since(exec_start));
        } catch (const NeatError& e) {
          const auto emitted_realtime_credits = st.emitter.end_input_credit_tracking();
          release_unforwarded_stage_input_credits(input_realtime_credits, emitted_realtime_credits,
                                                  "stage-on-input-exception");
          core->graph_request_stop(e);
          break;
        } catch (const std::exception& e) {
          const auto emitted_realtime_credits = st.emitter.end_input_credit_tracking();
          release_unforwarded_stage_input_credits(input_realtime_credits, emitted_realtime_credits,
                                                  "stage-on-input-exception");
          core->graph_request_stop(e.what());
          break;
        }
        std::vector<pipeline_internal::RealtimeFrameCredit> forwarded_realtime_credits =
            st.emitter.end_input_credit_tracking();
        for (const auto& out_msg : outputs) {
          append_realtime_frame_credits(
              &forwarded_realtime_credits,
              pipeline_internal::realtime_frame_credits_for_sample(out_msg.sample));
        }
        release_unforwarded_stage_input_credits(input_realtime_credits, forwarded_realtime_credits,
                                                "stage-input-consumed");

        for (auto& out_msg : outputs) {
          const auto route_start = std::chrono::steady_clock::now();
          const bool routed = route_stage_output(core, st, std::move(out_msg));
          st.telemetry.route_output_calls.fetch_add(1, std::memory_order_relaxed);
          atomic_add_max(st.telemetry.route_output_ns, st.telemetry.route_output_max_ns,
                         elapsed_ns_since(route_start));
          if (!routed) {
            break;
          }
        }
      }
      if (input_drained && !core->graph_stop_requested()) {
        core->graph_stage_worker_completed(st.group_index);
      }
    });
  }
}

void start_realtime_links(const std::shared_ptr<RunCore>& core) {
  ExecutionGraphRuntime& execution = core->graph_execution();
  for (std::size_t i = 0; i < execution.realtime_links.size(); ++i) {
    auto& link = execution.realtime_links[i];
    if (!link) {
      continue;
    }
    link->start(
        [core](const DownstreamTarget& target, Sample&& sample, std::size_t edge_index) {
          EdgeRouter router(core->graph_execution());
          const auto router_options = core->graph_options.router_options();
          const auto router_callbacks = make_edge_router_callbacks(core);
          EdgeRouterDispatchOptions dispatch_options;
          dispatch_options.sanitize_pipeline_input_before_enqueue = true;
          /*
           * RealtimeLatestLink already gives live sources the non-blocking
           * "latest frame per stream" behavior: offers overwrite each stream's
           * pending slot instead of backpressuring decoders.  The scheduler
           * side must not drop again when the downstream Model/input queue is
           * temporarily full; doing so biases fan-in toward whichever streams
           * happened to arrive last.  Block here until the downstream queue can
           * accept the selected stream, preserving the C++ fair-mux semantics
           * while keeping source producers non-blocking and zero-copy.
           */
          dispatch_options.drop_pipeline_input_when_full = false;
          dispatch_options.sink_backpressure_context = target.index;
          DownstreamTarget routed = target;
          routed.edge_index = edge_index;
          return router.dispatch_to_target(routed, std::move(sample), router_options,
                                           router_callbacks, dispatch_options);
        },
        [core] { return core->graph_stop_requested(); },
        [core](const std::string& err) { core->graph_request_stop(err); },
        [core, i] { core->graph_realtime_link_completed(i); });
  }
}

void build_source_pipeline_if_needed(const std::shared_ptr<RunCore>& core,
                                     PipelineSegmentRuntime& rt) {
  if (rt.seg.boundary.direct_graph_source) {
    {
      std::lock_guard<std::mutex> lock(rt.transport.mu);
      rt.transport.built.store(true, std::memory_order_release);
    }
    rt.transport.cv.notify_all();
    return;
  }

  if (rt.transport.has_input || !rt.seg.boundary.source_like) {
    return;
  }

  {
    RunCoreStartOptions start_opt;
    start_opt.run_options = rt.run_options;
    start_opt.graph_options = core->graph_options;
    start_opt.mode = RunMode::Async;
    start_opt.last_pipeline = &rt.last_pipeline;
    start_opt.push_sample_policy = PushSamplePolicy::PreserveSample;
    const std::weak_ptr<RunCore> weak_core = core;
    const auto& labels = core->graph_execution().node_labels;
    start_opt.source_monitor.events = core->source_events;
    if (!rt.seg.node_ids.empty())
      start_opt.source_monitor.label = labels.at(rt.seg.node_ids.front());
    if (rt.seg.fused_realtime_ingress)
      for (const auto& branch : rt.seg.fused_realtime_ingress->branches)
        start_opt.source_monitor.branch_labels.push_back(labels.at(branch.source_node));
    start_opt.fused_encoded_output_close = [weak_core, &rt](std::size_t branch,
                                                            const PullError& reason) {
      if (auto owner = weak_core.lock())
        owner->graph_encoded_output_completed(rt, branch, &reason);
    };
    start_opt.fused_encoded_output_dispatch =
        [weak_core](const FusedRealtimeIngressBranch::EncodedOutput& output, Sample&& sample,
                    const std::atomic_bool* interrupt, std::string* error) {
          const auto locked = weak_core.lock();
          if (!locked || locked->graph_stop_requested()) {
            if (error) {
              *error = "graph stopped before encoded Output dispatch";
            }
            return FusedEncodedOutputDispatchResult::Stopping;
          }
          auto& execution = locked->graph_execution();
          const auto sink = execution.sinks.find(output.sink_node);
          if (sink == execution.sinks.end() || !sink->second) {
            if (error) {
              *error = "encoded Output sink is unavailable";
            }
            locked->graph_request_stop("fused encoded Output sink is unavailable");
            return FusedEncodedOutputDispatchResult::Failed;
          }

          // Preserve OutputOptions exactly: Latest replaces its oldest queued
          // AU without blocking, while EveryFrame applies backpressure until
          // Run::pull() makes room. Closing the queue wakes blocked producers.
          const auto enqueue = enqueue_fused_encoded_output(*sink->second, output.options,
                                                            std::move(sample), interrupt);
          if (enqueue == FusedEncodedOutputEnqueueResult::Interrupted)
            return FusedEncodedOutputDispatchResult::Stopping;
          if (enqueue == FusedEncodedOutputEnqueueResult::Enqueued ||
              enqueue == FusedEncodedOutputEnqueueResult::ReplacedOldest ||
              enqueue == FusedEncodedOutputEnqueueResult::DroppedIncoming) {
            return FusedEncodedOutputDispatchResult::Delivered;
          }
          if (enqueue == FusedEncodedOutputEnqueueResult::Closed) {
            if (error) {
              *error = "encoded Output queue closed during graph stop";
            }
            return FusedEncodedOutputDispatchResult::Stopping;
          }

          const std::string reason = "encoded Output queue overflowed unexpectedly";
          if (error) {
            *error = reason;
          }
          locked->graph_request_stop(reason);
          return FusedEncodedOutputDispatchResult::Failed;
        };
    construct_graph_source_pipeline(
        rt, [&] { return RunCore::start_pipeline_segment(rt.seg, std::move(start_opt)); });
  }
}

void start_pipeline_pull_thread(const std::shared_ptr<RunCore>& core, std::size_t i) {
  auto& pipe = *core->graph_execution().pipelines[i];
  pipe.transport.pull_thread = std::thread([core, i]() {
    auto& execution = core->graph_execution();
    auto& pipe = *execution.pipelines[i];
    struct DoneGuard {
      std::atomic<bool>& flag;
      ~DoneGuard() {
        flag.store(true);
      }
    } done_guard{pipe.transport.pull_done};
    if (simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr, "[GRAPH] pipeline_pull_thread_start seg=%zu\n",
                   static_cast<std::size_t>(pipe.seg.id));
    }

    {
      std::unique_lock<std::mutex> lock(pipe.transport.mu);
      pipe.transport.cv.wait(lock, [&] {
        return pipe.transport.built.load(std::memory_order_acquire) ||
               pipe.transport.completion_forwarded.load(std::memory_order_acquire) ||
               core->graph_stop_requested();
      });
    }

    if (core->graph_stop_requested() ||
        pipe.transport.completion_forwarded.load(std::memory_order_acquire)) {
      if (simaai::neat::graph::graph_debug_enabled()) {
        std::fprintf(stderr, "[GRAPH] pipeline_pull_thread_stop_before_ready seg=%zu\n",
                     static_cast<std::size_t>(pipe.seg.id));
      }
      return;
    }
    if (simaai::neat::graph::graph_debug_enabled()) {
      std::fprintf(stderr, "[GRAPH] pipeline_pull_thread_ready seg=%zu\n",
                   static_cast<std::size_t>(pipe.seg.id));
    }

    try {
      EdgeRouter router(execution);
      const auto router_options = core->graph_options.router_options();
      const auto router_callbacks = make_edge_router_callbacks(core);
      EdgeRouterDispatchOptions dispatch_options;
      dispatch_options.sink_backpressure_context = static_cast<std::size_t>(pipe.seg.id);

      const int diag_ms = env_int("SIMA_GRAPH_PIPELINE_DIAG_MS", 0);
      const bool diag_summary = env_bool("SIMA_GRAPH_PIPELINE_DIAG_SUMMARY", false);
      auto last_output = std::chrono::steady_clock::now();
      auto last_diag = last_output;
      auto emit_diag = [&](const char* reason) {
        if (diag_ms <= 0) {
          return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - last_diag < std::chrono::milliseconds(diag_ms)) {
          return;
        }
        last_diag = now;
        const RunStats stats = pipe.run_core ? pipe.run_core->stats() : RunStats{};
        const InputStreamStats in_stats =
            pipe.run_core ? pipe.run_core->input_stats() : InputStreamStats{};
        const std::size_t in_q =
            pipe.transport.input_queue ? pipe.transport.input_queue->size() : 0;
        const auto idle_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_output).count();
        std::fprintf(stderr,
                     "[GRAPH] pipeline_diag seg=%zu reason=%s idle_ms=%lld in_q=%zu "
                     "in_enq=%llu in_push=%llu out_ready=%llu out_pulled=%llu out_drop=%llu "
                     "is_push=%llu is_fail=%llu is_pull=%llu "
                     "identity_rewrite_count=%lld identity_map_miss_count=%lld\n",
                     static_cast<std::size_t>(pipe.seg.id), reason ? reason : "tick",
                     static_cast<long long>(idle_ms), in_q,
                     static_cast<unsigned long long>(stats.inputs_enqueued),
                     static_cast<unsigned long long>(stats.inputs_pushed),
                     static_cast<unsigned long long>(stats.outputs_ready),
                     static_cast<unsigned long long>(stats.outputs_pulled),
                     static_cast<unsigned long long>(stats.outputs_dropped),
                     static_cast<unsigned long long>(in_stats.push_count),
                     static_cast<unsigned long long>(in_stats.push_failures),
                     static_cast<unsigned long long>(in_stats.pull_count),
                     static_cast<long long>(
                         pipe.transport.identity_rewrite_count.load(std::memory_order_relaxed)),
                     static_cast<long long>(
                         pipe.transport.identity_map_miss_count.load(std::memory_order_relaxed)));
        if (diag_summary) {
          const std::string summary =
              pipe.run_core ? pipe.run_core->diagnostics_summary() : std::string{};
          if (!summary.empty()) {
            std::fprintf(stderr, "[GRAPH] pipeline_diag_summary seg=%zu %s\n",
                         static_cast<std::size_t>(pipe.seg.id), summary.c_str());
          }
        }
      };
      int pull_logs = 0;
      while (!core->graph_stop_requested() &&
             pipe.transport.built.load(std::memory_order_acquire)) {
        if (simaai::neat::graph::graph_debug_enabled() && pull_logs < 5) {
          std::fprintf(stderr, "[GRAPH] pipeline_pull_wait seg=%zu\n",
                       static_cast<std::size_t>(pipe.seg.id));
          pull_logs++;
        }
        const auto pull_start = std::chrono::steady_clock::now();
        Sample sample;
        PullError pull_error;
        // The outer Run admits terminal public outputs. Internal edges still
        // carry transferable loans for downstream stages and nested Runs.
        const PullStatus pull_status =
            pipe.run_core
                ? pipe.run_core->pull(core->graph_options.pull_timeout_ms, sample, &pull_error,
                                      pipe.seg.boundary.graph_internal_output,
                                      /*defer_source_stop=*/true)
                : PullStatus::Closed;
        pipe.transport.telemetry.pull_thread_pull_calls.fetch_add(1, std::memory_order_relaxed);
        atomic_add_max(pipe.transport.telemetry.pull_thread_pull_ns,
                       pipe.transport.telemetry.pull_thread_pull_max_ns,
                       elapsed_ns_since(pull_start));
        if (pull_status != PullStatus::Ok) {
          pipe.transport.telemetry.pull_thread_pull_miss.fetch_add(1, std::memory_order_relaxed);
          emit_diag(pull_status == PullStatus::Timeout ? "empty" : "closed");
          if (pull_status == PullStatus::Error) {
            // Stopping the child ends its loan wait with an error that is no stage failure.
            if (!pipe.run_core->stop_started.load() || !pipe.run_core->last_error().empty())
              core->graph_request_stop(std::move(pull_error));
            return;
          }
          if (pull_status == PullStatus::Closed) {
            const bool reconnect_exhausted = pull_error.code == error_codes::kRtspConnectionFailed;
            if (pipe.seg.boundary.source_like) {
              core->graph_pipeline_completed(i, std::move(pull_error));
            } else {
              core->graph_pipeline_completed(i);
            }
            if (pipe.run_core && reconnect_exhausted)
              pipe.run_core->stop();
            return;
          }
          if (simaai::neat::graph::graph_debug_enabled()) {
            const std::string err = pipe.run_core ? pipe.run_core->last_error() : std::string{};
            if (!err.empty()) {
              std::fprintf(stderr, "[GRAPH] pipeline_pull_error seg=%zu err=%s\n",
                           static_cast<std::size_t>(pipe.seg.id), err.c_str());
            } else {
              static thread_local int empty_logs = 0;
              if (empty_logs < 5) {
                std::fprintf(stderr, "[GRAPH] pipeline_pull_empty seg=%zu\n",
                             static_cast<std::size_t>(pipe.seg.id));
                empty_logs++;
              }
            }
          }
          continue;
        }
        last_output = std::chrono::steady_clock::now();
        emit_diag("sample");
        if (env_bool("SIMA_GRAPH_PRE_RESTORE_DEBUG", false)) {
          static std::atomic<int> pre_restore_logs{0};
          const int seen = pre_restore_logs.fetch_add(1, std::memory_order_relaxed);
          if (seen < env_int("SIMA_GRAPH_PRE_RESTORE_DEBUG_LIMIT", 64)) {
            std::fprintf(stderr,
                         "[GRAPH] pre_restore_output seg=%zu kind=%d stream_id=%s frame_id=%lld "
                         "input_seq=%lld orig_input_seq=%lld pts_ns=%lld fields=%zu "
                         "tensors=%zu\n",
                         static_cast<std::size_t>(pipe.seg.id), static_cast<int>(sample.kind),
                         sample.stream_id.c_str(), static_cast<long long>(sample.frame_id),
                         static_cast<long long>(sample.input_seq),
                         static_cast<long long>(sample.orig_input_seq),
                         static_cast<long long>(sample.pts_ns), sample.fields.size(),
                         sample.tensors.size());
          }
        }
        core->graph_restore_stream_id_if_needed(i, sample);
        // Forwarding preserves realtime credits and any internal-edge holder
        // loans until terminal consumption, a drop or a closed sink releases them.
        simaai::neat::graph::log_first_decoded_once(sample, pipe.seg.id);
        if (simaai::neat::graph::graph_debug_enabled()) {
          simaai::neat::graph::graph_debug_sample("pipeline_pull", sample);
        }

        PortId out_port = kInvalidPort;
        if (!pipe.seg.output_edges.empty()) {
          const auto& e = execution.plan.edges[pipe.seg.output_edges[0]];
          out_port = e.from_port;
        }

        const auto* targets = router.targets(pipe.seg.node_ids.back(), out_port);
        if (!targets) {
          const NodeId sink_node = pipe.seg.node_ids.back();
          if (simaai::neat::graph::graph_debug_enabled() &&
              execution.sinks.find(sink_node) != execution.sinks.end()) {
            std::fprintf(stderr, "[GRAPH] model_output_received seg=%zu\n",
                         static_cast<std::size_t>(pipe.seg.id));
            simaai::neat::graph::graph_debug_sample("pipeline_to_sink", sample);
          }
          const auto route_start = std::chrono::steady_clock::now();
          (void)router.push_to_sink(sink_node, std::move(sample), invalid_edge_index(),
                                    router_options, router_callbacks,
                                    static_cast<std::size_t>(pipe.seg.id));
          pipe.transport.telemetry.pull_thread_route_calls.fetch_add(1, std::memory_order_relaxed);
          atomic_add_max(pipe.transport.telemetry.pull_thread_route_ns,
                         pipe.transport.telemetry.pull_thread_route_max_ns,
                         elapsed_ns_since(route_start));
          continue;
        }

        const auto route_start = std::chrono::steady_clock::now();
        (void)router.dispatch_to_targets(*targets, std::move(sample), router_options,
                                         router_callbacks, dispatch_options);
        pipe.transport.telemetry.pull_thread_route_calls.fetch_add(1, std::memory_order_relaxed);
        atomic_add_max(pipe.transport.telemetry.pull_thread_route_ns,
                       pipe.transport.telemetry.pull_thread_route_max_ns,
                       elapsed_ns_since(route_start));
      }
    } catch (const NeatError& e) {
      core->graph_request_stop(e);
    } catch (const std::exception& e) {
      core->graph_request_stop(e.what());
    }
  });
}

void start_pipeline_push_thread(const std::shared_ptr<RunCore>& core, std::size_t i) {
  auto& pipe = *core->graph_execution().pipelines[i];
  pipe.transport.push_thread = std::thread([core, i]() {
    auto& pipe = *core->graph_execution().pipelines[i];
    struct DoneGuard {
      std::atomic<bool>& flag;
      ~DoneGuard() {
        flag.store(true);
      }
    } done_guard{pipe.transport.push_done};
    while (!core->graph_stop_requested()) {
      RuntimePipelineQueueMsg queued;
      const auto pop_start = std::chrono::steady_clock::now();
      if (!pipe.transport.input_queue->pop(queued, core->graph_options.pull_timeout_ms)) {
        pipe.transport.telemetry.push_thread_pop_miss.fetch_add(1, std::memory_order_relaxed);
        atomic_add_max(pipe.transport.telemetry.push_thread_pop_wait_ns,
                       pipe.transport.telemetry.push_thread_pop_wait_max_ns,
                       elapsed_ns_since(pop_start));
        if (!pipe.transport.input_queue->closed()) {
          continue;
        }
        if (pipe.transport.built.load(std::memory_order_acquire) && pipe.run_core) {
          pipe.run_core->close_input();
          if (!pipe.transport.has_output) {
            core->graph_pipeline_completed(i);
          }
        } else {
          core->graph_pipeline_completed(i);
        }
        return;
      }
      pipe.transport.telemetry.push_thread_pop_calls.fetch_add(1, std::memory_order_relaxed);
      atomic_add_max(pipe.transport.telemetry.push_thread_pop_wait_ns,
                     pipe.transport.telemetry.push_thread_pop_wait_max_ns,
                     elapsed_ns_since(pop_start));
      if (pipe.seg.boundary.direct_graph_source) {
        // Admission has already succeeded for all branches. Drain accepted inputs even after EOS.
        try {
          core->graph_dispatch_direct_input(pipe, graph::kInvalidPort, std::move(queued.sample),
                                            core->graph_options.router_options(), false);
        } catch (const NeatError& error) {
          core->graph_request_stop(error);
        } catch (const std::exception& error) {
          core->graph_request_stop(error.what());
        }
        continue;
      }
      auto& execution = core->graph_execution();
      trace_graph_message_receive(execution, queued.edge_index, queued.sample);
      Sample sample = std::move(queued.sample);
      const auto realtime_credits = pipeline_internal::realtime_frame_credits_for_sample(sample);
      bool realtime_credits_released = false;
      const auto release_input_realtime_credits = [&](const char* mode) {
        if (realtime_credits_released) {
          return;
        }
        pipeline_internal::release_realtime_frame_credits(realtime_credits, mode);
        realtime_credits_released = true;
      };
      if (simaai::neat::graph::graph_debug_enabled()) {
        simaai::neat::graph::graph_debug_sample("pipeline_push_pop", sample);
      }

      if (!queued.sanitized) {
        const auto sanitize_start = std::chrono::steady_clock::now();
        core->graph_sanitize_pipeline_input(i, sample);
        pipe.transport.telemetry.push_thread_sanitize_calls.fetch_add(1, std::memory_order_relaxed);
        atomic_add_max(pipe.transport.telemetry.push_thread_sanitize_ns,
                       pipe.transport.telemetry.push_thread_sanitize_max_ns,
                       elapsed_ns_since(sanitize_start));
      }

      if (simaai::neat::graph::is_encoded_sample(sample) && sample.caps_string.empty()) {
        release_input_realtime_credits("pipeline-input-invalid");
        core->graph_request_stop("GraphRun: encoded Sample missing caps_string");
        return;
      }

      if (!pipe.transport.built.load(std::memory_order_acquire)) {
        std::string build_err;
        const auto ensure_start = std::chrono::steady_clock::now();
        pipe.transport.telemetry.push_thread_ensure_build_calls.fetch_add(
            1, std::memory_order_relaxed);
        if (!core->ensure_graph_pipeline_built(i, sample, &build_err)) {
          atomic_add_max(pipe.transport.telemetry.push_thread_ensure_build_ns,
                         pipe.transport.telemetry.push_thread_ensure_build_max_ns,
                         elapsed_ns_since(ensure_start));
          release_input_realtime_credits("pipeline-input-build-failed");
          core->graph_request_stop(build_err.empty() ? "GraphRun: pipeline build failed"
                                                     : build_err);
          return;
        }
        atomic_add_max(pipe.transport.telemetry.push_thread_ensure_build_ns,
                       pipe.transport.telemetry.push_thread_ensure_build_max_ns,
                       elapsed_ns_since(ensure_start));
      }

      const auto push_start = std::chrono::steady_clock::now();
      const bool realtime_edge =
          queued.edge_index != invalid_edge_index() &&
          queued.edge_index < core->graph_execution().plan.edges.size() &&
          core->graph_execution().plan.edges[queued.edge_index].link_options.policy ==
              GraphLinkPolicy::RealtimeLatestByStream;
      bool pushed = false;
      try {
        pushed = pipe.run_core && pipe.run_core->push_pipeline_sample(sample, !realtime_edge);
      } catch (const NeatError& error) {
        release_input_realtime_credits("pipeline-input-push-failed");
        core->graph_request_stop(error);
        return;
      } catch (const std::exception& error) {
        release_input_realtime_credits("pipeline-input-push-failed");
        core->graph_request_stop(error.what());
        return;
      }
      pipe.transport.telemetry.push_thread_push_samples_calls.fetch_add(1,
                                                                        std::memory_order_relaxed);
      atomic_add_max(pipe.transport.telemetry.push_thread_push_samples_ns,
                     pipe.transport.telemetry.push_thread_push_samples_max_ns,
                     elapsed_ns_since(push_start));
      if (!pushed) {
        release_input_realtime_credits("pipeline-input-push-failed");
        const std::string err = pipe.run_core ? pipe.run_core->last_error() : std::string{};
        if (realtime_edge && !core->graph_stop_requested() && err.empty()) {
          continue;
        }
        if (simaai::neat::graph::graph_debug_enabled() ||
            simaai::neat::graph::graph_push_fail_debug_enabled()) {
          std::fprintf(stderr, "[GRAPH] pipeline_push_failed seg=%zu stop=%d\n",
                       static_cast<std::size_t>(pipe.seg.id),
                       static_cast<int>(core->graph_stop_requested()));
          std::fprintf(
              stderr, "[GRAPH] pipeline_push_failed pid=%d thread=%zu\n",
              static_cast<int>(::getpid()),
              static_cast<std::size_t>(std::hash<std::thread::id>{}(std::this_thread::get_id())));
          simaai::neat::graph::graph_debug_sample("pipeline_push_failed", sample);
          if (!err.empty()) {
            std::fprintf(stderr, "[GRAPH] pipeline_push_failed err=%s\n", err.c_str());
          }
          const RunStats stats = pipe.run_core ? pipe.run_core->stats() : RunStats{};
          const InputStreamStats in_stats =
              pipe.run_core ? pipe.run_core->input_stats() : InputStreamStats{};
          std::fprintf(stderr,
                       "[GRAPH] pipeline_push_failed stats in_enq=%llu in_push=%llu "
                       "out_ready=%llu out_pulled=%llu is_push=%llu is_fail=%llu "
                       "is_pull=%llu\n",
                       static_cast<unsigned long long>(stats.inputs_enqueued),
                       static_cast<unsigned long long>(stats.inputs_pushed),
                       static_cast<unsigned long long>(stats.outputs_ready),
                       static_cast<unsigned long long>(stats.outputs_pulled),
                       static_cast<unsigned long long>(in_stats.push_count),
                       static_cast<unsigned long long>(in_stats.push_failures),
                       static_cast<unsigned long long>(in_stats.pull_count));
          const std::string diag =
              pipe.run_core ? pipe.run_core->diagnostics_summary() : std::string{};
          if (!diag.empty()) {
            std::fprintf(stderr, "[GRAPH] pipeline_push_failed diag=%s\n", diag.c_str());
          }
        }
        if (pipeline_internal::env_bool("SIMA_GRAPH_GDB_ON_PUSH_FAIL", false)) {
          std::fprintf(stderr, "[GRAPH] pipeline_push_failed: SIGSTOP for gdb attach pid=%d\n",
                       static_cast<int>(::getpid()));
          std::raise(SIGSTOP);
        }
        core->graph_request_stop_from_pipeline(pipe.run_core, pipe.transport.has_output);
        return;
      }
      if (!pipe.transport.has_output) {
        release_input_realtime_credits("pipeline-input-sink-only-pushed");
      }
    }
  });
}

// Calls check() every 20 ms until it throws an element error, or until the call that follows
// last_check() turning true (it is read before each call).
void poll_for_element_error(const std::function<void()>& check,
                            const std::function<bool()>& last_check,
                            const std::function<void(const NeatError&)>& on_error) {
  while (true) {
    const bool last = last_check();
    try {
      check();
    } catch (const NeatError& e) {
      on_error(e);
      break;
    }
    if (last) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
}

// Pops source's pipeline bus, so only for pipelines whose bus nobody else reads. Returns at once
// if stopping() is already true.
void watch_pipeline_bus(const RunCore* source, const char* where,
                        const std::function<bool()>& stopping,
                        const std::function<bool()>& last_check,
                        const std::function<void(const NeatError&)>& on_error) {
  // stop() releases the pipeline under the stream's teardown lock, so only a reference taken
  // under that lock is safe to poll.
  GstElement* pipeline = source ? source->pipeline.stream.acquire_pipeline_ref() : nullptr;
  if (!pipeline) {
    return;
  }
  if (stopping()) {
    gst_object_unref(pipeline);
    return;
  }
  const auto diag = source->pipeline.stream.diag_ctx();
  poll_for_element_error([&] { pipeline_internal::throw_if_bus_error(pipeline, diag, where); },
                         last_check, on_error);
  gst_object_unref(pipeline);
}

// A segment ending in its own sink has no pull thread to surface bus errors; the watch reuses
// the unused pull_thread slot so graph stop joins it.
void start_sink_segment_bus_watch(const std::shared_ptr<RunCore>& core, std::size_t i) {
  auto& pipe = *core->graph_execution().pipelines[i];
  pipe.transport.pull_thread = std::thread([core, i]() {
    auto& pipe = *core->graph_execution().pipelines[i];
    struct DoneGuard {
      std::atomic<bool>& flag;
      ~DoneGuard() {
        flag.store(true);
      }
    } done_guard{pipe.transport.pull_done};
    std::shared_ptr<RunCore> run_core;
    {
      std::unique_lock<std::mutex> lock(pipe.transport.mu);
      pipe.transport.cv.wait(lock, [&] {
        return pipe.transport.built.load(std::memory_order_acquire) ||
               pipe.transport.completion_forwarded.load(std::memory_order_acquire) ||
               core->graph_stop_requested();
      });
      run_core = pipe.run_core;
    }
    const auto last_check = [&] {
      return core->graph_stop_requested() ||
             pipe.transport.push_done.load(std::memory_order_acquire);
    };
    const auto on_error = [&](const NeatError& e) { core->graph_request_stop(e); };
    // A source-built segment is observed, not popped. An input-fed one keeps the popping watch,
    // which also reports a queue that stalled without posting an error.
    if (const auto errors = run_core ? run_core->pipeline.bus_errors : nullptr) {
      const auto diag = run_core->pipeline.stream.diag_ctx();
      poll_for_element_error([&] { errors->throw_if_error(diag, "GraphRun: sink segment"); },
                             last_check, on_error);
      errors->close();
      return;
    }
    watch_pipeline_bus(
        run_core.get(), "GraphRun: sink segment", [&] { return core->graph_stop_requested(); },
        last_check, on_error);
  });
}

// A pipeline with neither appsrc nor appsink has no worker reading its bus after build(). The
// watch takes no stream or teardown lock, so it ends within one poll of stop_requested.
void start_sink_pipeline_bus_watch(const std::shared_ptr<RunCore>& core) {
  const auto errors = core->pipeline.bus_errors;
  if (!errors) {
    return;
  }
  const auto diag = core->pipeline.stream.diag_ctx();
  core->pipeline.bus_watch_done.store(false);
  core->pipeline.bus_watch_thread = std::thread([core, errors, diag] {
    poll_for_element_error([&] { errors->throw_if_error(diag, "Run: sink pipeline"); },
                           [&] { return core->stop_requested.load(); },
                           [&](const NeatError& e) {
                             core->set_terminal_error(e);
                             core->stop_requested.store(true);
                           });
    errors->close();
    core->pipeline.bus_watch_done.store(true);
  });
}

void start_pipeline_threads(const std::shared_ptr<RunCore>& core) {
  ExecutionGraphRuntime& execution = core->graph_execution();
  for (std::size_t i = 0; i < execution.pipelines.size(); ++i) {
    auto& rt = *execution.pipelines[i];
    build_source_pipeline_if_needed(core, rt);
    if (rt.transport.has_output) {
      start_pipeline_pull_thread(core, i);
    } else if ((rt.transport.has_input && !rt.seg.boundary.direct_graph_source) ||
               rt.seg.boundary.source_like) {
      start_sink_segment_bus_watch(core, i);
    }
    if (rt.transport.has_input) {
      start_pipeline_push_thread(core, i);
    }
  }
}

void rollback_failed_graph_start(const std::shared_ptr<RunCore>& core, const NeatError* error,
                                 const std::string& message) noexcept {
  try {
    if (error) {
      core->graph_request_stop(*error);
    } else {
      core->graph_request_stop(message);
    }
  } catch (...) {
  }
  try {
    core->close();
  } catch (...) {
  }
}

// A plan that does not consist of exactly one built segment reports an empty string.
std::string single_segment_launch_string(const ExecutionGraphRuntime& execution) {
  if (execution.pipelines.size() != 1) {
    return {};
  }
  const auto& segment = execution.pipelines.front();
  if (!segment) {
    return {};
  }
  if (!segment->transport.built.load(std::memory_order_acquire)) {
    return {};
  }
  return segment->last_pipeline;
}

std::shared_ptr<RunCore> start_graph_plan(ExecutionGraphPlan plan, RunCoreStartOptions opt) {
  const auto total_start = pipeline_internal::build_timing_now();
  if (opt.graph_options.push_timeout_ms < 0) {
    throw_graph_start_error(plan, "RunCore::start(graph): push_timeout_ms must be >= 0");
  }
  if (opt.graph_options.pull_timeout_ms < 0) {
    throw_graph_start_error(plan, "RunCore::start(graph): pull_timeout_ms must be >= 0");
  }

  auto core = RunCore::create_graph_compat();
  core->source_events = std::make_shared<pipeline_internal::SourceEvents>();
  core->opt = opt.run_options;
  core->mode = opt.mode;
  core->graph_options = std::move(opt.graph_options);
  core->graph_verbose_guard = std::move(opt.graph_verbose_guard);
  core->graph_execution().plan = std::move(plan);

  try {
    auto step_start = pipeline_internal::build_timing_now();
    populate_node_labels(core->graph_execution());
    const auto labels_us = pipeline_internal::build_timing_us(step_start);
    step_start = pipeline_internal::build_timing_now();
    materialize_pipeline_runtimes(core);
    const auto materialize_pipelines_us = pipeline_internal::build_timing_us(step_start);
    step_start = pipeline_internal::build_timing_now();
    materialize_stage_runtimes(core);
    const auto materialize_stages_us = pipeline_internal::build_timing_us(step_start);
    step_start = pipeline_internal::build_timing_now();
    build_adjacency_and_sinks(core);
    size_realtime_producer_loan_windows(core);
    const auto adjacency_us = pipeline_internal::build_timing_us(step_start);
    initialize_completion_tracking(core);
    step_start = pipeline_internal::build_timing_now();
    prebuild_complete_pipeline_segments(core, opt.seed.has_value());
    const auto prebuild_complete_us = pipeline_internal::build_timing_us(step_start);
    step_start = pipeline_internal::build_timing_now();
    prebuild_seeded_default_input_segment(core, opt.seed, opt.allow_startup_preflight);
    const auto prebuild_seed_us = pipeline_internal::build_timing_us(step_start);
    step_start = pipeline_internal::build_timing_now();
    start_stage_workers(core);
    const auto start_stages_us = pipeline_internal::build_timing_us(step_start);
    step_start = pipeline_internal::build_timing_now();
    start_realtime_links(core);
    const auto start_links_us = pipeline_internal::build_timing_us(step_start);
    step_start = pipeline_internal::build_timing_now();
    start_pipeline_threads(core);
    const auto start_pipelines_us = pipeline_internal::build_timing_us(step_start);

    if (opt.after_pipeline_start_for_test) {
      opt.after_pipeline_start_for_test();
    }

    if (core->graph_options.power_monitor.enabled) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
      core->power_monitor =
          std::make_unique<simaai::neat::PowerMonitor>(core->graph_options.power_monitor);
#pragma GCC diagnostic pop
      core->power_monitor->start();
    }

    const auto& execution = core->graph_execution();
    pipeline_internal::emit_build_timing(
        "RunCore::start(graph)",
        {{"labels", labels_us},
         {"materialize_pipelines", materialize_pipelines_us},
         {"materialize_stages", materialize_stages_us},
         {"adjacency", adjacency_us},
         {"prebuild_complete", prebuild_complete_us},
         {"prebuild_seed", prebuild_seed_us},
         {"start_stage_workers", start_stages_us},
         {"start_realtime_links", start_links_us},
         {"start_pipeline_threads", start_pipelines_us},
         {"total", pipeline_internal::build_timing_us(total_start)}},
        "segments=" + std::to_string(execution.pipelines.size()) +
            " stages=" + std::to_string(execution.stages.size()) +
            " edges=" + std::to_string(execution.plan.edges.size()));

    // Published only once the start has fully succeeded, so a failed start leaves the caller's
    // value untouched.
    if (opt.last_pipeline) {
      *opt.last_pipeline = single_segment_launch_string(execution);
    }

    return core;
  } catch (const NeatError& e) {
    rollback_failed_graph_start(core, &e, e.what());
    throw;
  } catch (const std::exception& e) {
    const std::string message = e.what();
    rollback_failed_graph_start(core, nullptr, message);
    throw_graph_start_error(core->graph_execution().plan, message);
  } catch (...) {
    const std::string message = "unknown failure";
    rollback_failed_graph_start(core, nullptr, message);
    throw_graph_start_error(core->graph_execution().plan, message);
  }
}

} // namespace

GraphRuntimeOptions graph_runtime_options_from_run_options(const RunOptions& opt,
                                                           const VerboseOptions& verbose,
                                                           RunMode mode) {
  GraphRuntimeOptions out;
  const auto resolved = session_build_resolve_build_opt(mode, opt);
  out.edge_queue = static_cast<std::size_t>(std::max(0, resolved.queue_depth));
  out.verbose = verbose;
  out.queue_public_input = true;
  out.pipeline = opt;
  out.pipeline.overflow_policy = resolved.overflow_policy;
  // One board monitor belongs to the graph and covers all its pipeline segments.
  out.power_monitor = opt.power_monitor;
  out.pipeline.power_monitor = PowerMonitorOptions{};
  return out;
}

std::shared_ptr<RunCore> RunCore::start(ExecutionGraphPlan plan, RunCoreStartOptions opt) {
  gst_init_once();

  // Run::run feeds a graph-backed Run through push(), which a sync Run refuses, so a sync
  // single-segment plan starts as a pipeline segment even when its endpoints are named.
  const bool named = !plan.named_inputs.empty() || !plan.named_outputs.empty();
  if (is_simple_linear_plan(plan) && (opt.mode == RunMode::Sync || !named)) {
    if (!plan.node_labels.empty())
      opt.source_monitor.label = plan.node_labels.front();
    auto export_plan = std::make_unique<ExecutionGraphPlan>(plan);
    auto core = RunCore::start_pipeline_segment(plan.pipeline_segments.front(), std::move(opt));
    core->graph_export_plan_ = std::move(export_plan);
    // Graph children are watched by their graph, so only a top-level Run starts this watch.
    if (!core->pipeline.supports_push && !core->pipeline.supports_pull) {
      start_sink_pipeline_bus_watch(core);
    }
    return core;
  }

  return start_graph_plan(std::move(plan), std::move(opt));
}

} // namespace simaai::neat::runtime
