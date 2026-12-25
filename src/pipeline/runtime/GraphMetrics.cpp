#include "pipeline/GraphMetrics.h"

#include "pipeline/Run.h"
#include "pipeline/internal/Diagnostics.h"
#include "pipeline/runtime/DataflowRun.h"
#include "pipeline/runtime/ExecutionGraphPlan.h"
#include "pipeline/runtime/RunCore.h"
#include "RunInternal.h"

#include <algorithm>
#include <map>
#include <memory>
#include <chrono>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>

namespace simaai::neat {
namespace {

using runtime::MaterializedNodeAttribution;

std::string lowered_node_id(graph::NodeId id) {
  if (id == graph::kInvalidNode) {
    return {};
  }
  return "n" + std::to_string(static_cast<std::size_t>(id));
}

struct ElementTimingSnapshot {
  std::uint64_t samples = 0;
  std::uint64_t total_ns = 0;
  std::uint64_t min_ns = 0;
  std::uint64_t max_ns = 0;
};

double ms(std::uint64_t ns) {
  return static_cast<double>(ns) / 1e6;
}

std::unordered_map<std::string, ElementTimingSnapshot>
snapshot_element_timings(const std::shared_ptr<pipeline_internal::DiagCtx>& diag) {
  std::unordered_map<std::string, ElementTimingSnapshot> out;
  if (!diag) {
    return out;
  }
  for (const auto& counter : diag->element_timings) {
    if (!counter) {
      continue;
    }
    const auto snap = counter->snapshot();
    ElementTimingSnapshot& dst = out[snap.element_name];
    dst.samples += snap.samples;
    dst.total_ns += snap.total_us * 1000U;
    if (snap.samples > 0) {
      if (dst.min_ns == 0 || snap.min_us * 1000U < dst.min_ns) {
        dst.min_ns = snap.min_us * 1000U;
      }
      dst.max_ns = std::max(dst.max_ns, snap.max_us * 1000U);
    }
  }
  return out;
}

struct NodeAccumulator {
  GraphNodeMetrics metrics;
  std::set<std::string> elements_seen;
  std::uint64_t total_ns = 0;
  std::uint64_t max_samples = 0;
};

void finalize_node_accumulator(NodeAccumulator& acc) {
  acc.metrics.latency.samples = acc.max_samples;
  acc.metrics.latency.total_ms = ms(acc.total_ns);
  if (acc.max_samples > 0) {
    acc.metrics.latency.avg_ms = ms(acc.total_ns) / static_cast<double>(acc.max_samples);
    if (acc.metrics.elements.size() == 1U) {
      acc.metrics.latency.min_ms = acc.metrics.elements.front().latency.min_ms;
      acc.metrics.latency.max_ms = acc.metrics.elements.front().latency.max_ms;
      acc.metrics.latency.min_max_available =
          acc.metrics.elements.front().latency.min_max_available;
    } else {
      // Summing per-element min/max is not a valid node min/max when a node expands to
      // multiple elements. Keep total/avg exact and mark min/max unavailable.
      acc.metrics.latency.min_ms = 0.0;
      acc.metrics.latency.max_ms = 0.0;
      acc.metrics.latency.min_max_available = false;
    }
  } else {
    acc.metrics.latency.min_max_available = false;
  }
}

using NodeAccumulators = std::map<std::pair<std::size_t, graph::NodeId>, NodeAccumulator>;

// The row of `runtime_node` in `segment_id`, made for the first of its nodes, which names it.
NodeAccumulator& node_row(NodeAccumulators& nodes, std::size_t segment_id,
                          graph::NodeId runtime_node, const std::string& label,
                          const std::string& kind) {
  NodeAccumulator& acc = nodes[{segment_id, runtime_node}];
  acc.metrics.pipeline_segment_id = segment_id;
  acc.metrics.runtime_node_id = runtime_node;
  acc.metrics.node_id = lowered_node_id(runtime_node);
  if (acc.metrics.label.empty()) {
    acc.metrics.label = label;
  }
  if (acc.metrics.kind.empty()) {
    acc.metrics.kind = kind;
  }
  return acc;
}

void add_element(NodeAccumulator& acc, const std::string& name,
                 const ElementTimingSnapshot& timing) {
  GraphElementMetrics element_metric;
  element_metric.name = name;
  element_metric.latency.samples = timing.samples;
  element_metric.latency.total_ms = ms(timing.total_ns);
  if (timing.samples > 0) {
    element_metric.latency.avg_ms = ms(timing.total_ns) / static_cast<double>(timing.samples);
    element_metric.latency.min_ms = ms(timing.min_ns);
    element_metric.latency.max_ms = ms(timing.max_ns);
  } else {
    element_metric.latency.min_max_available = false;
  }
  acc.metrics.elements.push_back(std::move(element_metric));
  acc.total_ns += timing.total_ns;
  acc.max_samples = std::max(acc.max_samples, timing.samples);
}

void add_node_report_to_accumulator(
    NodeAccumulators& nodes, std::size_t segment_id, graph::NodeId runtime_node,
    const std::string& label, const NodeReport& node_report,
    const std::unordered_map<std::string, ElementTimingSnapshot>& element_timings) {
  if (runtime_node == graph::kInvalidNode) {
    return;
  }
  NodeAccumulator& acc =
      node_row(nodes, segment_id, runtime_node, !label.empty() ? label : node_report.user_label,
               node_report.kind);
  for (const std::string& element : node_report.elements) {
    if (element.empty() || !acc.elements_seen.insert(element).second) {
      continue;
    }
    acc.metrics.element_names.push_back(element);
    auto it = element_timings.find(element);
    if (it == element_timings.end()) {
      continue;
    }
    add_element(acc, element, it->second);
  }
}

void collect_linear_node_metrics(const std::shared_ptr<const runtime::RunCore>& core,
                                 NodeAccumulators& nodes) {
  if (!core) {
    return;
  }
  const auto diag = core->pipeline.stream.diag_ctx();
  if (!diag) {
    return;
  }
  const auto element_timings = snapshot_element_timings(diag);
  constexpr std::size_t kLinearSegment = 0;
  for (const NodeReport& node_report : diag->node_reports) {
    const graph::NodeId runtime_node = node_report.index >= 0
                                           ? static_cast<graph::NodeId>(node_report.index)
                                           : graph::kInvalidNode;
    add_node_report_to_accumulator(nodes, kLinearSegment, runtime_node, node_report.user_label,
                                   node_report, element_timings);
  }
}

void collect_graph_node_metrics(const std::shared_ptr<const runtime::RunCore>& core,
                                NodeAccumulators& nodes) {
  if (!core || !core->graph_execution_) {
    return;
  }
  const runtime::ExecutionGraphRuntime& execution = core->graph_execution();
  for (const auto& pipe : execution.pipelines) {
    if (!pipe) {
      continue;
    }
    // A live child may already have closed its stream, nulling diag_ctx(); fall back to
    // the snapshot stop_graph() took.
    auto diag = pipe->run_core ? pipe->run_core->pipeline.stream.diag_ctx() : nullptr;
    if (!diag) {
      diag = pipe->retained_diag;
    }
    if (!diag) {
      continue;
    }
    const auto element_timings = snapshot_element_timings(diag);
    const std::size_t segment_id = pipe->seg.id;
    const auto& mapping = pipe->seg.materialized_node_attribution;
    for (const NodeReport& node_report : diag->node_reports) {
      if (node_report.index < 0 || static_cast<std::size_t>(node_report.index) >= mapping.size()) {
        continue;
      }
      const MaterializedNodeAttribution& attr =
          mapping[static_cast<std::size_t>(node_report.index)];
      if (attr.role != MaterializedNodeAttribution::Role::SegmentNode) {
        continue;
      }
      std::string label;
      if (attr.runtime_node < execution.node_labels.size()) {
        label = execution.node_labels[attr.runtime_node];
      }
      add_node_report_to_accumulator(nodes, segment_id, attr.runtime_node, label, node_report,
                                     element_timings);
    }
  }
}

void attach_public_node_ids(const runtime::ExecutionGraphPlan& plan,
                            NodeAccumulators& accumulators) {
  std::unordered_map<graph::NodeId, std::vector<std::string>> public_ids_by_runtime;
  for (const auto& node : plan.public_nodes) {
    if (node.runtime_node == graph::kInvalidNode) {
      continue;
    }
    public_ids_by_runtime[node.runtime_node].push_back("p" + std::to_string(node.id));
  }

  for (auto& kv : accumulators) {
    const graph::NodeId runtime_node = kv.first.second;
    auto it = public_ids_by_runtime.find(runtime_node);
    if (it == public_ids_by_runtime.end()) {
      continue;
    }
    kv.second.metrics.public_node_ids = it->second;
  }
}

// Adds an operator's work to its node's row.
void add_node_time(NodeAccumulator& acc, const runtime::DataflowNodeTime& time) {
  // A second operator of the node that does the same work: "dequantization 2".
  std::string name = time.work;
  for (int n = 2; !acc.elements_seen.insert(name).second; ++n) {
    name = std::string(time.work) + " " + std::to_string(n);
  }
  acc.metrics.element_names.push_back(name);
  add_element(acc, name, {time.samples, time.total_ns, time.min_ns, time.max_ns});
}

// The rows of a Run on the Dataflow backend: those of GStreamer's Run of the same Graph, from the
// same plan (RunCore::graph_export_plan_), with what each node's operators worked. A node that no
// operator works for (an Input, an Output, a Queue) has a row without elements.
void collect_dataflow_node_metrics(const runtime::RunCore& core, NodeAccumulators& nodes) {
  const std::vector<runtime::DataflowNodeTime> times = core.dataflow_->node_times();
  const runtime::ExecutionGraphPlan* const plan = core.graph_export_plan_.get();
  if (!plan) { // a Graph that GStreamer does not build: a row per node that has work
    for (const runtime::DataflowNodeTime& time : times) {
      NodeAccumulator& acc = node_row(nodes, 0, static_cast<graph::NodeId>(time.vertex),
                                      time.node->user_label(), time.node->kind());
      acc.metrics.public_node_ids = {"p" + std::to_string(time.vertex)};
      add_node_time(acc, time);
    }
    return;
  }
  const bool one_segment = runtime::runs_as_one_segment(*plan, core.dataflow_->sync());
  std::unordered_map<graph::NodeId, NodeAccumulator*> rows;
  for (const runtime::PipelineSegmentPlan& segment : plan->pipeline_segments) {
    if (segment.boundary.direct_graph_source || segment.boundary.direct_graph_sink) {
      continue; // an Input or an Output alone: GStreamer runs no pipeline for it
    }
    for (std::size_t i = 0; i < segment.nodes.size(); ++i) {
      const graph::NodeId id = one_segment
                                   ? static_cast<graph::NodeId>(i)
                                   : runtime::attributed_runtime_node_for_segment_node(segment, i);
      if (!segment.nodes[i] || id == graph::kInvalidNode) {
        continue;
      }
      std::string label = segment.nodes[i]->user_label();
      if (!one_segment && id < plan->node_labels.size() && !plan->node_labels[id].empty()) {
        label = plan->node_labels[id];
      }
      rows.try_emplace(id, &node_row(nodes, segment.id, id, label, segment.nodes[i]->kind()));
    }
  }
  if (!one_segment) {
    attach_public_node_ids(*plan, nodes);
  }
  for (const runtime::DataflowNodeTime& time : times) {
    const auto row = rows.find(one_segment ? static_cast<graph::NodeId>(time.vertex)
                                           : plan->public_nodes[time.vertex].runtime_node);
    if (row != rows.end()) {
      add_node_time(*row->second, time);
    }
  }
}

} // namespace

GraphMetricsReport build_graph_metrics_report_run_lifetime(const Run& run,
                                                           const GraphMetricsOptions& opt) {
  return build_graph_metrics_report_run_lifetime(run_internal::core(run), opt);
}

GraphMetricsReport
build_graph_metrics_report_run_lifetime(const std::shared_ptr<const runtime::RunCore>& core,
                                        const GraphMetricsOptions& opt) {
  GraphMetricsReport out;
  const RunStats stats = core ? core->stats() : RunStats{};
  out.graph_metrics.counters.inputs_enqueued = stats.inputs_enqueued;
  out.graph_metrics.counters.inputs_dropped = stats.inputs_dropped;
  out.graph_metrics.counters.inputs_pushed = stats.inputs_pushed;
  out.graph_metrics.counters.outputs_ready = stats.outputs_ready;
  out.graph_metrics.counters.outputs_pulled = stats.outputs_pulled;
  out.graph_metrics.counters.outputs_dropped = stats.outputs_dropped;
  if (opt.include_power) {
    out.graph_metrics.power =
        (core && core->power_monitor) ? core->power_monitor->summary() : PowerSummary{};
  }
  if (core) {
    std::chrono::steady_clock::time_point start;
    std::chrono::steady_clock::time_point end;
    {
      std::lock_guard<std::mutex> lock(core->latency_mu);
      start = core->created_at;
      if (core->pull_timing_init) {
        end = core->last_pull_at;
      } else if (core->output_timing_init) {
        end = core->last_output_at;
      } else {
        end = std::chrono::steady_clock::now();
      }
    }
    if (start != std::chrono::steady_clock::time_point{} && end > start) {
      out.graph_metrics.elapsed_seconds = std::chrono::duration<double>(end - start).count();
      if (out.graph_metrics.elapsed_seconds > 0.0) {
        out.graph_metrics.throughput_fps =
            static_cast<double>(out.graph_metrics.counters.outputs_pulled) /
            out.graph_metrics.elapsed_seconds;
      }
    }
  }

  NodeAccumulators accumulators;
  if (core && core->dataflow_) {
    collect_dataflow_node_metrics(*core, accumulators);
    out.latency_semantics = runtime::kDataflowLatencySemantics;
  } else if (core && core->graph_execution_) {
    collect_graph_node_metrics(core, accumulators);
    attach_public_node_ids(core->graph_execution().plan, accumulators);
  } else {
    collect_linear_node_metrics(core, accumulators);
  }

  out.node_metrics.reserve(accumulators.size());
  for (auto& kv : accumulators) {
    finalize_node_accumulator(kv.second);
    out.node_metrics.push_back(std::move(kv.second.metrics));
  }
  return out;
}

} // namespace simaai::neat
