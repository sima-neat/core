#include "EdgeMetrics.h"

#include "pipeline/runtime/ExecutionGraphRuntime.h"
#include "pipeline/runtime/RunCore.h"
#include "pipeline/runtime/SortedPercentile.h"

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>

namespace simaai::neat::pipeline_internal {
namespace {

template <typename T> T delta_floor(T before, T after) {
  return after >= before ? after - before : after;
}

double us_to_ms(std::uint64_t us) {
  return static_cast<double>(us) / 1000.0;
}
double ns_to_ms(std::uint64_t ns) {
  return static_cast<double>(ns) / 1000000.0;
}

using PadKey = std::tuple<std::string, std::string, bool>;

PadKey key_for(const RunElementPadTimingStats& s) {
  return {s.element_name, s.pad_name, s.is_sink};
}

std::string pad_edge_id(const RunElementPadTimingStats& s) {
  return s.element_name + ":" + s.pad_name + (s.is_sink ? ":sink" : ":src");
}

void append_pad_metric(const RunElementPadTimingStats& before,
                       const RunElementPadTimingStats& after,
                       std::vector<MeasureEdgeLatency>* out) {
  const std::uint64_t samples = delta_floor(before.samples, after.samples);
  const std::uint64_t queue_samples =
      delta_floor(before.queue_wait_samples, after.queue_wait_samples);
  const std::uint64_t queue_total_us =
      delta_floor(before.queue_wait_total_us, after.queue_wait_total_us);
  if (samples == 0 && queue_samples == 0 && queue_total_us == 0) {
    return;
  }
  // Inter-arrival is cadence, not transport latency.  The edge table should show
  // upstream src departure -> downstream sink arrival.  Src pad probes stamp that departure on the
  // buffer; sink pad probes aggregate it as queue_wait_*.
  if (!after.is_sink || queue_samples == 0) {
    return;
  }

  MeasureEdgeLatency metric;
  metric.from_element_name = after.transport_from_element_name;
  metric.to_element_name = !after.transport_to_element_name.empty()
                               ? after.transport_to_element_name
                               : after.element_name;
  metric.edge_id =
      (!metric.from_element_name.empty() && !metric.to_element_name.empty())
          ? metric.from_element_name + "->" + metric.to_element_name + ":" + after.pad_name
          : pad_edge_id(after);
  metric.name = (!metric.from_element_name.empty() && !metric.to_element_name.empty())
                    ? metric.from_element_name + " -> " + metric.to_element_name
                    : after.element_name + "/" + after.pad_name;
  metric.source = "diagnostics";
  metric.timing_semantics = "edge_transport";
  metric.attribution_source = "src_depart_to_sink_arrival";
  metric.samples = queue_samples;
  metric.total_ms = us_to_ms(queue_total_us);
  metric.avg_ms = metric.samples > 0 ? metric.total_ms / static_cast<double>(metric.samples) : 0.0;
  metric.reliable = false;
  out->push_back(std::move(metric));
}

void append_boundary_metric(const BoundaryFlowStats& before, const BoundaryFlowStats& after,
                            std::vector<MeasureEdgeLatency>* out) {
  const std::uint64_t in_delta = delta_floor(before.in_buffers, after.in_buffers);
  const std::uint64_t out_delta = delta_floor(before.out_buffers, after.out_buffers);
  if (in_delta == 0 && out_delta == 0) {
    return;
  }

  MeasureEdgeLatency metric;
  metric.edge_id = after.boundary_name;
  metric.name = after.boundary_name;
  metric.from_runtime_node_id = after.after_node_index;
  metric.to_runtime_node_id = after.before_node_index;
  metric.from_node_id =
      after.after_node_index >= 0 ? "n" + std::to_string(after.after_node_index) : "";
  metric.to_node_id =
      after.before_node_index >= 0 ? "n" + std::to_string(after.before_node_index) : "";
  metric.source = "diagnostics";
  metric.timing_semantics = "boundary_flow";
  metric.attribution_source = "graph_boundary";
  metric.samples = std::max(in_delta, out_delta);
  metric.reliable = false;
  out->push_back(std::move(metric));
}

std::string runtime_node_name(graph::NodeId node) {
  return node == graph::kInvalidNode ? std::string() : "n" + std::to_string(node);
}

std::string port_suffix(const runtime::ExecutionGraphPlan& plan, graph::PortId from_port,
                        graph::PortId to_port) {
  auto port_name = [&](graph::PortId port) -> std::string {
    if (port == graph::kInvalidPort || port >= plan.port_names.size()) {
      return {};
    }
    return plan.port_names[port];
  };
  const std::string from = port_name(from_port);
  const std::string to = port_name(to_port);
  if (from.empty() && to.empty()) {
    return {};
  }
  return "[" + (from.empty() ? "-" : from) + "->" + (to.empty() ? "-" : to) + "]";
}

template <class Fn> void for_each_graph_queue(const runtime::RunCore& core, Fn visit) {
  if (!core.graph_execution_) {
    return;
  }
  const auto& execution = core.graph_execution();
  for (const auto& pipe : execution.pipelines) {
    if (pipe && pipe->transport.input_queue) {
      visit(*pipe->transport.input_queue);
    }
  }
  for (const auto& stage : execution.stages) {
    if (stage) {
      visit(stage->inbox);
    }
  }
  for (const auto& [node, queue] : execution.sinks) {
    if (queue) {
      visit(*queue);
    }
  }
}

std::vector<std::size_t> incoming_edges_for_node(const runtime::ExecutionGraphPlan& plan,
                                                 graph::NodeId node) {
  std::vector<std::size_t> out;
  for (std::size_t i = 0; i < plan.edges.size(); ++i) {
    if (plan.edges[i].to == node) {
      out.push_back(i);
    }
  }
  return out;
}

} // namespace

std::vector<MeasureEdgeLatency> build_edge_latency_from_diag_delta(const RunDiagSnapshot& before,
                                                                   const RunDiagSnapshot& after) {
  std::vector<MeasureEdgeLatency> out;

  std::map<PadKey, RunElementPadTimingStats> before_pad;
  for (const RunElementPadTimingStats& s : before.element_pad_timings) {
    before_pad[key_for(s)] = s;
  }
  for (const RunElementPadTimingStats& s : after.element_pad_timings) {
    const auto it = before_pad.find(key_for(s));
    append_pad_metric(it == before_pad.end() ? RunElementPadTimingStats{} : it->second, s, &out);
  }

  std::map<std::string, BoundaryFlowStats> before_boundaries;
  for (const BoundaryFlowStats& s : before.boundaries) {
    before_boundaries[s.boundary_name] = s;
  }
  for (const BoundaryFlowStats& s : after.boundaries) {
    const auto it = before_boundaries.find(s.boundary_name);
    append_boundary_metric(it == before_boundaries.end() ? BoundaryFlowStats{} : it->second, s,
                           &out);
  }
  return out;
}

EdgeLatencyAvailability edge_latency_availability(const MeasureEdgeLatency& edge) {
  if (edge.source == "lttng") {
    return {true, true, true, "measured_window_sample_max"};
  }
  if (edge.source == "diagnostics" && edge.timing_semantics == "queue_residence") {
    return {true, true, edge.reliable, "measured_window_sample_max"};
  }
  return {.average = edge.timing_semantics != "boundary_flow"};
}

void prepare_graph_queue_timing(
    const runtime::RunCore& core,
    const std::shared_ptr<const graph::runtime::QueueTimingEpoch>& epoch, bool collect_residence) {
  for_each_graph_queue(core, [&](auto& queue) { queue.attach_timing(epoch, collect_residence); });
}

void discard_graph_queue_timing(const runtime::RunCore& core,
                                const graph::runtime::QueueTimingEpoch& epoch) {
  for_each_graph_queue(core, [&](auto& queue) { (void)queue.detach_timing(epoch); });
}

void summarize_queue_residence(graph::runtime::QueueResidenceWindow& window,
                               MeasureEdgeLatency& row, std::vector<std::string>& warnings) {
  row.source = "diagnostics";
  row.timing_semantics = "queue_residence";
  row.samples = window.count;
  row.total_ms = ns_to_ms(window.total_ns);
  row.avg_ms = row.samples > 0 ? row.total_ms / static_cast<double>(row.samples) : 0.0;
  row.min_ms = ns_to_ms(window.min_ns);
  row.max_ms = ns_to_ms(window.max_ns);
  row.reliable = row.samples == window.samples_ns.size();
  if (row.reliable) {
    std::sort(window.samples_ns.begin(), window.samples_ns.end());
    row.p50_ms = sorted_percentile(window.samples_ns, 0.50) / 1000000.0;
    row.p95_ms = sorted_percentile(window.samples_ns, 0.95) / 1000000.0;
  } else {
    row.p50_ms = 0.0;
    row.p95_ms = 0.0;
    warnings.push_back("Edge latency percentiles unavailable for " + row.edge_id +
                       ": sample capacity exceeded. Count, total, average, minimum, and maximum "
                       "remain exact.");
  }
}

std::vector<MeasureEdgeLatency>
finish_graph_queue_timing(const runtime::RunCore& core,
                          const graph::runtime::QueueTimingEpoch& epoch,
                          std::vector<std::string>& warnings) {
  std::vector<MeasureEdgeLatency> out;
  if (!core.graph_execution_) {
    return out;
  }
  const auto& execution = core.graph_execution();
  const auto& plan = execution.plan;

  const auto append = [&](auto& queue, const auto& incoming, const char* kind,
                          std::string fallback_id, std::string fallback_name, graph::NodeId to) {
    auto window = queue.detach_timing(epoch);
    if (!window || !window->count) {
      return;
    }
    MeasureEdgeLatency row;
    graph::NodeId from = graph::kInvalidNode;
    if (incoming.size() == 1U && incoming.front() < plan.edges.size()) {
      const auto& edge = plan.edges[incoming.front()];
      from = edge.from;
      to = edge.to;
      row.edge_id = "e" + std::to_string(incoming.front());
      row.name = runtime_node_name(from) + "->" + runtime_node_name(to) +
                 port_suffix(plan, edge.from_port, edge.to_port);
    } else {
      row.edge_id = std::move(fallback_id);
      row.name = std::move(fallback_name);
    }
    row.from_node_id = runtime_node_name(from);
    row.to_node_id = runtime_node_name(to);
    row.from_runtime_node_id = from == graph::kInvalidNode ? -1 : static_cast<std::int32_t>(from);
    row.to_runtime_node_id = to == graph::kInvalidNode ? -1 : static_cast<std::int32_t>(to);
    row.attribution_source = kind;
    summarize_queue_residence(*window, row, warnings);
    out.push_back(std::move(row));
  };

  for (const auto& pipe : execution.pipelines) {
    if (pipe && pipe->transport.input_queue) {
      const auto to = pipe->seg.node_ids.empty() ? graph::kInvalidNode : pipe->seg.node_ids.front();
      const auto id = std::to_string(pipe->seg.id);
      append(*pipe->transport.input_queue, pipe->seg.input_edges, "pipeline_input_queue",
             "seg" + id + ":input_queue", "segment " + id + " input queue", to);
    }
  }
  for (std::size_t i = 0; i < execution.stages.size(); ++i) {
    const auto& stage = execution.stages[i];
    if (stage) {
      const auto id = std::to_string(stage->node_id);
      append(stage->inbox, incoming_edges_for_node(plan, stage->node_id), "stage_mailbox",
             "stage" + id + ":mailbox:" + std::to_string(i),
             "stage " + runtime_node_name(stage->node_id) + " mailbox", stage->node_id);
    }
  }
  for (const auto& [sink_node, queue] : execution.sinks) {
    if (queue) {
      append(*queue, incoming_edges_for_node(plan, sink_node), "graph_sink_queue",
             "sink" + std::to_string(sink_node) + ":queue",
             "sink " + runtime_node_name(sink_node) + " queue", sink_node);
    }
  }
  return out;
}

void attribute_edge_latency_to_nodes(const std::vector<GraphNodeMetrics>& nodes,
                                     std::vector<MeasureEdgeLatency>* edge_metrics,
                                     std::vector<MeasureEdgeLatency>* unattributed) {
  auto map_one = [&](std::vector<MeasureEdgeLatency>* metrics) {
    if (!metrics) {
      return;
    }

    std::unordered_map<std::string, const GraphNodeMetrics*> by_element;
    for (const GraphNodeMetrics& node : nodes) {
      for (const std::string& element : node.element_names) {
        if (!element.empty()) {
          by_element[element] = &node;
        }
      }
      for (const GraphElementMetrics& element : node.elements) {
        if (!element.name.empty()) {
          by_element[element.name] = &node;
        }
      }
    }

    for (MeasureEdgeLatency& edge : *metrics) {
      bool mapped_from = edge.from_runtime_node_id >= 0 || edge.from_element_name.empty();
      bool mapped_to = edge.to_runtime_node_id >= 0 || edge.to_element_name.empty();

      if (edge.from_runtime_node_id < 0 && !edge.from_element_name.empty()) {
        const auto it = by_element.find(edge.from_element_name);
        if (it != by_element.end() && it->second) {
          edge.from_runtime_node_id = static_cast<std::int32_t>(it->second->runtime_node_id);
          edge.from_node_id = it->second->node_id;
          mapped_from = true;
        }
      }
      if (edge.to_runtime_node_id < 0 && !edge.to_element_name.empty()) {
        const auto it = by_element.find(edge.to_element_name);
        if (it != by_element.end() && it->second) {
          edge.to_runtime_node_id = static_cast<std::int32_t>(it->second->runtime_node_id);
          edge.to_node_id = it->second->node_id;
          mapped_to = true;
        }
      }
      if ((!mapped_from || !mapped_to) && edge.mapping_error.empty()) {
        edge.mapping_error = "edge endpoint element did not match exported node metrics";
      }
      if (!edge.from_node_id.empty() && !edge.to_node_id.empty() &&
          edge.timing_semantics == "edge_transport") {
        edge.name = edge.from_node_id + " -> " + edge.to_node_id;
      }
    }
  };

  map_one(edge_metrics);
  map_one(unattributed);
}

} // namespace simaai::neat::pipeline_internal
