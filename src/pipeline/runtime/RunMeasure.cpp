#include "pipeline/internal/InputPublicationMeasurement.h"
#include "pipeline/Run.h"
#include "EdgeMetrics.h"
#include "LttngMetricsCollector.h"
#include "PathTimingBuilder.h"
#include "RunInternal.h"
#include "SortedPercentile.h"
#include "TraceAttribution.h"
#include "gst/TraceIdentity.h"
#include "pipeline/GraphMetrics.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace simaai::neat {
namespace {

using Clock = std::chrono::steady_clock;
// Cold measurement generation; never used as graph/run identity or touched per frame.
std::atomic<std::uint64_t> next_measurement_epoch{1};

std::vector<MeasurePluginLatencyWithPercentiles>
zip_plugin_percentiles(const std::vector<MeasurePluginLatency>& metrics,
                       const std::vector<MeasurePluginLatencyPercentiles>& percentiles) {
  if (metrics.size() != percentiles.size()) {
    throw std::logic_error("plugin latency percentile sidecars do not align with timing rows");
  }
  std::vector<MeasurePluginLatencyWithPercentiles> rows;
  rows.reserve(metrics.size());
  for (std::size_t index = 0; index < metrics.size(); ++index) {
    rows.push_back({metrics[index], percentiles[index]});
  }
  return rows;
}

RunStats delta_counters(const RunStats& before, const RunStats& after) {
  RunStats out;
  out.inputs_enqueued = after.inputs_enqueued >= before.inputs_enqueued
                            ? after.inputs_enqueued - before.inputs_enqueued
                            : 0;
  out.inputs_dropped = after.inputs_dropped >= before.inputs_dropped
                           ? after.inputs_dropped - before.inputs_dropped
                           : 0;
  out.inputs_pushed =
      after.inputs_pushed >= before.inputs_pushed ? after.inputs_pushed - before.inputs_pushed : 0;
  out.outputs_ready =
      after.outputs_ready >= before.outputs_ready ? after.outputs_ready - before.outputs_ready : 0;
  out.outputs_pulled = after.outputs_pulled >= before.outputs_pulled
                           ? after.outputs_pulled - before.outputs_pulled
                           : 0;
  out.outputs_dropped = after.outputs_dropped >= before.outputs_dropped
                            ? after.outputs_dropped - before.outputs_dropped
                            : 0;
  return out;
}

void populate_measurement_totals(MeasureReport& report, const MeasureOptions& options,
                                 const RunStats& measured, double elapsed_s) {
  report.options = options;
  if (report.options.logical_batch_size <= 0)
    report.options.logical_batch_size = 1;
  report.counters.inputs_enqueued = measured.inputs_enqueued;
  report.counters.inputs_pushed = measured.inputs_pushed;
  report.counters.outputs_ready = measured.outputs_ready;
  report.counters.outputs_pulled = measured.outputs_pulled;
  report.counters.inputs_dropped = measured.inputs_dropped;
  report.counters.outputs_dropped = measured.outputs_dropped;
  report.outputs = static_cast<std::size_t>(measured.outputs_pulled);
  report.elapsed_s = elapsed_s;
  report.throughput_batches_per_s =
      report.elapsed_s > 0.0 ? static_cast<double>(report.outputs) / report.elapsed_s : 0.0;
  report.throughput_inferences_per_s =
      report.throughput_batches_per_s * static_cast<double>(report.options.logical_batch_size);
}

MeasureInputStats delta_input_stats(const InputStreamStats& before, const InputStreamStats& after) {
  const auto delta = [](std::uint64_t b, std::uint64_t a) -> std::uint64_t {
    return a >= b ? a - b : 0;
  };
  const auto delta_avg = [](double before_avg, std::uint64_t before_count, double after_avg,
                            std::uint64_t after_count, std::uint64_t delta_count) -> double {
    if (delta_count == 0) {
      return 0.0;
    }
    const double before_total = before_avg * static_cast<double>(before_count);
    const double after_total = after_avg * static_cast<double>(after_count);
    if (after_total < before_total) {
      return after_avg;
    }
    return (after_total - before_total) / static_cast<double>(delta_count);
  };

  MeasureInputStats out;
  out.push_count = delta(before.push_count, after.push_count);
  out.push_failures = delta(before.push_failures, after.push_failures);
  out.pull_count = delta(before.pull_count, after.pull_count);
  out.poll_count = delta(before.poll_count, after.poll_count);
  out.dropped_frames = delta(before.dropped_frames, after.dropped_frames);
  out.renegotiations = delta(before.renegotiations, after.renegotiations);
  out.alloc_grows = delta(before.alloc_grows, after.alloc_grows);
  out.growth_blocked = delta(before.growth_blocked, after.growth_blocked);
  out.renegotiation_blocked = delta(before.renegotiation_blocked, after.renegotiation_blocked);
  out.avg_alloc_us = delta_avg(before.avg_alloc_us, before.push_count, after.avg_alloc_us,
                               after.push_count, out.push_count);
  out.avg_map_us = delta_avg(before.avg_map_us, before.push_count, after.avg_map_us,
                             after.push_count, out.push_count);
  out.avg_copy_us = delta_avg(before.avg_copy_us, before.push_count, after.avg_copy_us,
                              after.push_count, out.push_count);
  out.avg_push_us = delta_avg(before.avg_push_us, before.push_count, after.avg_push_us,
                              after.push_count, out.push_count);
  out.avg_pull_wait_us = delta_avg(before.avg_pull_wait_us, before.pull_count,
                                   after.avg_pull_wait_us, after.pull_count, out.pull_count);
  out.avg_decode_us = delta_avg(before.avg_decode_us, before.pull_count, after.avg_decode_us,
                                after.pull_count, out.pull_count);
  return out;
}

MeasureLatencyStats summarize_samples(std::vector<double> samples) {
  MeasureLatencyStats out;
  out.count = samples.size();
  if (samples.empty())
    return out;

  const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
  out.avg_ms = sum / static_cast<double>(samples.size());
  std::sort(samples.begin(), samples.end());

  out.p50_ms = pipeline_internal::sorted_percentile(samples, 0.50);
  out.p90_ms = pipeline_internal::sorted_percentile(samples, 0.90);
  out.p95_ms = pipeline_internal::sorted_percentile(samples, 0.95);
  out.p99_ms = pipeline_internal::sorted_percentile(samples, 0.99);
  out.max_ms = samples.back();
  return out;
}

void validate_options(const MeasureOptions& opt) {
  if (opt.duration_ms <= 0)
    throw std::runtime_error("MeasureOptions::duration_ms must be > 0");
  if (opt.warmup_ms < 0)
    throw std::runtime_error("MeasureOptions::warmup_ms must be >= 0");
  if (opt.timeout_ms <= 0)
    throw std::runtime_error("MeasureOptions::timeout_ms must be > 0");
}

MetricsTraceSource apply_metrics_trace_env(MetricsTraceSource source) {
  // Explicit API options must win.  The env knob is retained only as a legacy default override for
  // callers that intentionally leave the source at Auto.
  if (source != MetricsTraceSource::Auto) {
    return source;
  }
  const char* env = std::getenv("SIMA_NEAT_METRICS_TRACE_SOURCE");
  if (!env || !*env) {
    return source;
  }
  std::string value(env);
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (value == "off") {
    return MetricsTraceSource::Off;
  }
  if (value == "lttng") {
    return MetricsTraceSource::Lttng;
  }
  return MetricsTraceSource::Auto;
}

bool trace_source_requests_lttng(MetricsTraceSource source) {
  return source == MetricsTraceSource::Auto || source == MetricsTraceSource::Lttng;
}

pipeline_internal::InternalMetricsTraceOptions make_lttng_options(const MeasureOptions& opt,
                                                                  bool enable_message_events) {
  pipeline_internal::InternalMetricsTraceOptions out;
  out.trace_dir = opt.metrics_trace_dir;
  out.retain_trace = opt.retain_metrics_trace;
  out.enable_message_events = enable_message_events;
  out.enable_pipeline_fallback = true;
  if (const char* retain = std::getenv("SIMA_NEAT_METRICS_RETAIN_TRACE")) {
    out.retain_trace = std::string(retain) == "1" || std::string(retain) == "true";
  }
  if (const char* dir = std::getenv("SIMA_NEAT_METRICS_TRACE_DIR")) {
    if (*dir) {
      out.trace_dir = dir;
    }
  }
  if (const char* remote = std::getenv("SIMA_NEAT_LTTNG_ENABLE_REMOTE_CORE")) {
    out.enable_remote_core_debug = std::string(remote) == "1" || std::string(remote) == "true";
  }
  return out;
}

pipeline_internal::TraceIdentityContext
trace_identity_for_core(const std::shared_ptr<const runtime::RunCore>& core) {
  pipeline_internal::TraceIdentityContext ctx;
  if (core) {
    ctx.run_id_hash = pipeline_internal::stable_trace_hash(core->run_id);
    if (core->graph_execution_) {
      const auto& plan = core->graph_execution().plan;
      ctx.graph_id_hash = pipeline_internal::stable_trace_hash(
          std::to_string(plan.public_graph_id) + ":" + std::to_string(plan.public_graph_version));
    } else {
      ctx.graph_id_hash = ctx.run_id_hash;
    }
  }
  return ctx;
}

void print_latency_row(std::ostream& os, const char* name, const MeasureLatencyStats& s) {
  os << std::left << std::setw(28) << name << std::right << std::setw(9) << s.count << std::setw(11)
     << s.avg_ms << std::setw(11) << s.p50_ms << std::setw(11) << s.p90_ms << std::setw(11)
     << s.p95_ms << std::setw(11) << s.p99_ms << std::setw(11) << s.max_ms << "\n";
}

void print_path_row(std::ostream& os, const std::string& item, const std::string& stream,
                    const std::string& semantics, const MeasurePathStat& stat) {
  os << std::left << std::setw(26) << item.substr(0, 25) << std::setw(14)
     << (stream.empty() ? "-" : stream).substr(0, 13) << std::setw(28)
     << (semantics.empty() ? "-" : semantics).substr(0, 27) << std::right << std::setw(9)
     << stat.samples << std::setw(11) << stat.avg_ms << std::setw(11) << stat.p50_ms
     << std::setw(11) << stat.p95_ms << std::setw(11) << stat.max_ms << std::setw(10)
     << (stat.reliable ? "yes" : "no") << "\n";
}

std::string join_strings(const std::vector<std::string>& values, const char* sep = ",") {
  std::ostringstream os;
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      os << sep;
    }
    os << values[i];
  }
  return os.str();
}

std::string node_display_name(const GraphNodeMetrics& node) {
  if (!node.public_node_ids.empty()) {
    return join_strings(node.public_node_ids);
  }
  if (!node.node_id.empty()) {
    return node.node_id;
  }
  if (node.runtime_node_id != kInvalidRuntimeNodeId) {
    return "n" + std::to_string(node.runtime_node_id);
  }
  return "-";
}

std::string node_label_or_kind(const GraphNodeMetrics& node) {
  if (!node.label.empty()) {
    return node.label;
  }
  if (!node.kind.empty()) {
    return node.kind;
  }
  return "-";
}

std::string plugin_node_display_name(const MeasurePluginLatency& plugin) {
  if (!plugin.public_node_ids.empty()) {
    return join_strings(plugin.public_node_ids);
  }
  if (plugin.public_node_id >= 0) {
    return "p" + std::to_string(plugin.public_node_id);
  }
  if (plugin.runtime_node_id >= 0) {
    return "n" + std::to_string(plugin.runtime_node_id);
  }
  return "-";
}

PowerMonitorOptions
measurement_power_options_for_core(const std::shared_ptr<const runtime::RunCore>& core) {
  if (!core) {
    return {};
  }
  if (core->graph_execution_) {
    return core->graph_options.power_monitor;
  }
  return core->opt.power_monitor;
}

NodeLatencySummary delta_latency_summary(const NodeLatencySummary& before,
                                         const NodeLatencySummary& after) {
  NodeLatencySummary out;
  out.samples = after.samples >= before.samples ? after.samples - before.samples : after.samples;
  out.total_ms =
      after.total_ms >= before.total_ms ? after.total_ms - before.total_ms : after.total_ms;
  out.avg_ms = out.samples > 0 ? out.total_ms / static_cast<double>(out.samples) : 0.0;
  // Cumulative min/max counters cannot be subtracted exactly. Leave these unset for
  // measured-window deltas until window-local min/max counters exist.
  out.min_ms = 0.0;
  out.max_ms = 0.0;
  out.min_max_available = false;
  return out;
}

std::vector<GraphNodeMetrics> delta_node_metrics(const GraphMetricsReport& before,
                                                 const GraphMetricsReport& after) {
  using NodeKey = std::pair<std::size_t, RuntimeNodeId>;
  std::map<NodeKey, GraphNodeMetrics> before_by_node;
  for (const GraphNodeMetrics& node : before.node_metrics) {
    before_by_node[{node.pipeline_segment_id, node.runtime_node_id}] = node;
  }

  std::vector<GraphNodeMetrics> out;
  out.reserve(after.node_metrics.size());
  for (const GraphNodeMetrics& after_node : after.node_metrics) {
    GraphNodeMetrics delta = after_node;
    const auto before_it =
        before_by_node.find({after_node.pipeline_segment_id, after_node.runtime_node_id});
    const GraphNodeMetrics* before_node =
        before_it == before_by_node.end() ? nullptr : &before_it->second;

    const NodeLatencySummary empty_latency;
    delta.latency = delta_latency_summary(before_node ? before_node->latency : empty_latency,
                                          after_node.latency);

    std::map<std::string, GraphElementMetrics> before_elements;
    if (before_node) {
      for (const GraphElementMetrics& element : before_node->elements) {
        before_elements[element.name] = element;
      }
    }
    delta.elements.clear();
    for (const GraphElementMetrics& after_element : after_node.elements) {
      GraphElementMetrics element_delta = after_element;
      const auto before_element = before_elements.find(after_element.name);
      if (before_element != before_elements.end()) {
        element_delta.latency =
            delta_latency_summary(before_element->second.latency, after_element.latency);
      } else {
        element_delta.latency = delta_latency_summary(empty_latency, after_element.latency);
      }
      delta.elements.push_back(std::move(element_delta));
    }

    if (delta.latency.samples > 0 || delta.latency.total_ms > 0.0 || !delta.element_names.empty() ||
        !delta.elements.empty()) {
      out.push_back(std::move(delta));
    }
  }
  return out;
}

} // namespace

struct runtime::MeasurementObservers {
  explicit MeasurementObservers(std::uint64_t epoch) : epoch(epoch) {}

  void disarm_queues() {
    if (queue_timing)
      queue_timing->active.store(false, std::memory_order_release);
  }

  void disarm_trace(const std::shared_ptr<RunCore>& core) noexcept {
    if (!std::exchange(trace_identity_applied, false))
      return;
    try {
      pipeline_internal::apply_lttng_trace_identity(core, {}, 0, 0, false);
    } catch (...) {
    }
  }

  void retire(const std::shared_ptr<RunCore>& core) {
    disarm_queues();
    disarm_trace(core);
    if (linear_input_measurement) {
      linear_input_measurement->discard(epoch);
      linear_input_measurement.reset();
    }
    if (queue_timing) {
      pipeline_internal::discard_graph_queue_timing(*core, *queue_timing);
      queue_timing.reset();
    }
    lttng_metrics.reset();
    if (power_monitor) {
      power_monitor->stop();
      power_monitor.reset();
    }
  }

  const std::uint64_t epoch;
  std::shared_ptr<graph::runtime::QueueTimingEpoch> queue_timing;
  std::shared_ptr<pipeline_internal::InputPublicationMeasurement> linear_input_measurement;
  std::unique_ptr<pipeline_internal::LttngMetricsCollector> lttng_metrics;
  bool trace_identity_applied = false;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  std::unique_ptr<PowerMonitor> power_monitor; // Deprecated MeasureOptions::include_power.
#pragma GCC diagnostic pop
};

struct MeasureScope::Impl {
  std::shared_ptr<runtime::RunCore> core;
  MeasureOptions options;
  RunStats before{};
  InputStreamStats before_input{};
  RunDiagSnapshot before_diag{};
  GraphMetricsReport before_graph_metrics{};
  std::shared_ptr<runtime::MeasurementObservers> observers;
  std::uint64_t before_graph_sample_timing_unkeyed = 0;
  std::uint64_t before_graph_sample_timing_misses = 0;
  Clock::time_point start{};
  std::uint64_t measurement_epoch = 0;
  bool window_started = false;
  ~Impl() {
    if (!core || stopped)
      return;
    std::lock_guard control(core->measurement_control_mu);
    if (window_started) {
      std::lock_guard<std::mutex> lock(core->latency_mu);
      if (core->measurement_epoch == measurement_epoch) {
        if (observers)
          observers->disarm_queues();
        core->measurement_observers.reset();
        core->measurement_active = false;
        core->measurement_output_timing_init = false;
        core->measurement_latencies_ms.clear();
        core->measurement_frame_gaps_ms.clear();
        core->measurement_graph_entries.clear();
        core->measurement_graph_pulls.clear();
      }
    }
    if (observers) {
      observers->retire(core);
    }
  }
  std::vector<std::string> trace_plugin_instances;
  std::vector<std::string> warnings;
  std::string plugin_latency_status = "off";
  std::string plugin_latency_source = "none";
  std::string message_latency_status = "off";
  std::string message_latency_source = "none";
  bool stopped = false;
  MeasureReport cached{};
  std::vector<MeasurePluginLatencyPercentiles> cached_plugin_percentiles;
  std::vector<MeasurePluginLatencyPercentiles> cached_plugin_percentiles_unattributed;
};

void MeasureScope::disable_lttng_trace_identity_noexcept(Impl* impl) {
  if (impl && impl->observers)
    impl->observers->disarm_trace(impl->core);
}

MeasureScope::MeasureScope(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MeasureScope::MeasureScope(MeasureScope&&) noexcept = default;
MeasureScope& MeasureScope::operator=(MeasureScope&&) noexcept = default;
MeasureScope::~MeasureScope() = default;

bool MeasureScope::stopped() const {
  return !impl_ || impl_->stopped;
}

MeasureReport MeasureScope::stop() {
  if (!impl_)
    throw std::runtime_error("MeasureScope::stop: invalid moved-from scope");
  const auto& core = impl_->core;
  std::lock_guard control(core->measurement_control_mu);
  if (impl_->stopped)
    return impl_->cached;

  auto end = Clock::now();
  auto* observers = impl_->observers.get();
  const bool graph = core->graph_execution_ != nullptr;
  bool owns_window = false;
  RunStats after = impl_->before;
  std::uint64_t graph_admission_ns = 0;
  std::uint64_t graph_timing_unkeyed = 0;
  std::uint64_t graph_timing_misses = 0;
  pipeline_internal::InputPublicationSnapshot linear_input_snapshot;
  std::vector<double> latency_samples;
  std::vector<double> frame_gap_samples;
  std::vector<runtime::GraphSampleTimingEvent> graph_entry_events;
  std::vector<runtime::GraphSampleTimingEvent> graph_pull_events;
  {
    std::lock_guard<std::mutex> lock(core->latency_mu);
    if (graph) {
      end = Clock::now();
    }
    owns_window = core->measurement_epoch == impl_->measurement_epoch;
    if (!owns_window && graph)
      after = core->counter_stats();
    if (owns_window && core->measurement_active) {
      if (observers)
        observers->disarm_queues();
      core->measurement_active = false;
      core->measurement_output_timing_init = false;
      if (graph) {
        after = core->counter_stats();
        graph_admission_ns = core->measurement_graph_admission_ns;
        latency_samples.swap(core->measurement_latencies_ms);
        frame_gap_samples.swap(core->measurement_frame_gaps_ms);
        graph_entry_events.swap(core->measurement_graph_entries);
        graph_pull_events.swap(core->measurement_graph_pulls);
      } else {
        latency_samples = core->measurement_latencies_ms;
        frame_gap_samples = core->measurement_frame_gaps_ms;
        core->measurement_latencies_ms.clear();
        core->measurement_frame_gaps_ms.clear();
      }
      const auto unkeyed = core->graph_sample_timing_unkeyed.load(std::memory_order_relaxed);
      const auto misses = core->graph_sample_timing_misses.load(std::memory_order_relaxed);
      graph_timing_unkeyed = unkeyed >= impl_->before_graph_sample_timing_unkeyed
                                 ? unkeyed - impl_->before_graph_sample_timing_unkeyed
                                 : unkeyed;
      graph_timing_misses = misses >= impl_->before_graph_sample_timing_misses
                                ? misses - impl_->before_graph_sample_timing_misses
                                : misses;
    }
  }
  if (!owns_window) {
    if (!graph)
      after = core->counter_stats();
    if (observers)
      observers->retire(core);
    populate_measurement_totals(impl_->cached, impl_->options, delta_counters(impl_->before, after),
                                std::chrono::duration<double>(end - impl_->start).count());
    impl_->cached.plugin_latency_status = "off";
    impl_->cached.plugin_latency_source = "none";
    impl_->cached.message_latency_status = "off";
    impl_->cached.message_latency_source = "none";
    impl_->cached.warnings = {"Measurement window was superseded by another measurement."};
    impl_->stopped = true;
    return impl_->cached;
  }

  // Close trace admission before collecting or processing the remaining snapshots.
  disable_lttng_trace_identity_noexcept(impl_.get());
  if (observers && observers->linear_input_measurement) {
    linear_input_snapshot = observers->linear_input_measurement->stop(impl_->measurement_epoch);
    observers->linear_input_measurement.reset();
  }
  MeasureReport report;
  report.warnings = impl_->warnings;
  report.graph_sample_timing_unkeyed = graph_timing_unkeyed;
  report.graph_sample_timing_misses = graph_timing_misses;
  if (!graph) {
    after = core->stats();
    report.input = delta_input_stats(impl_->before_input, core->input_stats());
  }
  const auto after_diag =
      impl_->options.include_edge_latency ? core->diag_snapshot() : RunDiagSnapshot{};
  const auto after_graph_metrics =
      build_graph_metrics_report_run_lifetime(core, GraphMetricsOptions{.include_power = false});
  if (impl_->options.include_power) {
    if (observers && observers->power_monitor) {
      observers->power_monitor->stop();
      report.power = observers->power_monitor->summary();
      observers->power_monitor.reset();
    } else if (core->power_monitor) {
      report.power = core->power_monitor->summary();
    }
  }
  std::string trace_stop_error;
  const bool trace_stopped = !observers || !observers->lttng_metrics ||
                             observers->lttng_metrics->stop_and_destroy(&trace_stop_error);
  std::vector<MeasureEdgeLatency> queue_edges;
  if (observers && observers->queue_timing) {
    if (impl_->options.include_edge_latency) {
      queue_edges = pipeline_internal::finish_graph_queue_timing(*core, *observers->queue_timing,
                                                                 report.warnings);
    } else {
      pipeline_internal::discard_graph_queue_timing(*core, *observers->queue_timing);
    }
    observers->queue_timing.reset();
  }

  const RunStats measured = delta_counters(impl_->before, after);
  std::vector<MeasurePluginLatencyPercentiles> plugin_percentiles;
  std::vector<MeasurePluginLatencyPercentiles> plugin_percentiles_unattributed;
  populate_measurement_totals(report, impl_->options, measured,
                              std::chrono::duration<double>(end - impl_->start).count());
  if (graph) {
    report.input.push_count = measured.inputs_pushed;
    if (report.input.push_count != 0U) {
      report.input.avg_push_us = static_cast<double>(graph_admission_ns) /
                                 (1000.0 * static_cast<double>(report.input.push_count));
    }
  }
  report.plugin_latency_status = impl_->plugin_latency_status;
  report.plugin_latency_source = impl_->plugin_latency_source;
  report.message_latency_status = impl_->message_latency_status;
  report.message_latency_source = impl_->message_latency_source;
  report.end_to_end = summarize_samples(std::move(latency_samples));
  report.frame_gap = summarize_samples(std::move(frame_gap_samples));
  report.latency_samples_collected = report.end_to_end.count > 0 || report.frame_gap.count > 0;
  report.node_metrics = delta_node_metrics(impl_->before_graph_metrics, after_graph_metrics);

  if (observers && observers->lttng_metrics) {
    auto& collector = observers->lttng_metrics;
    std::string err;
    if (!trace_stopped) {
      report.warnings.push_back("LTTng metrics stop/destroy failed: " + trace_stop_error);
      if (impl_->options.include_plugin_latency) {
        report.plugin_latency_status = "failed";
      }
      if (impl_->options.include_message_latency) {
        report.message_latency_status = "failed";
      }
    } else {
      pipeline_internal::PluginTraceSelection selection;
      selection.require_session_identity = true;
      selection.measurement_epoch = impl_->measurement_epoch;
      selection.plugin_instance_ids.insert(impl_->trace_plugin_instances.begin(),
                                           impl_->trace_plugin_instances.end());
      selection.require_sample_identity = true;
      // Entries, not pulls alone, define this measurement: a warmup frame can
      // finish during the window. Retain unpulled entries so early-stop spans
      // remain incomplete evidence rather than silently disappearing.
      for (const auto& entry : graph_entry_events) {
        pipeline_internal::PluginSampleKeyKind kind;
        switch (entry.key_kind) {
        case runtime::GraphSampleTimingKeyKind::OrigInputSeq:
          kind = pipeline_internal::PluginSampleKeyKind::OrigInputSeq;
          break;
        case runtime::GraphSampleTimingKeyKind::InputSeq:
          kind = pipeline_internal::PluginSampleKeyKind::InputSeq;
          break;
        case runtime::GraphSampleTimingKeyKind::FrameId:
          kind = pipeline_internal::PluginSampleKeyKind::FrameId;
          break;
        }
        pipeline_internal::add_measured_plugin_sample(&selection,
                                                      {entry.stream_id, kind, entry.key_value});
      }
      // The optimized linear path has no graph router events. Its measured
      // identities come from final appsrc metadata, before ownership handoff,
      // rather than from unstamped public Samples or inferred frame counters.
      for (const auto& entry : linear_input_snapshot.entries) {
        auto kind = pipeline_internal::PluginSampleKeyKind::OrigInputSeq;
        auto value = entry.original_sequence;
        if (value < 0) {
          kind = pipeline_internal::PluginSampleKeyKind::InputSeq;
          value = entry.input_sequence;
        }
        if (value < 0) {
          kind = pipeline_internal::PluginSampleKeyKind::FrameId;
          value = entry.frame_id;
        }
        if (value >= 0)
          pipeline_internal::add_measured_plugin_sample(&selection, {entry.stream_id, kind, value});
      }
      pipeline_internal::LttngParseResult parsed = collector->parse(selection, &err);
      if (!parsed.parsed) {
        report.warnings.push_back("LTTng metrics parse failed: " + err);
        collector->retain_trace_for_debug();
        report.metrics_trace_dir = collector->trace_dir();
        if (impl_->options.include_plugin_latency) {
          report.plugin_latency_status = "failed";
        }
        if (impl_->options.include_message_latency) {
          report.message_latency_status = "failed";
        }
      } else {
        report.plugin_latency = std::move(parsed.plugin_metrics);
        plugin_percentiles = std::move(parsed.plugin_metric_percentiles);
        report.plugin_latency_unattributed = std::move(parsed.plugin_metrics_unattributed);
        plugin_percentiles_unattributed = std::move(parsed.plugin_metric_percentiles_unattributed);
        report.edge_latency.insert(report.edge_latency.end(),
                                   std::make_move_iterator(parsed.edge_metrics.begin()),
                                   std::make_move_iterator(parsed.edge_metrics.end()));
        report.edge_latency_unattributed.insert(
            report.edge_latency_unattributed.end(),
            std::make_move_iterator(parsed.edge_metrics_unattributed.begin()),
            std::make_move_iterator(parsed.edge_metrics_unattributed.end()));
        for (auto& warning : parsed.warnings) {
          report.warnings.push_back(std::move(warning));
        }
        if (impl_->options.include_message_latency && impl_->core &&
            impl_->core->graph_execution_) {
          report.path_timing = runtime::build_path_timing(
              impl_->core->graph_execution_->plan, parsed, graph_entry_events, graph_pull_events);
        }
        if (parsed.trace_loss_detected) {
          report.trace_loss_detected = true;
          report.warnings.push_back(
              "LTTng trace loss detected; plugin/edge latencies may be incomplete");
        }
        if (collector->retained()) {
          report.metrics_trace_dir = parsed.trace_dir;
        }
        if (impl_->options.include_plugin_latency && report.plugin_latency.empty() &&
            report.plugin_latency_unattributed.empty()) {
          report.plugin_latency_status = "unavailable";
          report.warnings.push_back(
              "LTTng plugin latency collected no selected complete plugin spans; verify session "
              "identity, measured input correlation and the installed trace-capable provider");
        }
        if (impl_->options.include_message_latency && parsed.raw_edge_spans.empty() &&
            parsed.raw_graph_events.empty()) {
          report.message_latency_status = "unavailable";
          report.warnings.push_back(
              "LTTng message latency requested but no sima_neat_edge:message spans were collected");
        } else if (impl_->options.include_message_latency && parsed.raw_edge_spans.empty()) {
          report.warnings.push_back(
              "LTTng message latency collected graph lifecycle events but no edge transport spans");
        }
      }
    }
    if (linear_input_snapshot.failed) {
      report.plugin_latency_status = "failed";
      report.warnings.push_back("Linear input publication identity observation failed");
      collector->retain_trace_for_debug();
      report.metrics_trace_dir = collector->trace_dir();
    }
    collector.reset();
  }

  if (impl_->options.include_edge_latency) {
    auto diag_edges =
        pipeline_internal::build_edge_latency_from_diag_delta(impl_->before_diag, after_diag);
    report.edge_latency.insert(report.edge_latency.end(),
                               std::make_move_iterator(diag_edges.begin()),
                               std::make_move_iterator(diag_edges.end()));
    report.edge_latency.insert(report.edge_latency.end(),
                               std::make_move_iterator(queue_edges.begin()),
                               std::make_move_iterator(queue_edges.end()));
    if (!report.edge_latency.empty() && report.message_latency_status == "off") {
      report.message_latency_status = "collected";
      report.message_latency_source = "diagnostics";
    }
  }
  if (!impl_->options.include_message_latency) {
    report.path_timing.available = false;
    report.path_timing.status = report.edge_latency.empty() ? "unavailable_message_trace_disabled"
                                                            : "diagnostic_aggregate_only";
    report.path_timing.source = report.edge_latency.empty() ? "none" : "diagnostics";
    report.path_timing.warnings.push_back(
        "Exact path timing requires MeasureOptions.include_message_latency=true.");
  } else if (report.path_timing.status.empty()) {
    report.path_timing.available = false;
    report.path_timing.status = "unavailable_message_trace_disabled";
    report.path_timing.source = "none";
    report.path_timing.reason = "No exact message trace data was available for path timing.";
  }
  pipeline_internal::attribute_edge_latency_to_nodes(report.node_metrics, &report.edge_latency,
                                                     &report.edge_latency_unattributed);
  pipeline_internal::attribute_plugin_latency_to_nodes(
      report.node_metrics, &report.plugin_latency, &plugin_percentiles,
      &report.plugin_latency_unattributed, &plugin_percentiles_unattributed);

  impl_->cached = report;
  impl_->cached_plugin_percentiles = std::move(plugin_percentiles);
  impl_->cached_plugin_percentiles_unattributed = std::move(plugin_percentiles_unattributed);
  core->measurement_observers.reset();
  impl_->stopped = true;
  return impl_->cached;
}

MeasureReportWithPluginPercentiles MeasureScope::stop_with_plugin_percentiles() {
  MeasureReportWithPluginPercentiles out;
  out.report = stop();
  out.plugin_latency =
      zip_plugin_percentiles(out.report.plugin_latency, impl_->cached_plugin_percentiles);
  out.plugin_latency_unattributed = zip_plugin_percentiles(
      out.report.plugin_latency_unattributed, impl_->cached_plugin_percentiles_unattributed);
  return out;
}

MeasureScope run_internal::start_measurement_on_core(std::shared_ptr<runtime::RunCore> core,
                                                     const MeasureOptions& opt) {
  validate_options(opt);
  if (!core) {
    throw std::runtime_error("start_measurement: no live run");
  }
  auto impl = std::unique_ptr<MeasureScope::Impl>(new MeasureScope::Impl());
  impl->core = std::move(core);
  // Release the control lock before the abandoned Impl cleans up a failed start.
  std::lock_guard control(impl->core->measurement_control_mu);
  impl->options = opt;
  impl->measurement_epoch = next_measurement_epoch.fetch_add(1, std::memory_order_relaxed);
  const bool graph = impl->core->graph_execution_ != nullptr;
  if (!graph) {
    impl->before = impl->core->stats();
    impl->before_input = impl->core->input_stats();
  }
  impl->before_graph_metrics = build_graph_metrics_report_run_lifetime(
      impl->core, GraphMetricsOptions{.include_power = false});

  MetricsTraceSource plugin_source = apply_metrics_trace_env(opt.plugin_latency_source);
  MetricsTraceSource message_source = apply_metrics_trace_env(opt.message_latency_source);
  if (!opt.include_plugin_latency || plugin_source == MetricsTraceSource::Off) {
    impl->plugin_latency_status = "off";
    impl->plugin_latency_source = "none";
  }
  if (!opt.include_message_latency || message_source == MetricsTraceSource::Off) {
    impl->message_latency_status = "off";
    impl->message_latency_source = "none";
  }

  const bool effective_plugin_lttng = opt.include_plugin_latency &&
                                      plugin_source != MetricsTraceSource::Off &&
                                      trace_source_requests_lttng(plugin_source);
  const bool effective_message_lttng = opt.include_message_latency &&
                                       message_source != MetricsTraceSource::Off &&
                                       trace_source_requests_lttng(message_source);
  const bool need_lttng = effective_plugin_lttng || effective_message_lttng;
  const bool time_queues = graph && (opt.include_edge_latency || opt.include_message_latency);
  if (time_queues || need_lttng || opt.include_power) {
    impl->observers = std::make_shared<runtime::MeasurementObservers>(impl->measurement_epoch);
  }
  auto* observers = impl->observers.get();
  pipeline_internal::TraceIdentityContext trace_context;
  if (need_lttng) {
    auto lttng_opt = make_lttng_options(opt, effective_message_lttng);
    trace_context = trace_identity_for_core(impl->core);
    auto& collector = observers->lttng_metrics;
    collector = std::make_unique<pipeline_internal::LttngMetricsCollector>(std::move(lttng_opt),
                                                                           trace_context);
    std::string err;
    if (!collector->start(&err)) {
      const bool required =
          plugin_source == MetricsTraceSource::Lttng || message_source == MetricsTraceSource::Lttng;
      collector.reset();
      if (required) {
        throw std::runtime_error("LTTng metrics start failed: " + err);
      }
      impl->warnings.push_back("LTTng metrics unavailable: " + err);
      if (opt.include_plugin_latency && plugin_source != MetricsTraceSource::Off) {
        impl->plugin_latency_status = "unavailable";
        impl->plugin_latency_source = "none";
      }
      if (opt.include_message_latency && message_source != MetricsTraceSource::Off) {
        impl->message_latency_status = "unavailable";
        impl->message_latency_source = "none";
      }
    } else {
      if (opt.include_plugin_latency && plugin_source != MetricsTraceSource::Off) {
        impl->plugin_latency_status = "collected";
        impl->plugin_latency_source = "lttng";
      }
      if (opt.include_message_latency && message_source != MetricsTraceSource::Off) {
        impl->message_latency_status = "collected";
        impl->message_latency_source = "lttng";
      }
    }
  }
  if (opt.include_power) {
    const PowerMonitorOptions power_opt = measurement_power_options_for_core(impl->core);
    if (power_opt.enabled) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
      observers->power_monitor = std::make_unique<PowerMonitor>(power_opt);
#pragma GCC diagnostic pop
    }
  }
  if (time_queues)
    observers->queue_timing = std::make_shared<graph::runtime::QueueTimingEpoch>();
  std::vector<double> reserved_gaps;
  if (graph) {
    reserved_gaps.reserve(impl->core->graph_sample_timing_capacity);
  }
  // Required trace admission above can fail without disturbing the old window.
  if (auto previous = impl->core->measurement_observers.lock()) {
    {
      std::lock_guard<std::mutex> lock(impl->core->latency_mu);
      previous->disarm_queues();
      impl->core->measurement_active = false;
      impl->core->measurement_output_timing_init = false;
      impl->core->measurement_epoch = 0;
    }
    impl->core->measurement_observers.reset();
    previous->retire(impl->core);
  }

  if (observers && observers->power_monitor)
    observers->power_monitor->start();
  // Enable the complete graph before opening the selected input window. Frames
  // entering during cold configuration remain warmup, even if they finish later.
  if (observers && observers->lttng_metrics) {
    observers->trace_identity_applied = true;
    pipeline_internal::apply_lttng_trace_identity(
        impl->core, impl->before_graph_metrics.node_metrics, trace_context.run_id_hash,
        trace_context.graph_id_hash, true, effective_message_lttng, impl->measurement_epoch,
        &impl->trace_plugin_instances);
    if (effective_plugin_lttng && !graph)
      observers->linear_input_measurement =
          impl->core->pipeline.stream.input_publication_measurement();
  }
  if (time_queues) {
    pipeline_internal::prepare_graph_queue_timing(*impl->core, observers->queue_timing,
                                                  opt.include_edge_latency);
  }
  if (opt.include_edge_latency) {
    impl->before_diag = impl->core->diag_snapshot();
  }
  {
    std::lock_guard<std::mutex> lock(impl->core->latency_mu);
    if (graph) {
      impl->before = impl->core->counter_stats();
      impl->before_graph_sample_timing_unkeyed =
          impl->core->graph_sample_timing_unkeyed.load(std::memory_order_relaxed);
      impl->before_graph_sample_timing_misses =
          impl->core->graph_sample_timing_misses.load(std::memory_order_relaxed);
      impl->core->measurement_frame_gaps_ms.swap(reserved_gaps);
    } else {
      impl->core->measurement_frame_gaps_ms.clear();
    }
    impl->core->measurement_latencies_ms.clear();
    impl->core->measurement_graph_entries.clear();
    impl->core->measurement_graph_pulls.clear();
    impl->start = Clock::now();
    impl->core->measurement_started_at = impl->start;
    impl->core->measurement_output_timing_init = false;
    impl->core->measurement_epoch = impl->measurement_epoch;
    impl->core->measurement_graph_admission_ns = 0;
    impl->core->measurement_active = true;
    impl->window_started = true;
    if (time_queues) {
      observers->queue_timing->start = impl->start;
      observers->queue_timing->active.store(true, std::memory_order_release);
    }
    if (observers && observers->linear_input_measurement)
      observers->linear_input_measurement->start(impl->measurement_epoch);
  }
  impl->core->measurement_observers = impl->observers;
  return MeasureScope(std::move(impl));
}

MeasureScope Run::start_measurement(const MeasureOptions& opt) {
  return run_internal::start_measurement_on_core(core_, opt);
}

MeasureScope Run::start_measurement(bool include_plugin_latency) {
  MeasureOptions opt;
  opt.include_plugin_latency = include_plugin_latency;
  return start_measurement(opt);
}

std::string MeasureReport::to_text() const {
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "\n============================================================\n"
     << " " << (options.title.empty() ? "NEAT measurement" : options.title) << "\n"
     << "============================================================\n";
  if (!options.model.empty())
    os << "Model                 : " << options.model << "\n";
  if (options.logical_batch_size > 0) {
    os << "Compiled batch size   : " << options.logical_batch_size << "\n";
  }
  if (!options.input.empty())
    os << "Input                 : " << options.input << "\n";
  if (!options.placement.empty())
    os << "Placement             : " << options.placement << "\n";
  os << "Measure mode          : graph-level measured window\n";
  if (warmup_iterations > 0) {
    os << "Warmup iterations     : " << warmup_iterations << " (excluded from all numbers below)\n";
  }
  if (options.warmup_ms > 0) {
    os << "Warmup request        : " << options.warmup_ms
       << " ms (caller-owned observer metadata)\n";
  }
  os << "Measured outputs      : " << outputs << "\n"
     << "Elapsed               : " << elapsed_s << " s\n"
     << "Throughput            : " << throughput_batches_per_s << " batches/s\n"
     << "Logical throughput    : " << throughput_inferences_per_s << " inferences/s\n";

  os << "\nGraph entry->public pull residency; excludes app decode/draw/write (ms):\n"
     << "  semantics: " << end_to_end_semantics << "\n"
     << "  note: single-flight ~= latency; async burst/queued windows include queue wait and must "
        "not be presented as standalone model latency.\n";
  if (latency_samples_collected) {
    os << std::left << std::setw(28) << "metric" << std::right << std::setw(9) << "count"
       << std::setw(11) << "avg" << std::setw(11) << "p50" << std::setw(11) << "p90"
       << std::setw(11) << "p95" << std::setw(11) << "p99" << std::setw(11) << "max" << "\n";
    print_latency_row(os, "queue-inclusive e2e", end_to_end);
    print_latency_row(os, "between output frames", frame_gap);
  } else {
    os << "  no graph-entry/public-pull timing samples were produced during this observer window\n";
  }

  os << "\nPer-node diagnostic latency during measured window (ms):\n";
  os << std::left << std::setw(18) << "node" << std::setw(30) << "label/kind" << std::right
     << std::setw(9) << "samples" << std::setw(11) << "avg" << std::setw(11) << "min"
     << std::setw(11) << "max" << std::setw(12) << "total" << "\n";
  if (node_metrics.empty()) {
    os << "  no node latency samples were reported\n";
  } else {
    for (const auto& node : node_metrics) {
      os << std::left << std::setw(18) << node_display_name(node).substr(0, 17) << std::setw(30)
         << node_label_or_kind(node).substr(0, 29) << std::right << std::setw(9)
         << node.latency.samples;
      if (node.latency.samples == 0 && node.latency.total_ms == 0.0) {
        os << std::setw(11) << "N/A" << std::setw(11) << "N/A" << std::setw(11) << "N/A"
           << std::setw(12) << "N/A";
      } else {
        os << std::setw(11) << node.latency.avg_ms;
        if (node.latency.min_max_available) {
          os << std::setw(11) << node.latency.min_ms << std::setw(11) << node.latency.max_ms;
        } else {
          os << std::setw(11) << "-" << std::setw(11) << "-";
        }
        os << std::setw(12) << node.latency.total_ms;
      }
      os << "\n";
    }
  }

  os << "\nPer-plugin / kernel latency during measured window (ms):\n"
     << "  note: diagnostic rows may be nested/overlapped; do not sum plugin totals.\n"
     << "  note: processcvu Exec/processcvu_dispatcher is a dispatcher/device window, not pure "
        "kernel math.\n";
  if (!plugin_latency_status.empty()) {
    os << "  source/status: " << (plugin_latency_source.empty() ? "none" : plugin_latency_source)
       << "/" << plugin_latency_status << "\n";
  }
  os << std::left << std::setw(28) << "plugin" << std::setw(10) << "phase" << std::setw(24)
     << "kernel" << std::setw(10) << "node" << std::setw(14) << "stream" << std::right
     << std::setw(9) << "calls" << std::setw(11) << "avg" << std::setw(11) << "min" << std::setw(11)
     << "max" << std::setw(12) << "total" << "\n";
  if (plugin_latency.empty()) {
    os << "  no plugin/kernel timing samples were reported\n";
  } else {
    for (const auto& p : plugin_latency) {
      os << std::left << std::setw(28) << p.name << std::setw(10)
         << (p.phase.empty() ? "-" : p.phase) << std::setw(24)
         << (p.kernel_name.empty() ? "-" : p.kernel_name).substr(0, 23) << std::setw(10)
         << plugin_node_display_name(p) << std::setw(14)
         << (p.stream_id.empty() ? "-" : p.stream_id).substr(0, 13) << std::right << std::setw(9)
         << p.calls << std::setw(11) << p.avg_ms << std::setw(11) << p.min_ms << std::setw(11)
         << p.max_ms << std::setw(12) << p.total_ms << "\n";
    }
  }
  if (!plugin_latency_unattributed.empty()) {
    os << "  unattributed plugin rows: " << plugin_latency_unattributed.size()
       << " (see JSON/HTML for mapping errors)\n";
  }

  os << "\nInter-plugin message / edge latency during measured window (ms):\n"
     << "  note: handoff/queue/transport diagnostics; do not add to plugin or graph latency.\n";
  os << std::left << std::setw(28) << "edge" << std::setw(18) << "semantics" << std::setw(14)
     << "source" << std::right << std::setw(9) << "samples" << std::setw(11) << "avg"
     << std::setw(11) << "p50" << std::setw(11) << "p95" << std::setw(11) << "max" << "\n";
  if (edge_latency.empty()) {
    os << "  no edge/message timing samples were reported\n";
  } else {
    for (const auto& e : edge_latency) {
      const auto availability = pipeline_internal::edge_latency_availability(e);
      const auto print_value = [&](double value, bool available) {
        if (available) {
          os << std::setw(11) << value;
        } else {
          os << std::setw(11) << "N/A";
        }
      };
      os << std::left << std::setw(28) << (e.name.empty() ? e.edge_id : e.name).substr(0, 27)
         << std::setw(18) << (e.timing_semantics.empty() ? "-" : e.timing_semantics).substr(0, 17)
         << std::setw(14) << (e.source.empty() ? "-" : e.source).substr(0, 13) << std::right
         << std::setw(9) << e.samples;
      print_value(e.avg_ms, availability.average);
      print_value(e.p50_ms, availability.percentiles);
      print_value(e.p95_ms, availability.percentiles);
      print_value(e.max_ms, availability.extrema);
      os << "\n";
    }
  }
  if (!edge_latency_unattributed.empty()) {
    os << "  unattributed edge/message rows: " << edge_latency_unattributed.size()
       << " (see JSON/HTML for reason codes)\n";
  }

  os << "\nPer-sample path timing during measured window (ms):\n"
     << "  source/status: " << (path_timing.source.empty() ? "none" : path_timing.source) << "/"
     << (path_timing.status.empty() ? "off" : path_timing.status) << "\n";
  if (!path_timing.reason.empty()) {
    os << "  reason: " << path_timing.reason << "\n";
  }
  os << std::left << std::setw(26) << "item" << std::setw(14) << "stream" << std::setw(28)
     << "semantics" << std::right << std::setw(9) << "samples" << std::setw(11) << "avg"
     << std::setw(11) << "p50" << std::setw(11) << "p95" << std::setw(11) << "max" << std::setw(10)
     << "reliable" << "\n";
  if (!path_timing.available) {
    os << "  no path timing rows were reported\n";
  } else {
    for (const auto& row : path_timing.node_arrival) {
      const std::string item =
          !row.customer_node_id.empty()
              ? row.customer_node_id
              : (!row.lowered_node_id.empty() ? row.lowered_node_id
                                              : std::to_string(row.runtime_node_id));
      print_path_row(os, item, row.stream_id, row.semantics, row.latency);
    }
    for (const auto& row : path_timing.inter_plugin_gap) {
      const std::string item =
          !row.customer_edge_id.empty() ? row.customer_edge_id : row.lowered_edge_id;
      print_path_row(os, item.empty() ? "-" : item, row.stream_id, row.semantics, row.latency);
    }
    for (const auto& row : path_timing.output_tail) {
      const std::string item =
          !row.output_endpoint.empty() ? row.output_endpoint : row.customer_output_node_id;
      print_path_row(os, item.empty() ? "-" : item, row.stream_id, row.semantics, row.latency);
    }
  }
  for (const std::string& warning : path_timing.warnings) {
    os << "  path warning: " << warning << "\n";
  }

  os << "\nNEAT counters during measured window:\n"
     << "  inputs_enqueued      : " << counters.inputs_enqueued << "\n"
     << "  inputs_pushed        : " << counters.inputs_pushed << "\n"
     << "  outputs_ready        : " << counters.outputs_ready << "\n"
     << "  outputs_pulled       : " << counters.outputs_pulled << "\n"
     << "  inputs_dropped       : " << counters.inputs_dropped << "\n"
     << "  outputs_dropped      : " << counters.outputs_dropped << "\n"
     << "  graph_timing_unkeyed : " << graph_sample_timing_unkeyed << "\n"
     << "  graph_timing_misses  : " << graph_sample_timing_misses << "\n";

  os << "\nInput boundary during measured window:\n"
     << "  push_count           : " << input.push_count << "\n"
     << "  push_failures        : " << input.push_failures << "\n"
     << "  pull_count           : " << input.pull_count << "\n"
     << "  poll_count           : " << input.poll_count << "\n"
     << "  dropped_frames       : " << input.dropped_frames << "\n"
     << "  renegotiations       : " << input.renegotiations << "\n"
     << "  avg_alloc_us         : " << input.avg_alloc_us << "\n"
     << "  avg_map_us           : " << input.avg_map_us << "\n"
     << "  avg_copy_us          : " << input.avg_copy_us << "\n"
     << "  avg_push_us          : " << input.avg_push_us << "\n"
     << "  avg_pull_wait_us     : " << input.avg_pull_wait_us << "\n"
     << "  avg_decode_us        : " << input.avg_decode_us << "\n";

  if (power.enabled && !power.rails.empty()) {
    os << "\nPower telemetry:\n"
       << "  note: graph-level board/SOM rail telemetry; DVT readings may be unavailable or "
          "unreliable.\n"
       << format_power_summary(power);
  } else if (power.enabled) {
    os << "\nPower telemetry:\n"
       << "  requested, but no rail samples were collected during the measured window\n"
       << "  note: DVT board power can be unavailable/unreliable; keep enabled for SOM "
          "validation\n";
  } else {
    os << "\nPower telemetry:\n"
       << "  disabled for this run; enable on Modalix SOMs for graph-level board rail average "
          "power\n";
  }
  if (!warnings.empty()) {
    os << "\nMetrics warnings:\n";
    for (const std::string& warning : warnings) {
      os << "  - " << warning << "\n";
    }
  }
  return os.str();
}

} // namespace simaai::neat
