/**
 * @file
 * @ingroup pipeline
 * @brief Run — the live pipeline returned by Graph::build, plus runtime options and diagnostics.
 *
 * `Run` is what a `Graph` becomes when built. It owns the running GStreamer pipeline,
 * its internal threads (typically 5–15: one per element thread boundary, plus dispatcher
 * workers, plus a bus watcher), and its bounded queues. Application code interacts with a
 * Run by `push()`-ing inputs and `pull()`-ing outputs — or `run()` for a push+pull
 * convenience call on an existing runner. Use `Graph::run(...)` when you want one-shot
 * graph execution without owning a long-lived runner.
 *
 * This header also defines:
 *   - `OverflowPolicy` — how `try_push()` handles a full input queue.
 *   - `RunPreset` — preset bundles for common workloads (realtime, balanced, reliable).
 *   - `RunOptions` — runtime knobs (queue depth, overflow policy, output memory).
 *   - `MeasureScope` / `MeasureReport` — the canonical measurement surface.
 *
 * @see Graph::build for how a Run is constructed
 * @see GraphOptions for build-time options (Run takes runtime options here)
 */
#pragma once

#include "nodes/io/Input.h"
#include "pipeline/GraphMetrics.h"
#include "pipeline/PowerTelemetry.h"
#include "pipeline/GraphOptions.h"
#include "policy/OverflowPolicy.h"

#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cv {
class Mat;
} // namespace cv

namespace simaai::neat {

class InputStream;
class MeasureScope;
struct MeasureOptions;
class Run;
struct InputStreamOptions;
namespace pipeline_internal {
struct InputRouteProcessor;
/// Shared pointer to a const internal route-processor (framework-internal use).
using InputRouteProcessorPtr = std::shared_ptr<const InputRouteProcessor>;
} // namespace pipeline_internal
namespace runtime {
class RunCore;
} // namespace runtime
#ifdef SIMA_NEAT_INTERNAL
namespace run_internal {
std::shared_ptr<runtime::RunCore> release_core(Run& run);
std::shared_ptr<runtime::RunCore> core(Run& run);
std::shared_ptr<const runtime::RunCore> core(const Run& run);
MeasureScope start_measurement_on_core(std::shared_ptr<runtime::RunCore> core,
                                       const MeasureOptions& opt);
} // namespace run_internal
#endif

/**
 * @brief Convenience preset bundles for `RunOptions`.
 *
 * Each preset adjusts queue depth, overflow policy, and output ownership to a profile that's
 * known to work well for one workload class. Use `start_measurement()` when you want
 * performance data for any preset.
 * @ingroup pipeline
 */
enum class RunPreset {
  Realtime, ///< Low-latency; small queues; KeepLatest overflow. Preserves existing
            ///< Gst queue time limits; configure media-time limits explicitly.
  Balanced, ///< Default; moderate queues; Block overflow.
  Reliable, ///< Lossless; deeper queues; Block overflow.
};

/**
 * @brief How output `Tensor`s relate to the underlying GStreamer buffers.
 *
 * `Auto` retains standard DMA-BUF output storage and certified framework CPU-only
 * terminal output pools in both sync and async runs. Other storage follows the
 * preset/mode policy. `ZeroCopy` explicitly shares producer storage. Retained
 * framework payloads are not copied to relieve queue pressure.
 * Retained tensors and their mappings hold producer-buffer loans; release them
 * to allow the pool to progress. `Owned` explicitly copies into independent
 * framework-owned system memory, without retaining the producer pool loan or
 * using device (CMA) memory. It is not supported for outputs that require DSP
 * placement. Explicit CPU conversion remains available through `Tensor::cpu()`.
 * An explicit owned environment override also applies
 * to `Auto`, but never overrides an explicit per-run choice.
 * @ingroup pipeline
 */
enum class OutputMemory {
  Auto = 0,
  ZeroCopy,
  Owned,
};

/// Advanced runtime tuning knobs (most users never set these).
struct RunAdvancedOptions {
  bool copy_input =
      false; ///< Force a copy of every pushed input (useful when the source buffer is short-lived).
  std::size_t max_input_bytes = 0; ///< Reject pushes larger than this many bytes (0 = no cap).
  int sync_num_buffers_override =
      -1; ///< Override the appsrc `num-buffers` for sync-mode runs (-1 = auto).
  /// @deprecated Since 0.7. Leave this unset. Mapping output tensors handles CPU visibility.
  /// This field will be removed in 1.0.
  bool prepare_output_cpu_visible = false;
};

/**
 * @brief Optional build-time Run JSON export.
 *
 * Set `path` before calling `Graph::build(...)` to write a topology snapshot as
 * soon as the Run is built. This is useful for CI artifacts and graph
 * visualization even if the application has not pushed samples yet.
 *
 * For final throughput/latency/power numbers, call `save_run_json(run, ...)`
 * after the run has executed/drained. Build-time export is an initial snapshot.
 */
struct RunAutoExportOptions {
  std::string path;  ///< Empty disables build-time export.
  std::string label; ///< Optional label; empty uses the exporter default.
  bool include_metrics = true;
  bool include_power = true;              ///< @deprecated Use `TelemetryMonitor`.
  bool include_node_metrics = true;       ///< Include node-level latency rows.
  bool include_plugin_metrics = true;     ///< Include plugin/kernel latency rows when available.
  bool include_empty_node_metrics = true; ///< Keep attributed node rows even before samples arrive.
  /// Negative values emit one line. Values above 1024 fail the build when export is enabled.
  int indent = 2;
};

/// Backward-compatible name for the previous graph-run export option spelling.
using GraphRunAutoExportOptions = RunAutoExportOptions;

/**
 * @brief Per-Run runtime options. Passed to `Graph::build()` and `Model::run()`.
 *
 * Most fields default to sensible values. The most commonly customized are `queue_depth`
 * (deeper for jittery sources, shallower for low latency) and `overflow_policy` (driven by
 * the input source's behavior — see the OverflowPolicy enum docs).
 * @ingroup pipeline
 */
struct RunOptions {
  RunPreset preset = RunPreset::Balanced; ///< Convenience preset that tunes the other fields.
  /**
   * @brief Default capacity per ingress or internal runtime queue, in samples.
   *
   * Framework-created output queues also use this default. A public `Output` node owns its
   * terminal queue contract through `OutputOptions::max_buffers`, which takes precedence over this
   * value.
   *
   * With the default `-1`, synchronous runs use depth 1 and asynchronous runs use 2 for
   * `Realtime`, 4 for `Balanced` and 8 for `Reliable`. An explicit depth overrides the default
   * in either mode. Zero removes the queue limit, so latency and memory use can grow without
   * bound. Values below -1 fail at build with `misconfig.option_out_of_range`.
   */
  int queue_depth = -1;
  /**
   * @brief Admission policy for `try_push()` on a full input queue.
   *
   * `Block` returns false for retry. `DropIncoming` counts a drop and returns false.
   * `KeepLatest` replaces the oldest pending input, counts a drop, and returns true.
   * A public `Output` node has its own `OutputOptions::drop` policy.
   */
  OverflowPolicy overflow_policy = OverflowPolicy::Auto;
  OutputMemory output_memory =
      OutputMemory::Auto; ///< Whether output tensors are zero-copy or owned.
  /**
   * @brief Output-wait timeout for input-mode `Graph::run()` and supported seeded build preflight.
   *
   * In milliseconds; `-1` selects framework defaults (and legacy env-var fallback).
   * `Run::run()` and `Model::run()` use their per-call `timeout_ms` instead; `-1` means
   * unlimited, as in `Run::pull(-1)`.
   */
  int input_timeout_ms = -1;
  /**
   * @brief Validate seeded `build(input, ...)` calls by pushing/pulling the seed once.
   *
   * This applies only to build overloads that receive an initial `cv::Mat`, `TensorList`, or
   * `Sample`. It catches payload-level failures (for example invalid encoded bitstreams or
   * caps that only the GStreamer element can reject) at build time instead of letting the first
   * failure surface asynchronously after a `Run` has already been returned. Seedless/source builds
   * ignore this option. A decoder reporting H.264 or H.265 can require several frames, so
   * Core skips the one-frame probe, including when the codec is still the element default.
   *
   * Set to `false` for latency-sensitive callers that only want the seed for caps/shape
   * adaptation and are prepared to observe first-sample errors through `Run::last_error()` or
   * `pull()`.
   */
  bool startup_preflight = true;
  RunAdvancedOptions advanced{}; ///< Advanced tuning (rarely needed).
  /// Optional board power telemetry from Sentinel.
  /// @deprecated Use `TelemetryMonitor` around the measured work.
  PowerMonitorOptions power_monitor{};
  RunAutoExportOptions run_export{}; ///< Optional build-time Run/graph JSON export.
  /// Backward-compatible spelling for the previous graph-run export field.
  RunAutoExportOptions graph_run_export{};

  /**
   * @brief Enable board power monitoring, read from Sentinel.
   *
   * `sample_interval_ms` is deprecated and ignored.
   * @deprecated Use `TelemetryMonitor` around the measured work; it also records
   * temperatures, CPU usage, and memory.
   */
  [[deprecated("Use TelemetryMonitor")]]
  RunOptions& enable_board_power(int sample_interval_ms = 100) {
    power_monitor = board_power_monitor_options(sample_interval_ms);
    return *this;
  }

  /// Same as `enable_board_power()`.
  [[deprecated("Use TelemetryMonitor")]]
  RunOptions& enable_modalix_som_power(int sample_interval_ms = 100) {
    power_monitor = board_power_monitor_options(sample_interval_ms);
    return *this;
  }

  /// Same as `enable_board_power()`.
  [[deprecated("Use TelemetryMonitor")]]
  RunOptions& enable_modalix_dvt_power(int sample_interval_ms = 100) {
    power_monitor = board_power_monitor_options(sample_interval_ms);
    return *this;
  }

  /**
   * @brief Disable power monitoring after it was enabled/configured.
   * @deprecated Use `TelemetryMonitor`.
   */
  RunOptions& disable_power_monitor() {
    power_monitor = PowerMonitorOptions{};
    return *this;
  }

  /**
   * @brief Optional callback for inputs the Run drops before processing them.
   *
   * Called once per dropped input, with an `InputDropInfo` whose `reason` is one of:
   * - `"overflow_drop_incoming"`: `try_push` refused the input because the input queue was full
   *   and `overflow_policy` is `DropIncoming`.
   * - `"overflow_keep_latest"`: `try_push` evicted the oldest waiting input to make room, under
   *   `KeepLatest`. The record describes the evicted input, not its replacement.
   * - `"graph_push_rejected"`: a legacy `graph::GraphRun::push` refused the sample, for example
   *   on a timeout or a stopped run.
   * - `"pending_regime_cancelled"`: an input waiting for an input-format change was discarded
   *   because the next input returned to the current format.
   * - `"pending_regime_overwrite"`: an input waiting for an input-format change was replaced by
   *   a newer one.
   *
   * The overflow and `graph_push_rejected` drops are also counted in
   * `MeasureCounters::inputs_dropped`. A blocking `Run::push` never causes an overflow drop. A
   * `GraphRun::push` stops at its first refused sample, and the samples after it are neither
   * pushed nor reported. Drops inside the Run (between internal pipelines, or at an `Output`
   * that drops) and inputs discarded while the Run shuts down are not reported.
   *
   * The callback runs synchronously, without any Run lock held:
   * - For `try_push` and `GraphRun::push` drops, on the pushing thread after the call has tried
   *   its inputs, before the call returns or throws. The callback may push to, pull from, close
   *   or stop the Run; it must not drop inputs without bound by pushing again.
   * - For format-change drops, on the thread that feeds the Run's input; in an asynchronous Run,
   *   a worker thread the Run owns. There the callback must not push to the Run (not even with
   *   `try_push`), must not stop, close or destroy it, and must not wait for work that needs
   *   that thread.
   *
   * Callbacks can run concurrently; synchronize shared state. A callback of another thread's
   * `try_push` can still be running when `close()` returns. An exception thrown by the callback
   * is logged and does not change the push result.
   */
  std::function<void(const struct InputDropInfo&)> on_input_drop;
};

/**
 * @brief Diagnostic record for a dropped input.
 *
 * Passed to the `on_input_drop` callback in `RunOptions`. It says why the input was dropped and
 * carries the identity the input itself had. A field the Run cannot describe stays empty or -1.
 * @ingroup diagnostics
 */
struct InputDropInfo {
  /// Kind of the input as the Run queued it: a `TensorList` or a list of tensor images becomes a
  /// `TensorSet` Sample, a pushed Sample keeps its own kind, a single raw image on a
  /// single-pipeline Run is `Tensor`, and an opaque `push_holder` input is `Unknown`.
  SampleKind kind = SampleKind::Unknown;
  std::string media_type; ///< MIME-style media type of the dropped input.
  std::string format;     ///< Format token (e.g., `"NV12"`, `"FP32"`).
  int width = -1;         ///< Frame width in pixels (-1 if not applicable).
  int height = -1;        ///< Frame height in pixels (-1 if not applicable).
  int depth = -1;         ///< Channel depth (-1 if not applicable).
  /// The `Sample::frame_id` the dropped input carried, or -1 when it has none, such as a pushed
  /// `TensorList`. To tell dropped inputs apart, push Samples with distinct `frame_id` values.
  int64_t frame_id = -1;
  /// The input's `stream_id`. A `try_push` drop of an input without one reports the name of the
  /// input it was pushed to (`"default"` for an unnamed input), and a `GraphRun::push` drop
  /// reports `"graph_input.n<node>"`, with `".p<port>"` for a push to a port.
  std::string stream_id;
  /// The input's `port_name`, filled like `stream_id` when the input has none.
  std::string port_name;
  std::string reason; ///< Why the input was dropped; see `RunOptions::on_input_drop`.
};

/**
 * @brief Metrics trace backend selection for framework-owned measurements.
 *
 * `Auto` prefers the low-overhead LTTng collector.  If LTTng is unavailable the report marks
 * the requested metric class as unavailable; it does not silently fall back to a second metrics
 * backend.
 */
enum class MetricsTraceSource {
  Auto,
  Off,
  Lttng,
};

/**
 * @brief Options for observing an application-controlled push/pull interval.
 *
 * Default construction is the production-safe/customer path: public E2E latency and throughput
 * only.  It does not start plugin tracing, message tracing, graph queue probes, or measurement-
 * local power monitoring.
 */
struct MeasureOptions {
  /// @deprecated Report metadata only. End measurement with `MeasureScope::stop`.
  int duration_ms = 10000;
  /// @deprecated Report metadata only. Finish warmup before starting measurement.
  int warmup_ms = 1000;
  /// @deprecated Report metadata only. Set the timeout on each `pull` call.
  int timeout_ms = 5000;
  /// Deprecated: capture per-plugin execution latency through LTTng. It will be removed.
  bool include_plugin_latency = false;
  /// Deprecated with `include_plugin_latency`: backend used for plugin execution latency.
  MetricsTraceSource plugin_latency_source = MetricsTraceSource::Lttng;
  /// Include low-overhead inter-plugin/edge/queue diagnostics in the report.
  bool include_edge_latency = false;
  /// Enable exact per-message LTTng edge tracing.  Higher volume; off by default.
  bool include_message_latency = false;
  /// Backend used for exact per-message edge tracing.
  MetricsTraceSource message_latency_source = MetricsTraceSource::Lttng;
  /// Keep the private LTTng CTF trace directory after parsing for support/debug.
  bool retain_metrics_trace = false;
  /// Optional parent/output directory for retained or temporary metrics traces.
  std::string metrics_trace_dir;
  /// Include power telemetry when enabled on the Run.
  /// @deprecated Use `TelemetryMonitor` around the measured window.
  bool include_power = false;

  /// Optional report metadata.  Model-owned wrappers/examples can fill these in so the
  /// standardized report is informative without custom formatting code.
  std::string title = "NEAT measurement";
  std::string model;
  std::string input;
  std::string placement;
  /// Inferences each pulled output carries: `throughput_inferences_per_s` is
  /// `throughput_batches_per_s` multiplied by it. 0 (default) means automatic: the compiled batch
  /// size of the model a `Model::Runner` was built from by `Model::build()`, and 1 for any other
  /// run. A positive value is used as given and a negative one as 1; the report holds the value
  /// used.
  int logical_batch_size = 0;
};

/**
 * @brief Percentile summary for a measured latency series.
 */
struct MeasureLatencyStats {
  std::size_t count = 0;
  double avg_ms = 0.0;
  double p50_ms = 0.0;
  double p90_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

/**
 * @brief Aggregated per-plugin/kernel timing captured during a measurement window.
 */
struct MeasurePluginLatency {
  std::string name;
  std::string backend;
  std::string phase;
  std::string kernel_name;
  std::string stage_name;
  std::int32_t physical_input_index = -1;
  std::int32_t output_slot = -1;
  std::uint64_t run_id_hash = 0;            ///< Stable run-id hash, 0 if trace payload omitted it.
  std::int32_t pipeline_segment_id = -1;    ///< Graph pipeline segment, -1 if unavailable.
  std::int32_t runtime_node_id = -1;        ///< Lowered runtime node id, -1 if unavailable.
  std::int32_t public_node_id = -1;         ///< Optional public graph node id, -1 if unavailable.
  std::vector<std::string> public_node_ids; ///< Public graph node ids, e.g. "p2".
  std::string gst_element_name;             ///< Owning GStreamer element name, if available.
  std::string stream_id;                    ///< Stream identity when provided by LTTng.
  std::string plugin_instance_id;           ///< Stable plugin instance id when provided by LTTng.
  std::string source;                       ///< lttng or diagnostics.
  std::string attribution_source;           ///< lttng_v2_identity, lttng_element_name, etc.
  std::string mapping_error;                ///< Non-empty when the row could not be attributed.
  bool reliable = true;                     ///< False when trace loss/unmatched pairs affect row.
  std::uint64_t calls = 0;
  double total_ms = 0.0;
  double avg_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
};

/**
 * @brief Aggregated handoff/queue/transport timing between plugins or runtime nodes.
 *
 * Edge/message latency is diagnostic and non-additive.  It must not be summed into plugin
 * execution latency or graph throughput/power.
 */
struct MeasureEdgeLatency {
  std::string edge_id;
  std::string name;
  std::string from_node_id;
  std::string to_node_id;
  std::int32_t from_runtime_node_id = -1;
  std::int32_t to_runtime_node_id = -1;
  std::string from_element_name;
  std::string to_element_name;
  std::string from_plugin_instance_id;
  std::string to_plugin_instance_id;
  std::string stream_id;

  std::uint64_t samples = 0;
  double total_ms = 0.0;
  double avg_ms = 0.0;
  double min_ms = 0.0;
  double max_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;

  std::string source;             ///< diagnostics or lttng.
  std::string timing_semantics;   ///< queue_residence, edge_transport, pad_wait, etc.
  std::string attribution_source; ///< graph_edge_identity, element_link, unattributed.
  std::string mapping_error;
  bool non_additive = true;
  bool reliable = true;
};

struct MeasurePathStat {
  std::uint64_t samples = 0;
  double avg_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double max_ms = 0.0;
  bool reliable = true;
};

struct MeasurePathIdentity {
  std::string primary_key;
  std::string fallback_key;
  std::vector<std::string> used_public_fields;
  std::string sample_identity_source;
};

struct MeasurePathNodeArrival {
  std::string customer_node_id;
  std::string lowered_node_id;
  std::int32_t runtime_node_id = -1;
  std::string plugin_instance_id;
  std::string stream_id;
  std::string semantics = "graph_entry_to_first_node_observation";
  MeasurePathStat latency;
};

struct MeasurePathInterPluginGap {
  std::string customer_edge_id;
  std::string lowered_edge_id;
  std::string from_customer_node_id;
  std::string to_customer_node_id;
  std::int32_t from_runtime_node_id = -1;
  std::int32_t to_runtime_node_id = -1;
  std::string from_plugin_instance_id;
  std::string to_plugin_instance_id;
  std::string stream_id;
  std::string semantics = "upstream_plugin_end_to_downstream_plugin_start";
  MeasurePathStat latency;
};

struct MeasurePathOutputTail {
  std::string output_endpoint;
  std::string customer_output_node_id;
  std::string lowered_edge_id;
  std::string stream_id;
  std::string semantics = "last_observed_work_to_public_pull";
  MeasurePathStat latency;
};

struct MeasurePathTiming {
  bool available = false;
  std::string status;
  std::string source;
  std::string reason;
  std::string aggregation = "measured_window";
  std::vector<std::string> warnings;
  MeasurePathIdentity identity;
  std::vector<MeasurePathNodeArrival> node_arrival;
  std::vector<MeasurePathInterPluginGap> inter_plugin_gap;
  std::vector<MeasurePathOutputTail> output_tail;
};

/**
 * @brief Common input/output/drop counters captured during a measurement window.
 *
 * This is the public counter shape. Raw runtime counters remain implementation details.
 */
struct MeasureCounters {
  std::uint64_t inputs_enqueued = 0;
  std::uint64_t inputs_pushed = 0;
  std::uint64_t outputs_ready = 0;
  std::uint64_t outputs_pulled = 0;
  std::uint64_t inputs_dropped = 0;
  /// Includes graph outputs evicted or refused by a dropping terminal queue.
  std::uint64_t outputs_dropped = 0;
};

/**
 * @brief Input-boundary telemetry captured during a measurement window.
 */
struct MeasureInputStats {
  std::uint64_t push_count = 0;
  std::uint64_t push_failures = 0;
  std::uint64_t pull_count = 0;
  std::uint64_t poll_count = 0;
  /// Inputs held back for an input-format change, when the Run executes directly as a single
  /// pipeline. Each is later replaced by a newer input or cancelled (both reported to
  /// `RunOptions::on_input_drop`), or released when the Run closes. Graph-backed Runs report 0.
  /// Overflow drops are counted in `MeasureCounters::inputs_dropped` instead.
  std::uint64_t dropped_frames = 0;
  std::uint64_t renegotiations = 0;
  std::uint64_t alloc_grows = 0;
  std::uint64_t growth_blocked = 0;
  std::uint64_t renegotiation_blocked = 0;

  double avg_alloc_us = 0.0;
  double avg_map_us = 0.0;
  double avg_copy_us = 0.0;
  double avg_push_us = 0.0;
  double avg_pull_wait_us = 0.0;
  double avg_decode_us = 0.0;
};

/**
 * @brief Framework-owned report returned by `MeasureScope::stop()`.
 */
struct MeasureReport {
  /// Measurement options with the `logical_batch_size` used (1 when default-constructed).
  MeasureOptions options = [] {
    MeasureOptions used;
    used.logical_batch_size = 1;
    return used;
  }();
  std::size_t warmup_iterations = 0;
  std::size_t outputs = 0;
  double elapsed_s = 0.0;
  double throughput_batches_per_s = 0.0;
  double throughput_inferences_per_s = 0.0;

  /// Queue-inclusive graph-entry to public-pull timing. In a single-flight loop this approximates
  /// user-visible latency; in async burst / queued workloads it includes queue wait and should be
  /// presented as queue residency, not standalone model latency.
  MeasureLatencyStats end_to_end;
  /// Graph: successive successful pulls across all outputs and streams. Linear: output arrivals.
  MeasureLatencyStats frame_gap;
  bool latency_samples_collected = false;
  std::string end_to_end_semantics = "queue_inclusive_graph_entry_to_public_pull";
  std::string end_to_end_interpretation =
      "Single-flight: approximates per-input latency. Async burst/queued: includes queue wait and "
      "should be presented as queue residency, not standalone latency.";
  MeasureCounters counters;
  MeasureInputStats input;
  std::vector<MeasurePluginLatency> plugin_latency;
  std::vector<MeasurePluginLatency> plugin_latency_unattributed;
  /// Queue residence spans insertion through committed dequeue in this window, including retries.
  std::vector<MeasureEdgeLatency> edge_latency;
  std::vector<MeasureEdgeLatency> edge_latency_unattributed;
  std::vector<GraphNodeMetrics> node_metrics;
  MeasurePathTiming path_timing;

  std::string plugin_latency_status;  ///< off, collected, unavailable, or failed.
  std::string plugin_latency_source;  ///< lttng or none.
  std::string message_latency_status; ///< off, collected, unavailable, or failed.
  std::string message_latency_source; ///< diagnostics, lttng, or none.
  std::string metrics_trace_dir;      ///< Retained CTF trace dir, otherwise empty.
  std::vector<std::string> warnings;
  bool trace_loss_detected = false;

  std::uint64_t graph_sample_timing_unkeyed = 0;
  std::uint64_t graph_sample_timing_misses = 0;
  PowerSummary power{}; ///< @deprecated Use `TelemetryMonitor` around the measured window.

  /// Render a compact customer-facing terminal report.
  std::string to_text() const;
  /// Render the same measured-window report as JSON. Negative indents emit one line.
  /// Values above 1024 throw `NeatError` (`misconfig.option_out_of_range`).
  std::string to_json(int indent = 2) const;
};

#ifdef SIMA_NEAT_INTERNAL
/** Framework-internal percentile sidecar that preserves MeasurePluginLatency's stable ABI. */
struct MeasurePluginLatencyPercentiles {
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  bool available = false;
};

/** Framework-internal plugin timing row with retained per-call percentile statistics. */
struct MeasurePluginLatencyWithPercentiles {
  MeasurePluginLatency metric;
  MeasurePluginLatencyPercentiles percentiles;
};

/** Framework-internal measured report used by exact component performance gates. */
struct MeasureReportWithPluginPercentiles {
  MeasureReport report;
  std::vector<MeasurePluginLatencyWithPercentiles> plugin_latency;
  std::vector<MeasurePluginLatencyWithPercentiles> plugin_latency_unattributed;
};
#endif

/**
 * @brief Observation scope for measuring an application-owned push/pull interval.
 *
 * This does not own the inference loop and does not consume outputs. Start it before
 * normal application push/pull code, then call `stop()` to get throughput, app-visible
 * latency samples, counter deltas, plugin/edge aggregation, and optional power telemetry.
 *
 * Starting a new scope on the same Run supersedes the active observations. Stopping a
 * superseded scope still reports counter deltas, elapsed time, and throughput from its
 * own start to stop, but no latency samples or optional diagnostics. It does not disturb
 * the newer scope. An optional Auto trace can replace this Run's collector. If a required
 * Lttng trace cannot start, the existing scope remains active.
 */
class MeasureScope {
public:
  MeasureScope(MeasureScope&&) noexcept;
  MeasureScope& operator=(MeasureScope&&) noexcept;
  ~MeasureScope();

  MeasureScope(const MeasureScope&) = delete;
  MeasureScope& operator=(const MeasureScope&) = delete;

  MeasureReport stop();
#ifdef SIMA_NEAT_INTERNAL
  /// Stop and return percentile sidecars without changing the stable MeasureReport ABI.
  MeasureReportWithPluginPercentiles stop_with_plugin_percentiles();
#endif
  bool stopped() const;

private:
  friend class Run;
#ifdef SIMA_NEAT_INTERNAL
  friend MeasureScope run_internal::start_measurement_on_core(std::shared_ptr<runtime::RunCore>,
                                                              const MeasureOptions&);
#endif
  struct Impl;
  explicit MeasureScope(std::unique_ptr<Impl> impl);
  static void disable_lttng_trace_identity_noexcept(Impl* impl);
  std::unique_ptr<Impl> impl_;
};

/**
 * @brief Live pipeline handle: push inputs in, pull outputs out.
 *
 * A `Run` is what `Graph::build()` returns. It owns the live GStreamer pipeline plus its
 * internal worker threads (typically 5–15 per Run, including streaming threads, dispatcher
 * pool threads, and a bus watcher). Application code drives the Run by `push()`-ing inputs
 * and `pull()`-ing outputs (or `run()` for one-shot synchronous use).
 *
 * @code
 *   auto run = graph.build(TensorList{input});
 *   run.push(TensorList{another_input});
 *   auto sample = run.pull(/ * timeout_ms = * / 100);
 * @endcode
 *
 * **Thread safety**: `push()` from one thread and `pull()` from another is safe. **Multiple
 * threads `push`-ing the same Run concurrently is NOT safe** — serialize push from one thread
 * or use external synchronization.
 *
 * Runs are **non-copyable** but **movable**. Destroying a Run shuts down its pipeline cleanly
 * (sends EOS, drains, transitions to NULL).
 *
 * @see Graph::build for how a Run is constructed
 * @see RunOptions for runtime configuration
 * @ingroup pipeline
 */
class Run {
public:
  /// Construct an empty Run; assign from `Graph::build()` before use.
  Run() = default;
  Run(const Run&) = delete;            ///< Non-copyable.
  Run& operator=(const Run&) = delete; ///< Non-copyable.

  Run(Run&&) noexcept;            ///< Move-constructible.
  Run& operator=(Run&&) noexcept; ///< Move-assignable.
  ~Run();                         ///< Cleanly tears down the pipeline.

  /// Returns `true` if the Run is alive (constructed by Graph::build, not yet stopped).
  explicit operator bool() const noexcept;
  /// Returns `true` if the input side accepts pushes (not closed).
  bool can_push() const;
  /// Returns `true` if the output side may produce more samples (pipeline not at EOS).
  bool can_pull() const;
  /// Returns `false` once the Run has been stopped or an element error ended it (see
  /// `last_error()`). A linear Run with an Output also returns `false` after its stream ends.
  bool running() const;
  /// Names accepted by `push(name, ...)` for graph-backed Runs. Empty for unnamed/linear Runs.
  std::vector<std::string> input_names() const;
  /// Names accepted by `pull(name, ...)` for graph-backed Runs. Empty for unnamed/linear Runs.
  std::vector<std::string> output_names() const;

  /**
   * @brief Push `cv::Mat` inputs into the pipeline. Multi-input models accept one Mat per ingress.
   * @return `true` once accepted. Waits for input space under every overflow policy.
   * A graph input timeout returns `false` and leaves accepted work available to drain.
   */
  bool push(const std::vector<cv::Mat>& inputs);
  /// Push `cv::Mat` inputs into a named graph ingress. Use for multi-input graphs.
  bool push(std::string_view input_name, const std::vector<cv::Mat>& inputs);
  /// Applies `RunOptions::overflow_policy` without waiting for input space.
  bool try_push(const std::vector<cv::Mat>& inputs);
  /// Non-blocking named-ingress variant.
  bool try_push(std::string_view input_name, const std::vector<cv::Mat>& inputs);
  /// Push `Tensor` inputs (one per ingress port).
  bool push(const TensorList& inputs);
  /// Push `Tensor` inputs into a named graph ingress. Use for multi-input graphs.
  bool push(std::string_view input_name, const TensorList& inputs);
  /// Non-blocking variant.
  bool try_push(const TensorList& inputs);
  /// Non-blocking named-ingress variant.
  bool try_push(std::string_view input_name, const TensorList& inputs);
  /**
   * @brief Push a batch of samples with their metadata.
   *
   * A Bundle passed directly supplies its fields as batch entries. An ordinary input receives
   * them separately; a multi-input model can consume them together, in `input_specs()` order,
   * for one inference. To send a Bundle as one event to a compatible ingress, use
   * `Sample batch; batch.push_back(bundle);` and push `batch`. `Sample{bundle}` copies the
   * Bundle; it does not wrap it.
   *
   * A batch can be partially accepted. Submit one entry per call to retry individual inputs,
   * and account for the input overflow policy when using `try_push()`.
   */
  bool push(const Sample& msgs);
  /// Push a `Sample` batch into a named graph ingress. The same batch rules apply.
  bool push(std::string_view input_name, const Sample& msgs);
  /// Non-blocking variant.
  bool try_push(const Sample& msgs);
  /// Non-blocking named-ingress variant.
  bool try_push(std::string_view input_name, const Sample& msgs);
  /// **Internal**: pushes a `GstBuffer` held by a tensor ref to preserve plugin metadata.
  bool push_holder(const std::shared_ptr<void>& holder);
  /// Non-blocking variant of `push_holder`.
  bool try_push_holder(const std::shared_ptr<void>& holder);
  /// Send EOS into the pipeline. Drain remaining outputs by continuing to pull until
  /// `PullStatus::Closed`.
  void close_input();
  /// Return the next RTSP source transition, or no value when none is pending.
  /// Retains the most recent 256 transitions across all sources.
  std::optional<SourceEvent> poll_source_event();

  /**
   * @brief Pull the next output sample with a structured status return.
   * @param timeout_ms Wait up to this many ms; `-1` waits forever; `0` is non-blocking.
   * @param out  Filled with the next sample on `Ok`.
   * @param err  Optional out-parameter populated on `Error` with a structured `PullError`.
   * @return `Ok`, `Timeout`, `Closed`, or `Error`.
   */
  PullStatus pull(int timeout_ms, Sample& out, PullError* err = nullptr);
  /**
   * @brief Pull from a named graph output with structured status.
   *
   * Use this when a graph has multiple terminal outputs. `pull()` without a name remains the
   * default-output convenience API for the common single-output case.
   */
  PullStatus pull(std::string_view output_name, int timeout_ms, Sample& out,
                  PullError* err = nullptr);
  /// Convenience pull returning an optional `Sample` (empty on timeout/closed; throws on error).
  std::optional<Sample> pull(int timeout_ms = -1);
  /// Convenience named-output pull (empty on timeout/closed; throws on error).
  std::optional<Sample> pull(std::string_view output_name, int timeout_ms = -1);
  /// Pull and unpack the next sample as a `TensorList`.
  TensorList pull_tensors(int timeout_ms = -1);
  /// Pull and unpack from a named graph output as a `TensorList`.
  TensorList pull_tensors(std::string_view output_name, int timeout_ms = -1);
  /// Pull the next sample as a `Sample` (preserves per-sample metadata).
  Sample pull_samples(int timeout_ms = -1);
  /// Pull samples from a named graph output (preserves per-sample metadata).
  Sample pull_samples(std::string_view output_name, int timeout_ms = -1);
  /// One-shot synchronous push+pull from `cv::Mat` inputs.
  TensorList run(const std::vector<cv::Mat>& inputs, int timeout_ms = -1);
  /// One-shot synchronous push+pull from `Tensor` inputs.
  TensorList run(const TensorList& inputs, int timeout_ms = -1);
  /// One-shot synchronous push+pull from `Sample` inputs.
  Sample run(const Sample& inputs, int timeout_ms = -1);

  /// Start observing a caller-owned push/pull interval without consuming outputs.
  MeasureScope start_measurement(const MeasureOptions& opt = {});
  /// Deprecated: use `start_measurement()`. True also collects plugin latency.
  [[deprecated("Plugin latency is deprecated and will be removed")]]
  MeasureScope start_measurement(bool include_plugin_latency);
  /// Returns the most recent runtime error string (empty if no error occurred).
  std::string last_error() const;

  /// Stop execution and initiate pipeline teardown.
  /// Resource release may complete asynchronously after this returns.
  void stop();
  /// Alias for `stop()`. Resource release may complete asynchronously.
  void close();

private:
  friend class MeasureScope;
#ifdef SIMA_NEAT_INTERNAL
  friend std::shared_ptr<runtime::RunCore> run_internal::release_core(Run& run);
  friend std::shared_ptr<runtime::RunCore> run_internal::core(Run& run);
  friend std::shared_ptr<const runtime::RunCore> run_internal::core(const Run& run);
#endif
  std::shared_ptr<runtime::RunCore> core_;

  explicit Run(std::shared_ptr<runtime::RunCore> core);
  void require_async_mode(const char* where) const;
  void require_async_pull_mode(const char* where) const;
  void enqueue_run_images(const std::vector<cv::Mat>& inputs);
  void enqueue_run_tensors(const TensorList& inputs);
  void enqueue_run_samples(const Sample& inputs);
  TensorList pull_tensors_strict(int timeout_ms);
  Sample pull_samples_strict(int timeout_ms);
  bool push_impl(const cv::Mat& input, bool block);
  bool push_impl(const simaai::neat::Tensor& input, bool block);
  bool push_holder_impl(const std::shared_ptr<void>& holder, bool block);
  bool push_message_impl(const Sample& msg, bool block);
  bool push_sample_impl(const Sample& msg, bool block);
  static Run create(InputStream stream, const RunOptions& opt,
                    const struct InputStreamOptions& stream_opt, RunMode mode = RunMode::Async,
                    const std::optional<InputOptions>& tensor_input_opt_for_cv = std::nullopt,
                    pipeline_internal::InputRouteProcessorPtr input_route_processor = nullptr);
  friend class Graph;
};

} // namespace simaai::neat
