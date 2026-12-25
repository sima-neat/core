/**
 * @file
 * @ingroup pipeline
 * @brief Run — the live pipeline returned by Graph::build, plus runtime options and diagnostics.
 *
 * `Run` is what a `Graph` becomes when built. It owns the running GStreamer pipeline,
 * its internal threads (typically 5–15: one per element thread boundary, plus dispatcher
 * workers, plus a bus watcher), and its bounded queues. Application code interacts with a
 * Run by pushing `TensorList` inputs (`push`) and pulling outputs (`pull(timeout)`, a
 * `Result<TensorList>`) — or `run()` for a push+pull convenience call on an existing runner.
 * Use `Graph::run(...)` when you want one-shot graph execution without owning a long-lived
 * runner.
 *
 * This header also defines:
 *   - `OverflowPolicy` — how `try_push()` handles a full input queue.
 *   - `RunPreset` — preset bundles for common workloads (realtime, balanced, reliable).
 *   - `RunOptions` — runtime knobs (queue depth, overflow policy, output memory).
 *   - `MeasureScope` / `MeasureReport` — the canonical measurement surface.
 *
 * @see Graph::build for how a Run is constructed
 * @see GraphOptions for build-time options (Run takes runtime options here)
 * @see "Runs: the live pipeline (and the timing decision)" (§0.13 of the design deep dive)
 */
#pragma once

#include "nodes/io/Input.h"
#include "pipeline/GraphMetrics.h"
#include "pipeline/PowerTelemetry.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/Result.h"
#include "policy/OverflowPolicy.h"

#include <chrono>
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
// Core's own calls of Run's deprecated forms (Model::Runner, the stage runner, the Python module):
// the same behavior without the deprecation warning, which is for the application's own calls.
bool push_mats(Run& run, const std::vector<cv::Mat>& inputs);
std::optional<Sample> pull_optional(Run& run, int timeout_ms);
std::optional<Sample> pull_optional(Run& run, std::string_view output_name, int timeout_ms);
TensorList pull_tensors(Run& run, int timeout_ms);
TensorList pull_tensors(Run& run, std::string_view output_name, int timeout_ms);
Sample pull_samples(Run& run, int timeout_ms);
Sample pull_samples(Run& run, std::string_view output_name, int timeout_ms);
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
 * using device (CMA) memory. Explicit CPU conversion remains available through
 * Tensor::cpu().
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
      false; ///< Force a copy of every pushed input (useful when the source buffer is short-lived
             ///< or reused as soon as push returns: otherwise the Run may keep its storage).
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
  int indent = 2;
};

/// Backward-compatible name for the previous graph-run export option spelling.
using GraphRunAutoExportOptions = RunAutoExportOptions;

/**
 * @brief The runtime that executes a process's Models and Graphs (`simaai::neat::set_backend`,
 * `neat/runtime.h`).
 *
 * `Dataflow` is the Neat Dataflow runtime, available in builds configured with it. A Run it does
 * not carry fails at its build with a `NeatError` that names what is not carried and how to select
 * `GStreamer`; nothing is built on GStreamer in its place. `GStreamer` is the GStreamer runtime.
 * @ingroup pipeline
 */
enum class RunBackend {
  Dataflow,  ///< The Neat Dataflow runtime.
  GStreamer, ///< The GStreamer runtime.
};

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
   */
  int queue_depth = 4;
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
   * unlimited, as a negative timeout does in `Run::pull(std::chrono::milliseconds)`.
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
   * the first `pull(timeout)`.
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
   * @brief Optional callback for frames discarded while the input stream changes format.
   *
   * Useful for telemetry — log the drop reason, update a counter, etc. Callback runs on the
   * pushing thread; keep it short.
   */
  std::function<void(const struct InputDropInfo&)> on_input_drop;
};

/**
 * @brief Diagnostic record for a dropped input frame.
 *
 * Passed to the `on_input_drop` callback in `RunOptions`. Contains enough info to identify
 * which frame was dropped and why, for telemetry and post-mortem analysis.
 * @ingroup diagnostics
 */
struct InputDropInfo {
  SampleKind kind = SampleKind::Unknown; ///< What kind of sample was dropped (image, tensor, etc.).
  std::string media_type;                ///< MIME-style media type of the dropped sample.
  std::string format;                    ///< Format token (e.g., `"NV12"`, `"FP32"`).
  int width = -1;                        ///< Frame width in pixels (-1 if not applicable).
  int height = -1;                       ///< Frame height in pixels (-1 if not applicable).
  int depth = -1;                        ///< Channel depth (-1 if not applicable).
  int64_t frame_id = -1;                 ///< Source-assigned frame ID, if any.
  std::string stream_id;                 ///< Stream identifier (multi-stream pipelines).
  std::string port_name;                 ///< Ingress port name (multi-input models).
  std::string reason; ///< Why the pending input was discarded during a format change.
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
  int logical_batch_size = 1;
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
  /// Frames an overflow policy dropped. Under `OverflowPolicy::KeepLatest` with several Outputs,
  /// the accepted frames that the Output which missed most did not get.
  std::uint64_t inputs_dropped = 0;
  /// On the Dataflow backend: the results that an Output with OutputOptions::drop dropped, those
  /// that only one of several Outputs did not get, and the frames that a VideoSender dropped or
  /// could not send whole. GStreamer does not count what an Output drops.
  std::uint64_t outputs_dropped = 0;
};

/**
 * @brief Input-boundary telemetry captured during a measurement window.
 */
struct MeasureInputStats {
  /// Dataflow backend: `push` and `try_push` calls that returned `true`. GStreamer backend:
  /// buffers the Run's own input stream gave the pipeline (0 for a Run whose input goes
  /// through the graph router).
  std::uint64_t push_count = 0;
  std::uint64_t push_failures = 0;
  /// Dataflow backend: outputs pulled. GStreamer backend: samples the input stream took from
  /// its sink.
  std::uint64_t pull_count = 0;
  std::uint64_t poll_count = 0;
  /// Dataflow backend: frames an overflow policy dropped (`OverflowPolicy::KeepLatest`,
  /// `OverflowPolicy::DropIncoming`), each counted once. GStreamer backend: buffers held back
  /// for a change of caps, never the policy's drops. On both backends the policy's drops are
  /// `MeasureCounters::inputs_dropped`.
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
  /// GStreamer backend: making Tensors of a pulled sample, in a Run without named endpoints. Always
  /// 0 on the Dataflow backend, which has no such step.
  double avg_decode_us = 0.0;
};

/**
 * @brief Framework-owned report returned by `MeasureScope::stop()`.
 */
struct MeasureReport {
  MeasureOptions options;
  std::size_t warmup_iterations = 0;
  std::size_t outputs = 0;
  double elapsed_s = 0.0;
  double throughput_batches_per_s = 0.0;
  double throughput_inferences_per_s = 0.0;

  /// Queue-inclusive graph-entry to public-pull timing. In a single-flight loop this approximates
  /// user-visible latency; in async burst / queued workloads it includes queue wait and should be
  /// presented as queue residency, not standalone model latency.
  MeasureLatencyStats end_to_end;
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
  std::vector<MeasureEdgeLatency> edge_latency;
  std::vector<MeasureEdgeLatency> edge_latency_unattributed;
  std::vector<GraphNodeMetrics> node_metrics; ///< Per node of the Graph, on both backends.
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
  /// Render the same measured-window report as JSON.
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
 * pool threads, and a bus watcher). Application code drives the Run by pushing `TensorList`
 * inputs (`push`) and pulling outputs (`pull(timeout)`, a `Result<TensorList>`), or by `run()`
 * for one-shot synchronous use.
 *
 * @code
 *   auto run = graph.build(TensorList{input});
 *   run.push(TensorList{another_input});
 *   auto out = run.pull(std::chrono::milliseconds(100));  // Result<TensorList>
 * @endcode
 *
 * **Thread safety**: `push` from one thread and `pull` from another is safe. **Multiple
 * threads `push`-ing the same Run concurrently is NOT safe** — serialize push from one thread
 * or use external synchronization.
 *
 * Runs are **non-copyable** but **movable**. Destroying a Run shuts down its pipeline cleanly
 * (sends EOS, drains, transitions to NULL).
 *
 * @see Graph::build for how a Run is constructed
 * @see RunOptions for runtime configuration
 * @see "Runs and the parallelism story" (§0.13 of the design deep dive)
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
  /// Returns `true` if the pipeline is in PLAYING state.
  bool running() const;
  /// Names accepted by `push(name, ...)` for graph-backed Runs. Empty for unnamed/linear Runs.
  std::vector<std::string> input_names() const;
  /// Names accepted by `pull(name, ...)` for graph-backed Runs. Empty for unnamed/linear Runs.
  std::vector<std::string> output_names() const;

  /**
   * @brief Push `cv::Mat` inputs into the pipeline. Multi-input models accept one Mat per ingress.
   * @return `true` once accepted. Waits for input space under every overflow policy.
   * A graph input timeout returns `false` and leaves accepted work available to drain.
   * @deprecated Use `push(TensorList{Tensor::from_cv_mat(mat, format, memory)})`. On the
   * GStreamer backend the first call in a process writes a one-line warning to stderr; on the
   * Dataflow backend this and every other deprecated form throws `NeatError` at the call.
   */
  [[deprecated("use push(TensorList{Tensor::from_cv_mat(mat, format, memory)})")]]
  bool push(const std::vector<cv::Mat>& inputs);
  /// Push `cv::Mat` inputs into a named graph ingress. Use for multi-input graphs.
  /// @deprecated Use `push(input_name, TensorList{Tensor::from_cv_mat(mat, format, memory)})`.
  [[deprecated("use push(input_name, TensorList{Tensor::from_cv_mat(mat, format, memory)})")]]
  bool push(std::string_view input_name, const std::vector<cv::Mat>& inputs);
  /// Applies `RunOptions::overflow_policy` without waiting for input space.
  /// @deprecated Use `try_push(TensorList{Tensor::from_cv_mat(mat, format, memory)})`.
  [[deprecated("use try_push(TensorList{Tensor::from_cv_mat(mat, format, memory)})")]]
  bool try_push(const std::vector<cv::Mat>& inputs);
  /// Non-blocking named-ingress variant.
  /// @deprecated Use `try_push(input_name, TensorList{Tensor::from_cv_mat(mat, format, memory)})`.
  [[deprecated("use try_push(input_name, TensorList{Tensor::from_cv_mat(mat, format, memory)})")]]
  bool try_push(std::string_view input_name, const std::vector<cv::Mat>& inputs);
  /**
   * @brief Push `Tensor` inputs (one per ingress port).
   *
   * The list is one item: one tensor is a leaf, several are a positional record (`run.push({t})`,
   * `run.push({a, b})`). The first tensor's stamp proposes the item's `stream_name`, `frame_id`,
   * `source_time` and `flags` (`Tensor::with_stamp`; a pulled tensor carries its stamp); a tensor
   * without a stamp proposes nothing, and the runtime writes `seq` and `publish_time`. A list of
   * one positional record (`Tensor::record`) pushes the record's fields; a record inside a list of
   * several tensors is refused (`misconfig.input_shape`). A list of one Tensor from this Run's
   * `alloc(name)` commits it (see `alloc`).
   *
   * The Run may keep the pushed tensor's storage instead of copying it (every push form, `try_push`
   * included): GStreamer copies it later on Core's input thread; the Dataflow runtime keeps a
   * CPU tensor's `TensorBuffer` until the item is pulled and returns that storage itself from
   * `pull`. Do not change a pushed tensor's bytes while any `Tensor` shares its storage; set
   * `RunAdvancedOptions::copy_input` to copy at the push.
   * @return `true` once queued; `false` when the input is closed or the Run stopped.
   */
  bool push(const TensorList& inputs);
  /// Push `Tensor` inputs into a named graph ingress. Use for multi-input graphs. Otherwise as
  /// `push(const TensorList&)`.
  bool push(std::string_view input_name, const TensorList& inputs);
  /// Non-blocking variant. The list's stamp and records as `push(const TensorList&)`; a Tensor from
  /// `alloc(name)` is read like any CPU tensor (a copy) and stays writable: `push` commits it.
  bool try_push(const TensorList& inputs);
  /// Non-blocking named-ingress variant.
  bool try_push(std::string_view input_name, const TensorList& inputs);
  /// Push a Sample with its metadata. A bundle is submitted in order. A sample that the input does
  /// not take fails the call before any of them is queued (GStreamer backend: a named input); a
  /// full input or a close can still leave the bundle partially accepted. Submit one sample per
  /// call when retrying individual inputs.
  bool push(const Sample& msgs);
  /// Push full `Sample` inputs into a named graph ingress. Use for multi-input graphs.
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
   *
   * The form for a `Sample`'s metadata (`attributes`, `caps_string`, `dts_ns`, `duration_ns`,
   * Bundle field names), which the `Result<TensorList>` of `pull(std::chrono::milliseconds)` does
   * not carry.
   * @param timeout_ms Wait up to this many ms; `-1` waits forever; `0` is non-blocking.
   * @param out  Filled with the next sample on `Ok`.
   * @param err  Optional out-parameter populated on `Error` with a structured `PullError`.
   * @return `Ok`, `Timeout`, `Closed`, or `Error`.
   */
  PullStatus pull(int timeout_ms, Sample& out, PullError* err = nullptr);
  /**
   * @brief Pull from a named graph output with structured status.
   *
   * Use this when a graph has multiple terminal outputs; `pull(int, Sample&, PullError*)` without
   * a name reads the single output.
   */
  PullStatus pull(std::string_view output_name, int timeout_ms, Sample& out,
                  PullError* err = nullptr);
  /**
   * @brief Convenience pull returning an optional `Sample` (empty on timeout/closed; throws on
   * error).
   * @deprecated Use `pull(std::chrono::milliseconds)`, which returns a `Result<TensorList>` with
   * the outcome; for the Sample's metadata, `pull(int, Sample&, PullError*)`. On the GStreamer
   * backend the first call in a process writes a one-line warning to stderr; on the Dataflow
   * backend the call throws `NeatError`.
   */
  [[deprecated("use pull(std::chrono::milliseconds) -> Result<TensorList>; for Sample metadata, "
               "pull(int, Sample&, PullError*)")]]
  std::optional<Sample> pull(int timeout_ms = -1);
  /// Convenience named-output pull (empty on timeout/closed; throws on error).
  /// @deprecated Use `pull(output_name, std::chrono::milliseconds)`; for the Sample's metadata,
  /// `pull(output_name, int, Sample&, PullError*)`.
  [[deprecated("use pull(output_name, std::chrono::milliseconds) -> Result<TensorList>; for Sample "
               "metadata, pull(output_name, int, Sample&, PullError*)")]]
  std::optional<Sample> pull(std::string_view output_name, int timeout_ms = -1);
  /// Pull and unpack the next sample as a `TensorList`.
  /// @deprecated Use `pull(std::chrono::milliseconds)`; `Tensor::leaves()` flattens a record.
  [[deprecated("use pull(std::chrono::milliseconds) -> Result<TensorList>")]]
  TensorList pull_tensors(int timeout_ms = -1);
  /// Pull and unpack from a named graph output as a `TensorList`.
  /// @deprecated Use `pull(output_name, std::chrono::milliseconds)`.
  [[deprecated("use pull(output_name, std::chrono::milliseconds) -> Result<TensorList>")]]
  TensorList pull_tensors(std::string_view output_name, int timeout_ms = -1);
  /// Pull the next sample as a `Sample` (preserves per-sample metadata).
  /// @deprecated Use `pull(std::chrono::milliseconds)` per item; for the Sample's metadata,
  /// `pull(int, Sample&, PullError*)`.
  [[deprecated("use pull(std::chrono::milliseconds) per item; for Sample metadata, "
               "pull(int, Sample&, PullError*)")]]
  Sample pull_samples(int timeout_ms = -1);
  /// Pull samples from a named graph output (preserves per-sample metadata).
  /// @deprecated Use `pull(output_name, std::chrono::milliseconds)` per item; for the Sample's
  /// metadata, `pull(output_name, int, Sample&, PullError*)`.
  [[deprecated("use pull(output_name, std::chrono::milliseconds) per item; for Sample metadata, "
               "pull(output_name, int, Sample&, PullError*)")]]
  Sample pull_samples(std::string_view output_name, int timeout_ms = -1);
  /// One-shot synchronous push+pull from `cv::Mat` inputs.
  TensorList run(const std::vector<cv::Mat>& inputs, int timeout_ms = -1);
  /// One-shot synchronous push+pull from `Tensor` inputs.
  TensorList run(const TensorList& inputs, int timeout_ms = -1);
  /// One-shot synchronous push+pull from `Sample` inputs.
  Sample run(const Sample& inputs, int timeout_ms = -1);

  // ── TensorList verbs ───────────────────────────────────────────────────────────────────────────
  // Core's Tensor surface is TensorList-only: push a TensorList (above), pull a
  // Result<TensorList>; no verb takes or returns a single Tensor but alloc().
  /**
   * @brief Pull the next output item of the Run's single output as a `TensorList`, in a `Result`.
   *
   * `timeout` 0 polls, a positive timeout waits up to it, a negative one (or one too large to
   * add to the current time) waits without limit. The Result is `Ok` with the item's tensors,
   * `Timeout`, `Closed` once the input was closed and everything was pulled, or `Error` with the
   * code and message (`Result::error()`). The list holds one tensor for a leaf and one per field,
   * in order, for an item of several tensors (a positional record); every tensor of it carries
   * the item's `stamp()`. A result matched by capture time (`OutputOptions::match_within`) holds
   * one tensor per branch, each with the stamp of its own item.
   */
  Result<TensorList> pull(std::chrono::milliseconds timeout);
  /// Pull from the output named `output_name`; otherwise as `pull(std::chrono::milliseconds)`.
  Result<TensorList> pull(std::string_view output_name, std::chrono::milliseconds timeout);
  /**
   * @brief Push `input` and wait for its output: `push(input)` then `pull` without limit.
   * @throws NeatError when the push is refused or the pull ends without an item.
   */
  TensorList operator()(const TensorList& input);
  /**
   * @brief Deliver every item of the single output to `callback` as a `TensorList` (as `pull`
   * returns it), in order, on a thread the Run owns, instead of `pull`.
   *
   * Delivery ends when the output closes, at `stop()`/`close()` (which wait for the callback in
   * progress), or at the first error (then `last_error()` says which; an exception thrown by the
   * callback ends it the same way). The output is the callback's: a `pull` of it returns
   * `PullStatus::Error`. One callback per output.
   * @throws NeatError for an unknown output, or one that already has a callback.
   */
  void on_output(std::function<void(TensorList)> callback);
  /// Deliver the output named `output_name` to `callback`; otherwise as `on_output(callback)`.
  void on_output(std::string_view output_name, std::function<void(TensorList)> callback);
  /**
   * @brief A writable Tensor for the input named `input_name`, to fill and then push in a list.
   *
   * The input must be declared with a shape whose every axis is fixed or bounded
   * (`Graph::input(name, shape, dtype, max_shape)`); the Tensor has the declared dtype and the
   * bound shape (lower `shape` on a dynamic axis before the push to push less). Pushing it alone
   * in a list into this Run (`run.push(name, {tensor})`, or `run.push({tensor})`) is its commit: it
   * is pushed once, and after the push it is empty (`map()` gives no data); release its Mappings
   * first. A push the Run refuses leaves it writable; any other push (another Run, `try_push`, a
   * list of several tensors, the Sample verbs) reads it like a CPU tensor. On the Dataflow backend
   * it is a slot of the input's pool, published without a copy (dropping it unpushed returns the
   * slot); on the GStreamer backend it is CPU memory.
   * @throws NeatError for an unknown or undeclared input, or a stopped Run.
   */
  Tensor alloc(std::string_view input_name);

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
  friend bool run_internal::push_mats(Run& run, const std::vector<cv::Mat>& inputs);
  friend std::optional<Sample> run_internal::pull_optional(Run& run, int timeout_ms);
  friend std::optional<Sample> run_internal::pull_optional(Run& run, std::string_view output_name,
                                                           int timeout_ms);
  friend TensorList run_internal::pull_tensors(Run& run, int timeout_ms);
  friend TensorList run_internal::pull_tensors(Run& run, std::string_view output_name,
                                               int timeout_ms);
  friend Sample run_internal::pull_samples(Run& run, int timeout_ms);
  friend Sample run_internal::pull_samples(Run& run, std::string_view output_name, int timeout_ms);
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
  // The deprecated forms' bodies, without their warning (RunDeprecation.h).
  bool push_mats_impl(const std::vector<cv::Mat>& inputs);
  bool push_mats_impl(std::string_view input_name, const std::vector<cv::Mat>& inputs);
  bool try_push_mats_impl(const std::vector<cv::Mat>& inputs);
  bool try_push_mats_impl(std::string_view input_name, const std::vector<cv::Mat>& inputs);
  std::optional<Sample> pull_optional_impl(int timeout_ms);
  std::optional<Sample> pull_optional_impl(std::string_view output_name, int timeout_ms);
  TensorList pull_tensors_impl(int timeout_ms);
  TensorList pull_tensors_impl(std::string_view output_name, int timeout_ms);
  Sample pull_samples_impl(int timeout_ms);
  Sample pull_samples_impl(std::string_view output_name, int timeout_ms);
  static Run create(InputStream stream, const RunOptions& opt,
                    const struct InputStreamOptions& stream_opt, RunMode mode = RunMode::Async,
                    const std::optional<InputOptions>& tensor_input_opt_for_cv = std::nullopt,
                    pipeline_internal::InputRouteProcessorPtr input_route_processor = nullptr);
  friend class Graph;
};

} // namespace simaai::neat
