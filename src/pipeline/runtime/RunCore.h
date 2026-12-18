#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "pipeline/internal/RunDiagnostics.h"
#include "pipeline/internal/RtspReconnect.h"
#include "ExecutionGraphRuntime.h"
#include "EdgeRouter.h"
#include "PipelineSegmentRuntime.h"
#include "pipeline/GraphOptions.h"
#include "pipeline/Run.h"
#include "pipeline/internal/HolderLoanGate.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace simaai::neat::graph {
struct GraphRunStats;
}

namespace simaai::neat {
class NeatError;
}

namespace simaai::neat::runtime {

struct ExecutionGraphPlan;
struct PipelineSegmentPlan;

enum class GraphSampleTimingKeyKind { OrigInputSeq, InputSeq, FrameId };

struct GraphSampleIdentityKey {
  std::string stream_id;
  GraphSampleTimingKeyKind kind = GraphSampleTimingKeyKind::OrigInputSeq;
  std::int64_t value = -1;
  bool operator==(const GraphSampleIdentityKey& other) const noexcept {
    return stream_id == other.stream_id && kind == other.kind && value == other.value;
  }
};

struct GraphSampleIdentityKeyHash {
  std::size_t operator()(const GraphSampleIdentityKey& key) const noexcept {
    std::size_t h = std::hash<std::string>{}(key.stream_id);
    h ^= static_cast<std::size_t>(key.kind) + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    h ^= std::hash<std::int64_t>{}(key.value) + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h;
  }
};

struct GraphSampleTimingState {
  std::chrono::steady_clock::time_point graph_entry_at{};
  std::string input_endpoint;
  std::uint64_t generation = 0;
  bool ambiguous = false;
};

struct GraphSampleTimingOrderEntry {
  GraphSampleIdentityKey key;
  std::uint64_t generation = 0;
};

struct GraphSampleTimingEvent {
  std::string endpoint;
  std::string stream_id;
  GraphSampleTimingKeyKind key_kind = GraphSampleTimingKeyKind::OrigInputSeq;
  std::int64_t key_value = -1;
  double timestamp_s = 0.0;
};

// Milliseconds left before `deadline`, rounded up: a positive remainder never becomes a poll.
inline int timeout_ms_until(std::chrono::steady_clock::time_point deadline,
                            std::chrono::steady_clock::time_point now) {
  return now < deadline ? static_cast<int>(
                              std::chrono::ceil<std::chrono::milliseconds>(deadline - now).count())
                        : 0;
}

// Sleeps one pull retry pause, cut to the time left before `deadline`; false once it has passed.
bool pause_before_retry(const std::optional<std::chrono::steady_clock::time_point>& deadline);

inline OverflowPolicy resolve_overflow_policy(const RunOptions& options) {
  if (options.overflow_policy != OverflowPolicy::Auto)
    return options.overflow_policy;
  return options.preset == RunPreset::Realtime ? OverflowPolicy::KeepLatest : OverflowPolicy::Block;
}

struct GraphRuntimeOptions {
  std::size_t edge_queue = 256;
  int push_timeout_ms = 5000;
  int pull_timeout_ms = 50;
  VerboseOptions verbose;
  RunOptions pipeline;
  bool queue_public_input = false;
  PowerMonitorOptions power_monitor;

  EdgeRouterOptions router_options() const {
    return EdgeRouterOptions{
        .edge_queue = edge_queue,
        // Accepted public inputs wait for reliable handoffs until the run stops.
        .push_timeout_ms = queue_public_input ? -1 : push_timeout_ms,
        .request_stop_on_backpressure = true,
    };
  }
};

GraphRuntimeOptions graph_runtime_options_from_run_options(const RunOptions& opt,
                                                           const VerboseOptions& verbose = {},
                                                           RunMode mode = RunMode::Async);

enum class PushSamplePolicy {
  // Public linear Run compatibility: image Samples may use the legacy cv::Mat ingress path
  // when the pipeline is a simple raw-image appsrc pipeline.
  PublicCompatibility,
  // Graph-internal execution: Sample is the only runtime currency. Never downgrade
  // Sample -> cv::Mat, because that drops graph identity/timing metadata.
  PreserveSample,
};

struct RunCoreStartOptions {
  pipeline_internal::SourceMonitor source_monitor;
  RunOptions run_options{};
  RunMode mode = RunMode::Async;
  std::shared_ptr<const cv::Mat> image_seed;
  std::optional<Sample> seed;
  std::optional<PipelineIngress> tensor_input_opt_for_cv;
  std::shared_ptr<void> guard;
  pipeline_internal::InputRouteProcessorPtr input_route_processor;
  std::string* last_pipeline = nullptr;
  const void* owner = nullptr;
  bool allow_startup_preflight = false;
  bool require_sink = false;
  GraphRuntimeOptions graph_options;
  std::shared_ptr<void> graph_verbose_guard;
  PushSamplePolicy push_sample_policy = PushSamplePolicy::PublicCompatibility;
  FusedEncodedOutputDispatch fused_encoded_output_dispatch;
  FusedEncodedOutputCloseDispatch fused_encoded_output_close;
  std::function<void()> after_pipeline_start_for_test;
};

// Names the single thread that must call InputStream::close(). Teardown can detach a worker
// still using the stream, so the closer has to be whichever thread exits last.
//
// Ownership only ever leaves the RunCoreOwns* values, so a handoff is never revoked.
// InputThreadOwns is claimed by compare-exchange because the input thread races it with
// RunCoreOwnsAfterInputFinished; StreamStopThreadOwns is a plain store that outranks both,
// safe because stop() writes it only after claiming task detachment and runs the
// input-thread handoff strictly afterwards.
enum class InputStreamCloseState {
  // Initial. RunCore::close() closes; the input thread has not published completion.
  RunCoreOwnsWhileInputRunning,
  // RunCore::close() closes; the input thread already exited, so the stop path joins it.
  RunCoreOwnsAfterInputFinished,
  // Stream-stop task was detached; it waits for the input thread, then closes.
  StreamStopThreadOwns,
  // Input thread was detached; it closes as its last act.
  InputThreadOwns,
  // Terminal.
  Closed,
};

struct RunCore : std::enable_shared_from_this<RunCore> {
  std::shared_ptr<pipeline_internal::SourceEvents> source_events;
  static std::shared_ptr<RunCore> start(ExecutionGraphPlan plan, RunCoreStartOptions opt);
  static std::shared_ptr<RunCore> create_graph_compat();
  static std::shared_ptr<RunCore> start_pipeline_segment(const PipelineSegmentPlan& segment,
                                                         RunCoreStartOptions opt);

  static std::shared_ptr<RunCore> start_single_pipeline(
      InputStream stream, const RunOptions& opt, const InputStreamOptions& stream_opt,
      RunMode mode = RunMode::Async,
      const std::optional<PipelineIngress>& tensor_input_opt_for_cv = std::nullopt,
      pipeline_internal::InputRouteProcessorPtr input_route_processor = nullptr,
      std::function<void()> after_pipeline_start_for_test = {});

  ~RunCore();

  bool valid() const noexcept;
  bool can_push() const;
  bool can_pull() const;
  bool running() const;
  std::vector<std::string> input_names() const;
  std::vector<std::string> output_names() const;

  void close_input();
  void stop();
  void stop_graph();
  void close();

  bool push_samples(const Sample& msgs, bool block = true);
  // Graph edges carry one sample, including a joined multi-input bundle.
  bool push_pipeline_sample(const Sample& sample, bool block = true);
  bool push_named_samples(std::string_view input_name, const Sample& msgs, bool block = true);
  PullStatus pull(int timeout_ms, Sample& out, PullError* err = nullptr,
                  bool acquire_output_loan = true, bool defer_source_stop = false);
  PullStatus pull_impl(int timeout_ms, Sample& out, PullError* err, bool acquire_output_loan,
                       bool defer_source_stop, std::uint64_t run_sequence_count);
  PullStatus pull_named_output(std::string_view output_name, int timeout_ms, Sample& out,
                               PullError* err = nullptr);
  // A default-route item left this Run without run() returning it: the app pulled its output
  // (`pulled`), or Core dropped the input or its output. `item` is null when the departing input's
  // number is not known (a queued input before numbering, or a frame InputStream discarded during
  // a format change). Settles one push() or, for a pull, one output a timed-out run() owes
  // (RunPull.cpp).
  // Drop sites must call it before the output that replaces the dropped one can be pulled.
  void settle_departed_item(const Sample* item, bool pulled);
  // An output queue dropped `output`. Behind a public Run that is the queue run() pulls from, so
  // the number is kept for run()'s check; it then settles like any other drop.
  void settle_dropped_output(const Sample& output);
  std::optional<Sample> pull_optional(int timeout_ms = -1);
  bool attach_public_output_loan(Sample& sample, std::string* err = nullptr);

  RunStats stats() const;
  InputStreamStats input_stats() const;
  RunDiagSnapshot diag_snapshot() const;
  std::string last_error() const;
  std::optional<PullError> last_error_detail() const;
  std::string diagnostics_summary() const;
  std::optional<PullError> wait_for_report_bearing_error(std::chrono::milliseconds timeout) const;

  ExecutionGraphRuntime& graph_execution();
  const ExecutionGraphRuntime& graph_execution() const;
  bool graph_stop_requested() const;
  void graph_signal_stop();
  void set_terminal_error(PullError err);
  void set_terminal_error(const NeatError& err);
  void graph_request_stop(const std::string& err);
  void graph_request_stop(PullError err);
  void graph_request_stop(const NeatError& err);
  void graph_request_stop_from_pipeline(const std::shared_ptr<RunCore>& pipeline_core,
                                        bool has_pull_worker);
  void graph_encoded_output_completed(PipelineSegmentRuntime& pipe, std::size_t branch,
                                      const PullError* reason);
  void graph_pipeline_completed(std::size_t pipeline_index,
                                std::optional<PullError> close_detail = std::nullopt);
  void graph_stage_worker_completed(std::size_t group_index);
  void graph_realtime_link_completed(std::size_t link_index);
  void graph_producer_completed(simaai::neat::graph::NodeId producer_node);
  void graph_target_producer_completed(const DownstreamTarget& target);
  bool graph_begin_public_push();
  void graph_end_public_push();
  bool graph_public_input_closed() const;
  void graph_close_public_input();
  void graph_forward_public_input_completion();
  void graph_mark_downstream_close_provenance(simaai::neat::graph::NodeId producer_node,
                                              const PullError* source_close_detail);
  std::optional<PullError> graph_last_error_detail() const;
  std::optional<PullError> graph_close_detail(simaai::neat::graph::NodeId sink_node) const;
  bool graph_sink_drained(simaai::neat::graph::NodeId node_id) const;
  bool ensure_graph_pipeline_built(std::size_t index, const Sample& sample, std::string* err,
                                   bool allow_startup_preflight = false,
                                   bool cancel_on_public_input_close = false,
                                   PullError* current_failure = nullptr);
  bool graph_dispatch_to_stage_group(std::size_t group_index, simaai::neat::graph::PortId port,
                                     Sample&& sample, std::size_t edge_index,
                                     const EdgeRouterOptions& options,
                                     bool cancel_on_public_input_close = false);
  bool graph_dispatch_direct_input(const PipelineSegmentRuntime& pipe, graph::PortId port,
                                   Sample sample, const EdgeRouterOptions& options,
                                   bool cancel_on_public_input_close);
  bool graph_push(simaai::neat::graph::NodeId node_id, simaai::neat::graph::PortId port,
                  bool has_port, const Sample& sample, const EdgeRouterOptions& options);
  void record_graph_sample_entry(std::string_view endpoint, const Sample& sample,
                                 std::chrono::steady_clock::time_point at);
  void record_graph_sample_output(std::string_view endpoint, const Sample& sample,
                                  std::chrono::steady_clock::time_point at);
  void graph_sanitize_pipeline_input(std::size_t index, Sample& sample);
  void graph_restore_stream_id_if_needed(std::size_t index, Sample& sample);
  std::optional<RuntimeSinkQueueMsg> graph_pull_msg(simaai::neat::graph::NodeId node_id,
                                                    int timeout_ms);
  std::optional<RuntimeSinkQueueMsg>
  graph_pull_msg_with_restore_reservation(simaai::neat::graph::NodeId node_id, int timeout_ms);
  bool graph_restore_sink_front(simaai::neat::graph::NodeId node_id, RuntimeSinkQueueMsg&& msg);
  bool graph_restore_reserved_sink_front(simaai::neat::graph::NodeId node_id,
                                         RuntimeSinkQueueMsg&& msg);
  bool graph_release_sink_restore_reservation(simaai::neat::graph::NodeId node_id);
  std::optional<Sample> graph_pull(simaai::neat::graph::NodeId node_id, int timeout_ms);
  GraphSinkQueue::Delivery graph_sink_delivery(graph::NodeId sink) const;
  // Releases realtime credits and applies Owned copying to a sample leaving a graph sink.
  void graph_finish_sink_pull(Sample& sample, GraphSinkQueue::Delivery delivery);

  RunOptions opt;
  RunMode mode = RunMode::Async;
  pipeline_internal::InputMemoryTarget model_input_allocation =
      pipeline_internal::InputMemoryTarget::Unspecified;

  // Phase 3B: the existing linear Run path is represented as one default
  // pipeline segment. Later Phase 3 slices will generalize this to a vector of
  // segments behind one ExecutionGraphPlan.
  PipelineSegmentRuntime pipeline;
  std::unique_ptr<ExecutionGraphRuntime> graph_execution_;
  // When a public Graph::build() compiles to a single linear pipeline, runtime
  // intentionally collapses to the lower-overhead legacy single-pipeline Run
  // path. Keep the compiled plan for reporting/visualization so graph metrics
  // can still show the customer's Graph::add topology instead of falling back
  // to node-metric order.
  std::unique_ptr<ExecutionGraphPlan> graph_export_plan_;
  GraphRuntimeOptions graph_options;
  PushSamplePolicy push_sample_policy = PushSamplePolicy::PublicCompatibility;
  pipeline_internal::HolderLoanGatePtr holder_loan_gate;
  // Loan stalls of public graph outputs, by output node.
  std::mutex graph_loan_stall_mu;
  std::unordered_map<simaai::neat::graph::NodeId, LoanStall> graph_loan_stalls;
  std::shared_ptr<simaai::neat::graph::GraphRunStats> graph_stats;

  std::uint64_t latency_count = 0;
  double latency_mean_ms = 0.0;
  double latency_min_ms = 0.0;
  double latency_max_ms = 0.0;
  std::chrono::steady_clock::time_point created_at{};
  std::chrono::system_clock::time_point created_wall_at{};
  std::chrono::system_clock::time_point closed_wall_at{};
  std::string run_id;
  std::chrono::steady_clock::time_point first_output_at{};
  std::chrono::steady_clock::time_point last_output_at{};
  std::chrono::steady_clock::time_point first_pull_at{};
  std::chrono::steady_clock::time_point last_pull_at{};
  std::chrono::steady_clock::time_point measurement_last_output_at{};
  bool output_timing_init = false;
  bool pull_timing_init = false;
  bool measurement_active = false;
  bool measurement_output_timing_init = false;
  std::chrono::steady_clock::time_point measurement_started_at{};
  std::vector<double> measurement_latencies_ms;
  std::vector<double> measurement_frame_gaps_ms;
  std::vector<GraphSampleTimingEvent> measurement_graph_entries;
  std::vector<GraphSampleTimingEvent> measurement_graph_pulls;

  std::atomic<std::uint64_t> inputs_enqueued{0};
  std::atomic<std::uint64_t> inputs_dropped{0};
  std::atomic<std::uint64_t> inputs_pushed{0};
  std::atomic<std::uint64_t> outputs_ready{0};
  std::atomic<std::uint64_t> outputs_pulled{0};
  std::atomic<std::uint64_t> outputs_dropped{0};
  // Upper bound on late default outputs. Caller-provided sequences cannot be correlated safely.
  std::atomic<std::uint64_t> run_outputs_owed{0};
  std::atomic<std::int64_t> next_public_graph_input_seq{0};
  std::string error;
  std::atomic<bool> push_refused_after_close{false};
  std::atomic<bool> caller_supplied_sequence{false};
  // run() refuses while outputs of push() calls are unpulled (RunPull.cpp). Every default-route
  // item that leaves without run() returning it goes through settle_departed_item().
  std::atomic<std::int64_t> newest_push_seq{-1}; // graph Runs; single-pipeline Runs derive it
  std::atomic<std::int64_t> highest_pulled_seq{-1};
  // Highest number dropped by the queue run() pulls from (settle_dropped_output).
  std::atomic<std::int64_t> highest_dropped_seq{-1};
  std::atomic<std::uint64_t> push_items_settled{0};
  std::atomic<std::uint64_t> core_drops{0};    // Core drops settled by position, see the check
  std::atomic<std::int64_t> run_inputs_end{0}; // numbers below it belong to run() calls
  std::atomic<bool> unnumbered_output_pulled{false};
  struct RunMark {
    std::uint64_t enqueued = 0, settled = 0, dropped = 0;
  };
  RunMark last_run_mark; // Only the thread that calls run() reads or writes it.
  // Set by Run::Run: only a core behind a public Run settles pushes. Graph segment children and
  // GraphRun cores never do; a child that takes its graph's default input or ends at its default
  // Output forwards its input evictions, format-change discards and output-queue drops to that
  // graph's core.
  std::atomic<bool> owned_by_run{false};
  // Set by ensure_graph_pipeline_built, before the child is published, on a child that takes the
  // graph's default input or ends at its default Output: that child's input evictions,
  // format-change discards and output-queue drops settle on the graph's core.
  std::weak_ptr<RunCore> default_output_owner;
  std::optional<PullError> terminal_error_detail;
  std::string diag_sysinfo;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  std::unique_ptr<PowerMonitor> power_monitor; // Deprecated RunOptions::power_monitor.
#pragma GCC diagnostic pop
  std::shared_ptr<void> graph_verbose_guard;
  std::atomic<bool> graph_output_rate_reported{false};
  std::atomic<bool> graph_sched_reported{false};

  mutable std::mutex latency_mu;
  mutable std::mutex graph_sample_timing_mu;
  // A graph transport thread may observe EOS while the graph owner is tearing
  // down the same child pipeline. Only one caller may join its worker threads.
  mutable std::mutex stop_mu;
  // Set only by stop(), unlike stop_requested, which end of stream also sets. Atomic so a
  // pull can read it without stop_mu, which stop() holds while it joins streaming threads.
  std::atomic<bool> stop_started{false};
  std::unordered_map<GraphSampleIdentityKey, GraphSampleTimingState, GraphSampleIdentityKeyHash>
      graph_sample_timing_by_key;
  std::deque<GraphSampleTimingOrderEntry> graph_sample_timing_order;
  std::size_t graph_sample_timing_capacity = 4096;
  std::uint64_t graph_sample_timing_generation = 0;
  std::atomic<std::uint64_t> graph_sample_timing_unkeyed{0};
  std::atomic<std::uint64_t> graph_sample_timing_misses{0};
  mutable std::mutex error_mu;
  bool latency_init = false;
  std::atomic<bool> stop_requested{false};
  // Who must close `pipeline.stream`; `closed` below only records close() being entered.
  std::atomic<InputStreamCloseState> stream_close_state{
      InputStreamCloseState::RunCoreOwnsWhileInputRunning};
  std::atomic<bool> closed{false};
  bool diag_enabled = false;
  std::atomic<bool> diag_logged{false};
  std::int64_t first_input_seq = 0;
};

void initialize_run_identity(RunCore& core);

// A frame a pull took from a graph sink with its slot reserved. The pull hands the frame on or puts
// it back; if the pull unwinds first, the slot is released, so waiters on a closed sink still end.
class ReservedSinkFrame {
public:
  ReservedSinkFrame(RunCore& core, simaai::neat::graph::NodeId node) noexcept
      : core_(&core), node_(node) {}
  ReservedSinkFrame(const ReservedSinkFrame&) = delete;
  ReservedSinkFrame& operator=(const ReservedSinkFrame&) = delete;
  ~ReservedSinkFrame() {
    if (core_) {
      (void)core_->graph_release_sink_restore_reservation(node_);
    }
  }

  // The frame was handed on.
  void release() {
    (void)core_->graph_release_sink_restore_reservation(node_);
    core_ = nullptr;
  }

  // Puts the frame back at the front of the sink; false if it held no reservation.
  bool restore(RuntimeSinkQueueMsg&& msg) {
    const bool restored = core_->graph_restore_reserved_sink_front(node_, std::move(msg));
    core_ = nullptr;
    return restored;
  }

private:
  RunCore* core_;
  simaai::neat::graph::NodeId node_;
};

} // namespace simaai::neat::runtime
