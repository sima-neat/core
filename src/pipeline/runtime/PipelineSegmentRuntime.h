#pragma once
#ifndef SIMA_NEAT_INTERNAL
#error "Internal header. Not part of the public API."
#endif

#include "internal/InputStream.h"
#include "ExecutionGraphPlan.h"
#include "pipeline/internal/InputRouteProcessor.h"
#include "pipeline/Run.h"

#include <opencv2/core/mat.hpp>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace simaai::neat {

namespace pipeline_internal {
class BusErrorObserver;
} // namespace pipeline_internal

namespace graph::runtime {
template <typename T> class BlockingQueue;
}

enum class QueuedInputKind {
  Mat,
  Tensor,
  Holder,
  Message,
};

struct InputItem {
  QueuedInputKind kind = QueuedInputKind::Mat;
  cv::Mat mat;
  simaai::neat::Tensor tensor;
  std::shared_ptr<void> holder;
  // Output loans of the frame behind `holder`, from the push until the stream has handed them to
  // the downstream buffer.
  std::vector<std::shared_ptr<void>> holder_loans;
  Sample msg;
  // The caller's port_name when an input route rebuilt `msg`; on_input_drop reports it.
  std::string drop_port;
};

namespace runtime {

struct RunCore;

// When exhausted loan credits first kept a queued output from being delivered, and whether
// that stall has been reported. Cleared when an output is delivered.
struct LoanStall {
  std::optional<std::chrono::steady_clock::time_point> since;
  bool warned = false;
};

struct RuntimePipelineQueueMsg {
  Sample sample;
  std::size_t edge_index = static_cast<std::size_t>(-1);
  bool sanitized = false;
  // The caller's port_name when an input route rebuilt `sample`; on_input_drop reports it.
  std::string drop_port;
};

struct IdentitySeqKey {
  enum class Kind : std::uint8_t {
    Input,
    Orig,
  };

  Kind kind = Kind::Input;
  std::int64_t value = -1;
  std::string stream_id;

  bool operator==(const IdentitySeqKey& other) const {
    return kind == other.kind && value == other.value && stream_id == other.stream_id;
  }
};

struct IdentitySeqKeyHash {
  std::size_t operator()(const IdentitySeqKey& key) const noexcept {
    std::size_t h = std::hash<std::int64_t>{}(key.value);
    h ^= static_cast<std::size_t>(key.kind) + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    h ^= std::hash<std::string>{}(key.stream_id) + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h;
  }
};

// Runtime state for one compiled pipeline segment.
//
// Phase 3B keeps the existing public Run behavior intact while separating the
// single linear segment state from RunCore. Later Phase 3 slices will move the
// segment-specific algorithms currently implemented in Run facade files behind
// this type and allow RunCore to own more than one segment.
struct PipelineSegmentRuntime {
  // Graph-only transport state attached to a pipeline segment while the graph
  // runtime is being collapsed onto the same segment abstraction as linear
  // Run. This intentionally contains only queues/threads/identity maps around
  // a segment; the compiled segment description stays in the graph compiler
  // plan and aggregate lifecycle/error/metrics stay in RunCore/GraphRun state.
  struct GraphTransport {
    struct Telemetry {
      std::atomic<std::uint64_t> push_thread_pop_calls{0};
      std::atomic<std::uint64_t> push_thread_pop_miss{0};
      std::atomic<std::uint64_t> push_thread_pop_wait_ns{0};
      std::atomic<std::uint64_t> push_thread_pop_wait_max_ns{0};
      std::atomic<std::uint64_t> push_thread_sanitize_calls{0};
      std::atomic<std::uint64_t> push_thread_sanitize_ns{0};
      std::atomic<std::uint64_t> push_thread_sanitize_max_ns{0};
      std::atomic<std::uint64_t> push_thread_ensure_build_calls{0};
      std::atomic<std::uint64_t> push_thread_ensure_build_ns{0};
      std::atomic<std::uint64_t> push_thread_ensure_build_max_ns{0};
      std::atomic<std::uint64_t> push_thread_push_samples_calls{0};
      std::atomic<std::uint64_t> push_thread_push_samples_ns{0};
      std::atomic<std::uint64_t> push_thread_push_samples_max_ns{0};

      std::atomic<std::uint64_t> pull_thread_pull_calls{0};
      std::atomic<std::uint64_t> pull_thread_pull_miss{0};
      std::atomic<std::uint64_t> pull_thread_pull_ns{0};
      std::atomic<std::uint64_t> pull_thread_pull_max_ns{0};
      std::atomic<std::uint64_t> pull_thread_route_calls{0};
      std::atomic<std::uint64_t> pull_thread_route_ns{0};
      std::atomic<std::uint64_t> pull_thread_route_max_ns{0};

      std::atomic<std::uint64_t> router_ensure_build_calls{0};
      std::atomic<std::uint64_t> router_ensure_build_ns{0};
      std::atomic<std::uint64_t> router_ensure_build_max_ns{0};
      std::atomic<std::uint64_t> router_sanitize_calls{0};
      std::atomic<std::uint64_t> router_sanitize_ns{0};
      std::atomic<std::uint64_t> router_sanitize_max_ns{0};
      std::atomic<std::uint64_t> router_input_push_calls{0};
      std::atomic<std::uint64_t> router_input_push_ns{0};
      std::atomic<std::uint64_t> router_input_push_max_ns{0};

      std::atomic<std::uint64_t> ensure_build_calls{0};
      std::atomic<std::uint64_t> ensure_build_wait_ns{0};
      std::atomic<std::uint64_t> ensure_build_wait_max_ns{0};
      std::atomic<std::uint64_t> ensure_build_canonicalize_ns{0};
      std::atomic<std::uint64_t> ensure_build_segment_ns{0};
      std::atomic<std::uint64_t> ensure_build_total_ns{0};
      std::atomic<std::uint64_t> ensure_build_total_max_ns{0};
      std::atomic<std::uint64_t> ensure_build_failures{0};
    };

    std::atomic<bool> built{false};
    bool building = false;
    bool has_input = false;
    bool has_output = false;
    // Kernel segment: a joined Bundle input is pushed as one tensor set (EdgeRouter).
    bool flattens_bundle_input = false;
    std::vector<std::string> expected_buffer_names;

    std::shared_ptr<simaai::neat::graph::runtime::BlockingQueue<RuntimePipelineQueueMsg>>
        input_queue;
    std::thread push_thread;
    std::thread pull_thread;
    std::atomic<bool> push_done{false};
    std::atomic<bool> pull_done{false};
    std::atomic<std::size_t> producers_remaining{0};
    std::atomic<bool> completion_started{false};
    std::vector<std::size_t> closed_encoded_branches; // Guarded by mu.
    std::atomic<bool> completion_forwarded{false};

    std::mutex stream_mu;
    std::atomic<int64_t> next_input_seq{0};
    struct SampleIdentity {
      int64_t frame_id = -1;
      int64_t pts_ns = -1;
      int64_t dts_ns = -1;
      int64_t duration_ns = -1;
      int64_t input_seq = -1;
      int64_t orig_input_seq = -1;
      std::string stream_id;
      std::string stream_label;
      std::string port_name;
    };

    std::unordered_map<IdentitySeqKey, SampleIdentity, IdentitySeqKeyHash> identity_by_input_seq;
    std::unordered_map<int64_t, std::deque<SampleIdentity>> identity_by_frame;
    std::deque<std::vector<IdentitySeqKey>> input_seq_order;
    std::deque<int64_t> stream_order;
    std::deque<SampleIdentity> pending_identities;
    std::atomic<int64_t> identity_rewrite_count{0};
    std::atomic<int64_t> identity_map_miss_count{0};

    std::mutex mu;
    std::condition_variable cv;
    Telemetry telemetry;
  };

  std::thread input_thread;
  // Reports element errors for a Run with neither Input nor Output. It has its own slot and
  // done flag because input_thread_done is already true for such a Run.
  std::thread bus_watch_thread;
  std::atomic<bool> bus_watch_done{true};
  // Set for a source-built pipeline without an Output; never changed after start.
  std::shared_ptr<pipeline_internal::BusErrorObserver> bus_errors;

  // Compiled segment materialization state used by graph/runtime execution.
  // Linear public Run uses the InputStream/queue fields below directly; graph
  // execution uses the same segment runtime plus GraphTransport for edge
  // queues and lazy segment build.
  PipelineSegmentPlan seg;
  std::vector<std::shared_ptr<simaai::neat::Node>> nodes;
  GraphOptions route_options;
  RunOptions run_options;
  std::string last_pipeline;
  std::shared_ptr<RunCore> run_core;
  // Keeps final child counters available after run_core teardown for an active MeasureScope.
  std::shared_ptr<pipeline_internal::DiagCtx> retained_diag;
  GraphTransport transport;

  std::optional<pipeline_internal::OrderedPublicInputContract> public_input_contract;
  InputStream stream;
  InputStreamOptions stream_opt;
  std::optional<PipelineIngress> tensor_input_opt_for_cv;
  pipeline_internal::InputRouteProcessorPtr input_route_processor;

  std::mutex in_mu;
  std::condition_variable in_cv;
  mutable std::mutex out_mu;
  std::condition_variable out_cv;
  std::deque<InputItem> in_queue;
  std::deque<Sample> out_queue;
  std::optional<PullError> source_close_detail; // Guarded by out_mu; survives stream teardown.
  std::deque<std::chrono::steady_clock::time_point> pending_times;
  // Guarded by out_mu.
  LoanStall loan_stall;
  // How long a loan stall lasts before it is reported, for this core's segment and graph
  // outputs.
  std::chrono::steady_clock::duration loan_stall_warn_after = std::chrono::seconds(5);
  // Names this segment in loan-stall reports; empty when the core is the app's own Run.
  std::string loan_stall_label;

  bool supports_push = false;
  bool supports_pull = false;
  bool zero_copy_fallback_enabled = false;
  std::atomic<bool> copy_output_latched{true};
  std::atomic<bool> zero_copy_warned{false};
  std::atomic<bool> input_closed{false};
  std::atomic<bool> input_thread_done{false};
  std::atomic<bool> pull_timeout_logged{false};
};

} // namespace runtime

} // namespace simaai::neat
