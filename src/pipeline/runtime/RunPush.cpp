#include "pipeline/Run.h"
#include "RunInternal.h"

#include "pipeline/ErrorCodes.h"
#include "pipeline/internal/ErrorUtil.h"
#include "pipeline/internal/EnvUtil.h"
#include "pipeline/internal/InputDropReport.h"
#include "pipeline/internal/InputStreamUtil.h"
#include "pipeline/internal/RealtimeFrameCredit.h"
#include "pipeline/internal/SampleUtil.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <exception>
#include <mutex>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <vector>

namespace simaai::neat::graph {
InputOptions input_opts_from_spec(const OutputSpec& spec, bool complete);
} // namespace simaai::neat::graph

namespace simaai::neat {

using pipeline_internal::error_util::throw_session_error;

void run_internal::validate_image_inputs(const std::vector<cv::Mat>& inputs, const char* where) {
  if (inputs.empty()) {
    throw_session_error(error_codes::kInputShape, std::string(where) + ": empty image list");
  }
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    if (inputs[i].empty()) {
      throw_session_error(error_codes::kInputShape,
                          std::string(where) + ": empty image input at index " + std::to_string(i));
    }
  }
}

namespace {

using run_internal::validate_image_inputs;

bool push_return_debug_enabled() {
  return pipeline_internal::env_bool("SIMA_PIPELINE_PUSH_RETURN_DEBUG", false);
}

bool run_push_timing_enabled() {
  return pipeline_internal::env_bool("SIMA_RUN_PUSH_TIMING", false);
}

bool allow_public_cross_run_gstsample_push() {
  return pipeline_internal::env_bool("SIMA_ALLOW_CROSS_RUN_GSTSAMPLE_PUSH", false);
}

void enforce_public_sample_push_transferable(const Sample& msg, const char* where) {
  if (!allow_public_cross_run_gstsample_push() &&
      pipeline_internal::sample_has_device_gstsample_producer_lifetime(msg,
                                                                       /*require_expired=*/false)) {
    std::string reason;
    if (!pipeline_internal::sample_has_transferable_zero_copy_loan(msg, &reason)) {
      throw_session_error(error_codes::kRuntimePush,
                          pipeline_internal::cross_run_zero_copy_sample_error(where) +
                              (reason.empty() ? std::string{} : " Reason: " + reason + "."));
    }
  }
}

int run_push_timing_limit() {
  static const int limit =
      std::max(0, pipeline_internal::env_int("SIMA_RUN_PUSH_TIMING_LIMIT", 32));
  return limit;
}

bool input_options_expect_tensor_media(const std::optional<runtime::PipelineIngress>& opt) {
  if (!opt.has_value()) {
    return false;
  }
  const std::string media = pipeline_internal::lower_copy(resolve_input_media_type(opt->options));
  return media == "application/vnd.simaai.tensor";
}

// Allocation preference suppresses implicit compatibility copies, not explicit
// copy_input requests. A preference can still admit existing CPU storage.
bool input_prefers_device_storage(const runtime::RunCore& core) {
  if (core.pipeline.stream_opt.require_device_visible_input) {
    return true;
  }
  const auto& options = core.pipeline.tensor_input_opt_for_cv;
  return options && pipeline_internal::is_device_input_memory(options->allocation);
}

const runtime::PipelineSegmentPlan* graph_default_input_segment(const runtime::RunCore& core) {
  if (!core.graph_execution_) {
    return nullptr;
  }
  const auto& plan = core.graph_execution_->plan;
  if (!plan.default_input.has_value()) {
    return nullptr;
  }
  const auto segment_index = plan.default_input->segment;
  if (segment_index == static_cast<std::size_t>(-1) ||
      segment_index >= plan.pipeline_segments.size()) {
    return nullptr;
  }
  return &plan.pipeline_segments[segment_index];
}

const runtime::PipelineSegmentPlan*
graph_input_segment_for_endpoint(const runtime::RunCore& core, const runtime::Endpoint& endpoint) {
  if (!core.graph_execution_) {
    return nullptr;
  }
  const auto segment_index = endpoint.segment;
  if (segment_index == static_cast<std::size_t>(-1) ||
      segment_index >= core.graph_execution_->plan.pipeline_segments.size()) {
    return nullptr;
  }
  return &core.graph_execution_->plan.pipeline_segments[segment_index];
}

pipeline_internal::InputRouteProcessorPtr
graph_default_input_route_processor(const runtime::RunCore& core) {
  const runtime::PipelineSegmentPlan* segment = graph_default_input_segment(core);
  if (!segment || !segment->boundary_hints.has_value()) {
    return nullptr;
  }
  return segment->boundary_hints->input_route_processor;
}

pipeline_internal::InputRouteProcessorPtr
graph_input_route_processor_for_endpoint(const runtime::RunCore& core,
                                         const runtime::Endpoint& endpoint) {
  const runtime::PipelineSegmentPlan* segment = graph_input_segment_for_endpoint(core, endpoint);
  if (!segment || !segment->boundary_hints.has_value()) {
    return nullptr;
  }
  return segment->boundary_hints->input_route_processor;
}

std::optional<runtime::PipelineIngress> graph_default_ingress_input(const runtime::RunCore& core,
                                                                    std::size_t index = 0) {
  const runtime::PipelineSegmentPlan* segment = graph_default_input_segment(core);
  if (!segment) {
    return std::nullopt;
  }
  return runtime::pipeline_segment_ingress_input(*segment, index);
}

std::optional<runtime::PipelineIngress>
graph_ingress_input_for_endpoint(const runtime::RunCore& core, const runtime::Endpoint& endpoint,
                                 std::size_t index = 0) {
  const runtime::PipelineSegmentPlan* segment = graph_input_segment_for_endpoint(core, endpoint);
  if (!segment) {
    return std::nullopt;
  }
  return runtime::pipeline_segment_ingress_input(*segment, index);
}

const InputOptions& declared_linear_input(const runtime::RunCore& core) {
  static const InputOptions unspecified;
  return core.pipeline.tensor_input_opt_for_cv ? core.pipeline.tensor_input_opt_for_cv->options
                                               : unspecified;
}

void validate_original_images(const runtime::RunCore& core, const std::vector<cv::Mat>& inputs,
                              const runtime::PipelineSegmentPlan* segment, const char* where) {
  const auto route = segment && segment->boundary_hints
                         ? segment->boundary_hints->input_route_processor
                         : core.pipeline.input_route_processor;
  if (route) {
    route->validate_images(inputs, where);
    return;
  }
  const auto& first =
      segment ? runtime::pipeline_segment_declared_ingress(*segment) : declared_linear_input(core);
  if (first.payload_type != PayloadType::Tensor && inputs.size() != 1U)
    pipeline_internal::error_util::throw_session_error(
        error_codes::kInputShape,
        std::string(where) + ": raw-image ingress requires exactly one image per inference item");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto& options = segment ? runtime::pipeline_segment_declared_ingress(*segment, i) : first;
    validate_public_input(inputs[i], options,
                          segment ? segment->stream_options : core.pipeline.stream_opt, where);
  }
}

std::string available_input_names(const runtime::RunCore& core) {
  if (!core.graph_execution_) {
    return "[]";
  }
  std::vector<std::string> names;
  names.reserve(core.graph_execution_->plan.named_inputs.size());
  for (const auto& kv : core.graph_execution_->plan.named_inputs) {
    names.push_back(kv.first);
  }
  std::sort(names.begin(), names.end());
  std::ostringstream oss;
  oss << "[";
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0)
      oss << ", ";
    oss << names[i];
  }
  oss << "]";
  return oss.str();
}

runtime::Endpoint named_input_endpoint_or_throw(const runtime::RunCore& core,
                                                std::string_view input_name) {
  if (!core.graph_execution_) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::push(name): named inputs require a graph-backed Run");
  }
  if (input_name.empty()) {
    throw_session_error(error_codes::kPipelineShape, "Run::push(name): input name is empty");
  }
  const auto& named = core.graph_execution_->plan.named_inputs;
  auto it = named.find(std::string(input_name));
  if (it == named.end()) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::push(\"" + std::string(input_name) +
                            "\"): unknown input. Available inputs: " + available_input_names(core));
  }
  return it->second;
}

runtime::EdgeRouterOptions graph_router_options_for_push(const runtime::RunCore& core, bool block,
                                                         pipeline_internal::InputDropRecords* drops,
                                                         std::string_view drop_port) {
  return {.edge_queue = core.graph_options.edge_queue,
          .push_timeout_ms = block ? core.graph_options.push_timeout_ms : 0,
          .request_stop_on_backpressure = false,
          .public_try_push_policy =
              block ? std::nullopt : std::optional{core.graph_options.pipeline.overflow_policy},
          .public_drops = block ? nullptr : drops,
          .public_drop_port = drop_port};
}

// The port_name every pushed Sample shares, kept for on_input_drop when an input route rebuilds
// them without it. Empty without a callback, or when one of them has none or they differ.
std::string_view routed_drop_port(const runtime::RunCore& core, const Sample& msgs) {
  if (!(core.graph_execution_ ? core.graph_options.pipeline.on_input_drop : core.opt.on_input_drop))
    return {};
  std::string_view port;
  for (const auto& msg : msgs) {
    if (msg.port_name.empty() || (!port.empty() && port != msg.port_name))
      return {};
    port = msg.port_name;
  }
  return port;
}

std::string default_input_name(const runtime::RunCore& core) {
  if (!core.graph_execution_ || !core.graph_execution_->plan.default_input.has_value()) {
    return "default";
  }
  const auto& def = *core.graph_execution_->plan.default_input;
  for (const auto& [name, ep] : core.graph_execution_->plan.named_inputs) {
    if (ep.node == def.node && ep.port == def.port && ep.kind == def.kind) {
      return name;
    }
  }
  return "default";
}

Sample stamp_public_graph_ingress_sample(runtime::RunCore& core, const Sample& in,
                                         std::string_view endpoint_name) {
  Sample out = in;
  if (out.stream_id.empty()) {
    if (endpoint_name.empty()) {
      out.stream_id = "default";
    } else {
      out.stream_id.assign(endpoint_name.data(), endpoint_name.size());
    }
  }
  if (!endpoint_name.empty()) {
    if (out.port_name.empty()) {
      out.port_name.assign(endpoint_name.data(), endpoint_name.size());
    }
    if (out.stream_label.empty()) {
      out.stream_label.assign(endpoint_name.data(), endpoint_name.size());
    }
  }

  // Prefer a run-local public-ingress sequence over frame_id fallback whenever sequence fields are
  // absent. frame_id can repeat across looping sources, reconnects, generated tests, and fanout
  // reuse; orig_input_seq/input_seq are the stable correlation key for this Run's measurements.
  if (out.orig_input_seq < 0 && out.input_seq < 0) {
    const auto seq = core.next_public_graph_input_seq.fetch_add(1, std::memory_order_relaxed);
    out.orig_input_seq = seq;
    out.input_seq = seq;
  } else if (out.orig_input_seq < 0 && out.input_seq >= 0) {
    out.orig_input_seq = out.input_seq;
  } else if (out.input_seq < 0 && out.orig_input_seq >= 0) {
    out.input_seq = out.orig_input_seq;
  }
  return out;
}

bool push_graph_samples_to_endpoint(runtime::RunCore& core, const runtime::Endpoint& endpoint,
                                    std::string_view endpoint_name, const Sample& msgs, bool block,
                                    pipeline_internal::InputDropRecords* drops = nullptr,
                                    std::string_view drop_port = {}) {
  const auto* segment = graph_input_segment_for_endpoint(core, endpoint);
  if (segment && segment->public_input_contract) {
    for (const auto& msg : msgs)
      pipeline_internal::validate_ordered_public_input(*segment->public_input_contract, msg);
  }
  if (!core.graph_begin_public_push()) {
    core.push_refused_after_close = true;
    return false;
  }
  struct PublicPushGuard {
    runtime::RunCore& core;
    ~PublicPushGuard() {
      core.graph_end_public_push();
    }
  } public_push_guard{core};

  // Reject invalid items before queuing any part of the batch.
  for (const auto& msg : msgs) {
    if (segment) {
      // Routed items have already been checked against their original source
      // declaration. Do not apply that declaration to the transformed handoff.
      const bool routed = segment->boundary_hints && segment->boundary_hints->input_route_processor;
      static const InputOptions inferred;
      validate_public_input(
          msg, routed ? inferred : runtime::pipeline_segment_declared_ingress(*segment),
          routed ? InputStreamOptions{} : segment->stream_options, "Run::push");
      // The segment worker re-checks against the seed-completed ingress. Refuse
      // here what it would refuse there, so the caller gets the error and the Run
      // keeps running.
      if (!routed) {
        const auto ingress = runtime::pipeline_segment_ingress_input(*segment);
        validate_public_input(msg, ingress ? ingress->options : inferred, segment->stream_options,
                              "Run::push");
      }
    }
    enforce_public_sample_push_transferable(msg, "Run::push");
  }

  for (const auto& msg : msgs) {
    Sample stamped = stamp_public_graph_ingress_sample(core, msg, endpoint_name);
    if (pipeline_internal::sample_timing_debug_enabled()) {
      std::fprintf(stderr,
                   "[SAMPLE_TIMING] graph_push_endpoint node=%zu port=%u has_port=%d "
                   "kind=%d frame_id=%lld pts_ns=%lld dts_ns=%lld duration_ns=%lld "
                   "stream_id=%s block=%d\n",
                   static_cast<std::size_t>(endpoint.node), static_cast<unsigned>(endpoint.port),
                   endpoint.port != simaai::neat::graph::kInvalidPort ? 1 : 0,
                   static_cast<int>(stamped.kind), static_cast<long long>(stamped.frame_id),
                   static_cast<long long>(stamped.pts_ns), static_cast<long long>(stamped.dts_ns),
                   static_cast<long long>(stamped.duration_ns), stamped.stream_id.c_str(),
                   block ? 1 : 0);
    }
    const auto entry_at = std::chrono::steady_clock::now();
    if (const auto args =
            runtime::make_trace_graph_endpoint_args(core.graph_execution_.get(), stamped))
      runtime::trace_graph_message_event(runtime::TraceGraphMessageEventType::GraphEntry, *args,
                                         endpoint_name);
    if (!core.graph_push(endpoint.node, endpoint.port,
                         endpoint.port != simaai::neat::graph::kInvalidPort, stamped,
                         graph_router_options_for_push(core, block, drops, drop_port))) {
      if (core.graph_public_input_closed())
        core.push_refused_after_close = true;
      return false;
    }
    core.inputs_enqueued.fetch_add(1, std::memory_order_relaxed);
    core.record_graph_sample_entry(stamped, entry_at);
  }
  return true;
}

#if defined(SIMA_WITH_OPENCV)
std::optional<Sample> try_materialize_image_sample(const Sample& msg) {
  if (!sample_has_tensor_list(msg) || msg.tensors.size() != 1U) {
    return std::nullopt;
  }
  const Tensor& tensor = msg.tensors.front();
  if (!tensor.semantic.image.has_value()) {
    return std::nullopt;
  }
  // Allocation preference does not authorize materializing existing DMA storage.
  // Keep its holder path; explicit input copies are handled by InputStream.
  if (pipeline_internal::tensor_has_dmabuf_memory(tensor)) {
    return std::nullopt;
  }
  const auto fmt = tensor.semantic.image->format;
  cv::Mat pixels;
  if (auto view = tensor.map_cv_mat_view(fmt); view.has_value()) {
    pixels = view->mat.clone();
  } else {
    try {
      pixels = tensor.to_cv_mat_copy(fmt);
    } catch (const std::exception&) {
      return std::nullopt;
    }
  }
  Sample snapshot = msg;
  snapshot.owned = true;
  snapshot.tensors.front() = Tensor::from_cv_mat_view(pixels, fmt);
  snapshot.tensors.front().semantic = tensor.semantic;
  snapshot.tensors.front().route = tensor.route;
  return snapshot;
}
#endif

// A single-pipeline Run has one unnamed ingress.
constexpr std::string_view kLinearIngressName = "default";

// Describes an input a single-pipeline queue dropped. A Sample keeps its own kind and identity,
// a raw image is a Tensor, and an opaque holder is Unknown.
InputDropInfo describe_linear_drop(const runtime::RunCore& core, QueuedInputKind kind,
                                   const Sample* msg, const cv::Mat* mat, std::string_view port,
                                   const char* reason) noexcept {
  if (kind == QueuedInputKind::Message && msg)
    return pipeline_internal::describe_dropped_input(*msg, reason, kLinearIngressName, port);
  InputDropInfo info = pipeline_internal::describe_dropped_input(
      kind == QueuedInputKind::Holder ? SampleKind::Unknown : SampleKind::Tensor, reason,
      kLinearIngressName);
  if (kind != QueuedInputKind::Mat || !mat)
    return info;
  try {
    const SampleSpec spec = derive_mat_spec_or_throw(*mat, declared_linear_input(core));
    info.width = spec.width;
    info.height = spec.height;
    info.depth = spec.depth;
    info.media_type = spec.media_type;
    info.format = spec.format;
  } catch (...) {
    // The payload description is best effort; the drop itself is still reported.
  }
  return info;
}

// AdmissionDrop::enqueue evicts after the replacement is queued, so moving an item must not throw.
// cv::Mat's move constructor only transfers pointers but is not declared noexcept.
static_assert(std::is_nothrow_move_constructible_v<Sample> &&
                  std::is_nothrow_move_constructible_v<Tensor>,
              "moving a queued input must not throw");

// What one admission to a single-pipeline queue dropped. Declare it before locking in_mu: it is
// destroyed after the lock is released, also when admission throws. With `drops` set (a public
// try_push with an on_input_drop callback) it then records the dropped input; internal segment
// forwarding leaves it null, so its overflow is only counted on the segment. Last, it returns
// the evicted input's realtime credits and releases its payload, outside the lock.
struct AdmissionDrop {
  AdmissionDrop(runtime::RunCore& core, pipeline_internal::InputDropRecords* drops,
                QueuedInputKind kind, const Sample* msg = nullptr, const cv::Mat* mat = nullptr,
                std::string_view port = {})
      : core(core), drops(drops), kind(kind), msg(msg), mat(mat), port(port) {
    if (drops)
      drops->reserve_one();
  }
  AdmissionDrop(const AdmissionDrop&) = delete;
  AdmissionDrop& operator=(const AdmissionDrop&) = delete;
  ~AdmissionDrop() {
    if (drops && refused)
      drops->add(describe_linear_drop(core, kind, msg, mat, port, "overflow_drop_incoming"));
    if (!evicted)
      return;
    if (drops)
      drops->add(describe_linear_drop(core, evicted->kind, &evicted->msg, &evicted->mat,
                                      evicted->drop_port, "overflow_keep_latest"));
    // The keys were collected before the eviction; a failure to release them is only logged.
    try {
      pipeline_internal::release_realtime_frame_credits(evicted_credits, "async-input-drop-oldest");
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[PIPELINE] releasing the credits of a dropped input failed: %s\n",
                   e.what());
    } catch (...) {
      std::fprintf(stderr, "[PIPELINE] releasing the credits of a dropped input failed\n");
    }
  }

  // Under in_mu, before anything changes: KeepLatest will replace the oldest input. Collecting
  // its credit keys may throw, and then nothing was evicted, counted or recorded.
  void prepare_replacement(const InputItem& oldest) {
    if (oldest.kind == QueuedInputKind::Message)
      evicted_credits = pipeline_internal::realtime_frame_credits_for_sample(oldest.msg);
    replace_oldest = true;
  }

  // Under in_mu: queues `item`, then evicts the input prepare_replacement chose. The push commits
  // here; a failure before it leaves the queue and its counters unchanged.
  void enqueue(InputItem&& item) {
    core.pipeline.in_queue.push_back(std::move(item));
    if (replace_oldest) {
      evicted.emplace(std::move(core.pipeline.in_queue.front()));
      core.pipeline.in_queue.pop_front();
      core.inputs_dropped.fetch_add(1, std::memory_order_relaxed);
    }
    core.inputs_enqueued.fetch_add(1, std::memory_order_relaxed);
  }

  runtime::RunCore& core;
  pipeline_internal::InputDropRecords* const drops;
  // The incoming input, described if DropIncoming refuses it.
  const QueuedInputKind kind;
  const Sample* const msg;
  const cv::Mat* const mat;
  const std::string_view port;
  bool refused = false;        // DropIncoming refused the incoming input.
  bool replace_oldest = false; // KeepLatest replaces the oldest input when `enqueue` runs.
  std::vector<pipeline_internal::RealtimeFrameCredit> evicted_credits;
  std::optional<InputItem> evicted; // The oldest waiting input KeepLatest replaced.
};

bool admit_input_queue_locked(runtime::RunCore& core, runtime::PipelineSegmentRuntime& segment,
                              std::unique_lock<std::mutex>& lock, bool block, AdmissionDrop& drop) {
  const int max = core.opt.queue_depth;
  const auto reject = [&](const char* reason) {
    if (segment.input_closed)
      core.push_refused_after_close = true;
    if (push_return_debug_enabled())
      std::fprintf(stderr, "[PIPELINE] push_return_false reason=%s qsize=%zu max=%d drop=%d\n",
                   reason, segment.in_queue.size(), max,
                   static_cast<int>(core.opt.overflow_policy));
    return false;
  };
  if ((core.stop_requested.load() || segment.stream.reached_eos())) {
    return reject("stop_requested");
  }
  if (segment.input_closed) {
    return reject("input_closed");
  }

  // A blocking caller must never silently drop. Internal inter-segment forwarding pushes with
  // block=true; honoring that by waiting for room (regardless of the user-facing overflow policy)
  // lets downstream slowness backpressure upstream instead of being mistaken for a fatal push
  // failure. The drop / keep-latest policies apply only to non-blocking callers (the user-facing
  // try_push at graph ingress, which pushes with block=false).
  if (block) {
    segment.in_cv.wait(lock, [&]() {
      return (core.stop_requested.load() || segment.stream.reached_eos()) || segment.input_closed ||
             !run_internal::queue_full(segment.in_queue, max);
    });
  } else if (core.opt.overflow_policy == OverflowPolicy::Block) {
    if (run_internal::queue_full(segment.in_queue, max)) {
      return reject("queue_full_block");
    }
  } else if (core.opt.overflow_policy == OverflowPolicy::DropIncoming) {
    if (run_internal::queue_full(segment.in_queue, max)) {
      core.inputs_dropped.fetch_add(1, std::memory_order_relaxed);
      drop.refused = true;
      return reject("queue_full_drop_newest");
    }
  } else if (core.opt.overflow_policy == OverflowPolicy::KeepLatest) {
    if (run_internal::queue_full(segment.in_queue, max))
      drop.prepare_replacement(segment.in_queue.front());
  }

  if ((core.stop_requested.load() || segment.stream.reached_eos())) {
    return reject("stop_requested");
  }
  if (segment.input_closed) {
    return reject("input_closed");
  }
  return true;
}

bool push_mat_to_core(runtime::RunCore& core, const cv::Mat& input, bool block) {
  if (!core.pipeline.supports_push) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::push: pipeline has no Input (push not supported)");
  }
  if (core.pipeline.public_input_contract)
    pipeline_internal::validate_ordered_public_input(*core.pipeline.public_input_contract,
                                                     Sample{});
  validate_public_input(input, declared_linear_input(core), core.pipeline.stream_opt, "Run::push");
  auto* st = &core;
  AdmissionDrop drop(core, nullptr, QueuedInputKind::Mat, nullptr, &input);
  {
    std::unique_lock<std::mutex> lock(st->pipeline.in_mu);
    if (!admit_input_queue_locked(*st, st->pipeline, lock, block, drop))
      return false;

    InputItem item;
    item.kind = QueuedInputKind::Mat;
    const bool force_copy = st->opt.advanced.copy_input;
    if (force_copy) {
      item.mat = input.clone();
    } else {
      item.mat = input;
    }
    drop.enqueue(std::move(item));
  }
  st->pipeline.in_cv.notify_one();
  return true;
}

bool push_message_to_core(runtime::RunCore& core, const Sample& msg, bool block,
                          pipeline_internal::InputDropRecords* drops = nullptr,
                          std::string_view drop_port = {}) {
  if (core.graph_execution_) {
    return core.push_samples(Sample{msg}, block, drops, drop_port);
  }
  if (!core.pipeline.supports_push) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::push: pipeline has no Input (push not supported)");
  }
  if (core.pipeline.public_input_contract && !core.pipeline.input_route_processor)
    pipeline_internal::validate_ordered_public_input(*core.pipeline.public_input_contract, msg);
  // The route already validates each original input. Its output is a different,
  // possibly heterogeneous carrier, not another instance of the source geometry.
  // Keep intrinsic span checks and the actual handoff storage limit.
  if (core.pipeline.input_route_processor) {
    InputStreamOptions handoff;
    handoff.max_input_bytes = core.pipeline.stream_opt.max_input_bytes;
    validate_public_input(msg, InputOptions{}, handoff, "Run::push");
  } else {
    validate_public_input(msg, declared_linear_input(core), core.pipeline.stream_opt, "Run::push");
  }
  const bool timing = run_push_timing_enabled();
  const auto t0 =
      timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  std::size_t q_before = 0;
  std::size_t q_after = 0;
  std::chrono::steady_clock::time_point t_admit{};
  std::chrono::steady_clock::time_point t_copy{};
  auto* st = &core;
  AdmissionDrop drop(core, drops, QueuedInputKind::Message, &msg, nullptr, drop_port);
  {
    std::unique_lock<std::mutex> lock(st->pipeline.in_mu);
    q_before = st->pipeline.in_queue.size();
    const bool accepted = admit_input_queue_locked(*st, st->pipeline, lock, block, drop);
    if (timing) {
      t_admit = std::chrono::steady_clock::now();
    }
    if (!accepted)
      return false;

    InputItem item;
    item.kind = QueuedInputKind::Message;
    Sample copy = msg;
    const bool force_copy = st->opt.advanced.copy_input;
    if (force_copy && !st->pipeline.stream_opt.require_device_visible_input) {
      run_internal::force_copy_sample_if_zero_copy(copy);
    } else if (!input_prefers_device_storage(*st)) {
      // The input KeepLatest replaces is still queued until `enqueue`; it does not count.
      const std::size_t qsize = st->pipeline.in_queue.size() - (drop.replace_oldest ? 1U : 0U);
      run_internal::maybe_force_copy_for_backpressure(
          copy, qsize, "queue_depth",
          pipeline_internal::env_bool("SIMA_GRAPH_ZERO_COPY_DEBUG", false));
    }
    item.msg = std::move(copy);
    item.drop_port = drop_port;
    if (timing) {
      t_copy = std::chrono::steady_clock::now();
    }
    drop.enqueue(std::move(item));
    q_after = st->pipeline.in_queue.size();
  }
  st->pipeline.in_cv.notify_one();
  if (timing) {
    static std::atomic<int> printed{0};
    const int idx = printed.fetch_add(1, std::memory_order_relaxed);
    const int limit = run_push_timing_limit();
    if (idx < limit || (limit > 0 && (idx % limit) == 0)) {
      const auto t1 = std::chrono::steady_clock::now();
      const auto admit_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(t_admit - t0).count();
      const auto copy_ns =
          std::chrono::duration_cast<std::chrono::nanoseconds>(t_copy - t_admit).count();
      const auto total_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
      std::fprintf(stderr,
                   "[RUN_PUSH_TIMING] Run::push_message_impl idx=%d q_before=%zu q_after=%zu "
                   "admit_ns=%lld copy_ns=%lld total_ns=%lld block=%d\n",
                   idx, q_before, q_after, static_cast<long long>(admit_ns),
                   static_cast<long long>(copy_ns), static_cast<long long>(total_ns),
                   block ? 1 : 0);
    }
  }
  return true;
}

bool push_sample_to_core(runtime::RunCore& core, const Sample& msg, bool block,
                         pipeline_internal::InputDropRecords* drops = nullptr) {
  if (core.pipeline.public_input_contract && !core.pipeline.input_route_processor)
    pipeline_internal::validate_ordered_public_input(*core.pipeline.public_input_contract, msg);
  if (core.push_sample_policy == runtime::PushSamplePolicy::PreserveSample) {
    return push_message_to_core(core, msg, block, drops);
  }
  if (!input_prefers_device_storage(core) &&
      !input_options_expect_tensor_media(core.pipeline.tensor_input_opt_for_cv)) {
#if defined(SIMA_WITH_OPENCV)
    // Validate the original before a possible snapshot; the queue helper checks
    // the new handoff. PreserveSample delegates directly to that helper instead.
    validate_public_input(msg, declared_linear_input(core), core.pipeline.stream_opt, "Run::push");
    if (auto snapshot = try_materialize_image_sample(msg); snapshot.has_value()) {
      return push_message_to_core(core, *snapshot, block, drops);
    }
#endif
  }
  return push_message_to_core(core, msg, block, drops);
}

// The bodies of the Run push helpers. A public try_push passes its `drops` so the inputs a full
// queue drops are reported after the call; blocking pushes never drop and pass none.

bool push_public_mat(const std::shared_ptr<runtime::RunCore>& core, const cv::Mat& input,
                     bool block, pipeline_internal::InputDropRecords* drops = nullptr) {
  if (!core) {
    throw_session_error(error_codes::kRuntimePush, "Run::push: stream is closed");
  }
  if (!core->pipeline.supports_push) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::push: pipeline has no Input (push not supported)");
  }
  auto st = core;
  if (st->pipeline.public_input_contract)
    pipeline_internal::validate_ordered_public_input(*st->pipeline.public_input_contract, Sample{});
  validate_public_input(input, declared_linear_input(*st), st->pipeline.stream_opt, "Run::push");
  AdmissionDrop drop(*st, drops, QueuedInputKind::Mat, nullptr, &input);
  {
    std::unique_lock<std::mutex> lock(st->pipeline.in_mu);
    if (!admit_input_queue_locked(*st, st->pipeline, lock, block, drop))
      return false;

    InputItem item;
    item.kind = QueuedInputKind::Mat;
    const bool force_copy = st->opt.advanced.copy_input;
    if (force_copy) {
      item.mat = input.clone();
    } else {
      item.mat = input;
    }
    drop.enqueue(std::move(item));
  }
  st->pipeline.in_cv.notify_one();
  return true;
}

bool push_public_holder(const std::shared_ptr<runtime::RunCore>& core,
                        const std::shared_ptr<void>& holder, bool block,
                        pipeline_internal::InputDropRecords* drops = nullptr) {
  if (!core) {
    throw_session_error(error_codes::kRuntimePush, "Run::push_holder: stream is closed");
  }
  if (!core->pipeline.supports_push) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::push_holder: pipeline has no Input (push not supported)");
  }
  if (!holder) {
    throw_session_error(error_codes::kInputShape, "Run::push_holder: missing holder");
  }
  auto st = core;
  // The caller may drop its exported Sample right after this call: keep every live loan of the
  // frame, its other exported heads included, until the push has attached them downstream.
  std::vector<std::shared_ptr<void>> loans = pipeline_internal::zero_copy_loans_from_holder(holder);
  AdmissionDrop drop(*st, drops, QueuedInputKind::Holder);
  {
    std::unique_lock<std::mutex> lock(st->pipeline.in_mu);
    if (!admit_input_queue_locked(*st, st->pipeline, lock, block, drop))
      return false;

    InputItem item;
    item.kind = QueuedInputKind::Holder;
    item.holder = holder;
    item.holder_loans = std::move(loans);
    drop.enqueue(std::move(item));
  }
  st->pipeline.in_cv.notify_one();
  return true;
}

bool push_public_message(const std::shared_ptr<runtime::RunCore>& core, const Sample& msg,
                         bool block, pipeline_internal::InputDropRecords* drops = nullptr,
                         std::string_view drop_port = {}) {
  if (!core) {
    throw_session_error(error_codes::kRuntimePush, "Run::push: stream is closed");
  }
  enforce_public_sample_push_transferable(msg, "Run::push");
  return push_message_to_core(*core, msg, block, drops, drop_port);
}

bool push_public_sample(const std::shared_ptr<runtime::RunCore>& core, const Sample& msg,
                        bool block, pipeline_internal::InputDropRecords* drops = nullptr) {
  if (core && core->pipeline.public_input_contract && !core->pipeline.input_route_processor)
    pipeline_internal::validate_ordered_public_input(*core->pipeline.public_input_contract, msg);
  if (core && core->graph_execution_)
    return push_public_message(core, msg, block, drops);
  enforce_public_sample_push_transferable(msg, "Run::push");
  if (core && core->push_sample_policy == runtime::PushSamplePolicy::PreserveSample) {
    return push_public_message(core, msg, block, drops);
  }
  if (core && !input_prefers_device_storage(*core) &&
      !input_options_expect_tensor_media(core->pipeline.tensor_input_opt_for_cv)) {
#if defined(SIMA_WITH_OPENCV)
    // A materialized image is a different handoff, not a duplicate admission.
    validate_public_input(msg, declared_linear_input(*core), core->pipeline.stream_opt,
                          "Run::push");
    if (auto snapshot = try_materialize_image_sample(msg); snapshot.has_value()) {
      return push_public_message(core, *snapshot, block, drops);
    }
#endif
  }
  return push_public_message(core, msg, block, drops);
}

// Owns the on_input_drop records of one public try_push call. It keeps the RunCore alive and
// reports the records when the call returns or throws: after the call's last admission attempt
// (it may have stopped at a refused or failing input) and after every queue lock and public-push
// guard was released. A callback may therefore push to, close or stop the Run; nothing in the
// call touches the Run after it.
class PublicInputDrops {
public:
  explicit PublicInputDrops(std::shared_ptr<runtime::RunCore> core) : core_(std::move(core)) {}
  PublicInputDrops(const PublicInputDrops&) = delete;
  PublicInputDrops& operator=(const PublicInputDrops&) = delete;
  ~PublicInputDrops() {
    if (!drops_.empty())
      drops_.report(callback());
  }

  // Null when the Run has no callback, so admission records nothing.
  pipeline_internal::InputDropRecords* drops() {
    return core_ && callback() ? &drops_ : nullptr;
  }

private:
  const pipeline_internal::InputDropCallback& callback() const {
    return core_->graph_execution_ ? core_->graph_options.pipeline.on_input_drop
                                   : core_->opt.on_input_drop;
  }

  std::shared_ptr<runtime::RunCore> core_;
  pipeline_internal::InputDropRecords drops_;
};

} // namespace

void run_internal::validate_original_images(const Run& run, const std::vector<cv::Mat>& inputs,
                                            const char* where) {
  const auto retained = run_internal::core(run);
  if (!retained) {
    throw_session_error(error_codes::kRuntimePush, std::string(where) + ": stream is closed");
  }
  ::simaai::neat::validate_original_images(*retained, inputs,
                                           graph_default_input_segment(*retained), where);
}

void Run::require_async_mode(const char* where) const {
  if (core_ && core_->mode == RunMode::Sync) {
    throw_session_error(error_codes::kRuntimePush,
                        std::string(where ? where : "Run") +
                            ": push/try_push are not allowed in sync mode; use run(...) instead");
  }
}

bool Run::push_impl(const cv::Mat& input, bool block) {
  return push_public_mat(core_, input, block);
}

bool Run::push_impl(const simaai::neat::Tensor& input, bool block) {
  if (!core_) {
    throw_session_error(error_codes::kRuntimePush, "Run::push: stream is closed");
  }
  if (!core_->pipeline.supports_push) {
    throw_session_error(error_codes::kPipelineShape,
                        "Run::push: pipeline has no Input (push not supported)");
  }
  auto st = core_;
  if (st->pipeline.public_input_contract)
    pipeline_internal::validate_ordered_public_input(*st->pipeline.public_input_contract, input);
  validate_public_input(input, declared_linear_input(*st), st->pipeline.stream_opt, "Run::push");
  AdmissionDrop drop(*st, nullptr, QueuedInputKind::Tensor);
  {
    std::unique_lock<std::mutex> lock(st->pipeline.in_mu);
    if (!admit_input_queue_locked(*st, st->pipeline, lock, block, drop))
      return false;

    InputItem item;
    item.kind = QueuedInputKind::Tensor;
    const bool force_copy = st->opt.advanced.copy_input;
    if (force_copy && !st->pipeline.stream_opt.require_device_visible_input) {
      item.tensor = input.clone();
      item.tensor.read_only = false;
    } else {
      item.tensor = input;
      if (!input_prefers_device_storage(*st)) {
        const std::size_t qsize = st->pipeline.in_queue.size() - (drop.replace_oldest ? 1U : 0U);
        run_internal::maybe_force_copy_for_backpressure(
            item.tensor, qsize, "queue_depth",
            pipeline_internal::env_bool("SIMA_GRAPH_ZERO_COPY_DEBUG", false));
      }
    }
    drop.enqueue(std::move(item));
  }
  st->pipeline.in_cv.notify_one();
  return true;
}

bool Run::push_holder_impl(const std::shared_ptr<void>& holder, bool block) {
  return push_public_holder(core_, holder, block);
}

bool Run::push_message_impl(const Sample& msg, bool block) {
  return push_public_message(core_, msg, block);
}

bool Run::push_sample_impl(const Sample& msg, bool block) {
  return push_public_sample(core_, msg, block);
}

bool Run::push(const std::vector<cv::Mat>& inputs) {
  require_async_mode("Run::push");
  validate_image_inputs(inputs, "Run::push");
  if (!core_)
    throw_session_error(error_codes::kRuntimePush, "Run::push: stream is closed");
  validate_original_images(*core_, inputs, graph_default_input_segment(*core_), "Run::push");
  if (core_ && core_->graph_execution_) {
    TensorList tensors;
    tensors.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto input =
          graph_default_ingress_input(*core_, i).value_or(runtime::PipelineIngress{});
      tensors.emplace_back(
          tensor_from_cv_mat(inputs[i], input.options, "Run::push(inputs)", input.allocation));
    }
    if (auto route = graph_default_input_route_processor(*core_)) {
      return core_->push_samples(Sample{route->process_tensors(tensors, "Run::push")}, true);
    }
    const auto input_opt = graph_default_ingress_input(*core_);
    if (!input_options_expect_tensor_media(input_opt) && tensors.size() != 1U) {
      throw_session_error(
          error_codes::kInputShape,
          "Run::push: raw-image graph ingress supports exactly one cv::Mat per inference item");
    }
    Sample sample =
        input_opt.has_value()
            ? pipeline_internal::sample_from_tensors_for_input(tensors, input_opt->options)
            : sample_from_tensors(tensors);
    return core_->push_samples(Sample{std::move(sample)}, true);
  }
  if (!input_options_expect_tensor_media(core_->pipeline.tensor_input_opt_for_cv)) {
    if (inputs.size() != 1U) {
      throw_session_error(
          error_codes::kInputShape,
          "Run::push: raw-image ingress supports exactly one cv::Mat per inference item");
    }
    return push_impl(inputs.front(), true);
  }
  TensorList tensors;
  tensors.reserve(inputs.size());
  for (const auto& input : inputs) {
    tensors.emplace_back(tensor_from_cv_mat(input, core_->pipeline.tensor_input_opt_for_cv->options,
                                            "Run::push(inputs)",
                                            core_->pipeline.tensor_input_opt_for_cv->allocation));
  }
  return push_message_impl(pipeline_internal::sample_from_tensors_for_input(
                               tensors, core_->pipeline.tensor_input_opt_for_cv->options),
                           true);
}

bool Run::push(std::string_view input_name, const std::vector<cv::Mat>& inputs) {
  require_async_mode("Run::push(name)");
  validate_image_inputs(inputs, "Run::push(name)");
  if (!core_) {
    throw_session_error(error_codes::kRuntimePush, "Run::push(name): stream is closed");
  }
  const runtime::Endpoint endpoint = named_input_endpoint_or_throw(*core_, input_name);
  validate_original_images(*core_, inputs, graph_input_segment_for_endpoint(*core_, endpoint),
                           "Run::push(name)");
  TensorList tensors;
  tensors.reserve(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto input =
        graph_ingress_input_for_endpoint(*core_, endpoint, i).value_or(runtime::PipelineIngress{});
    tensors.emplace_back(
        tensor_from_cv_mat(inputs[i], input.options, "Run::push(name, inputs)", input.allocation));
  }
  if (auto route = graph_input_route_processor_for_endpoint(*core_, endpoint)) {
    return push_graph_samples_to_endpoint(
        *core_, endpoint, input_name, Sample{route->process_tensors(tensors, "Run::push(name)")},
        true);
  }
  const auto input_opt = graph_ingress_input_for_endpoint(*core_, endpoint);
  if (!input_options_expect_tensor_media(input_opt) && tensors.size() != 1U) {
    throw_session_error(
        error_codes::kInputShape,
        "Run::push(name): raw-image graph ingress supports exactly one cv::Mat per inference "
        "item");
  }
  Sample sample =
      input_opt.has_value()
          ? pipeline_internal::sample_from_tensors_for_input(tensors, input_opt->options)
          : sample_from_tensors(tensors);
  return push_graph_samples_to_endpoint(*core_, endpoint, input_name, Sample{std::move(sample)},
                                        true);
}

bool Run::try_push(const std::vector<cv::Mat>& inputs) {
  require_async_mode("Run::try_push");
  validate_image_inputs(inputs, "Run::try_push");
  if (!core_)
    throw_session_error(error_codes::kRuntimePush, "Run::try_push: stream is closed");
  PublicInputDrops drops(core_);
  validate_original_images(*core_, inputs, graph_default_input_segment(*core_), "Run::try_push");
  if (core_ && core_->graph_execution_) {
    TensorList tensors;
    tensors.reserve(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      const auto input =
          graph_default_ingress_input(*core_, i).value_or(runtime::PipelineIngress{});
      tensors.emplace_back(
          tensor_from_cv_mat(inputs[i], input.options, "Run::try_push(inputs)", input.allocation));
    }
    if (auto route = graph_default_input_route_processor(*core_)) {
      return core_->push_samples(Sample{route->process_tensors(tensors, "Run::try_push")}, false,
                                 drops.drops());
    }
    const auto input_opt = graph_default_ingress_input(*core_);
    if (!input_options_expect_tensor_media(input_opt) && tensors.size() != 1U) {
      throw_session_error(
          error_codes::kInputShape,
          "Run::try_push: raw-image graph ingress supports exactly one cv::Mat per inference "
          "item");
    }
    Sample sample =
        input_opt.has_value()
            ? pipeline_internal::sample_from_tensors_for_input(tensors, input_opt->options)
            : sample_from_tensors(tensors);
    return core_->push_samples(Sample{std::move(sample)}, false, drops.drops());
  }
  if (!input_options_expect_tensor_media(core_->pipeline.tensor_input_opt_for_cv)) {
    if (inputs.size() != 1U) {
      throw_session_error(
          error_codes::kInputShape,
          "Run::try_push: raw-image ingress supports exactly one cv::Mat per inference item");
    }
    return push_public_mat(core_, inputs.front(), false, drops.drops());
  }
  TensorList tensors;
  tensors.reserve(inputs.size());
  for (const auto& input : inputs) {
    tensors.emplace_back(tensor_from_cv_mat(input, core_->pipeline.tensor_input_opt_for_cv->options,
                                            "Run::try_push(inputs)",
                                            core_->pipeline.tensor_input_opt_for_cv->allocation));
  }
  return push_public_message(core_,
                             pipeline_internal::sample_from_tensors_for_input(
                                 tensors, core_->pipeline.tensor_input_opt_for_cv->options),
                             false, drops.drops());
}

bool Run::try_push(std::string_view input_name, const std::vector<cv::Mat>& inputs) {
  require_async_mode("Run::try_push(name)");
  validate_image_inputs(inputs, "Run::try_push(name)");
  if (!core_) {
    throw_session_error(error_codes::kRuntimePush, "Run::try_push(name): stream is closed");
  }
  PublicInputDrops drops(core_);
  const runtime::Endpoint endpoint = named_input_endpoint_or_throw(*core_, input_name);
  validate_original_images(*core_, inputs, graph_input_segment_for_endpoint(*core_, endpoint),
                           "Run::try_push(name)");
  TensorList tensors;
  tensors.reserve(inputs.size());
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto input =
        graph_ingress_input_for_endpoint(*core_, endpoint, i).value_or(runtime::PipelineIngress{});
    tensors.emplace_back(tensor_from_cv_mat(inputs[i], input.options, "Run::try_push(name, inputs)",
                                            input.allocation));
  }
  if (auto route = graph_input_route_processor_for_endpoint(*core_, endpoint)) {
    return push_graph_samples_to_endpoint(
        *core_, endpoint, input_name,
        Sample{route->process_tensors(tensors, "Run::try_push(name)")}, false, drops.drops());
  }
  const auto input_opt = graph_ingress_input_for_endpoint(*core_, endpoint);
  if (!input_options_expect_tensor_media(input_opt) && tensors.size() != 1U) {
    throw_session_error(
        error_codes::kInputShape,
        "Run::try_push(name): raw-image graph ingress supports exactly one cv::Mat per inference "
        "item");
  }
  Sample sample =
      input_opt.has_value()
          ? pipeline_internal::sample_from_tensors_for_input(tensors, input_opt->options)
          : sample_from_tensors(tensors);
  return push_graph_samples_to_endpoint(*core_, endpoint, input_name, Sample{std::move(sample)},
                                        false, drops.drops());
}

bool Run::push(const TensorList& inputs) {
  require_async_mode("Run::push");
  if (inputs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::push: empty tensor list");
  }
  if (core_ && core_->graph_execution_) {
    if (auto route = graph_default_input_route_processor(*core_)) {
      return core_->push_samples(Sample{route->process_tensors(inputs, "Run::push")}, true);
    }
    const auto input_opt = graph_default_ingress_input(*core_);
    if (!input_options_expect_tensor_media(input_opt) && inputs.size() != 1U) {
      throw_session_error(
          error_codes::kInputShape,
          "Run::push: raw-image graph ingress supports exactly one tensor per inference item");
    }
    Sample sample =
        input_opt.has_value()
            ? pipeline_internal::sample_from_tensors_for_input(inputs, input_opt->options)
            : sample_from_tensors(inputs);
    return core_->push_samples(Sample{std::move(sample)}, true);
  }
  if (core_ && core_->pipeline.input_route_processor) {
    return push_message_impl(
        core_->pipeline.input_route_processor->process_tensors(inputs, "Run::push"), true);
  }
  if (core_ && core_->pipeline.tensor_input_opt_for_cv.has_value()) {
    return push_message_impl(pipeline_internal::sample_from_tensors_for_input(
                                 inputs, core_->pipeline.tensor_input_opt_for_cv->options),
                             true);
  }
  return push_message_impl(sample_from_tensors(inputs), true);
}

bool Run::push(std::string_view input_name, const TensorList& inputs) {
  require_async_mode("Run::push(name)");
  if (inputs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::push(name): empty tensor list");
  }
  if (!core_) {
    throw_session_error(error_codes::kRuntimePush, "Run::push(name): stream is closed");
  }
  const runtime::Endpoint endpoint = named_input_endpoint_or_throw(*core_, input_name);
  if (auto route = graph_input_route_processor_for_endpoint(*core_, endpoint)) {
    return push_graph_samples_to_endpoint(*core_, endpoint, input_name,
                                          Sample{route->process_tensors(inputs, "Run::push(name)")},
                                          true);
  }
  const auto input_opt = graph_ingress_input_for_endpoint(*core_, endpoint);
  if (!input_options_expect_tensor_media(input_opt) && inputs.size() != 1U) {
    throw_session_error(
        error_codes::kInputShape,
        "Run::push(name): raw-image graph ingress supports exactly one tensor per inference item");
  }
  Sample sample = input_opt.has_value()
                      ? pipeline_internal::sample_from_tensors_for_input(inputs, input_opt->options)
                      : sample_from_tensors(inputs);
  return push_graph_samples_to_endpoint(*core_, endpoint, input_name, Sample{std::move(sample)},
                                        true);
}

bool Run::try_push(const TensorList& inputs) {
  require_async_mode("Run::try_push");
  if (inputs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::try_push: empty tensor list");
  }
  PublicInputDrops drops(core_);
  if (core_ && core_->graph_execution_) {
    if (auto route = graph_default_input_route_processor(*core_)) {
      return core_->push_samples(Sample{route->process_tensors(inputs, "Run::try_push")}, false,
                                 drops.drops());
    }
    const auto input_opt = graph_default_ingress_input(*core_);
    if (!input_options_expect_tensor_media(input_opt) && inputs.size() != 1U) {
      throw_session_error(
          error_codes::kInputShape,
          "Run::try_push: raw-image graph ingress supports exactly one tensor per inference item");
    }
    Sample sample =
        input_opt.has_value()
            ? pipeline_internal::sample_from_tensors_for_input(inputs, input_opt->options)
            : sample_from_tensors(inputs);
    return core_->push_samples(Sample{std::move(sample)}, false, drops.drops());
  }
  if (core_ && core_->pipeline.input_route_processor) {
    return push_public_message(
        core_, core_->pipeline.input_route_processor->process_tensors(inputs, "Run::try_push"),
        false, drops.drops());
  }
  if (core_ && core_->pipeline.tensor_input_opt_for_cv.has_value()) {
    return push_public_message(core_,
                               pipeline_internal::sample_from_tensors_for_input(
                                   inputs, core_->pipeline.tensor_input_opt_for_cv->options),
                               false, drops.drops());
  }
  return push_public_message(core_, sample_from_tensors(inputs), false, drops.drops());
}

bool Run::try_push(std::string_view input_name, const TensorList& inputs) {
  require_async_mode("Run::try_push(name)");
  if (inputs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::try_push(name): empty tensor list");
  }
  if (!core_) {
    throw_session_error(error_codes::kRuntimePush, "Run::try_push(name): stream is closed");
  }
  PublicInputDrops drops(core_);
  const runtime::Endpoint endpoint = named_input_endpoint_or_throw(*core_, input_name);
  if (auto route = graph_input_route_processor_for_endpoint(*core_, endpoint)) {
    return push_graph_samples_to_endpoint(
        *core_, endpoint, input_name, Sample{route->process_tensors(inputs, "Run::try_push(name)")},
        false, drops.drops());
  }
  const auto input_opt = graph_ingress_input_for_endpoint(*core_, endpoint);
  if (!input_options_expect_tensor_media(input_opt) && inputs.size() != 1U) {
    throw_session_error(
        error_codes::kInputShape,
        "Run::try_push(name): raw-image graph ingress supports exactly one tensor per inference "
        "item");
  }
  Sample sample = input_opt.has_value()
                      ? pipeline_internal::sample_from_tensors_for_input(inputs, input_opt->options)
                      : sample_from_tensors(inputs);
  return push_graph_samples_to_endpoint(*core_, endpoint, input_name, Sample{std::move(sample)},
                                        false, drops.drops());
}

bool Run::push_holder(const std::shared_ptr<void>& holder) {
  require_async_mode("Run::push_holder");
  return push_holder_impl(holder, true);
}

bool Run::try_push_holder(const std::shared_ptr<void>& holder) {
  require_async_mode("Run::try_push_holder");
  PublicInputDrops drops(core_);
  return push_public_holder(core_, holder, false, drops.drops());
}

bool runtime::RunCore::push_pipeline_sample(const Sample& sample, bool block) {
  if (pipeline.input_route_processor)
    return push_samples(sample, block);
  return push_sample_to_core(*this, sample, block);
}

bool runtime::RunCore::push_samples(const Sample& msgs, bool block,
                                    pipeline_internal::InputDropRecords* drops,
                                    std::string_view drop_port) {
  if (mode == RunMode::Sync) {
    throw_session_error(
        error_codes::kRuntimePush,
        "Run::push: push/try_push are not allowed in sync mode; use run(...) instead");
  }
  if (msgs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::push: empty sample list");
  }
  if (graph_execution_) {
    const auto& endpoint = graph_execution_->plan.default_input;
    if (!endpoint.has_value()) {
      throw_session_error(
          error_codes::kPipelineShape,
          "Run::push: graph has no unambiguous default input; use push(name, ...). Available "
          "inputs: " +
              available_input_names(*this));
    }
    return push_graph_samples_to_endpoint(*this, *endpoint, default_input_name(*this), msgs, block,
                                          drops, drop_port);
  }
  if (pipeline.input_route_processor) {
    return push_message_to_core(
        *this, pipeline.input_route_processor->process_samples(msgs, "Run::push"), block, drops);
  }
  for (const auto& msg : msgs) {
    if (!push_sample_to_core(*this, msg, block, drops)) {
      return false;
    }
  }
  return true;
}

bool runtime::RunCore::push_named_samples(std::string_view input_name, const Sample& msgs,
                                          bool block, pipeline_internal::InputDropRecords* drops) {
  if (mode == RunMode::Sync) {
    throw_session_error(
        error_codes::kRuntimePush,
        "Run::push(name): push/try_push are not allowed in sync mode; use run(...) instead");
  }
  if (msgs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::push(name): empty sample list");
  }
  const runtime::Endpoint endpoint = named_input_endpoint_or_throw(*this, input_name);
  return push_graph_samples_to_endpoint(*this, endpoint, input_name, msgs, block, drops);
}

bool Run::push(const Sample& msgs) {
  require_async_mode("Run::push");
  if (msgs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::push: empty sample list");
  }
  if (core_ && core_->graph_execution_) {
    if (auto route = graph_default_input_route_processor(*core_)) {
      return core_->push_samples(Sample{route->process_samples(msgs, "Run::push")}, true, nullptr,
                                 routed_drop_port(*core_, msgs));
    }
    return core_->push_samples(msgs, true);
  }
  if (core_ && core_->pipeline.input_route_processor) {
    return push_public_message(
        core_, core_->pipeline.input_route_processor->process_samples(msgs, "Run::push"), true,
        nullptr, routed_drop_port(*core_, msgs));
  }
  for (const auto& msg : msgs) {
    if (!push_sample_impl(msg, true)) {
      return false;
    }
  }
  return true;
}

bool Run::push(std::string_view input_name, const Sample& msgs) {
  require_async_mode("Run::push(name)");
  if (msgs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::push(name): empty sample list");
  }
  if (!core_) {
    throw_session_error(error_codes::kRuntimePush, "Run::push(name): stream is closed");
  }
  const runtime::Endpoint endpoint = named_input_endpoint_or_throw(*core_, input_name);
  if (auto route = graph_input_route_processor_for_endpoint(*core_, endpoint)) {
    return push_graph_samples_to_endpoint(*core_, endpoint, input_name,
                                          Sample{route->process_samples(msgs, "Run::push(name)")},
                                          true, nullptr, routed_drop_port(*core_, msgs));
  }
  return core_->push_named_samples(input_name, msgs, true);
}

bool Run::try_push(const Sample& msgs) {
  require_async_mode("Run::try_push");
  if (msgs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::try_push: empty sample list");
  }
  // Every admission attempt of the call happens before any drop of the call is reported.
  PublicInputDrops drops(core_);
  if (core_ && core_->graph_execution_) {
    if (auto route = graph_default_input_route_processor(*core_)) {
      return core_->push_samples(Sample{route->process_samples(msgs, "Run::try_push")}, false,
                                 drops.drops(), routed_drop_port(*core_, msgs));
    }
    return core_->push_samples(msgs, false, drops.drops());
  }
  if (core_ && core_->pipeline.input_route_processor) {
    return push_public_message(
        core_, core_->pipeline.input_route_processor->process_samples(msgs, "Run::try_push"), false,
        drops.drops(), routed_drop_port(*core_, msgs));
  }
  for (const auto& msg : msgs) {
    if (!push_public_sample(core_, msg, false, drops.drops())) {
      return false;
    }
  }
  return true;
}

bool Run::try_push(std::string_view input_name, const Sample& msgs) {
  require_async_mode("Run::try_push(name)");
  if (msgs.empty()) {
    throw_session_error(error_codes::kInputShape, "Run::try_push(name): empty sample list");
  }
  if (!core_) {
    throw_session_error(error_codes::kRuntimePush, "Run::try_push(name): stream is closed");
  }
  PublicInputDrops drops(core_);
  const runtime::Endpoint endpoint = named_input_endpoint_or_throw(*core_, input_name);
  if (auto route = graph_input_route_processor_for_endpoint(*core_, endpoint)) {
    return push_graph_samples_to_endpoint(
        *core_, endpoint, input_name, Sample{route->process_samples(msgs, "Run::try_push(name)")},
        false, drops.drops(), routed_drop_port(*core_, msgs));
  }
  return core_->push_named_samples(input_name, msgs, false, drops.drops());
}

} // namespace simaai::neat
